"""The VFL environment and one synchronous FL round (Sec. V-A, Steps 1-7).

One round, starting at simulated time t0, with hard barrier t0 + T_syn:

  Steps 1-3  Vehicles in coverage report their status; the server predicts
             each one's remaining sojourn time (mobility/sojourn.py).
  Step 4     The scheduler decides, vehicle by vehicle, whether to select it
             and with which epochs E_v, amplification α_v, upload slot T_s and
             bandwidth b_v. Vehicles already in coverage are considered first
             (random order), then new arrivals in time order (Algorithm 2
             lines 8-10). Selection stops when the scheduler says it is done
             (e.g. N_r vehicles scheduled, Algorithm 2 line 14).
  Step 5     Each selected vehicle downloads the model, trains E_v epochs
             (time from Eq. 4) and waits for its slot.
  Step 6     Uploads compete for the uplink (network/uplink.py, Eqs. 8 and 16).
             An upload fails if the vehicle leaves coverage first.
  Step 7     Soft barrier (Eq. 15): the round ends when N_r updates have arrived,
             otherwise at the hard barrier T_syn (greedy MR-VFL may close earlier).
             The server aggregates  w ← w + Σ q_v α_v Δ_v  (Algorithm 1 line 18).

Actual SGD only runs for the updates that are aggregated: a failed vehicle's
work never reaches the server, so skipping it changes nothing but saves time.
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from ..fl.client import local_train
from ..fl.data import dirichlet_partition, load_dataset
from ..fl.models import build_model
from ..fl.server import aggregate, evaluate
from ..mobility.grid import GridMobility
from ..mobility.sojourn import get_predictor
from ..network.channel import (channel_gain, downlink_time, fading_power, model_bits,
                               predicted_uplink_time, sampled_tx_bits)
from ..network.uplink import UplinkChannel, UploadJob
from ..utils import get_device, set_seed
from .fleet import make_fleet

_DATA_CACHE = {}


def get_data(cfg, name):
    """Load a dataset once per process."""
    key = (name, cfg.DATA_ROOT, cfg.EMNIST_SPLIT)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = load_dataset(name, cfg.DATA_ROOT, cfg.EMNIST_SPLIT)
    return _DATA_CACHE[key]


def road_types_for(cfg, mobility: str) -> list:
    if mobility == "low":
        return list(cfg.LOW_MOBILITY_ROAD_TYPES)
    if mobility == "high":
        return list(cfg.HIGH_MOBILITY_ROAD_TYPES)
    return list(range(cfg.NUM_ROAD_TYPES))


@dataclass
class Decision:
    """What the scheduler tells a selected vehicle (Step 4 control information)."""
    epochs: int                 # E_v local epochs
    alpha: float                # α_v amplification
    bandwidth: float            # b_v (Hz)
    slot: float = None          # T_s: earliest upload time (absolute); None = as soon as trained
    vid: int = None
    t_decide: float = None
    info: dict = None
    extra: dict = field(default_factory=dict)   # scheduler-private data (RL state/action)


class VFLEnv:
    def __init__(self, cfg, dataset: str, seed: int, density: float = None,
                 mobility: str = None, train: bool = True, predictor_seed: int = None):
        self.cfg = cfg
        self.dataset = dataset
        self.seed = seed
        self.train = train                      # False: timing-only (no SGD), used by Fig. 9
        self.device = get_device(cfg.DEVICE)
        self.density = density if density is not None else cfg.TRAFFIC_DENSITY
        self.mobility_level = mobility or cfg.MOBILITY
        self.rng = np.random.default_rng(seed + 1)

        # ---- data: validation hold-out + Dirichlet split over the fleet ----
        x_tr, y_tr, x_te, y_te, self.num_classes = get_data(cfg, dataset)
        area_km2 = math.pi * (cfg.AREA_RADIUS_M / 1000) ** 2
        self.num_vehicles = int(round(self.density * area_km2))
        perm = np.random.default_rng(seed).permutation(len(y_tr))
        val_idx, train_idx = perm[:cfg.VAL_SIZE], perm[cfg.VAL_SIZE:]
        labels = y_tr.numpy()
        parts = dirichlet_partition(labels[train_idx], self.num_vehicles, cfg.DIRICHLET_ALPHA,
                                    np.random.default_rng(seed), min_size=2)
        parts = [train_idx[p] for p in parts]
        self.fleet = make_fleet(parts, labels, self.num_classes, cfg, np.random.default_rng(seed + 2))

        dev = self.device
        self.x_train, self.y_train = x_tr.to(dev), y_tr.to(dev)
        self.x_val, self.y_val = x_tr[val_idx].to(dev), y_tr[val_idx].to(dev)
        self.x_test, self.y_test = x_te.to(dev), y_te.to(dev)
        # fixed subset of the vehicles' training data for the training loss of Fig. 13
        sub = np.random.default_rng(seed + 3).choice(train_idx, min(cfg.TRAIN_LOSS_SAMPLES, len(train_idx)),
                                                     replace=False)
        self.x_trsub, self.y_trsub = x_tr[sub].to(dev), y_tr[sub].to(dev)

        # ---- model ----
        set_seed(seed)
        model_name = getattr(cfg, f"MODEL_{dataset.upper()}")
        self.model = build_model(model_name, x_tr.shape[1], self.num_classes, x_tr.shape[-1]).to(dev)
        self.global_vec = parameters_to_vector(self.model.parameters()).detach()
        self.model_bits = model_bits(self.global_vec.numel(), cfg)

        # ---- mobility + sojourn predictor ----
        road_types = road_types_for(cfg, self.mobility_level)
        self.mobility = GridMobility(cfg, self.num_vehicles, road_types, seed)
        # The predictor learns from other vehicles on this same road network (see sojourn.py).
        # predictor_seed is kept for backwards compatibility but must not point at another network.
        self.predictor = get_predictor(cfg, road_types, self.num_vehicles,
                                       seed if predictor_seed is None else predictor_seed)
        self.pred_ratio = self._check_predictor()

        self.clock = 0.0
        self.round = 0
        self.prev_loss = None

    def _check_predictor(self, horizon: float = 2000.0, step: float = 5.0) -> float:
        """Median of predicted / true remaining sojourn on this run's own traffic (should be ~1).
        Logged with every run so a predictor that does not fit the roads is caught early."""
        ratios = []
        for t in np.arange(step, horizon, step):
            for vid in self.mobility.in_coverage_at(float(t)):
                st = self.mobility.state(vid, float(t))
                true = self.mobility.exit_time(vid, float(t)) - t
                if st is not None and true > 0:
                    ratios.append(self.predictor.predict(st, true) / true)
        return float(np.median(ratios)) if ratios else float("nan")

    # ------------------------------------------------------------------ Step 2-3
    def observe(self, vid: int, t: float) -> dict:
        """Information the server has about vehicle `vid` at time t (None if out of coverage)."""
        st = self.mobility.state(vid, t)
        if st is None:
            return None
        v = self.fleet[vid]
        true_exit = self.mobility.exit_time(vid, t)
        pred_remaining = self.predictor.predict(st, true_exit - t)
        t_up = predicted_uplink_time(self.model_bits, v.bandwidth, v.power, st["dist"], self.cfg)
        t_down = predicted_uplink_time(self.model_bits, self.cfg.SERVER_BANDWIDTH_MHZ * 1e6,
                                       10 ** ((self.cfg.SERVER_TX_POWER_DBM - 30) / 10),
                                       st["dist"], self.cfg) if self.cfg.INCLUDE_DOWNLINK else 0.0
        return {"vid": vid, "t": t, "dist": st["dist"], "speed": st["speed"],
                "time_in_cov": st["time_in_cov"],
                "pred_remaining": pred_remaining, "true_exit": true_exit,
                "epoch_time": v.epoch_time, "t_up_pred": t_up, "t_down_pred": t_down,
                "num_samples": v.num_samples, "data_fraction": v.data_fraction,
                "label_coverage": v.label_coverage, "bandwidth": v.bandwidth,
                "n_recent": v.n_recent(self.round, self.cfg.FAIRNESS_WINDOW_ROUNDS),
                "n_selected": len(v.selected_rounds)}

    # ------------------------------------------------------------------ helpers
    def train_vehicle(self, vid: int, start_vec: torch.Tensor, epochs: int) -> torch.Tensor:
        """Local SGD on vehicle vid; returns Δ_v."""
        v = self.fleet[vid]
        idx = torch.as_tensor(v.indices, device=self.device)
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + self.round * 1_009 + vid)
        return local_train(self.model, start_vec, self.x_train[idx], self.y_train[idx], epochs,
                           self.cfg.LEARNING_RATE, self.cfg.BATCH_SIZE, gen)

    def evaluate_test(self):
        return evaluate(self.model, self.global_vec, self.x_test, self.y_test)

    def train_loss(self) -> float:
        """Loss of the global model on a fixed subset of the training data (Fig. 13)."""
        return evaluate(self.model, self.global_vec, self.x_trsub, self.y_trsub)[1]

    def val_accuracy(self, vec: torch.Tensor) -> float:
        return evaluate(self.model, vec, self.x_val, self.y_val)[0]

    def make_upload_job(self, d: Decision, ready: float, deadline: float) -> UploadJob:
        """Realised channel for a vehicle's upload (random shadowing/fading/retransmissions)."""
        v = self.fleet[d.vid]
        st = self.mobility.state(d.vid, min(ready, deadline - 1e-6)) or self.mobility.state(d.vid, d.t_decide)
        dist = st["dist"]
        return UploadJob(vid=d.vid, ready=ready,
                         bits=sampled_tx_bits(self.model_bits, self.cfg, self.rng),
                         bandwidth=d.bandwidth, power=v.power,
                         gain=channel_gain(dist, self.cfg, self.rng),
                         fading=fading_power(dist, self.cfg, self.rng),
                         deadline=deadline, payload=d)

    # ------------------------------------------------------------------ one round
    def run_round(self, scheduler) -> dict:
        cfg = self.cfg
        r, t0 = self.round, self.clock
        hard = t0 + cfg.SYNC_LIMIT_S
        n_required = scheduler.required_updates(r)

        # Steps 1-3: who is in coverage now, and who arrives during the round.
        present = self.mobility.in_coverage_at(t0)
        self.rng.shuffle(present)
        present_infos = [i for i in (self.observe(v, t0) for v in present) if i is not None]
        scheduler.on_round_start(self, r, t0, n_required, present_infos)
        events = [(t0, i["vid"]) for i in present_infos]
        events += [(t, v) for t, v in self.mobility.arrivals_between(t0, hard)]

        # Step 4: sequential scheduling decisions.
        decisions, jobs, latencies, seen = [], [], [], set()
        closed = False                                    # scheduler ended the selection window early
        for t, vid in events:
            if scheduler.done_selecting():
                break
            if scheduler.closes_selection(t):
                closed = True
                break
            if vid in seen:
                continue                                  # one decision per vehicle per round
            seen.add(vid)
            info = self.observe(vid, t)
            if info is None:
                continue
            tic = time.perf_counter()
            d = scheduler.decide(self, info)
            latencies.append(time.perf_counter() - tic)
            if d is None:
                continue
            d.vid, d.t_decide, d.info = vid, t, info

            # Step 5: true timeline of this vehicle (download -> train -> wait for slot).
            exit_ = info["true_exit"]
            t_down = downlink_time(self.model_bits, info["dist"], cfg, self.rng)
            ready = t + t_down + d.epochs * self.fleet[vid].epoch_time
            if d.slot is not None:
                ready = max(ready, d.slot)
            decisions.append(d)
            jobs.append(self.make_upload_job(d, ready, deadline=min(exit_, hard)))

        # Step 6: competing uploads.
        channel = UplinkChannel(cfg, t0)
        for j in sorted(jobs, key=lambda j: j.ready):
            channel.add(j)
        finished = channel.advance(hard)
        done = sorted((j for j in finished if j.status == "done"), key=lambda j: j.end)

        # Step 7: soft / hard synchronisation barrier (Eq. 15): the round ends when N_r
        # updates have arrived, otherwise at the hard barrier T_syn. Only in greedy mode
        # (no fixed N_r) can MR-VFL close the round early, once it predicts that no further
        # vehicle can finish (`closed`, Sec. VI-F).
        if len(done) >= n_required:
            t_end = done[n_required - 1].end
            aggregated = done[:n_required]
        elif closed:
            t_end = max([j.end for j in finished] + [t0])       # everyone scheduled resolved
            aggregated = done
        else:
            t_end = hard
            aggregated = done
        t_end = min(max(t_end, t0 + cfg.MOBILITY_DT_S), hard)
        decisions = [d for d in decisions if d.t_decide <= t_end]   # later decisions never happened

        # Aggregation (Algorithm 1 line 18).
        thetas = {}
        if self.train and aggregated:
            deltas, weights = [], []
            for j in aggregated:
                d = j.payload
                deltas.append(d.alpha * self.train_vehicle(d.vid, self.global_vec, d.epochs))
                weights.append(self.fleet[d.vid].num_samples)
            new_vec = aggregate(self.global_vec, deltas, weights)

            # θ_acc,v (Eq. 34): accuracy gain due to v's update, measured leave-one-out
            # on the server validation set: acc(new model) − acc(new model without v).
            if scheduler.needs_theta and cfg.THETA_ACC_MODE == "real":
                acc_all = self.val_accuracy(new_vec)
                for k, j in enumerate(aggregated):
                    others = [x for i, x in enumerate(deltas) if i != k]
                    w_others = [x for i, x in enumerate(weights) if i != k]
                    thetas[j.vid] = acc_all - self.val_accuracy(aggregate(self.global_vec, others, w_others))
            self.global_vec = new_vec

        # Book-keeping for fairness (n_v) and logging.
        for d in decisions:
            self.fleet[d.vid].selected_rounds.append(r)
        for j in aggregated:
            self.fleet[j.vid].n_success += 1

        result = {
            "round": r + 1, "t_start": t0, "round_time": t_end - t0,
            "n_required": n_required, "n_scheduled": len(decisions),
            "n_success": len(aggregated),
            "selection_time": (max(d.t_decide for d in decisions) - t0) if decisions else 0.0,
            "decision_ms_mean": 1000 * float(np.mean(latencies)) if latencies else 0.0,
            "decision_ms_total": 1000 * float(np.sum(latencies)),
            "mean_epochs": float(np.mean([j.payload.epochs for j in aggregated])) if aggregated else 0.0,
            "mean_alpha": float(np.mean([j.payload.alpha for j in aggregated])) if aggregated else 0.0,
            "mean_wait": float(np.mean([j.wait_time for j in finished if j.wait_time is not None]))
            if any(j.wait_time is not None for j in finished) else 0.0,
        }
        if self.train and (r + 1) % cfg.EVAL_EVERY == 0:
            result["accuracy"], result["loss"] = self.evaluate_test()
            result["train_loss"] = self.train_loss()

        scheduler.on_round_end(self, r, decisions, aggregated, thetas, t_end)
        self.clock = t_end
        self.round += 1
        return result

    def converged(self, result) -> bool:
        """Eq. 18 stop rule: loss decrease below φ (disabled when PERF_THRESHOLD_PHI = 0)."""
        phi = self.cfg.PERF_THRESHOLD_PHI
        loss = result.get("loss")
        stop = phi > 0 and loss is not None and self.prev_loss is not None and \
            0 <= self.prev_loss - loss <= phi
        self.prev_loss = loss if loss is not None else self.prev_loss
        return stop
