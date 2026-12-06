"""Asynchronous FL benchmarks of Fig. 12: FedAsync, FedBuff, FADAS, PORT.

Same vehicles, mobility, channel and data as the synchronous methods. There
are no rounds: every vehicle in coverage downloads the current global model,
trains E epochs and uploads (competing for the uplink, network/uplink.py).
If it is still in coverage when its upload completes, it starts again.
The server applies updates as they arrive. For plotting, one "round" =
DEVICES_PER_ROUND received updates (Table I devices per round).

Server rules (re-implemented from the cited papers' core update equations):
  fedasync (Xie et al. 2019):  w ← (1 − a_τ) w + a_τ w_v,  a_τ = a (τ + 1)^(−e)
  fedbuff  (Nguyen et al. 2022): buffer K updates, w ← w + η_g · mean(Δ / sqrt(1 + τ))
  fadas    (Wang et al. 2024):  buffered + AMSGrad server optimiser with a
                                delay-adaptive step η·min(1, τ_c / τ_max)
  port     (Su & Li 2022):      buffered; drop updates staler than τ_max;
                                weight by data size, staleness and agreement
                                (cosine) with the buffer's mean direction
τ = staleness = number of global versions since the vehicle downloaded the model.
"""

import torch
import torch.nn.functional as F

from .env.vfl_env import Decision
from .network.channel import downlink_time
from .network.uplink import UplinkChannel

METHODS = ("fedasync", "fedbuff", "fadas", "port")


class AsyncServer:
    def __init__(self, cfg, method, global_vec):
        self.cfg, self.method = cfg, method
        self.w = global_vec
        self.version = 0
        self.buffer = []                     # (Δ, staleness, num_samples)
        self.m = torch.zeros_like(global_vec)
        self.v = torch.zeros_like(global_vec)
        self.v_hat = torch.zeros_like(global_vec)

    def receive(self, delta, staleness, num_samples):
        cfg = self.cfg
        if self.method == "fedasync":
            a = cfg.FEDASYNC_MIXING * (staleness + 1) ** (-cfg.FEDASYNC_STALENESS_EXP)
            local = self.w + delta           # vehicle's model in the current coordinate frame
            self.w = (1 - a) * self.w + a * local
            self.version += 1
            return
        if self.method == "port" and staleness > cfg.PORT_MAX_STALENESS:
            return                           # too stale: discarded
        self.buffer.append((delta, staleness, num_samples))
        if len(self.buffer) >= cfg.DEVICES_PER_ROUND:
            self._flush()

    def _flush(self):
        cfg = self.cfg
        deltas = torch.stack([d for d, _, _ in self.buffer])
        if self.method == "fedbuff":
            # FedBuff scales each update by its staleness, s(τ) = 1 / sqrt(1 + τ)
            stale = torch.tensor([(1 + s) ** -0.5 for _, s, _ in self.buffer],
                                 device=deltas.device, dtype=deltas.dtype)
            self.w = self.w + cfg.FEDBUFF_SERVER_LR * (deltas * stale[:, None]).mean(0)
        elif self.method == "fadas":
            g = deltas.mean(0)
            b1, b2 = cfg.FADAS_BETAS
            self.m = b1 * self.m + (1 - b1) * g
            self.v = b2 * self.v + (1 - b2) * g * g
            self.v_hat = torch.maximum(self.v_hat, self.v)
            tau_max = max(s for _, s, _ in self.buffer)
            lr = cfg.FADAS_SERVER_LR * min(1.0, cfg.FADAS_DELAY_THRESHOLD / max(tau_max, 1e-9))
            # ε (FADAS_EPS) as in adaptive federated optimisation (Reddi et al. 2021): ~1e-3;
            # a tiny ε turns near-zero coordinates into full-size noisy steps
            self.w = self.w + lr * self.m / (self.v_hat.sqrt() + cfg.FADAS_EPS)
        elif self.method == "port":
            mean_dir = deltas.mean(0)
            weights = []
            for d, s, n in self.buffer:
                agree = (1 + F.cosine_similarity(d, mean_dir, dim=0).item()) / 2
                weights.append(n * (s + 1) ** -0.5 * agree)
            q = torch.tensor(weights, device=deltas.device, dtype=deltas.dtype)
            q = q / q.sum()
            self.w = self.w + (deltas * q[:, None]).sum(0)
        self.buffer = []
        self.version += 1


def run_async(env, method: str, rounds: int, on_round=None) -> list:
    """Run an asynchronous method on `env` for `rounds` logging rounds."""
    cfg = env.cfg
    E, K = cfg.LOCAL_EPOCHS, cfg.DEVICES_PER_ROUND
    server = AsyncServer(cfg, method, env.global_vec)
    channel = UplinkChannel(cfg, env.clock)
    busy = set()                             # vehicles currently training/uploading
    dt = cfg.MOBILITY_DT_S
    t = env.clock
    results, received, round_start = [], 0, t

    def start_job(vid, now):
        info = env.observe(vid, now)
        if info is None or vid in busy:
            return
        d = Decision(epochs=E, alpha=1.0, bandwidth=info["bandwidth"], vid=vid, t_decide=now, info=info)
        d.extra = {"start_vec": server.w.clone(), "version": server.version}
        ready = now + downlink_time(env.model_bits, info["dist"], cfg, env.rng) + E * env.fleet[vid].epoch_time
        channel.add(env.make_upload_job(d, ready, deadline=info["true_exit"]))
        busy.add(vid)

    for vid in env.mobility.in_coverage_at(t):
        start_job(vid, t)

    while len(results) < rounds and t - round_start < 10 * cfg.SYNC_LIMIT_S:
        t_next = t + dt
        for _, vid in env.mobility.arrivals_between(t, t_next):
            start_job(vid, t_next)
        for job in channel.advance(t_next):
            busy.discard(job.vid)
            if job.status == "done":
                d = job.payload
                if env.train:
                    delta = env.train_vehicle(job.vid, d.extra["start_vec"], E)
                    server.receive(delta, server.version - d.extra["version"], env.fleet[job.vid].num_samples)
                received += 1
                if received % K == 0:                       # one logging "round"
                    env.global_vec = server.w
                    res = {"round": len(results) + 1, "t_start": round_start,
                           "round_time": job.end - round_start, "n_success": K,
                           "version": server.version}
                    if env.train:
                        res["accuracy"], res["loss"] = env.evaluate_test()
                        res["train_loss"] = env.train_loss()
                    results.append(res)
                    if on_round:
                        on_round(res)
                    env.round += 1
                    round_start = job.end
            if job.end is not None and env.mobility.state(job.vid, t_next) is not None:
                start_job(job.vid, t_next)                  # still in coverage: go again
        t = t_next
    env.clock = t
    env.global_vec = server.w
    return results
