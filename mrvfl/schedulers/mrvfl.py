"""MR-VFL dual-timescale scheduler (Sec. V-C).

Macro timescale: N_r from the sigmoid schedule, Eq. 31 (selection="macro").
Micro timescale: for every vehicle considered (in coverage at round start or
arriving later), the Mamba actor-critic outputs the action of Eq. 33:

    a = (x_v, T_s, b_v, α_v)

decoded with the paper's constraints:
    * E_v >= E_low (Eq. 14) and E_v <= E
    * finish within the predicted sojourn with margin ξ (Eqs. 9, 12)
    * upload before the hard barrier (Eq. 19b)
    * 1 <= α_v <= E / E_low (Eq. 13) and α_v < β_v = E / E_v (Corollary V.3)
    * b_v within the Table-I vehicle bandwidth range
If no feasible slot exists the vehicle is not selected (x_v = 0).

State (Eq. 32): context token (round index, elapsed round time, scheduled
count vs N_r, FL workload, bandwidth use now and per remaining time slot) +
one token per vehicle already scheduled this round + the candidate's token.
Vehicle status features follow Eq. 32: predicted departure, time since
arrival, selection counts, data quality, T_com and T_cmp, and (for scheduled
vehicles) their action.

Reward (Eq. 34), given once the round outcome is known:
    r = x_v [ c1 (|V_t|/N_r)(T_syn − T_s) + c2 θ_acc,v − c3 (e^{n_v} − 1) ]
x_v = 1 only if v's update was successfully aggregated (Eq. 11).
An extra penalty λ·violation enforces the fairness constraint Eq. 17 by
primal-dual updates of λ (Theorem V.6). A scheduled vehicle that fails gets
−λ_fail (violation of the sojourn constraint Eq. 12), with λ_fail updated the
same way (start value REWARD_FAIL_PENALTY, target failure rate FAIL_TOLERANCE).
"""

import math

import numpy as np

from ..core.avfl import e_low, usable_time
from ..env.vfl_env import Decision
from .base import Scheduler

VEH_FEATURES = 13


def ctx_dim(cfg) -> int:
    return 6 + cfg.NUM_TIME_SLOTS


def veh_shape(cfg) -> tuple:
    return (cfg.MAX_SCHEDULED_TOKENS + 1, VEH_FEATURES)


class MRVFLScheduler(Scheduler):
    name = "mrvfl"
    needs_theta = True

    def __init__(self, cfg, agent, selection="macro", macro="sigmoid", learn=False):
        super().__init__(cfg, selection, macro)
        self.agent = agent
        self.learn = learn
        self.trajectory = []         # [(state, action, reward)] waiting for their next state
        self.episode_rewards = []
        self.terms = {"time": [], "acc": [], "fair": [], "n_sched": 0, "n_fail": 0}   # logging only

    # ------------------------------------------------------------------ state
    def _vehicle_token(self, info, t, d=None, candidate=False):
        cfg = self.cfg
        E, T = cfg.LOCAL_EPOCHS, cfg.SYNC_LIMIT_S
        bw_lo, bw_hi = cfg.VEHICLE_BANDWIDTH_MHZ
        return [
            (info["t"] + info["pred_remaining"] - t) / 60.0,       # predicted departure (from now)
            (info["time_in_cov"] + t - info["t"]) / 60.0,          # time since arrival
            info["n_recent"] / cfg.FAIRNESS_WINDOW_ROUNDS,         # recent selections n_v
            info["n_selected"] / (self.round + 1),                 # cumulative selection rate
            info["data_fraction"], info["label_coverage"],         # data quality
            info["t_up_pred"] / 10.0,                              # T_com (with packet loss)
            info["epoch_time"] * E / 60.0,                         # T_cmp for E epochs
            ((d.slot - t) / T) if d else 0.0,                      # scheduled slot
            (d.epochs / E) if d else 0.0,
            ((d.bandwidth / 1e6 - bw_lo) / (bw_hi - bw_lo)) if d else 0.0,
            ((d.alpha - 1) / max(1, E - 1)) if d else 0.0,
            1.0 if candidate else 0.0,
        ]

    def _bandwidth_use(self, a, b):
        """Fraction of the uplink capacity planned for use during [a, b)."""
        cap = self.cfg.SERVER_BANDWIDTH_MHZ * 1e6
        used = sum(d.bandwidth for d in self.scheduled
                   if d.slot < b and d.slot + d.info["t_up_pred"] > a)
        return min(used / cap, 2.0)

    def build_state(self, env, info):
        cfg = self.cfg
        t, T = info["t"], cfg.SYNC_LIMIT_S
        end = self.t0 + T
        n_req = min(self.n_required, cfg.MACRO_KMAX)
        edges = np.linspace(t, end, cfg.NUM_TIME_SLOTS + 1)
        ctx = [self.round / max(1, cfg.ROUNDS - 1), (t - self.t0) / T,
               self.n_scheduled / max(1, n_req), n_req / cfg.MACRO_KMAX,
               env.model_bits / 1e8,                                  # FL workload w(r)
               self._bandwidth_use(t, t + 1.0)]
        ctx += [self._bandwidth_use(edges[i], edges[i + 1]) for i in range(cfg.NUM_TIME_SLOTS)]

        M = cfg.MAX_SCHEDULED_TOKENS
        veh = np.zeros(veh_shape(cfg), np.float32)              # left-padded with zeros
        recent = self.scheduled[-M:]
        for k, d in enumerate(recent):
            veh[M - len(recent) + k] = self._vehicle_token(d.info, t, d)
        veh[M] = self._vehicle_token(info, t, candidate=True)
        return np.array(ctx, np.float32), veh

    # ------------------------------------------------------------------ action
    def decode(self, info, a):
        """Turn the actor's output a ∈ [0,1]^4 into a feasible Decision (or None)."""
        cfg = self.cfg
        if a[0] < 0.5:
            return None                                            # x_v = 0
        E, t = cfg.LOCAL_EPOCHS, info["t"]
        elow = e_low(info["data_fraction"], info["label_coverage"], self.round, cfg.ROUNDS, E, cfg)
        ep, t_down, t_up = info["epoch_time"], info["t_down_pred"], info["t_up_pred"]

        earliest = t + t_down + elow * ep                          # ready with E_low epochs
        latest = min(self.t0 + cfg.SYNC_LIMIT_S,                   # Eq. 19b
                     t + usable_time(info["pred_remaining"], cfg)) - t_up   # Eqs. 9, 12
        if earliest > latest:
            return None                                            # infeasible -> not selected
        slot = earliest + float(a[1]) * (latest - earliest)
        epochs = int(min(E, max(elow, math.floor((slot - t - t_down) / ep))))

        # b_v between the Table-I minimum and the vehicle's own bandwidth (its radio cannot use
        # more; the benchmarks always use exactly this), never more than the server pool (Eq. 16).
        bw_lo, _ = cfg.VEHICLE_BANDWIDTH_MHZ
        bw_hi = min(info["bandwidth"] / 1e6, cfg.SERVER_BANDWIDTH_MHZ)
        bw_lo = min(bw_lo, bw_hi)
        bandwidth = (bw_lo + float(a[2]) * (bw_hi - bw_lo)) * 1e6

        alpha = 1.0
        if epochs < E:
            alpha_max = min(E / elow, E / epochs)                  # Eq. 13 and Corollary V.3
            alpha = 1.0 + float(a[3]) * (alpha_max - 1.0) * 0.999  # strictly below β
        return Decision(epochs=epochs, alpha=alpha, bandwidth=bandwidth, slot=slot)

    # ------------------------------------------------------------------ hooks
    def on_round_start(self, env, r, t0, n_required, present_infos):
        super().on_round_start(env, r, t0, n_required, present_infos)
        self.scheduled = []
        self.round_log = []          # every decision of this round: state, action, Decision
        self.min_cycle = min((self._cycle(i) for i in present_infos), default=0.0)

    def _cycle(self, info) -> float:
        """Shortest predicted download + E_low-epoch training + upload time of a vehicle."""
        elow_min = max(1, math.ceil(self.cfg.ELOW_MIN_FRACTION * self.cfg.LOCAL_EPOCHS))
        return info["t_down_pred"] + elow_min * info["epoch_time"] + info["t_up_pred"]

    def closes_selection(self, t: float) -> bool:
        """Stop selecting once no vehicle (judged by the fastest one seen this round) can
        finish before the hard barrier, so the round ends when the scheduled ones are done
        instead of waiting for T_syn (Sec. VI-F, greedy: MR-VFL cuts ~10% per round)."""
        if not self.cfg.MRVFL_PREDICTIVE_CLOSE or self.selection != "greedy":
            return False          # with a fixed N_r, Eq. 15 decides when the round ends
        return t > self.t0 + self.cfg.SYNC_LIMIT_S - (1 + self.cfg.XI_SAFETY_MARGIN) * self.min_cycle

    def decide(self, env, info):
        self.min_cycle = min(self.min_cycle, self._cycle(info)) if self.min_cycle else self._cycle(info)
        state = self.build_state(env, info)
        a = self.agent.act(state, explore=self.learn)
        d = self.decode(info, a)
        self.round_log.append({"state": state, "action": a, "decision": d,
                               "vid": info["vid"], "t": info["t"]})
        if d is not None:
            d.info = info
            self.scheduled.append(d)
            self.n_scheduled += 1
        return d

    def on_round_end(self, env, r, decisions, aggregated, thetas, t_end):
        if not self.learn:
            return
        cfg = self.cfg
        success = {j.vid for j in aggregated}
        n_sched = sum(1 for e in self.round_log if e["decision"] is not None and e["t"] <= t_end)
        ratio = min(1.0, n_sched / max(1, self.n_required))

        # Fairness constraint Eq. 17: Σ_{v scheduled} exp(n_v) <= Γ, with dual ascent on λ.
        n_v = {d.vid: env.fleet[d.vid].n_recent(r, cfg.FAIRNESS_WINDOW_ROUNDS) for d in decisions}
        violation = sum(math.exp(n) for n in n_v.values()) - cfg.FAIRNESS_GAMMA
        self.agent.dual_lambda = max(0.0, self.agent.dual_lambda + cfg.DUAL_LR * violation / cfg.FAIRNESS_GAMMA)
        fair_pen = self.agent.dual_lambda * max(0.0, violation) / (cfg.FAIRNESS_GAMMA * max(1, n_sched))

        for e in self.round_log:
            if e["t"] > t_end:
                continue                                  # decision never happened
            d, reward = e["decision"], 0.0
            if d is not None:
                self.terms["n_sched"] += 1
                self.terms["n_fail"] += e["vid"] not in success
            if d is not None and e["vid"] not in success:
                # Scheduled but not aggregated: the sojourn constraint (Eq. 12) was violated.
                # Lagrangian penalty λ_fail (Theorem V.6 treats constraints (12)-(17) this way),
                # so selecting a vehicle that cannot finish is worse than not selecting it.
                reward = -self.agent.fail_lambda
            if d is not None and e["vid"] in success:     # x_v = 1 (Eq. 11)
                ts = (d.slot - self.t0) / cfg.SYNC_LIMIT_S if cfg.REWARD_TIME_NORMALISE else d.slot - self.t0
                tsyn = 1.0 if cfg.REWARD_TIME_NORMALISE else cfg.SYNC_LIMIT_S
                theta = thetas.get(e["vid"], 0.0) if cfg.THETA_ACC_MODE == "real" else \
                    0.01 * d.info["data_fraction"] * d.epochs / cfg.LOCAL_EPOCHS   # proxy
                t_time = cfg.REWARD_C1 * ratio * (tsyn - ts)
                t_acc = cfg.REWARD_C2 * theta
                t_fair = cfg.REWARD_C3 * (math.exp(n_v.get(e["vid"], 0)) - 1)
                reward = t_time + t_acc - t_fair - fair_pen
                self.terms["time"].append(t_time)
                self.terms["acc"].append(t_acc)
                self.terms["fair"].append(t_fair)
            self.trajectory.append((e["state"], e["action"], reward))
            self.episode_rewards.append(reward)

        # Dual ascent on λ_fail: grows while the failure rate of scheduled vehicles exceeds
        # FAIL_TOLERANCE (prediction errors make a few failures unavoidable), shrinks otherwise.
        n_dec = sum(1 for e in self.round_log if e["decision"] is not None and e["t"] <= t_end)
        n_fail = sum(1 for e in self.round_log if e["decision"] is not None and e["t"] <= t_end
                     and e["vid"] not in success)
        if n_dec:
            self.agent.fail_lambda = max(0.0, self.agent.fail_lambda
                                         + cfg.DUAL_LR * (n_fail / n_dec - cfg.FAIL_TOLERANCE))

        # Push (s, a, r, s') for every decision whose successor is known.
        for (s, a, rew), (s2, _, _) in zip(self.trajectory[:-1], self.trajectory[1:]):
            self.agent.memory.push(s, a, rew, s2, done=False)
        self.trajectory = self.trajectory[-1:]

    def end_episode(self):
        """Close the episode: the last transition is terminal."""
        if self.learn and self.trajectory:
            s, a, rew = self.trajectory[0]
            self.agent.memory.push(s, a, rew, s, done=True)
        self.trajectory = []
        total = float(np.sum(self.episode_rewards))
        self.episode_rewards = []
        return total

    def pop_terms(self) -> dict:
        """Mean size of each Eq.-34 term this episode (for balancing c1, c2, c3) and the failure rate."""
        t = self.terms
        out = {f"term_{k}": float(np.mean(t[k])) if t[k] else 0.0 for k in ("time", "acc", "fair")}
        out["term_acc_absmean"] = float(np.mean(np.abs(t["acc"]))) if t["acc"] else 0.0
        out["fail_rate"] = t["n_fail"] / max(1, t["n_sched"])
        self.terms = {"time": [], "acc": [], "fair": [], "n_sched": 0, "n_fail": 0}
        return out
