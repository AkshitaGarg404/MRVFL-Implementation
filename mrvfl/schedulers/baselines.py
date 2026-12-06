"""Fixed-rule schedulers: FedAvg, AVFL (+ variants), FDL-FL, FEDDATE-CS.

All of them pick vehicles first come, first served (vehicles in coverage at
round start in random order, then arrivals), i.e. random selection as in
FedAvg. They differ in how many epochs a vehicle trains and how its update is
scaled (core/avfl.py), and FEDDATE-CS / AVFL-filter in which vehicles they accept.
None of them chooses upload slots (upload as soon as trained) or bandwidth
(each vehicle uses its own b_v).
"""

import math

from ..core.avfl import adaptive_epochs, amplification, e_low
from ..env.vfl_env import Decision
from .base import Scheduler


class FixedRuleScheduler(Scheduler):
    """method in {"fedavg", "avfl", "avfl_a", "fdl_fl", "avfl_filter"}."""

    def __init__(self, cfg, method: str, selection: str = "constant", macro: str = None):
        super().__init__(cfg, selection, macro)
        self.method = method
        self.name = method

    def _decide(self, env, info):
        E = self.cfg.LOCAL_EPOCHS
        if self.method == "fedavg":
            # FedAvg ignores mobility: always E epochs, α = 1 (fails if the vehicle leaves).
            return Decision(epochs=E, alpha=1.0, bandwidth=info["bandwidth"])

        # AVFL family: Eq. 21 with the predicted sojourn time.
        overhead = info["t_down_pred"] + info["t_up_pred"]
        e_v = adaptive_epochs(info["pred_remaining"], overhead, info["epoch_time"], E, self.cfg)
        need = e_low(info["data_fraction"], info["label_coverage"], self.round,
                     self.cfg.ROUNDS, E, self.cfg)                   # E_low, Eq. 14
        if self.method == "avfl_filter" and e_v < need:
            return None          # benchmark of Sec. VI-F: skip vehicles without enough sojourn time
        e_v = max(1, e_v)        # without the filter a vehicle still tries at least one epoch
        return Decision(epochs=e_v, alpha=amplification(self.method, e_v, E, self.cfg, elow=need),
                        bandwidth=info["bandwidth"])


class FeddateCSScheduler(Scheduler):
    """FEDDATE-CS (Li et al., TMC 2023), re-implemented from its core idea.

    Surplus client scheduling: select (1 + FEDDATE_SURPLUS_RATIO)·N_r vehicles,
    preferring those most likely to finish (largest predicted time margin), and
    aggregate the first N_r updates that arrive. Local training is FedAvg-style
    (E epochs, no amplification).
    """
    name = "feddate_cs"

    def selection_target(self, n_required):
        if self.selection == "greedy":
            return math.inf
        return math.ceil((1 + self.cfg.FEDDATE_SURPLUS_RATIO) * n_required)

    def _margin(self, info):
        E = self.cfg.LOCAL_EPOCHS
        t_total = info["t_down_pred"] + E * info["epoch_time"] + info["t_up_pred"]
        return info["pred_remaining"] - t_total

    def on_round_start(self, env, r, t0, n_required, present_infos):
        super().on_round_start(env, r, t0, n_required, present_infos)
        # Rank vehicles present now by their margin; keep the best ones (up to the target).
        ranked = sorted(present_infos, key=self._margin, reverse=True)
        k = len(ranked) if self.target == math.inf else int(self.target)
        self.allowed_now = {i["vid"] for i in ranked[:k]}
        self.t0 = t0

    def _decide(self, env, info):
        is_present = info["t"] == self.t0
        if is_present and info["vid"] not in self.allowed_now:
            return None
        if not is_present and self._margin(info) <= 0:
            return None             # arrivals: only those expected to finish
        return Decision(epochs=self.cfg.LOCAL_EPOCHS, alpha=1.0, bandwidth=info["bandwidth"])
