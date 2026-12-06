"""Scheduler interface used by VFLEnv.run_round.

A scheduler answers three questions each round:
  * required_updates(r): N_r, the soft-barrier count (Eq. 15),
  * decide(env, info):   select this vehicle? with which E_v, α_v, T_s, b_v,
  * done_selecting():    stop considering more vehicles this round?

Selection modes (Sec. VI-F):
  * "constant": schedule exactly N_r vehicles per round (N_r = DEVICES_PER_ROUND
                unless a macro schedule is given),
  * "greedy":   schedule every vehicle the policy accepts; N_r is
                GREEDY_REQUIRED_UPDATES, so the round normally runs to the hard barrier,
  * "macro":    N_r follows a macro schedule (Eq. 31 sigmoid, linear, ...).
"""

import math

from ..core.macro import MACRO_SCHEDULES


class Scheduler:
    name = "base"
    needs_theta = False          # True if on_round_end needs θ_acc,v (MR-VFL reward)

    def __init__(self, cfg, selection: str = "constant", macro: str = None):
        if cfg.ROUNDS <= 0:
            raise ValueError("cfg.ROUNDS must be set (use common.with_rounds(cfg, dataset))")
        self.cfg = cfg
        self.selection = selection
        self.macro = macro
        self.n_scheduled = 0
        self.target = 0

    def required_updates(self, r: int) -> int:
        if self.selection == "greedy":
            return int(self.cfg.GREEDY_REQUIRED_UPDATES)
        if self.selection == "macro":
            return MACRO_SCHEDULES[self.macro](r, self.cfg)
        return int(self.cfg.DEVICES_PER_ROUND)

    def selection_target(self, n_required: int) -> float:
        """How many vehicles to schedule this round (Algorithm 2 line 14)."""
        return math.inf if self.selection == "greedy" else n_required

    def on_round_start(self, env, r, t0, n_required, present_infos):
        self.round, self.t0, self.n_required = r, t0, n_required
        self.n_scheduled = 0
        self.target = self.selection_target(n_required)

    def done_selecting(self) -> bool:
        return self.n_scheduled >= self.target

    def closes_selection(self, t: float) -> bool:
        """True if no vehicle arriving at time t or later can still finish this round.

        Only MR-VFL uses its predictions for this (Sec. VI-F: in greedy mode the
        benchmarks run to the synchronous limit, MR-VFL ends rounds earlier).
        """
        return False

    def decide(self, env, info):
        d = self._decide(env, info)
        if d is not None:
            self.n_scheduled += 1
        return d

    def _decide(self, env, info):
        raise NotImplementedError

    def on_round_end(self, env, r, decisions, aggregated, thetas, t_end):
        pass
