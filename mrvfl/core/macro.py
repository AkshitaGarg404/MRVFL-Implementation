"""Macro (long-timescale) scheduling: how many vehicles to aggregate in round r.

Paper Eq. 31 (sigmoid, motivated by Theorem V.4: few vehicles early for fast
convergence, more later for a better final model):

    K_r = K0 + (Kmax − K0) / (1 + exp(−κ1 (r − κ2)))

Fig. 8 compares it with a linear schedule, a constant schedule and FedAvg.
"""

import math


def sigmoid_k(r: int, cfg) -> int:
    kappa2 = cfg.MACRO_KAPPA2_FRACTION * cfg.ROUNDS
    k = cfg.MACRO_K0 + (cfg.MACRO_KMAX - cfg.MACRO_K0) / (1 + math.exp(-cfg.MACRO_KAPPA1 * (r - kappa2)))
    return int(round(k))


def linear_k(r: int, cfg) -> int:
    frac = r / max(1, cfg.ROUNDS - 1)
    return int(round(cfg.MACRO_K0 + frac * (cfg.MACRO_KMAX - cfg.MACRO_K0)))


def constant_k(r: int, cfg) -> int:
    return int(cfg.DEVICES_PER_ROUND)


MACRO_SCHEDULES = {"sigmoid": sigmoid_k, "linear": linear_k, "constant": constant_k}
