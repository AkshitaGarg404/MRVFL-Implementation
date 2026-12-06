"""AVFL: amplification-based adaptive local training (Sec. V-B, Algorithm 1).

Three formulas from the paper live here:

  Eq. 21   E_v = floor( (T_soj − T_com) / (time per epoch) ),  capped at E
           (with the safety margin of Eq. 9: only T_soj / (1+ξ) is usable)
  Eq. 22   w_v ← w − α_v·η·Σ g      i.e. the update Δ_v is multiplied by α_v
  Eq. 13   α_v ∈ [1, E / E_low]     and Corollary V.3 needs α_v < β_v = E / E_v
  Eq. 14   E_low = G(data distribution, data amount, round index)

How each method treats a vehicle that can only do E_v < E epochs:

    method   | 0 < E_v < E                    | E_v == E
    ---------+--------------------------------+---------
    fedavg   | trains E anyway (may not finish)| α = 1
    avfl_a   | trains E_v, α = 1              | α = 1     (ablation "AVFL-A", Fig. 7)
    fdl_fl   | trains E_v, α = β = E / E_v     | α = 1     (Ruan et al., benchmark)
    avfl     | trains E_v, α = 1 + ρ(β − 1)    | α = 1
    mrvfl    | E_v and α chosen by the RL scheduler (see schedulers/mrvfl.py)

The fixed-ρ rule for standalone AVFL is an assumption (AVFL_RHO): Algorithm 1
line 13 only says "choose amplification factor α ≤ β".
"""

import math


def usable_time(t_sojourn: float, cfg) -> float:
    """Eq. 9: vehicle must finish within T_soj / (1 + ξ)."""
    return t_sojourn / (1.0 + cfg.XI_SAFETY_MARGIN)


def adaptive_epochs(t_sojourn: float, t_overhead: float, epoch_time: float, E: int, cfg) -> int:
    """Eq. 21. t_overhead = time not available for computing (download + upload)."""
    remaining = usable_time(t_sojourn, cfg) - t_overhead
    if remaining <= 0:
        return 0
    return max(0, min(E, int(math.floor(remaining / epoch_time))))


def amplification(method: str, epochs_done: int, E: int, cfg, elow: int = None) -> float:
    """α for the fixed-rule methods (Algorithm 1 lines 11-15).

    AVFL obeys both limits of the paper: α < β = E / E_v (Corollary V.3) and
    α <= E / E_low (Eq. 13). `elow` is the vehicle's E_low (Eq. 14); FDL-FL is a
    benchmark from another paper and uses its own rule α = β.
    """
    if epochs_done >= E:
        return 1.0
    beta = E / epochs_done
    if method == "avfl_a":
        return 1.0
    if method == "fdl_fl":
        return beta
    if method in ("avfl", "avfl_filter"):
        alpha = 1.0 + cfg.AVFL_RHO * (beta - 1.0)
        if elow is not None:
            alpha = min(alpha, E / elow)                       # Eq. 13
        return alpha
    raise ValueError(f"method {method} has no fixed amplification rule")


def e_low(data_fraction: float, label_coverage: float, round_idx: int, total_rounds: int,
          E: int, cfg) -> int:
    """Eq. 14: least acceptable local epochs E_low = G(distribution, amount, round).

    The paper only says E_low is lower when the vehicle has more data, a more
    comprehensive label distribution, or when the round is early. We use a
    linear mix of those three signals (all in [0, 1]) between
    ELOW_MIN_FRACTION·E and ELOW_MAX_FRACTION·E. (Assumption.)

      data_fraction   : vehicle's data size relative to the largest vehicle
      label_coverage  : normalised label entropy (1 = all classes equally present)
    """
    richness = 0.5 * data_fraction + 0.5 * label_coverage           # high -> fewer epochs needed
    progress = round_idx / max(1, total_rounds - 1)                  # late -> more epochs needed
    need = 0.5 * (1.0 - richness) + 0.5 * progress                   # in [0, 1]
    frac = cfg.ELOW_MIN_FRACTION + need * (cfg.ELOW_MAX_FRACTION - cfg.ELOW_MIN_FRACTION)
    return max(1, int(math.ceil(frac * E)))
