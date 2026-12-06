"""Vehicles: their data, compute speed (Eq. 4) and radio parameters (Table I)."""

import math
from dataclasses import dataclass, field

import numpy as np

from ..network.channel import dbm_to_watt


@dataclass
class Vehicle:
    vid: int
    indices: np.ndarray        # indices of this vehicle's training samples
    num_samples: int           # D_v
    data_fraction: float       # D_v / max_v D_v                 (input to E_low, Eq. 14)
    label_coverage: float      # label entropy / log(#classes)   (input to E_low, Eq. 14)
    capacity: float            # δ_v, computational capacity (relative units)
    epoch_time: float          # seconds per local epoch = c_v D_v / δ_v (Eq. 4 with E = 1)
    bandwidth: float           # b_v in Hz, Table I: U[10, 30] MHz
    power: float               # p_v in W,  Table I: U[23, 30] dBm
    selected_rounds: list = field(default_factory=list)   # rounds in which v was scheduled
    n_success: int = 0         # updates that reached the server in time

    def n_recent(self, r: int, window: int) -> int:
        """n_v in Eqs. 17/34: times selected in the last `window` rounds (incl. round r)."""
        return sum(1 for s in self.selected_rounds if r - window < s <= r)


def make_fleet(parts: list, labels: np.ndarray, num_classes: int, cfg,
               rng: np.random.Generator) -> list:
    """Build one Vehicle per data partition.

    Compute model (Eq. 4): T_cmp = E · c_v · D_v / δ_v.
      * δ_v ~ Normal(mean=COMPUTE_CAPACITY_MEAN, variance=COMPUTE_CAPACITY_VARIANCE)
        (paper: Gaussian, mean from a reference laptop, variance 20).
      * c_v is the same for every vehicle and is chosen so that a vehicle with
        mean data and mean capacity needs MEAN_EPOCH_TIME_S per epoch.
    """
    sizes = np.array([len(p) for p in parts], dtype=float)
    mean_cap = float(cfg.COMPUTE_CAPACITY_MEAN)
    caps = rng.normal(mean_cap, math.sqrt(cfg.COMPUTE_CAPACITY_VARIANCE), len(parts))
    caps = np.maximum(caps, 0.1 * mean_cap)                       # no non-physical values
    c = cfg.MEAN_EPOCH_TIME_S * mean_cap / sizes.mean()           # cycles-per-sample equivalent
    bw_lo, bw_hi = cfg.VEHICLE_BANDWIDTH_MHZ
    p_lo, p_hi = cfg.VEHICLE_TX_POWER_DBM

    fleet = []
    for vid, idx in enumerate(parts):
        counts = np.bincount(labels[idx], minlength=num_classes)
        p = counts[counts > 0] / counts.sum()
        entropy = float(-(p * np.log(p)).sum()) / math.log(num_classes)
        fleet.append(Vehicle(
            vid=vid, indices=idx, num_samples=len(idx),
            data_fraction=len(idx) / sizes.max(), label_coverage=entropy,
            capacity=float(caps[vid]), epoch_time=c * len(idx) / caps[vid],
            bandwidth=rng.uniform(bw_lo, bw_hi) * 1e6,
            power=dbm_to_watt(rng.uniform(p_lo, p_hi)),
        ))
    return fleet
