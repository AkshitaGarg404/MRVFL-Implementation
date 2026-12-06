"""Check the mobility model against the paper's sojourn-time ranges (Sec. III-A).

    python experiments/calibrate_mobility.py [--set RSU_COVERAGE_RADIUS_M=150]

Prints sojourn-time percentiles, vehicles in coverage and arrivals per
SYNC_LIMIT_S for each mobility level and traffic density, plus the sojourn
predictor's MAPE (Eq. 3). Compare with URBAN_/HIGHWAY_SOJOURN_TARGET_S.
"""

import math

import numpy as np

from common import parse_args
from mrvfl.env.vfl_env import road_types_for
from mrvfl.mobility.grid import GridMobility
from mrvfl.mobility.sojourn import get_predictor


def main():
    cfg, _ = parse_args(__doc__)
    area = math.pi * (cfg.AREA_RADIUS_M / 1000) ** 2
    print(f"targets: urban {cfg.URBAN_SOJOURN_TARGET_S} s, highway {cfg.HIGHWAY_SOJOURN_TARGET_S} s")
    for density in cfg.TRAFFIC_DENSITIES:
        n = int(round(density * area))
        for level in ["low", "high", "mixed"]:
            types = road_types_for(cfg, level)
            sim = GridMobility(cfg, n, types, seed=0)
            sim.ensure(5000)
            s = np.array(sim.sojourn_samples())
            in_cov = np.mean([len(sim.records[k]) for k in range(5000)])
            arrivals = len(sim.arrivals_between(0, cfg.SYNC_LIMIT_S))
            mape = get_predictor(cfg, types, n, 0).mape
            print(f"density={density:3d} ({n} vehicles) {level:5s}: sojourn p10/p50/p90 = "
                  f"{np.percentile(s, [10, 50, 90]).round(1)} s | in coverage {in_cov:.1f} | "
                  f"arrivals per {cfg.SYNC_LIMIT_S}s {arrivals} | predictor MAPE "
                  f"{mape if mape is None else round(mape, 3)}")


if __name__ == "__main__":
    main()
