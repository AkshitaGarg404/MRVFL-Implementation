"""Fig. 10: scheduler decision-model structures (Mamba vs LSTM vs Transformer).

(a)(b) Adaptability score under escalating challenges, per traffic density.
       Paper: "weights the performance gains (20%/30%/50%) across escalating
       challenges - mobility, connectivity, and resource constraints. The
       metric normalizes growth to [0,1], rewards stability under stress, and
       defaults to 0.5 for incomplete phase data."
       Our reading (assumption): performance = mean successfully scheduled
       vehicles per round. Phase p adds one stress on top of the previous:
         mobility     -> MOBILITY=high
         connectivity -> packet loss x3, shadowing +4 dB
         resource     -> server bandwidth halved, epochs 1.5x slower
       retention_p = clip(perf_p / perf_baseline, 0, 1); score = Σ w_p retention_p.
(c)    Decision latency of one scheduling decision vs. number of vehicles in
       the state sequence (50 ... 1000).

Needs trained schedulers for (a)(b):
    python experiments/train_scheduler.py --set SCHED_ENCODER=lstm \
        SCHEDULER_CHECKPOINT=./results/scheduler/lstm_fmnist.pt     (same for transformer)
Usage:  python experiments/fig10_decision_models.py [--set ...]
"""

import os
import time

import numpy as np
import pandas as pd
import torch

from common import load_agent, make_agent, parse_args, run, save, seeds

ENCODERS = ["mamba", "lstm", "transformer"]


def stress_phases(cfg):
    """Cumulative stress configurations: (name, config, mobility)."""
    conn = dict(PACKET_LOSS_RATIO=min(0.5, 3 * cfg.PACKET_LOSS_RATIO),
                SHADOWING_STD_DB=cfg.SHADOWING_STD_DB + 4)
    res = dict(SERVER_BANDWIDTH_MHZ=cfg.SERVER_BANDWIDTH_MHZ / 2,
               MEAN_EPOCH_TIME_S=1.5 * cfg.MEAN_EPOCH_TIME_S)
    return [("baseline", cfg, None),
            ("mobility", cfg, "high"),
            ("connectivity", cfg.replace(**conn), "high"),
            ("resource", cfg.replace(**conn, **res), "high")]


def adaptability(cfg):
    rows = []
    ckpt_dir = os.path.dirname(cfg.SCHEDULER_CHECKPOINT)
    for density in cfg.TRAFFIC_DENSITIES:
        for kind in ENCODERS:
            path = os.path.join(ckpt_dir, f"{kind}_fmnist.pt")
            if not os.path.exists(path):
                print(f"  skip {kind}: {path} missing")
                continue
            perf = {}
            for phase, pcfg, mob in stress_phases(cfg):
                agent = load_agent(pcfg.replace(SCHED_ENCODER=kind), kind, path)
                vals = [run(pcfg, "fmnist", "mrvfl:constant", s, density=density, mobility=mob,
                            train=False, agent=agent, tag=f"{kind}_{phase}")["n_success"].mean()
                        for s in seeds(cfg)]
                perf[phase] = float(np.mean(vals))
            weights = cfg.FIG10_ADAPTABILITY_WEIGHTS
            score = 0.0
            for w, phase in zip(weights, ["mobility", "connectivity", "resource"]):
                if phase in perf and perf["baseline"] > 0:
                    score += w * float(np.clip(perf[phase] / perf["baseline"], 0, 1))
                else:
                    score += w * cfg.FIG10_ADAPTABILITY_DEFAULT
            rows.append({"density": density, "encoder": kind, "score": score, **perf})
    return pd.DataFrame(rows)


@torch.no_grad()
def latency(cfg, reps=20):
    rows = []
    for n in cfg.FIG10_VEHICLE_COUNTS:
        c = cfg.replace(MAX_SCHEDULED_TOKENS=int(n))
        for kind in ENCODERS:
            agent = make_agent(c, kind)
            ctx = torch.randn(1, agent.memory.ctx.shape[1], device=agent.device)
            veh = torch.randn(1, *agent.memory.veh.shape[1:], device=agent.device)
            agent.actor(ctx, veh)                                     # warm-up
            if agent.device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                agent.actor(ctx, veh)
            if agent.device.type == "mps":
                torch.mps.synchronize()
            ms = 1000 * (time.perf_counter() - t0) / reps
            rows.append({"vehicles": n, "encoder": kind, "decision_ms": ms})
            print(f"  latency n={n:5d} {kind:12s} {ms:8.2f} ms", flush=True)
    return pd.DataFrame(rows)


def main():
    cfg, _ = parse_args(__doc__)
    cfg = cfg.replace(DEVICES_PER_ROUND=cfg.FIG9_CONSTANT_SELECTION)
    print("== fig10 (c): decision latency")
    save(latency(cfg), cfg, "fig10", "latency")
    print("== fig10 (a)(b): adaptability")
    df = adaptability(cfg)
    if len(df):
        save(df, cfg, "fig10", "adaptability")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
