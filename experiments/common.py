"""Helpers shared by all experiment scripts.

A method is described by a spec string  "method[:selection[:macro]]":
    fedavg                  FedAvg, constant selection (DEVICES_PER_ROUND)
    avfl:macro:sigmoid      AVFL with the Eq. 31 sigmoid macro schedule
    mrvfl:greedy            MR-VFL scheduler, greedy selection
    fedbuff                 asynchronous benchmark (no selection mode)
"""

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mrvfl.async_fl import METHODS as ASYNC_METHODS, run_async          # noqa: E402
from mrvfl.config import as_list, load_config                           # noqa: E402
from mrvfl.env.vfl_env import VFLEnv                                     # noqa: E402
from mrvfl.schedulers.agent import ACAgent                               # noqa: E402
from mrvfl.schedulers.baselines import FeddateCSScheduler, FixedRuleScheduler  # noqa: E402
from mrvfl.schedulers.mrvfl import MRVFLScheduler, ctx_dim, veh_shape    # noqa: E402
from mrvfl.utils import get_device                                       # noqa: E402

LABELS = {"fedavg": "FedAvg", "avfl": "AVFL", "avfl_a": "AVFL-A", "fdl_fl": "FDL-FL",
          "avfl_filter": "AVFL+filter", "feddate_cs": "FEDDATE-CS", "mrvfl": "MR-VFL",
          "fedbuff": "FedBuff", "fedasync": "FedAsync", "fadas": "FADAS", "port": "PORT"}


def parse_args(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any mrvfl.env value, e.g. --set ROUNDS=20 SEEDS=0,1,2")
    p.add_argument("--env", default=None, help="alternative env file")
    args = p.parse_args()
    cfg = load_config(args.env, args.set) if args.env else load_config(overrides=args.set)
    return cfg, args


def make_agent(cfg, kind=None, seed=0):
    return ACAgent(cfg, kind or cfg.SCHED_ENCODER, ctx_dim(cfg), veh_shape(cfg), get_device(cfg.DEVICE), seed)


def load_agent(cfg, kind=None, path=None):
    path = path or cfg.SCHEDULER_CHECKPOINT
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: train it first with "
                                f"python experiments/train_scheduler.py")
    agent = make_agent(cfg, kind)
    agent.load(path)
    return agent


def make_scheduler(cfg, spec: str, agent=None):
    parts = spec.split(":")
    method = parts[0]
    selection = parts[1] if len(parts) > 1 else "constant"
    macro = parts[2] if len(parts) > 2 else None
    if method == "feddate_cs":
        return FeddateCSScheduler(cfg, selection, macro)
    if method == "mrvfl":
        return MRVFLScheduler(cfg, agent or load_agent(cfg), selection, macro or "sigmoid")
    return FixedRuleScheduler(cfg, method, selection, macro)


def with_rounds(cfg, dataset: str):
    """ROUNDS=0 in mrvfl.env means: use ROUNDS_<DATASET>. ROUNDS is also the R of Eq. 31 / E_low."""
    if cfg.ROUNDS:
        return cfg
    return cfg.replace(ROUNDS=int(getattr(cfg, f"ROUNDS_{dataset.upper()}")))


def run(cfg, dataset: str, spec: str, seed: int, density=None, mobility=None,
        train: bool = True, agent=None, rounds: int = None, tag: str = "") -> pd.DataFrame:
    """Run one method for `rounds` rounds and return its per-round log."""
    cfg = with_rounds(cfg, dataset)
    rounds = rounds or cfg.ROUNDS
    env = VFLEnv(cfg, dataset, seed, density=density, mobility=mobility, train=train)
    t0 = time.time()
    method = spec.split(":")[0]
    if method in ASYNC_METHODS:
        rows = run_async(env, method, rounds)
    else:
        scheduler = make_scheduler(cfg, spec, agent)
        rows = []
        for _ in range(rounds):
            res = env.run_round(scheduler)
            rows.append(res)
            if env.converged(res):
                break
    df = pd.DataFrame(rows)
    df["method"], df["spec"], df["seed"], df["dataset"] = method, spec, seed, dataset
    df["density"], df["mobility"], df["tag"] = env.density, env.mobility_level, tag
    df["pred_ratio"] = env.pred_ratio          # sojourn predictor health (should be ~1)
    acc = df["accuracy"].iloc[-1] if "accuracy" in df else float("nan")
    print(f"  {dataset:8s} {spec:24s} seed={seed} {tag:12s} rounds={len(df)} "
          f"final_acc={acc:.4f}  mean_round_time={df['round_time'].mean():.1f}s  ({time.time() - t0:.0f}s)",
          flush=True)
    return df


def save(df: pd.DataFrame, cfg, figure: str, name: str) -> str:
    out_dir = os.path.join(cfg.RESULTS_DIR, figure)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.csv")
    df.to_csv(path, index=False)
    return path


def seeds(cfg):
    return [int(s) for s in as_list(cfg.SEEDS)]
