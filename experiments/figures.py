"""Experiments for Figs. 5-9, 11, 12/13 of the paper.

    python experiments/figures.py fig5            # run one figure
    python experiments/figures.py fig7 --set ROUNDS=30 SEEDS=0,1,2
    python experiments/plot.py fig7               # then plot it

Every figure is a list of runs: (dataset, method spec, tag, overrides).
Method specs are explained in common.py. Results: results/<fig>/*.csv

Datasets: each figure uses the paper's datasets unless FIGURE_DATASETS lists
others (e.g. --set FIGURE_DATASETS=fmnist).

Parallel workers: several `figures.py` processes can run the same figure at
once. Each run is claimed with a lock file (<name>.lock) so no run is done
twice; finished runs (CSV exists) are skipped when SKIP_EXISTING_RESULTS=true.
MR-VFL runs are deferred (skipped) while SCHEDULER_CHECKPOINT does not exist.
"""

import os
import sys

from common import parse_args, run, save, seeds
from mrvfl.config import as_list

D3 = ["fmnist", "emnist", "cifar10"]


def datasets(cfg, paper: list) -> list:
    """The paper's datasets for this figure, or FIGURE_DATASETS if set."""
    return paper if cfg.FIGURE_DATASETS == "paper" else as_list(cfg.FIGURE_DATASETS)


def fig5(cfg):
    """Fig. 5: FedAvg vs AVFL under non-IID degrees 0.1 and 0.7."""
    for ds in datasets(cfg, ["fmnist", "emnist"]):
        for a in cfg.FIG5_DIRICHLET_ALPHAS:
            for spec in ["fedavg", "avfl"]:
                yield ds, spec, f"dir{a}", {"DIRICHLET_ALPHA": a}, {}


def fig6(cfg):
    """Fig. 6: FedAvg vs AVFL under low and high mobility."""
    for ds in datasets(cfg, ["fmnist", "emnist"]):
        for mob in ["low", "high"]:
            for spec in ["fedavg", "avfl"]:
                yield ds, spec, f"{mob}_mobility", {}, {"mobility": mob}


def fig7(cfg):
    """Fig. 7: amplification ablation (AVFL vs AVFL-A vs FedAvg vs FDL-FL)."""
    for ds in datasets(cfg, D3):
        for spec in ["avfl", "avfl_a", "fedavg", "fdl_fl"]:
            yield ds, spec, "", {}, {}


def fig8(cfg):
    """Fig. 8: macro strategies: sigmoid (Eq. 31), linear, constant, FedAvg."""
    for ds in datasets(cfg, D3):
        for spec in ["avfl:macro:sigmoid", "avfl:macro:linear", "avfl:constant", "fedavg"]:
            yield ds, spec, "", {}, {}


def fig9(cfg):
    """Fig. 9: scheduling efficiency (round time, selection time, #successful vehicles).

    Timing-only (no SGD): scheduling decisions do not depend on the model.
    """
    n = cfg.FIG9_CONSTANT_SELECTION
    for density in cfg.TRAFFIC_DENSITIES:
        for mode in ["constant", "greedy"]:
            for m in ["fedavg", "feddate_cs", "avfl_filter", "mrvfl"]:
                yield "fmnist", f"{m}:{mode}", f"density{density}_{mode}", \
                    {"DEVICES_PER_ROUND": n}, {"density": density, "train": False}


# Fig. 11 (AVFL with vs without the macro schedule) uses the "avfl:macro:sigmoid"
# and "avfl:constant" runs of Fig. 8; `python experiments/plot.py fig11` plots them.


def fig12(cfg):
    """Figs. 12 & 13: MR-VFL vs synchronous and asynchronous benchmarks (accuracy, loss)."""
    for ds in datasets(cfg, ["emnist", "cifar10"]):
        for spec in ["mrvfl:macro:sigmoid", "fedavg", "fdl_fl", "feddate_cs",
                     "fedbuff", "fadas", "fedasync", "port"]:
            yield ds, spec, "", {}, {}


FIGURES = {"fig5": fig5, "fig6": fig6, "fig7": fig7, "fig8": fig8,
           "fig9": fig9, "fig12": fig12}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in FIGURES:
        sys.exit(f"usage: figures.py {{{','.join(FIGURES)}}} [--set KEY=VALUE ...]")
    fig = sys.argv.pop(1)
    cfg, _ = parse_args(FIGURES[fig].__doc__)
    print(f"== {fig}: {FIGURES[fig].__doc__.strip().splitlines()[0]}")
    for ds, spec, tag, overrides, kwargs in FIGURES[fig](cfg):
        run_cfg = cfg.replace(**overrides)
        for seed in seeds(cfg):
            name = f"{ds}_{tag}_{spec.replace(':', '-')}_s{seed}".replace("__", "_")
            out = os.path.join(cfg.RESULTS_DIR, fig, name)
            if cfg.SKIP_EXISTING_RESULTS and os.path.exists(out + ".csv"):
                continue                                   # already done
            if spec.startswith("mrvfl") and not os.path.exists(cfg.SCHEDULER_CHECKPOINT):
                print(f"  defer {name} (scheduler not trained yet)")
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            try:                                           # claim the run (atomic)
                os.close(os.open(out + ".lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue                                   # another worker has it
            df = run(run_cfg, ds, spec, seed, tag=tag, **kwargs)
            save(df, cfg, fig, name)
            os.remove(out + ".lock")


if __name__ == "__main__":
    main()
