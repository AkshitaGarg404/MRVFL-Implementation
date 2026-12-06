"""Sweep the AVFL amplification strength AVFL_RHO (alpha = 1 + rho*(beta - 1)).

    python experiments/tune_rho.py emnist 0.5 0       # dataset, rho, seed
    python experiments/tune_rho.py emnist fedavg 1    # reference run of another method
                                                      # (fedavg | avfl_a | fdl_fl)

Results: results/tuning/<dataset>_dir<alpha>_<rho|fedavg>_s<seed>.csv
Judge with the mean accuracy of the last 5 rounds (single rounds are noisy under non-IID 0.1).
"""
import sys

from common import parse_args, run, save

ds, what, seed = sys.argv.pop(1), sys.argv.pop(1), int(sys.argv.pop(1))
cfg, _ = parse_args(__doc__)
if what in ("fedavg", "avfl_a", "fdl_fl"):
    spec, name = what, what
else:
    cfg = cfg.replace(AVFL_RHO=float(what))
    spec, name = "avfl", f"rho{what}"
df = run(cfg, ds, spec, seed, tag=name)
save(df, cfg, "tuning", f"{ds}_dir{cfg.DIRICHLET_ALPHA}_{name}_s{seed}")
a = df["accuracy"]
print(f"RESULT {ds} {name} seed={seed} last={a.iloc[-1]:.4f} mean_last5={a.iloc[-5:].mean():.4f} max={a.max():.4f}")
