"""Health check of an iteration while it is still running (catch errors early).

    python experiments/monitor.py results/runs/iter02            # print status + warnings
    python experiments/monitor.py results/runs/iter02 --watch    # repeat every 10 min; exit 1 on
                                                                 # the first new warning, 0 when done

Checks every finished run CSV and every training log written so far:
  * sojourn predictor health: median predicted / true sojourn (pred_ratio) outside [0.7, 1.3]
  * training that does not learn: accuracy <= 0.15 after 10 rounds, or NaN loss
  * scheduling collapse: successful updates < 50% of the required number in > 30% of rounds
    (not for FedAvg, whose update loss under mobility is expected)
  * seed outliers: a seed's final accuracy > 8 points away from the mean of the other seeds
    (normal seed spread is 2-7 points; iter01's broken seed was 9.4 points off), or more
    than twice the run's own std over its last 10 rounds if that is larger
  * Python tracebacks in any log
  * scheduler training: failure rate > 20%, or actions stuck (reward not finite)
"""

import glob
import math
import os
import sys
import time

import numpy as np
import pandas as pd


def check(it):
    warn, status = [], []
    for fig in ("fig8", "fig9", "fig12"):
        files = sorted(glob.glob(os.path.join(it, fig, "*.csv")))
        status.append(f"{fig}: {len(files)} runs finished, "
                      f"{len(glob.glob(os.path.join(it, fig, '*.lock')))} in progress")
        finals = {}
        for f in files:
            name = os.path.basename(f)[:-4]
            d = pd.read_csv(f)
            if "pred_ratio" in d and not (0.7 <= d["pred_ratio"].iloc[0] <= 1.3):
                warn.append(f"{fig}/{name}: sojourn predictor off (pred/true = {d['pred_ratio'].iloc[0]:.2f})")
            if "accuracy" in d and d["accuracy"].notna().any():
                if len(d) >= 10 and d["accuracy"].iloc[9:].max() <= 0.15:
                    warn.append(f"{fig}/{name}: not learning (accuracy <= 0.15 after 10 rounds)")
                if d["loss"].isna().any() or np.isinf(d["loss"]).any():
                    warn.append(f"{fig}/{name}: NaN/inf loss")
                spec = name.rsplit("_s", 1)[0]
                finals.setdefault(spec, {})[name] = (d["accuracy"].iloc[-5:].mean(),
                                                     d["accuracy"].iloc[-10:].std())
            # FedAvg (fixed E) is *expected* to lose updates to mobility - that is the paper's
            # motivation - so the collapse check covers only the mobility-aware methods.
            if "n_required" in d and d["n_required"].iloc[0] < 1000 and "fedavg" not in name:
                low = (d["n_success"] < 0.5 * d["n_required"]).mean()
                if low > 0.3:
                    warn.append(f"{fig}/{name}: < 50% of required updates in {low:.0%} of rounds")
        for spec, runs in finals.items():
            if len(runs) < 3:
                continue
            for name, (v, sd) in runs.items():
                others = [x for n, (x, _) in runs.items() if n != name]
                # a method that oscillates (e.g. FDL-FL's full beta amplification) has a noisy
                # 5-round mean, so the allowed gap grows with the run's own late-round spread
                if abs(v - np.mean(others)) > max(0.08, 2 * sd):
                    warn.append(f"{fig}/{name}: seed outlier (final {v:.3f} vs others {np.mean(others):.3f})")
    for log in glob.glob(os.path.join(it, "logs", "*.log")):
        txt = open(log, errors="ignore").read()
        if "Traceback" in txt:
            warn.append(f"{os.path.basename(log)}: Python traceback")
        if os.path.basename(log).startswith("train_"):
            eps = [l for l in txt.splitlines() if l.strip().startswith("episode=")]
            status.append(f"{os.path.basename(log)}: {len(eps)} episodes")
            for l in txt.splitlines():
                if "pred/true median" in l:
                    r = float(l.rsplit("=", 1)[1])
                    if not 0.7 <= r <= 1.3:
                        warn.append(f"{os.path.basename(log)}: training predictor off ({l.strip()})")
            for l in eps:
                kv = dict(p.split("=") for p in l.split() if "=" in p)
                if float(kv.get("fail_rate", 0)) > 0.2:
                    warn.append(f"{os.path.basename(log)}: failure rate > 20% ({l.split()[0]})")
                if not math.isfinite(float(kv.get("reward", 0))):
                    warn.append(f"{os.path.basename(log)}: non-finite reward ({l.split()[0]})")
    done = os.path.exists(os.path.join(it, "report.md"))
    return status, warn, done


def main():
    it = sys.argv[1].rstrip("/")
    watch = "--watch" in sys.argv
    seen = set()
    while True:
        status, warn, done = check(it)
        new = [w for w in warn if w not in seen]
        print(time.strftime("[%H:%M] ") + " | ".join(status), flush=True)
        for w in warn:
            print("  WARNING " + w, flush=True)
        if not watch:
            return
        if new:
            sys.exit(1)            # wake up whoever is watching
        if done:
            return
        seen.update(warn)
        time.sleep(600)


if __name__ == "__main__":
    main()
