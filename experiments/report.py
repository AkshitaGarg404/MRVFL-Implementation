"""Figures, metrics and trend checklist for one iteration:

    python experiments/report.py results/runs/iter00

Reads the CSVs that run_iteration.sh wrote into the iteration folder, draws the
paper's Figs. 8-13 (FashionMNIST versions), scores every trend the paper states
for those figures (pass / fail) and writes report.md + metrics.json next to them.

How accuracy is compared (single rounds swing by 10-25 points under non-IID 0.1):
    final = mean accuracy of the last 5 rounds, averaged over seeds
    early = mean accuracy over rounds 1..20 (paper, Sec. VI-G: "within 20 rounds")
Curves show the seed mean (3-round moving average) with a ± 1 std band.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import LABELS  # noqa: E402

EARLY_ROUNDS = 20
SMOOTH = 3


def label(spec):
    parts = spec.split(":")
    name = LABELS.get(parts[0], parts[0])
    return name + (f" ({parts[-1]})" if len(parts) > 1 else "")


def load(folder):
    files = [f for f in glob.glob(os.path.join(folder, "*.csv")) if not f.endswith(("latency.csv", "adaptability.csv"))]
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["tag"] = df["tag"].astype(object).fillna("").astype(str)
    return df


# ------------------------------------------------------------------ metrics
def acc_summary(df, metric="accuracy"):
    """Per spec: final (last-5 mean) and early (rounds 1..20 mean), mean ± std over seeds."""
    rows = []
    for spec, g in df.groupby("spec"):
        per_seed = g.sort_values("round").groupby("seed")[metric]
        final = per_seed.apply(lambda a: a.iloc[-5:].mean())
        early = per_seed.apply(lambda a: a.iloc[:EARLY_ROUNDS].mean())
        whole = per_seed.mean()
        rows.append({"spec": spec, "method": label(spec), "seeds": len(final),
                     "final": final.mean(), "final_std": final.std(ddof=0),
                     "early": early.mean(), "early_std": early.std(ddof=0), "all_rounds": whole.mean()})
    return pd.DataFrame(rows).set_index("spec")


def best(summary, col, lower=False):
    return summary[col].idxmin() if lower else summary[col].idxmax()


# ------------------------------------------------------------------ plots
def curves(df, metric, out, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for spec, g in df.groupby("spec", sort=False):
        st = g.groupby("round")[metric].agg(["mean", "std"]).fillna(0)
        m = st["mean"].rolling(SMOOTH, min_periods=1).mean()
        s = st["std"].rolling(SMOOTH, min_periods=1).mean()
        lw = 2.4 if spec.startswith("mrvfl") or spec == "avfl:macro:sigmoid" else 1.4
        ax.plot(st.index, m, label=label(spec), lw=lw)
        ax.fill_between(st.index, m - s, m + s, alpha=0.12)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy" if metric == "accuracy" else "Training loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig9_plot(df, out):
    metrics = [("round_time", "Avg round time (s)"), ("selection_time", "Longest scheduling time (s)"),
               ("n_success", "Successfully scheduled vehicles")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for row, mode in enumerate(["constant", "greedy"]):
        sub = df[df["tag"].str.endswith(mode)]
        summ = sub.groupby(["density", "spec"])[[m for m, _ in metrics]].mean().reset_index()
        for ax, (m, title) in zip(axes[row], metrics):
            pv = summ.pivot(index="density", columns="spec", values=m)
            pv.columns = [label(c.split(":")[0]) for c in pv.columns]
            pv.plot.bar(ax=ax, rot=0)
            ax.set_title(f"({'abcdef'[row * 3 + metrics.index((m, title))]}) {title}, {mode}")
            ax.set_xlabel("Traffic density (vehicles/km²)")
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig10_plots(folder):
    made = []
    lat = os.path.join(folder, "latency.csv")
    if os.path.exists(lat):
        d = pd.read_csv(lat)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for enc, g in d.groupby("encoder"):
            ax.plot(g["vehicles"], g["decision_ms"], marker="o", label=enc)
        ax.set_xlabel("Number of vehicles")
        ax.set_ylabel("Decision time (ms)")
        ax.set_title("(c) Decision latency")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "fig10c_latency.png"), dpi=150)
        plt.close(fig)
        made.append("fig10c_latency.png")
    ad = os.path.join(folder, "adaptability.csv")
    if os.path.exists(ad):
        d = pd.read_csv(ad)
        ax = d.pivot(index="density", columns="encoder", values="score").plot.bar(rot=0, figsize=(5.5, 4))
        ax.set_ylabel("Adaptability score")
        ax.set_title("(a)(b) Adaptability")
        ax.grid(alpha=0.3, axis="y")
        ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(folder, "fig10ab_adaptability.png"), dpi=150)
        plt.close(ax.figure)
        made.append("fig10ab_adaptability.png")
    return made


# ------------------------------------------------------------------ report
def md_table(df, cols, fmt="{:.3f}"):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in df.iterrows():
        body += "| " + " | ".join(fmt.format(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c])
                                  for c in cols) + " |\n"
    return head + body


def main():
    it = sys.argv[1].rstrip("/")
    name = os.path.basename(it)
    checks, sections, metrics = [], [], {}

    def check(fig, claim, ok, detail):
        checks.append({"fig": fig, "claim": claim, "pass": bool(ok), "detail": detail})

    # ---------------- Fig. 8 and Fig. 11
    df8 = load(os.path.join(it, "fig8"))
    if df8 is not None:
        curves(df8, "accuracy", os.path.join(it, "fig8", "fig8_accuracy.png"),
               "Fig. 8: macro strategies (FashionMNIST)")
        s8 = acc_summary(df8)
        metrics["fig8"] = s8.reset_index().to_dict("records")
        sig = "avfl:macro:sigmoid"
        others = [s for s in s8.index if s != sig]
        check("8", "Sigmoid macro has the highest early accuracy (rounds 1-20)",
              best(s8, "early") == sig, ", ".join(f"{label(s)} {s8.loc[s, 'early']:.3f}" for s in s8.index))
        if "avfl:macro:linear" in s8.index:
            check("8", "Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds)",
                  s8.loc[sig, "early"] > s8.loc["avfl:macro:linear", "early"],
                  f"sigmoid {s8.loc[sig, 'early']:.3f} vs linear {s8.loc['avfl:macro:linear', 'early']:.3f}")
        check("8", "Sigmoid macro has the highest final accuracy",
              best(s8, "final") == sig, ", ".join(f"{label(s)} {s8.loc[s, 'final']:.3f}" for s in s8.index))
        sections.append("## Fig. 8: macro scheduling strategies\n\n![fig8](fig8/fig8_accuracy.png)\n\n"
                        + md_table(s8.reset_index(), ["method", "seeds", "early", "early_std", "final", "final_std"]))

        d11 = df8[df8["spec"].isin([sig, "avfl:constant"])]
        os.makedirs(os.path.join(it, "fig11"), exist_ok=True)
        curves(d11, "accuracy", os.path.join(it, "fig11", "fig11_accuracy.png"),
               "Fig. 11: AVFL with vs without macro scheduling")
        if {sig, "avfl:constant"} <= set(s8.index):
            a, b = s8.loc[sig], s8.loc["avfl:constant"]
            check("11", "AVFL with macro scheduling beats AVFL without (early and final)",
                  a["early"] > b["early"] and a["final"] > b["final"],
                  f"macro early {a['early']:.3f} / final {a['final']:.3f} vs "
                  f"constant early {b['early']:.3f} / final {b['final']:.3f}")
        sections.append("## Fig. 11: effect of macro scheduling on AVFL\n\n![fig11](fig11/fig11_accuracy.png)\n")

    # ---------------- Fig. 9
    df9 = load(os.path.join(it, "fig9"))
    if df9 is not None:
        fig9_plot(df9, os.path.join(it, "fig9", "fig9.png"))
        df9["mode"] = df9["tag"].str.split("_").str[-1]
        df9["base"] = df9["spec"].str.split(":").str[0]
        s9 = df9.groupby(["mode", "density", "base"])[["round_time", "selection_time", "n_success", "n_required"]] \
            .mean().reset_index()
        metrics["fig9"] = s9.to_dict("records")
        for (mode, dens), g in s9.groupby(["mode", "density"]):
            g = g.set_index("base")
            if "mrvfl" not in g.index:
                continue
            m = g.loc["mrvfl"]
            fmt = lambda col: ", ".join(f"{LABELS.get(b, b)} {g.loc[b, col]:.1f}" for b in g.index)  # noqa: E731
            check("9", f"{mode}, density {dens}: MR-VFL has the shortest round time",
                  g["round_time"].idxmin() == "mrvfl" and (g["round_time"] > m["round_time"]).sum() == len(g) - 1,
                  fmt("round_time"))
            if mode == "constant":
                check("9", f"constant, density {dens}: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter",
                      m["selection_time"] <= min(g.loc[["feddate_cs", "avfl_filter"], "selection_time"]),
                      fmt("selection_time"))
                check("9", f"constant, density {dens}: MR-VFL reliably reaches the 20 required updates (>= 95%)",
                      m["n_success"] >= 0.95 * m["n_required"], fmt("n_success"))
            else:
                check("9", f"greedy, density {dens}: MR-VFL completes selection fastest",
                      g["selection_time"].idxmin() == "mrvfl", fmt("selection_time"))
                check("9", f"greedy, density {dens}: MR-VFL schedules the most vehicles successfully",
                      g["n_success"].idxmax() == "mrvfl", fmt("n_success"))
        tab = s9.copy()
        tab["method"] = tab["base"].map(lambda b: LABELS.get(b, b))
        sections.append("## Fig. 9: scheduling efficiency\n\n![fig9](fig9/fig9.png)\n\n"
                        + md_table(tab, ["mode", "density", "method", "round_time", "selection_time", "n_success"],
                                   "{:.1f}"))

    # ---------------- Fig. 10
    f10 = os.path.join(it, "fig10")
    if os.path.isdir(f10):
        made = fig10_plots(f10)
        ad = os.path.join(f10, "adaptability.csv")
        if os.path.exists(ad):
            d = pd.read_csv(ad)
            metrics["fig10_adaptability"] = d.to_dict("records")
            for dens, g in d.groupby("density"):
                g = g.set_index("encoder")
                check("10", f"density {dens}: Mamba scheduler has the highest adaptability score",
                      g["score"].idxmax() == "mamba", ", ".join(f"{e} {g.loc[e, 'score']:.3f}" for e in g.index))
        lat = os.path.join(f10, "latency.csv")
        if os.path.exists(lat):
            d = pd.read_csv(lat)
            growth = {e: g.sort_values("vehicles")["decision_ms"].iloc[-1] / g.sort_values("vehicles")["decision_ms"].iloc[0]
                      for e, g in d.groupby("encoder")}
            check("10", "Mamba decision time grows slowest from 50 to 1000 vehicles (expected miss: no CUDA kernels)",
                  min(growth, key=growth.get) == "mamba", ", ".join(f"{e} x{v:.1f}" for e, v in growth.items()))
        sections.append("## Fig. 10: decision-model structures\n\n"
                        + "\n".join(f"![{m}](fig10/{m})" for m in made) + "\n")

    # ---------------- Figs. 12 and 13
    df12 = load(os.path.join(it, "fig12"))
    if df12 is not None:
        curves(df12, "accuracy", os.path.join(it, "fig12", "fig12_accuracy.png"),
               "Fig. 12: accuracy vs benchmarks (FashionMNIST)")
        loss_col = "train_loss" if "train_loss" in df12 and df12["train_loss"].notna().all() else "loss"
        curves(df12, loss_col, os.path.join(it, "fig12", "fig13_loss.png"),
               "Fig. 13: training loss vs benchmarks (FashionMNIST)" if loss_col == "train_loss"
               else "Fig. 13: test loss vs benchmarks (FashionMNIST)")
        s12 = acc_summary(df12)
        l12 = acc_summary(df12, loss_col)
        s12["loss_all_rounds"] = l12["all_rounds"]
        s12["loss_final"] = l12["final"]
        metrics["fig12"] = s12.reset_index().to_dict("records")
        mr = [s for s in s12.index if s.startswith("mrvfl")]
        if mr:
            mr = mr[0]
            check("12", "MR-VFL has the highest final accuracy of all benchmarks",
                  best(s12, "final") == mr, ", ".join(f"{label(s)} {s12.loc[s, 'final']:.3f}"
                                                      for s in s12.sort_values("final", ascending=False).index))
            check("13", "MR-VFL converges fastest (lowest training loss averaged over all rounds)",
                  best(s12, "loss_all_rounds", lower=True) == mr,
                  ", ".join(f"{label(s)} {s12.loc[s, 'loss_all_rounds']:.3f}"
                            for s in s12.sort_values("loss_all_rounds").index))
        sections.append("## Figs. 12 and 13: comparison with benchmarks\n\n![fig12](fig12/fig12_accuracy.png)\n"
                        "![fig13](fig12/fig13_loss.png)\n\n"
                        + md_table(s12.sort_values("final", ascending=False).reset_index(),
                                   ["method", "seeds", "early", "final", "final_std", "loss_all_rounds", "loss_final"]))

    # ---------------- scheduler training log
    tr = glob.glob(os.path.join(it, "scheduler", "*_training.csv"))
    for f in tr:
        d = pd.read_csv(f)
        sections.append(f"## Scheduler training: {os.path.basename(f)}\n\n"
                        + md_table(d, list(d.columns), "{:.4f}"))

    n_pass = sum(c["pass"] for c in checks)
    out = [f"# Iteration report: {name}\n"]
    for meta in ("commit.txt", "reused.txt"):
        if os.path.exists(os.path.join(it, meta)):
            out.append(f"_{meta[:-4]}: {open(os.path.join(it, meta)).read().strip()}_\n")
    out += [f"Trend checklist: **{n_pass} / {len(checks)} passed**\n",
           "| Fig. | Trend stated in the paper | Result | Numbers |\n|---|---|---|---|"]
    out += [f"| {c['fig']} | {c['claim']} | {'PASS' if c['pass'] else 'FAIL'} | {c['detail']} |" for c in checks]
    out.append("\n_final = last-5-round mean accuracy; early = mean over rounds 1-20; both averaged over seeds._\n")
    out += sections
    with open(os.path.join(it, "report.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(it, "metrics.json"), "w") as f:
        json.dump({"checks": checks, "metrics": metrics}, f, indent=1, default=float)
    print(f"{name}: {n_pass}/{len(checks)} trend checks passed -> {os.path.join(it, 'report.md')}")


if __name__ == "__main__":
    main()
