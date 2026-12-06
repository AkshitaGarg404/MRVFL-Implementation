"""Plot the results of one figure:   python experiments/plot.py fig7

Accuracy figures: one panel per (dataset, tag), one line per method
(mean over seeds, shaded ± std). Fig. 9: bar charts of round time, selection
time and successfully scheduled vehicles. Fig. 10: latency curve + scores.
Fig. 12 also produces the loss plot (Fig. 13). PNGs are written next to the CSVs.
"""

import glob
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import LABELS                       # noqa: E402
from mrvfl.config import load_config            # noqa: E402


def label(spec):
    parts = spec.split(":")
    name = LABELS.get(parts[0], parts[0])
    return name + (f" ({parts[-1]})" if len(parts) > 1 else "")


def curves(df, metric, out, title_suffix=""):
    groups = list(df.groupby(["dataset", "tag"], sort=True))
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.8), squeeze=False)
    for ax, ((ds, tag), g) in zip(axes[0], groups):
        for spec, gs in g.groupby("spec", sort=False):
            st = gs.groupby("round")[metric].agg(["mean", "std"]).fillna(0)
            ax.plot(st.index, st["mean"], label=label(spec))
            ax.fill_between(st.index, st["mean"] - st["std"], st["mean"] + st["std"], alpha=0.15)
        ax.set_title(f"{ds} {tag}{title_suffix}")
        ax.set_xlabel("Round")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def fig9_bars(df, out):
    metrics = [("round_time", "Avg round time (s)"), ("selection_time", "Longest scheduling time (s)"),
               ("n_success", "Successfully scheduled vehicles")]
    summary = df.groupby(["tag", "spec"])[[m for m, _ in metrics]].mean().reset_index()
    print(summary.to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (m, title) in zip(axes, metrics):
        pivot = summary.pivot(index="tag", columns="spec", values=m)
        pivot.columns = [label(c) for c in pivot.columns]
        pivot.plot.bar(ax=ax, rot=20)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def fig10_plots(folder):
    lat = os.path.join(folder, "latency.csv")
    if os.path.exists(lat):
        df = pd.read_csv(lat)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        for enc, g in df.groupby("encoder"):
            ax.plot(g["vehicles"], g["decision_ms"], marker="o", label=enc)
        ax.set_xlabel("Number of vehicles")
        ax.set_ylabel("Decision time (ms)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "fig10c_latency.png"), dpi=150)
        print("saved", os.path.join(folder, "fig10c_latency.png"))
    ad = os.path.join(folder, "adaptability.csv")
    if os.path.exists(ad):
        df = pd.read_csv(ad)
        print(df.to_string(index=False))
        ax = df.pivot(index="density", columns="encoder", values="score").plot.bar(rot=0)
        ax.set_ylabel("Adaptability score")
        ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(folder, "fig10ab_adaptability.png"), dpi=150)


def main():
    fig = sys.argv[1]
    results = load_config().RESULTS_DIR
    folder = os.path.join(results, fig)
    if fig == "fig10":
        return fig10_plots(folder)
    source = os.path.join(results, "fig8") if fig == "fig11" else folder   # Fig. 11 reuses Fig. 8 runs
    files = glob.glob(os.path.join(source, "*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["tag"] = df["tag"].fillna("")
    if fig == "fig11":
        df = df[df["spec"].isin(["avfl:macro:sigmoid", "avfl:constant"])]
        os.makedirs(folder, exist_ok=True)
    if fig == "fig9":
        return fig9_bars(df, os.path.join(folder, "fig9.png"))
    curves(df, "accuracy", os.path.join(folder, f"{fig}_accuracy.png"))
    if fig == "fig12":
        curves(df, "loss", os.path.join(folder, "fig13_loss.png"))


if __name__ == "__main__":
    main()
