"""Build the report figure from the Stage 2 summary.csv files of several models.

    python code/relative_distance/make_report_figure.py \
        --results_dir results/relative_distance --out_dir results/relative_distance/figures

Panels: (a) raw ||dh|| and ||h|| indexed to layer 1, (b) relative distance over all pairs,
(c) matched within / different-question ratio. The last layer entry (after the final norm)
is left out, and depth is shown as layer / total layers so models of different size line up.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = [  # (label, folder name under results_dir)
    ("Qwen1.5-0.5B", "Qwen__Qwen1.5-0.5B"),
    ("Pythia-410M", "EleutherAI__pythia-410m"),
    ("GPT-2", "gpt2"),
]
COLORS = ["#257de0", "#f47230", "#00b894"]  # first three slots of a colorblind-checked palette
RATIO = "ratio_within_over_between"


def load_summary(path):
    """summary.csv -> {(group, metric): (mean, lo, hi)} with each a numpy array over layer entries."""
    cols = {}
    for r in csv.DictReader(open(path)):
        cols.setdefault((r["group"], r["metric"]), {})[int(r["layer"])] = (
            float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"]))
    return {k: tuple(np.array([v[l][i] for l in sorted(v)]) for i in range(3)) for k, v in cols.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/relative_distance")
    ap.add_argument("--out_dir", default="results/relative_distance/figures")
    ap.add_argument("--dataset", default="ARC_Challenge")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    plt.rcParams.update({
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888", "axes.linewidth": .6, "xtick.color": "#444", "ytick.color": "#444",
        "axes.labelcolor": "#222", "axes.titlesize": 8.5, "axes.titleweight": "regular",
        "axes.titlelocation": "left"})
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.1))

    for (label, folder), color in zip(MODELS, COLORS):
        s = load_summary(os.path.join(args.results_dir, folder, args.dataset, "analysis", "summary.csv"))
        n = len(s[("all", "raw")][0])           # layer entries
        last = n - 1                             # final entry, after the final norm
        x = np.arange(n) / last                  # relative depth
        keep = slice(1, last)                    # entries 1 .. last-1
        keep0 = slice(0, last)                   # entries 0 .. last-1

        raw, hnorm = s[("all", "raw")][0], s[("all", "hnorm")][0]
        ax[0].plot(x[keep], raw[keep] / raw[1], color=color, lw=1.4, label=label)
        ax[0].plot(x[keep], hnorm[keep] / hnorm[1], color=color, lw=1.4, ls=(0, (3, 2)))

        for a, key, sl in [(ax[1], ("all", "rel0"), keep0), (ax[2], ("same_last_token", RATIO), keep)]:
            mean, lo, hi = s[key]
            a.plot(x[sl], mean[sl], color=color, lw=1.4)
            a.fill_between(x[sl], lo[sl], hi[sl], color=color, alpha=.18, lw=0)

    ax[0].set(yscale="log", ylabel="growth vs. layer 1 (log)", title="(a) ‖Δh‖ (solid) and ‖h‖ (dashed)")
    ax[1].set(ylim=(0, 1.15), ylabel="‖Δh‖ / ‖h‖", title="(b) relative distance, all pairs")
    ax[2].set(ylim=(0.45, 1.8), ylabel="within / different-question", title="(c) matched ratio")
    ax[2].axhline(1.0, color="#222", lw=.7)
    for a in ax:
        a.set_xlabel("relative depth (layer / total layers)")
        a.set_xlim(0, 1)
        a.grid(axis="y", color="#ddd", lw=.5)
        a.set_axisbelow(True)
        a.tick_params(length=2.5, width=.5)
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(w_pad=1.2)
    for ext, kw in [("pdf", {}), ("png", {"dpi": 200})]:
        path = os.path.join(args.out_dir, f"fig_relative_distance.{ext}")
        fig.savefig(path, **kw)
        print("wrote", path)


if __name__ == "__main__":
    main()
