"""Plotting for the relative-distance analysis (kept separate from the numerics)."""

import numpy as np

PAIR_GROUPS = ["all", "same_last_token", "diff_last_token"]
RATIO = "ratio_within_over_between"


def plot_summary(curves, n_entries, title, path):
    """Draw the 6-panel summary figure from `curves` = {(group, metric): (mean, lo, hi)}.

    Returns True if the figure was written, False if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        return False

    panels = [
        ("raw", "raw ||dh||"),
        ("hnorm", "||h|| (hidden-state norm)"),
        ("rel0", "relative ||dh|| / ||h||"),
        ("cos", "cosine distance"),
        (RATIO, "within / different-meaning distance"),
        ("upper", "paper's upper bound"),
    ]
    ratio_labels = {"all": "all pairs (unmatched)", "same_last_token": "same-last-token only (matched)"}
    x = np.arange(n_entries)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (metric, name) in zip(axes.ravel(), panels):
        if metric in ("raw", "rel0", "cos"):
            groups = PAIR_GROUPS
        elif metric == RATIO:
            groups = ["all", "same_last_token"]
        else:
            groups = ["all"]
        for g in groups:
            if (g, metric) not in curves:
                continue
            mean, lo, hi = curves[(g, metric)]
            label = ratio_labels[g] if metric == RATIO else g
            line, = ax.plot(x, mean, label=label, ls="-" if g == "all" else "--")
            if g == "all" or metric == RATIO:
                ax.fill_between(x, lo, hi, alpha=0.2, color=line.get_color())
        if metric == RATIO:
            ax.axhline(1.0, color="black", lw=0.8)
        ax.axvline(n_entries - 1, color="gray", ls=":", lw=1)
        ax.set_title(name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("layer entry (0 = embeddings; last = post final norm)")
        if len(groups) > 1:
            ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
