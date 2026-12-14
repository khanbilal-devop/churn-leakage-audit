"""Plots (matplotlib is only needed here)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import SEED


def plot_model_scores(scores, summary, out_path):
    """Strip plot of each model's per-split AUC next to the naive score of 1.0."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    jitter = np.random.default_rng(SEED)
    for position, name in enumerate(summary.index):
        vals = scores.loc[scores["model"] == name, "auc"].values
        ax.scatter(position + jitter.uniform(-0.08, 0.08, len(vals)), vals,
                   s=38, color="#2a6fbb", alpha=0.8, zorder=3)
        ax.hlines(vals.mean(), position - 0.22, position + 0.22,
                  color="#1b3d6d", linewidth=2.5, zorder=4)
    ax.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.6, zorder=2)
    ax.text(len(summary) - 0.55, 1.006, "Naive model: AUC 1.0",
            color="#c0392b", ha="right", va="bottom", fontsize=10)
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(summary.index, rotation=15)
    ax.set_xlim(-0.5, len(summary) - 0.5)
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel("Test AUC")
    ax.set_title("Honest models vs the naive score (5 splits per model)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
