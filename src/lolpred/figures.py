"""Draw the calibration and landmark-curve figures from the saved results.

Reads results/calibration.csv, results/landmark_curves.csv and
results/crossover.csv, so it never touches the test games again.

    python -m lolpred.figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"
SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: fixed order

MODEL_ORDER = [
    "Logistic, early objectives",
    "Ridge logistic, early objectives + draft",
    "Boosting, early objectives + draft + T",
]


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(REFERENCE)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def calibration_figure(cal, path):
    """Predicted against observed blue win rate by decile, one panel per row set."""
    panels = list(dict.fromkeys(cal["rows"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.8), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, panel in zip(axes, panels):
        rows = cal[cal["rows"] == panel]
        ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--",
                label="Perfect calibration")
        models = [m for m in MODEL_ORDER if m in set(rows["model"])]
        for color, model in zip(SERIES, models):
            t = rows[rows["model"] == model].sort_values("predicted")
            ece = t["ece"].iloc[0]
            ax.plot(t["predicted"], t["observed"], color=color, linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                    label=f"{model} (ECE {ece:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"Test games, {panel}", fontsize=11, loc="left")
        ax.set_xlabel("Predicted blue win probability (decile mean)")
        _style(ax)
    axes[0].set_ylabel("Observed blue win rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def landmark_figure(curves, cross, path):
    """Implied win probability of first tower and first dragon by landmark minute."""
    c = cross.iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axvspan(c["paper_lo95"], c["paper_hi95"], color="#f0f0f0", zorder=0,
               label=f"Paper's crossover, 95% CI {c['paper_lo95']:.1f} to {c['paper_hi95']:.1f}")
    ax.axhline(0.5, color=REFERENCE, linewidth=1, linestyle="--")
    ax.plot(curves["T"], curves["first_tower_win_prob"], color=SERIES[0], linewidth=2,
            label="Blue took first tower")
    ax.plot(curves["T"], curves["first_dragon_win_prob"], color=SERIES[1], linewidth=2,
            label="Blue took first dragon")
    ax.axvline(c["crossover"], color=TEXT_MUTED, linewidth=1)
    ax.annotate(f"Crossover at minute {c['crossover']:.1f}", xy=(c["crossover"], 0.5),
                xytext=(6, 8), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlim(curves["T"].min(), curves["T"].max())
    ax.set_xlabel("Landmark minute (game still running)")
    ax.set_ylabel("Implied blue win probability")
    ax.set_title(f"{c['model']}, test games", fontsize=11, loc="left")
    _style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--figures", default="figures")
    args = parser.parse_args(argv)

    results, figures = Path(args.results), Path(args.figures)
    figures.mkdir(exist_ok=True)
    calibration_figure(pd.read_csv(results / "calibration.csv"), figures / "calibration.png")
    landmark_figure(pd.read_csv(results / "landmark_curves.csv"),
                    pd.read_csv(results / "crossover.csv"), figures / "landmark_curves.png")


if __name__ == "__main__":
    main()
