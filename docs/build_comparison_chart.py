"""Generate the chart of the comparison page: score of a linear model against its number of columns.

Numbers are those saved in ``docs/source/examples/Comparison/comparison_notebook.ipynb`` (sections "Score at
the same model size", means over 5 random splits). Update them when the notebook is run again.

Usage::

    uv run python docs/build_comparison_chart.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "source" / "_static" / "comparison_chart.svg"

# same navy as docs/build_hero_chart.py
INK, COLORS = "#2E3A59", {"AutoCarver": "#2E3A59", "optbinning": "#D9722E"}

# library: [(maximum number of bins, columns after one-hot encoding, test score)]
RESULTS = {
    "Home Credit (binary), test AUC": {
        "AutoCarver": [(5, 210.8, 0.7507), (7, 225.6, 0.7530), (10, 232.8, 0.7536)],
        "optbinning": [(3, 230.4, 0.7439), (4, 289.0, 0.7477), (5, 333.2, 0.7512)],
    },
    "Allstate (regression), test R²": {
        "AutoCarver": [(3, 165.8, 0.5055), (4, 193.4, 0.5079), (5, 215.0, 0.5099)],
        "optbinning": [(5, 181.2, 0.4716), (7, 228.4, 0.4775), (10, 265.4, 0.4790)],
    },
}

HOME_CREDIT, ALLSTATE = RESULTS
# where the name of each library is written, next to its line
NAMES = {
    (HOME_CREDIT, "AutoCarver"): (258, 0.7534),
    (HOME_CREDIT, "optbinning"): (300, 0.7468),
    (ALLSTATE, "AutoCarver"): (178, 0.5115),
    (ALLSTATE, "optbinning"): (205, 0.4805),
}

if __name__ == "__main__":
    plt.rcParams["svg.hashsalt"] = "autocarver"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (title, libraries) in zip(axes, RESULTS.items(), strict=True):
        for library, points in libraries.items():
            bins, columns, scores = zip(*points, strict=True)
            ax.plot(columns, scores, "o-", color=COLORS[library], linewidth=2, markersize=8)
            ax.text(*NAMES[title, library], library, color=COLORS[library], size=12, weight="bold")
            steep = library == "AutoCarver" and ax is axes[0]  # no room under these points
            offset, align = ((10, -4), "left") if steep else ((0, -17), "center")
            for n, x, y in points:
                ax.annotate(f"{n} bins", (x, y), offset, textcoords="offset points", ha=align, color=INK, size=8)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_ylabel("Score (higher is better)", color=INK)
        ax.set_xlabel("Columns of the model (fewer is simpler)", color=INK)
        ax.text(0.02, 0.98, "↖ better", transform=ax.transAxes, color="#5A6478", size=10, va="top")
        ax.margins(0.2, 0.16)
        ax.grid(color=INK, alpha=0.12, linewidth=0.5)
        ax.tick_params(colors=INK, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9CA6B8")
    fig.tight_layout()
    fig.savefig(OUT, format="svg", facecolor="white", metadata={"Date": None})
    print(f"wrote {OUT.name}")
