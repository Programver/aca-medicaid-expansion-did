"""Shared chart style for all figures (reference categorical palette, light surface)."""
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4, fixed order
NEUTRAL = "#8c8c8c"


def apply():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    })
