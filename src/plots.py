"""Shared chart style + plotting helpers (matplotlib / seaborn).

One consistent look: thin marks, light grid, the same two colours everywhere
  blue   = customer STAYED (churn = 0)
  orange = customer CHURNED (churn = 1)
"""
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from . import config as C

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CHURN_COLORS = {0: BLUE, 1: ORANGE}
SEQ = sns.blend_palette(["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"], as_cmap=True)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, name: str):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def label_bars(ax, fmt="{:.3f}", horizontal=False):
    for p in ax.patches:
        v = p.get_width() if horizontal else p.get_height()
        if np.isnan(v):
            continue
        if horizontal:
            ax.annotate(fmt.format(v), (v, p.get_y() + p.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT2)
        else:
            ax.annotate(fmt.format(v), (p.get_x() + p.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8, color=TEXT2)
