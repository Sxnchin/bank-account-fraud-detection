"""
One place for figure styling so every PNG in figures/ looks consistent.

Colour roles (colour-blind-checked reference palette):
  LEGIT  - blue,   used for the non-fraud class / first series
  FRAUD  - orange, used for the fraud class / second series
  Further model series take the next slots in fixed order.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: scripts only write PNGs
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import FIG_DIR

# Categorical slots, fixed order (never cycled).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LEGIT, FRAUD = SERIES[0], SERIES[1]

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
NEUTRAL = "#9a9890"   # reference lines (e.g. overall fraud rate)

# Diverging blue <-> gray <-> red for correlations (gray midpoint = 0).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32b2a"]
)
# Sequential single hue (light -> dark blue).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"]
)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.family": "sans-serif",
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
    })


def save(fig, name: str) -> None:
    """Save a figure to figures/<name>.png and close it."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved figures/{path.name}")
