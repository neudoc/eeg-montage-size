"""Shared figure style: one palette, thin marks, recessive axes; scalp-layout helper."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import POSITIONS
from recording_io import STANDARD_19

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"
# categorical slots, fixed order (validated default palette)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
NEUTRAL = "#8f8e88"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
FAMILY_LABEL = {"spectral": "Spectral", "functional": "Functional connectivity", "directed": "Directed connectivity",
                "microstate": "Microstate", "graph": "Graph", "topography": "Topography"}
FAMILY_COLOR = dict(zip(FAMILY_LABEL, SERIES))


def apply() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7, "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "lines.linewidth": 1.4,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def panel_label(ax, text: str) -> None:
    ax.text(-0.02, 1.06, text, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def head(ax, values: dict[str, float] | None = None, selected: list[str] | None = None, cmap=None, vmax: float | None = None,
         size: float = 60.0, title: str | None = None, inside: dict[str, str] | None = None) -> None:
    """Schematic scalp (nose up) with the 19 electrodes.

    `selected`: those electrodes are filled and named, the others are small open rings.
    `values`: every electrode is filled on a sequential ramp, named above the marker, with `inside[name]` printed in it.
    """
    theta = np.linspace(0, 2 * np.pi, 200)
    radius = 1.2
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), color=INK_2, linewidth=0.7)
    ax.plot([-0.1, 0, 0.1], [radius - 0.005, radius + 0.13, radius - 0.005], color=INK_2, linewidth=0.7)
    for side in (-1, 1):
        ax.plot(side * (radius + 0.05 * np.sin(np.linspace(0, np.pi, 30))), 0.22 * np.cos(np.linspace(0, np.pi, 30)), color=INK_2, linewidth=0.7)
    for index, name in enumerate(STANDARD_19):
        x, y = POSITIONS[index]
        if values is not None:
            top = vmax if vmax else max(values.values()) or 1.0
            share = values.get(name, 0.0) / top
            ax.scatter([x], [y], s=size, color=(cmap or plt.get_cmap("Blues"))(share), edgecolor=INK_2, linewidth=0.4, zorder=3)
            ax.text(x, y + 0.15, name, ha="center", va="bottom", fontsize=4.4, color=INK_2, zorder=4)
            if inside:
                ax.text(x, y - 0.005, inside.get(name, ""), ha="center", va="center", fontsize=4.6, color="white" if share > 0.5 else INK, zorder=4)
        elif selected is not None and name in selected:
            ax.scatter([x], [y], s=size, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
            ax.text(x, y, name, ha="center", va="center", fontsize=4.0 if len(name) <= 2 else 3.2, color="white", zorder=4)
        else:
            ax.scatter([x], [y], s=size * 0.22, facecolor="white", edgecolor=NEUTRAL, linewidth=0.5, zorder=2)
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.32, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7.5, pad=3)
