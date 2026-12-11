"""Figures of the montage-size manuscript (paper_k/figures). Reads work/results_k/*.csv.

    python make_figures_k.py [--preview]     (--preview: also low-resolution copies in paper_k/figures/preview)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs
from recording_io import STANDARD_19

HERE = Path(__file__).resolve().parent
RES = HERE / "work" / "results_k"
OUT = HERE / "paper_k" / "figures"
FEATURE, SIGNAL = fs.BLUE, fs.ORANGE
BLUES = LinearSegmentedColormap.from_list("ramp", fs.BLUE_RAMP)
DOMAINS = ["Spectral", "Functional connectivity", "Directed connectivity", "Microstate", "Graph", "Topography"]
DOMAIN_KEY = {"Spectral": "spectral", "Functional connectivity": "functional", "Directed connectivity": "directed",
              "Microstate": "microstate", "Graph": "graph", "Topography": "topography"}
DOMAIN_COLOR = dict(zip(DOMAINS, fs.SERIES))
SOURCE_LABEL = {"Heukseok Natus": "Hospital A, Natus", "Heukseok TWin": "Hospital A, TWin", "Gwangmyeong Natus": "Hospital B, Natus"}
PREVIEW = False


def read(name: str) -> list[dict[str, str]]:
    with (RES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    if PREVIEW:
        (OUT / "preview").mkdir(exist_ok=True)
        fig.savefig(OUT / "preview" / f"{name}.png", dpi=170)
    plt.close(fig)
    print("saved", name, flush=True)


def label(ax, text: str, x: float = -0.02, y: float = 1.06) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def figure_performance() -> None:
    """Performance against the number of electrodes: both criteria, gain per electrode, feature domains."""
    rows = read("representative_test.csv")
    rep = [r for r in rows if r["role"] in ("representative", "all electrodes")]
    k = np.array([int(r["k"]) for r in rep])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), gridspec_kw={"wspace": 0.42, "right": 0.86})

    ax = axes[0]
    for key, color, name in (("fraction_of_19", FEATURE, "feature reconstruction (fraction of the 19-electrode score)"),
                             ("signal", SIGNAL, "signal reproduction (fraction of the potential variance)")):
        ax.plot(k, [float(r[key]) for r in rep], color=color, marker="o", markersize=2.8, label=name)
    best_f = [r for r in rows if r["role"] == "best by feature reconstruction"]
    best_s = [r for r in rows if r["role"] == "best by signal reproduction"]
    ax.plot([int(r["k"]) for r in best_f], [float(r["fraction_of_19"]) for r in best_f], linestyle="none", marker="_", markersize=5, color=FEATURE, alpha=0.75)
    ax.plot([int(r["k"]) for r in best_s], [float(r["signal"]) for r in best_s], linestyle="none", marker="_", markersize=5, color=SIGNAL, alpha=0.75)
    for level in (0.8, 0.9):
        ax.axhline(level, color=fs.NEUTRAL, linewidth=0.5, linestyle=(0, (3, 2)))
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Fraction of the full montage")
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 19])
    ax.set_ylim(0.2, 1.02)
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="_", markersize=6, color=fs.INK_2))
    names.append("best montage by that criterion alone")
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.06, 0.98), ncol=1, fontsize=6.2, handlelength=1.6, labelspacing=0.3)
    label(ax, "a")

    ax = axes[1]
    full = float(rep[-1]["feature_composite"])
    gf = np.array([float(r["feature_gain"]) / full if r.get("feature_gain") else np.nan for r in rep])
    gs = np.array([float(r["signal_gain"]) if r.get("signal_gain") else np.nan for r in rep])
    ax.plot(k, gf, color=FEATURE, marker="o", markersize=2.8)
    ax.plot(k, gs, color=SIGNAL, marker="o", markersize=2.8)
    ax.annotate("signal\nreproduction", xy=(6, gs[k == 6][0]), xytext=(8.2, 0.118), fontsize=6, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=fs.NEUTRAL, linewidth=0.5, shrinkA=1, shrinkB=2))
    ax.annotate("feature\nreconstruction", xy=(6, gf[k == 6][0]), xytext=(8.2, 0.078), fontsize=6, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=fs.NEUTRAL, linewidth=0.5, shrinkA=1, shrinkB=2))
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Gain (fraction of the full montage)")
    ax.set_xticks([3, 5, 7, 9, 11, 13, 15, 17, 19])
    ax.set_ylim(0, 0.19)
    label(ax, "b")

    ax = axes[2]
    ends = []
    for domain in DOMAINS:
        values = [float(r[f"feature_{DOMAIN_KEY[domain]}"]) for r in rep]
        ax.plot(k, values, color=DOMAIN_COLOR[domain], marker="o", markersize=2.2, linewidth=1.2)
        ends.append((values[-1], domain))
    ends.sort(reverse=True)                        # legend in the order in which the lines end
    ax.legend(handles=[Line2D([], [], color=DOMAIN_COLOR[d], marker="o", markersize=2.4, linewidth=1.2, label=d.replace(" connectivity", "\nconnectivity")) for _, d in ends],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5.8, handlelength=1.4, labelspacing=0.9)
    for level in (0.5, 0.8):
        ax.axhline(level, color=fs.NEUTRAL, linewidth=0.5, linestyle=(0, (3, 2)))
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Mean $R^2$ of the feature domain")
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 19])
    ax.set_ylim(0, 1.03)
    label(ax, "c")
    save(fig, "figure2_performance_by_size")


def figure_layouts() -> None:
    """Representative montage of every size, and how often each electrode occurs among the best montages."""
    rep = {int(r["k"]): r["representative"].split("-") for r in read("representative_by_k.csv")}
    fig = plt.figure(figsize=(7.4, 6.9))
    grid = fig.add_gridspec(4, 6, height_ratios=[1, 1, 1, 1.55], hspace=0.28, wspace=0.05)
    for i, k in enumerate(sorted(rep)):
        ax = fig.add_subplot(grid[i // 6, i % 6])
        fs.head(ax, selected=rep[k], size=50, title=f"{k} electrodes")
        if i == 0:
            label(ax, "a", x=0.08, y=1.0)
    ax = fig.add_subplot(grid[2, 5])
    ax.axis("off")
    ax.text(0.0, 0.62, "filled: electrode of\nthe montage", fontsize=6, va="center")
    ax.text(0.0, 0.30, "open: electrode\nleft out", fontsize=6, va="center")

    sub = grid[3, :].subgridspec(1, 2, wspace=0.22, width_ratios=[17, 4.6])
    for col, (name, title) in enumerate((("signal_electrode_frequency.csv", "Best 1% of montages by signal reproduction"),
                                         ("feature_electrode_frequency.csv", "Best 1% by feature\nreconstruction"))):
        freq = read(name)
        sizes = sorted({int(r["k"]) for r in freq})
        if col == 0:
            sizes = [s for s in sizes if s <= 17]
        matrix = np.array([[float(next(r["share_of_top_1pct"] for r in freq if int(r["k"]) == s and r["electrode"] == e)) for s in sizes] for e in STANDARD_19])
        ax = fig.add_subplot(sub[0, col])
        image = ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_yticks(range(19), STANDARD_19 if col == 0 else [""] * 19, fontsize=6)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(sizes)), minor=True)
        ax.set_yticks(np.arange(-0.5, 19), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, s in enumerate(sizes):
            for i, e in enumerate(STANDARD_19):
                if s in rep and e in rep[s]:
                    ax.plot(j, i, marker="o", markersize=2.2, color="white", markeredgecolor=fs.INK, markeredgewidth=0.5)
        ax.set_xlabel("Electrodes in the montage")
        ax.set_title(title, fontsize=7.5, pad=4)
        if col == 0:
            label(ax, "b", x=-0.03, y=1.02)
        else:
            label(ax, "c", x=-0.12, y=1.02)
            bar = fig.colorbar(image, ax=ax, fraction=0.09, pad=0.06)
            bar.set_label("Share of montages that contain the electrode", fontsize=6)
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=6, length=2)
    save(fig, "figure3_layouts")


def figure_measures() -> None:
    """49 groups of measures against the number of electrodes: category of each cell and the smallest sufficient montage."""
    rows = read("measure_by_k_representative.csv")
    least = {(r["domain"], r["measure"]): r for r in read("measure_min_k_representative.csv")}
    sizes = sorted({int(r["k"]) for r in rows})
    order = []
    for r in rows:
        key = (r["domain"], r["measure"])
        if key not in order:
            order.append(key)
    order.sort(key=lambda key: DOMAINS.index(key[0]))
    value = {(r["domain"], r["measure"], int(r["k"])): float(r["r2"]) for r in rows}
    matrix = np.array([[value[(d, m, s)] for s in sizes] for d, m in order])
    level = np.digitize(matrix, [0.5, 0.8])
    cmap = ListedColormap(["#eef0f3", fs.BLUE_RAMP[1], fs.BLUE_RAMP[4]])
    fig, ax = plt.subplots(figsize=(7.2, 8.3))
    ax.imshow(level, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_yticks(range(len(order)), [m for _, m in order], fontsize=6.2)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Electrodes in the montage")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(sizes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (d, m) in enumerate(order):
        for j, s in enumerate(sizes):
            value = matrix[i, j]
            shown = "1.0" if value >= 0.995 else ("\u2212" + f"{-value:.2f}"[1:] if value <= -0.005 else f"{abs(value):.2f}"[1:])
            ax.text(j, i, shown,
                    ha="center", va="center", fontsize=4.6, color="white" if level[i, j] == 2 else fs.INK)
    start = 0
    for domain in DOMAINS:
        n = sum(d == domain for d, _ in order)
        if start:
            ax.axhline(start - 0.5, color=fs.INK_2, linewidth=0.7)
        ax.text(len(sizes) - 0.3, start + (n - 1) / 2, domain.replace(" connectivity", "\nconnectivity"), fontsize=6.6, va="center", ha="left", fontweight="bold")
        start += n
    ax.legend(handles=[Patch(color=cmap(2), label="reliable ($R^2 \\geq 0.80$)"), Patch(color=cmap(1), label="approximate (0.50–0.80)"),
                       Patch(color=cmap(0), label="not recoverable (below 0.50)")], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.6)
    save(fig, "figure4_measures_by_size")


def figure_robustness() -> None:
    """Sources at every size, and what a montage chosen for one domain gains."""
    rows = read("sources_nooverlap_by_k.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"wspace": 0.5, "right": 0.86})
    sizes = sorted({int(r["k"]) for r in rows})
    for ax, key, name, tag in ((axes[0], "feature", "Feature-reconstruction composite", "a"), (axes[1], "signal", "Signal-reproduction score", "b")):
        for color, (source, shown) in zip((fs.BLUE, fs.ORANGE, fs.AQUA), SOURCE_LABEL.items()):
            for analysis, style, marker in (("test patients of the source", "-", "o"), ("source withheld, test patients", (0, (3, 2)), "s")):
                part = {int(r["k"]): float(r[key]) for r in rows if r["source"] == source and r["analysis"] == analysis}
                ks = [s for s in sizes if s in part and (key == "feature" or s < 19)]
                ax.plot(ks, [part[s] for s in ks], color=color, linestyle=style, marker=marker, markersize=2.0, linewidth=1.0,
                        markerfacecolor=color if marker == "o" else "white", markeredgewidth=0.5)
        ax.set_xlabel("Electrodes in the montage")
        ax.set_ylabel(name)
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 19])
        label(ax, tag)
    handles = [Line2D([], [], color=c, linewidth=1.2, label=n) for c, n in zip((fs.BLUE, fs.ORANGE, fs.AQUA), SOURCE_LABEL.values())]
    handles += [Line2D([], [], color=fs.INK_2, linewidth=1.0, marker="o", markersize=2.5, label="test patients; source used for fitting"),
                Line2D([], [], color=fs.INK_2, linewidth=1.0, linestyle=(0, (3, 2)), marker="s", markersize=2.5, markerfacecolor="white", label="same test patients; source withheld")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.97), ncol=3, fontsize=6, handlelength=2.2, columnspacing=1.2)

    ax = axes[2]
    table = read("domain_specific_test.csv")
    ends = []
    for domain in DOMAINS:
        part = sorted(((int(r["k"]), float(r["gain"])) for r in table if r["domain"] == domain))
        ax.plot([p[0] for p in part], [p[1] for p in part], color=DOMAIN_COLOR[domain], marker="o", markersize=2.2, linewidth=1.1)
        ends.append((max(p[1] for p in part), domain))
    ends.sort(reverse=True)
    ax.legend(handles=[Line2D([], [], color=DOMAIN_COLOR[d], marker="o", markersize=2.4, linewidth=1.1, label=d.replace(" connectivity", "\nconnectivity")) for _, d in ends],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5.8, handlelength=1.4, labelspacing=0.9)
    ax.axhline(0, color=fs.INK_2, linewidth=0.6)
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Gain in domain $R^2$ from a montage\nchosen for that domain", fontsize=7)
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    label(ax, "c")
    save(fig, "figure5_sources_and_domains")


def figure_design() -> None:
    """Design of the study (numbers from work/results)."""
    from matplotlib.patches import FancyBboxPatch
    old = HERE / "work" / "results"

    def table(name):
        with (old / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    count = lambda value: f"{int(float(value)):,}".replace(",", " ")
    cohort = {row["source"]: row for row in table("cohort_table.csv")}
    number = {row["item"]: int(row["value"]) for row in table("flow_numbers.csv")}
    tones = {"blue": (fs.BLUE, "#eef4fd"), "aqua": (fs.AQUA, "#eaf7f2"), "orange": (fs.ORANGE, "#fdf1ec")}
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, body, tone="blue"):
        edge, fill = tones[tone]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=1.0", linewidth=0.8, edgecolor=edge, facecolor=fill))
        ax.text(x + 1.2, y + h - 1.4, "\n".join(title), fontsize=6.6, fontweight="bold", va="top", linespacing=1.25)
        ax.text(x + 1.2, y + h - 2.0 - 3.3 * len(title), "\n".join(body), fontsize=5.8, va="top", color=fs.INK_2, linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=fs.INK_2, linewidth=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))

    sources = [("Heukseok, Natus NeuroWorks", ["Hospital A", "Natus NeuroWorks"]), ("Heukseok, Grass-Telefactor TWin", ["Hospital A", "Grass-Telefactor TWin"]),
               ("Gwangmyeong, Natus NeuroWorks", ["Hospital B", "Natus NeuroWorks"])]
    for i, (name, title) in enumerate(sources):
        row = cohort[name]
        box(1 + i * 33.3, 81, 31, 17, title, [f"{count(row['used'])} recordings analysed", f"{count(row['patients'])} patients"])
        arrow(16.5 + i * 33.3, 81, 16.5 + i * 33.3, 77.4)
    box(1, 62, 97.6, 15, [f"{count(number['analysed'])} routine 19-channel recordings of {count(number['patients'])} patients"],
        ["30-300 s after the start of the recording; 2-s epochs; at least 60 s artifact-free; cross-spectra 1-45 Hz",
         "examinations of one patient on different days are separate recordings; patients, not recordings, are partitioned"])
    parts = [("Training", "train", "fit the models", "blue"), ("Validation", "val", "rank the montages", "blue"), ("Test", "test", "report performance only", "aqua")]
    for i, (title, key, role, tone) in enumerate(parts):
        box(1 + i * 33.3, 41, 31, 16, [title], [f"{count(number[key])} recordings, {count(number[key + '_patients'])} patients", role], tone)
        arrow(16.5 + i * 33.3, 62, 16.5 + i * 33.3, 57.4)
    box(1, 12, 31, 24, ["Criterion 1:", "feature reconstruction"],
        ["spectra and pairwise connectivity of the", "montage predict 773 features of the", "19-channel recording (ridge regression);", "mean R² over six feature domains"])
    box(34.3, 12, 31, 24, ["Criterion 2:", "signal reproduction"],
        ["potential differences within the", "montage reproduce the 19-channel", "potentials (linear map per band);", "fraction of variance reproduced"], "orange")
    box(67.6, 12, 31, 24, ["Montages of 2 to 18 electrodes"],
        ["one representative montage of every", "size, close to the best by both criteria;", "its performance; the measures it can", "deliver; systems and hospitals;", "montages chosen for a single domain"], "aqua")
    arrow(16.5, 41, 16.5, 36.4)
    arrow(49.8, 41, 49.8, 36.4)
    arrow(83.1, 41, 83.1, 36.4)
    arrow(32, 24, 34.1, 24)
    arrow(65.3, 24, 67.4, 24)
    ax.text(50, 6, "A montage is always given only its own electrodes, re-referenced among themselves.", ha="center", fontsize=6.4, color=fs.INK_2)
    save(fig, "figure1_design")


def main() -> None:
    global PREVIEW
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    PREVIEW = parser.parse_args().preview
    fs.apply()
    figure_design()
    figure_performance()
    figure_layouts()
    figure_measures()
    figure_robustness()


if __name__ == "__main__":
    main()
