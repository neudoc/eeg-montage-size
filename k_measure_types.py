"""Summaries of feature reconstruction by kind of measure, for the representative montage of every size.

Reads work/results_k/measure_by_k_representative.csv (mean R^2 and number of features of each of the
49 groups of measures) and writes
  work/results_k/feature_weighted_by_k.csv   mean R^2 over all 773 features weighted equally, and by kind of measure
  paper_k/figures/figureS3_measure_types.png/.pdf
The group R^2 is the mean over the features of the group, so a mean weighted by the number of features
is the mean over the features themselves.

Usage: python k_measure_types.py [--results work/results_k] [--figures paper_k/figures]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2 = "#0b0b0b", "#52514e"
BLUE_RAMP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]

KINDS = [
    ("all", "All 773 features", lambda m: True),
    ("absolute", "Absolute power", lambda m: m.startswith("Absolute power")),
    ("relative", "Relative power", lambda m: m.startswith("Relative power")),
    ("coherence", "Coherence", lambda m: m.startswith("Coherence,")),
    ("wpli", "Weighted phase-lag index", lambda m: m.startswith("Weighted phase-lag index,")),
    ("plv", "Phase-locking value", lambda m: m.startswith("Phase-locking value")),
    ("psi", "Phase-slope index", lambda m: m.startswith("Phase-slope index")),
]


def weighted(rows: list[dict[str, str]]) -> float:
    n = sum(int(r["n_features"]) for r in rows)
    return sum(float(r["r2"]) * int(r["n_features"]) for r in rows) / n


def summarise(results: Path) -> tuple[list[int], dict[str, dict[int, float]], dict[str, int]]:
    by_k: dict[int, list[dict[str, str]]] = defaultdict(list)
    with open(results / "measure_by_k_representative.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_k[int(row["k"])].append(row)
    sizes = sorted(by_k)
    values = {slug: {k: weighted([r for r in by_k[k] if keep(r["measure"])]) for k in sizes} for slug, _, keep in KINDS}
    counts = {slug: sum(int(r["n_features"]) for r in by_k[sizes[0]] if keep(r["measure"])) for slug, _, keep in KINDS}
    assert counts["all"] == 773, counts
    return sizes, values, counts


def write_csv(results: Path, sizes: list[int], values: dict[str, dict[int, float]], counts: dict[str, int]) -> None:
    with open(results / "feature_weighted_by_k.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["k"] + [f"{slug}_r2" for slug, _, _ in KINDS] + ["all_percent_of_19"])
        for k in sizes:
            writer.writerow([k] + [f"{values[slug][k]:.6f}" for slug, _, _ in KINDS]
                            + [f"{100 * values['all'][k] / values['all'][19]:.2f}"])
        writer.writerow(["n_features"] + [counts[slug] for slug, _, _ in KINDS] + [""])


def figure(figures: Path, sizes: list[int], values: dict[str, dict[int, float]], counts: dict[str, int]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "savefig.dpi": 600, "savefig.bbox": "tight",
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    matrix = np.array([[values[slug][k] for k in sizes] for slug, _, _ in KINDS])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.imshow(np.clip(matrix, 0, 1), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("1.00", "1.0"), ha="center", va="center", fontsize=6.2,
                    fontweight="bold" if v >= 0.80 else "normal", color="white" if v >= 0.62 else INK)
    ax.set_xticks(range(len(sizes)), [str(k) for k in sizes])
    ax.set_yticks(range(len(KINDS)), [f"{label} ({counts[slug]})" for slug, label, _ in KINDS])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Number of electrodes (representative montage)", color=INK_2)
    ax.tick_params(length=0, colors=INK_2)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.axhline(0.5, color=INK_2, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "figureS3_measure_types.png")
    fig.savefig(figures / "figureS3_measure_types.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("work/results_k"))
    parser.add_argument("--figures", type=Path, default=Path("paper_k/figures"))
    args = parser.parse_args()
    sizes, values, counts = summarise(args.results)
    write_csv(args.results, sizes, values, counts)
    figure(args.figures, sizes, values, counts)
    for slug, label, _ in KINDS:
        print(f"{label:26s} n={counts[slug]:3d} " + " ".join(f"{values[slug][k]:.3f}" for k in sizes))
    print("all, % of 19:", " ".join(f"{100 * values['all'][k] / values['all'][19]:.1f}" for k in sizes))


if __name__ == "__main__":
    main()
