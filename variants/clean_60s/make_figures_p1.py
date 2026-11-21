"""Figures of the study-1 manuscript (design basis of a four-electrode device). PNG 600 dpi + PDF in paper1/figures."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import figstyle as fs
from features import POSITIONS
from recording_io import STANDARD_19

HERE = Path(__file__).resolve().parent
P1 = HERE / "work" / "results_p1"
OLD = HERE / "work" / "results"
OUT = HERE / "paper1" / "figures"
BLUES = LinearSegmentedColormap.from_list("ramp", fs.BLUE_RAMP)
ORANGES = LinearSegmentedColormap.from_list("ramp2", ["#fbe3d8", "#f6b99f", "#f08e66", "#eb6834", "#c2501f", "#8f3a15"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a58a", "#c2401c"])
FEATURE, SIGNAL = fs.BLUE, fs.ORANGE
TONES = {"blue": (fs.BLUE, "#eef4fd"), "aqua": (fs.AQUA, "#eaf7f2"), "orange": (fs.ORANGE, "#fdf1ec")}
SOURCE_LABEL = {"Heukseok Natus": "Hospital A\nNatus", "Heukseok TWin": "Hospital A\nTWin", "Gwangmyeong Natus": "Hospital B\nNatus"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", name, flush=True)


def count(value: object) -> str:
    return f"{int(float(value)):,}".replace(",", " ")


def label(ax, text: str, x: float = -0.02, y: float = 1.06) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


# ------------------------------------------------------------------ Figure 1: design
def figure_design() -> None:
    cohort = {row["source"]: row for row in read(OLD / "cohort_table.csv")}
    number = {row["item"]: int(row["value"]) for row in read(OLD / "flow_numbers.csv")}
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, lines, tone="blue"):
        edge, fill = TONES[tone]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=1.0", linewidth=0.8, edgecolor=edge, facecolor=fill))
        ax.text(x + 1.2, y + h - 1.4, "\n".join(title), fontsize=6.6, fontweight="bold", va="top", linespacing=1.25)
        ax.text(x + 1.2, y + h - 2.0 - 3.3 * len(title), "\n".join(lines), fontsize=5.8, va="top", color=fs.INK_2, linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=fs.INK_2, linewidth=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))

    sources = [("Heukseok, Natus NeuroWorks", ["Hospital A", "Natus NeuroWorks"]), ("Heukseok, Grass-Telefactor TWin", ["Hospital A", "Grass-Telefactor TWin"]),
               ("Gwangmyeong, Natus NeuroWorks", ["Hospital B", "Natus NeuroWorks"])]
    for i, (name, title) in enumerate(sources):
        row = cohort[name]
        box(1 + i * 33.3, 81, 31, 17, title, [f"{count(row['used'])} recordings analysed", f"{count(row['patients'])} patients"])
        arrow(16.5 + i * 33.3, 81, 16.5 + i * 33.3, 77.4)
    box(1, 62, 97.6, 15, [f"{count(number['analysed'])} routine 19-channel recordings of {count(number['patients'])} patients"],
        ["earliest artifact-free 60 s between 30 and 300 s of the recording (at least 50 s clean); 2-s epochs; cross-spectra 1-45 Hz",
         "examinations of one patient on different days are separate recordings; patients, not recordings, are partitioned"])
    parts = [("Training", "train", "fit the models", "blue"), ("Validation", "val", "rank the montages", "blue"), ("Test", "test", "report performance only", "aqua")]
    for i, (title, key, role, tone) in enumerate(parts):
        box(1 + i * 33.3, 41, 31, 16, [title], [f"{count(number[key])} recordings, {count(number[key + '_patients'])} patients", role], tone)
        arrow(16.5 + i * 33.3, 62, 16.5 + i * 33.3, 57.4)
    box(1, 15, 31, 21, ["Criterion 1: feature reconstruction"],
        ["spectra and pairwise connectivity of the", "montage predict 773 features of the", "19-channel recording (ridge regression);", "mean R² over six feature domains"])
    box(34.3, 15, 31, 21, ["Criterion 2: signal reproduction"],
        ["potential differences within the montage", "reproduce the 19-channel potentials", "(linear map per frequency band);", "fraction of variance reproduced"], "orange")
    box(67.6, 15, 31, 21, ["Recommended layout"],
        ["montages among the best 1% of the", "3876 four-electrode montages by both", "criteria; measures it can deliver;", "electrode loss and misplacement"], "aqua")
    arrow(16.5, 41, 16.5, 36.4)
    arrow(49.8, 41, 49.8, 36.4)
    arrow(83.1, 41, 83.1, 36.4)
    arrow(32, 25.5, 34.1, 25.5)
    arrow(65.3, 25.5, 67.4, 25.5)
    ax.text(50, 9, "A montage is always given only its own electrodes, re-referenced among themselves.", ha="center", fontsize=6.4, color=fs.INK_2)
    save(fig, "figure1_design")


# ------------------------------------------------------------------ Figure 2: the two criteria and the recommended layout
def figure_criteria(representative: str) -> None:
    table = read(P1 / "recommended_k4.csv")
    feature = np.array([float(r["feature_composite"]) for r in table])
    signal = np.array([float(r["signal_score"]) for r in table])
    both = np.array([r["in_top_of_both"] == "1" for r in table])
    names = [r["montage"] for r in table]
    rank = lambda v: np.argsort(np.argsort(-v))
    rho = np.corrcoef(rank(feature), rank(signal))[0, 1]
    top = len(table) // 100
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.12)
    ax = fig.add_subplot(grid[0, 0:2])
    ax.scatter(feature[~both], signal[~both], s=3, color=fs.NEUTRAL, alpha=0.45, linewidth=0, rasterized=True, label=f"four-electrode montages (n = {len(table):,})".replace(",", " "))
    ax.axvline(np.sort(feature)[-top], color=FEATURE, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.axhline(np.sort(signal)[-top], color=SIGNAL, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.scatter(feature[both], signal[both], s=16, color=fs.AQUA, edgecolor="white", linewidth=0.5, zorder=3, label="among the best 1% by both criteria")
    i = names.index(representative)
    ax.scatter([feature[i]], [signal[i]], s=46, facecolor="none", edgecolor=fs.INK, linewidth=1.0, zorder=4)
    ax.annotate(representative.replace("-", " "), (feature[i], signal[i]), xytext=(feature[i] - 0.062, signal[i] + 0.004), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=fs.INK_2, linewidth=0.6))
    j = int(np.argmax(feature))
    ax.annotate(names[j].replace("-", " "), (feature[j], signal[j]), xytext=(feature[j] - 0.03, signal[j] - 0.07), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", color=fs.INK_2, linewidth=0.6))
    ax.text(0.02, 0.97, f"Spearman $\\rho$ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel("Criterion 1: feature reconstruction (composite, validation patients)")
    ax.set_ylabel("Criterion 2: signal reproduction")
    ax.legend(loc="lower right", fontsize=6.3, markerscale=1.6)
    label(ax, "a")
    ax = fig.add_subplot(grid[0, 2])
    fs.head(ax, selected=representative.split("-"), size=110, title="Representative layout")
    label(ax, "b", x=0.05, y=1.02)
    panels = [("c", feature, BLUES, "Best 1%, feature reconstruction"), ("d", signal, ORANGES, "Best 1%, signal reproduction")]
    for column, (letter, score, cmap, title) in enumerate(panels):
        best = np.argsort(-score)[:top]
        counts = Counter(e for k in best for e in names[k].split("-"))
        ax = fig.add_subplot(grid[1, column])
        fs.head(ax, values={name: counts.get(name, 0) / top for name in STANDARD_19}, cmap=cmap, size=105,
                inside={name: f"{100 * counts.get(name, 0) / top:.0f}" for name in STANDARD_19}, title=f"{title}:\n% containing the electrode")
        label(ax, letter, x=0.02, y=1.14)
    counts = Counter(e for k in np.flatnonzero(both) for e in names[k].split("-"))
    ax = fig.add_subplot(grid[1, 2])
    fs.head(ax, values={name: counts.get(name, 0) / both.sum() for name in STANDARD_19}, cmap=LinearSegmentedColormap.from_list("aqua", ["#e3f5ee", "#1baf7a", "#0e6e4c"]), size=105,
            inside={name: f"{counts.get(name, 0)}" for name in STANDARD_19}, title=f"The {both.sum()} montages in both:\nnumber containing the electrode")
    label(ax, "e", x=0.02, y=1.14)
    save(fig, "figure2_two_criteria")


# ------------------------------------------------------------------ Figure 3: what the device can measure
def figure_measures() -> None:
    rows = read(P1 / "measure_table.csv")
    colour = {"reliable": fs.BLUE_RAMP[5], "approximate": fs.BLUE_RAMP[2], "not recoverable": fs.NEUTRAL}
    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    y, ticks, labels, position = [], [], [], 0.0
    previous = None
    for r in rows:
        if previous is not None and r["domain"] != previous:
            position += 0.9
        previous = r["domain"]
        y.append(position)
        ticks.append(position)
        labels.append(r["measure"])
        position += 1.0
    y = np.array(y)
    value = np.array([float(r["r2"]) for r in rows])
    ax.axvspan(0.8, 1.02, color="#eef4fd", zorder=0)
    ax.axvspan(0.5, 0.8, color="#f7f9fd", zorder=0)
    for threshold in (0.5, 0.8):
        ax.axvline(threshold, color=fs.NEUTRAL, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.hlines(y, [float(r["ci_low"]) for r in rows], [float(r["ci_high"]) for r in rows], color=fs.INK_2, linewidth=0.8, zorder=2)
    for category, c in colour.items():
        pick = np.array([r["category"] == category for r in rows])
        ax.scatter(value[pick], y[pick], s=20, color=c, edgecolor="white", linewidth=0.5, zorder=3, label=category)
    domain_start = {}
    for r, yy in zip(rows, y):
        domain_start.setdefault(r["domain"], yy)
    for domain, yy in domain_start.items():
        ax.text(-0.72, yy - 0.75, domain, fontsize=7, fontweight="bold", ha="left", va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks(ticks, labels, fontsize=6.2)
    ax.set_ylim(position - 0.3, -1.6)
    ax.set_xlim(-0.03, 1.02)
    ax.set_xlabel("Mean $R^2$ of the reconstruction from four electrodes (test patients, 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.text(0.9, -1.0, "reliable", ha="center", fontsize=6.5, color=fs.INK_2)
    ax.text(0.65, -1.0, "approximate", ha="center", fontsize=6.5, color=fs.INK_2)
    ax.text(0.25, -1.0, "not recoverable", ha="center", fontsize=6.5, color=fs.INK_2)
    save(fig, "figure3_measures")


# ------------------------------------------------------------------ Figure 4: robustness
def figure_robustness(representative: str) -> None:
    signal = read(P1 / "signal_robustness.csv")
    loso = read(P1 / "leave_one_source_out.csv")
    drop = read(P1 / "electrode_drop.csv")
    moves = read(P1 / "displacement.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.45, "width_ratios": [1.15, 0.8, 1.25]})

    ax = axes[0]
    sources = ["Heukseok Natus", "Heukseok TWin", "Gwangmyeong Natus"]
    for i, source in enumerate(sources):
        own = next(r for r in loso if r["held_out"] == source and r["montage_origin"].startswith("model trained"))
        held = next(r for r in loso if r["held_out"] == source and r["montage_origin"] == "chosen with all sources")
        s_own = next(r for r in signal if r["analysis"] == "test patients of the source" and r["group"] == source)
        s_held = next(r for r in signal if r["analysis"] == "source withheld from fitting" and r["group"] == source)
        for offset, row, keys, colour, filled in ((-0.27, own, ("heldout_value", "heldout_ci_low", "heldout_ci_high"), FEATURE, True),
                                                  (-0.09, held, ("heldout_value", "heldout_ci_low", "heldout_ci_high"), FEATURE, False),
                                                  (0.09, s_own, ("value", "ci_low", "ci_high"), SIGNAL, True), (0.27, s_held, ("value", "ci_low", "ci_high"), SIGNAL, False)):
            ax.vlines(i + offset, float(row[keys[1]]), float(row[keys[2]]), color=colour, linewidth=0.9)
            ax.scatter([i + offset], [float(row[keys[0]])], s=16, marker="o" if filled else "s", color=colour if filled else "white", edgecolor=colour, linewidth=0.9, zorder=3)
    ax.scatter([], [], s=16, color=FEATURE, label="feature reconstruction")
    ax.scatter([], [], s=16, color=SIGNAL, label="signal reproduction")
    ax.scatter([], [], s=16, marker="o", color=fs.INK_2, label="source used for fitting")
    ax.scatter([], [], s=16, marker="s", color="white", edgecolor=fs.INK_2, linewidth=0.9, label="source withheld")
    ax.set_xticks(range(3), [SOURCE_LABEL[s] for s in sources], fontsize=6.5)
    ax.set_ylim(0.40, 0.56)
    ax.set_ylabel("Score of the representative montage")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=5.8, ncol=1, handletextpad=0.3, borderaxespad=0.2)
    label(ax, "a")

    ax = axes[1]
    base_f, base_s = float(drop[0]["feature_value"]), float(drop[0]["signal_value"])
    ax.axhline(base_f, color=FEATURE, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.axhline(base_s, color=SIGNAL, linewidth=0.7, linestyle=(0, (3, 2)))
    for i, r in enumerate(drop[1:]):
        for offset, prefix, colour in ((-0.13, "feature", FEATURE), (0.13, "signal", SIGNAL)):
            ax.vlines(i + offset, float(r[f"{prefix}_ci_low"]), float(r[f"{prefix}_ci_high"]), color=colour, linewidth=0.9)
            ax.scatter([i + offset], [float(r[f"{prefix}_value"])], s=16, color=colour, zorder=3)
    ax.set_xticks(range(len(drop) - 1), [r["removed"] for r in drop[1:]])
    ax.set_xlabel("Electrode lost")
    ax.set_ylabel("Score of the remaining three electrodes")
    ax.set_ylim(0.30, 0.54)
    ax.grid(axis="x", visible=False)
    ax.text(len(drop) - 1.55, base_s + 0.004, "all four", fontsize=6.2, color=fs.INK_2, ha="right")
    label(ax, "b")

    ax = axes[2]
    names = [f"{r['electrode']} at {r['worn_at']}" for r in moves][::-1]
    y = np.arange(len(names))
    for prefix, colour, offset in (("feature", FEATURE, 0.16), ("signal", SIGNAL, -0.16)):
        unaware = np.array([float(r[f"{prefix}_unaware_value"]) for r in moves])[::-1]
        refit = np.array([float(r[f"{prefix}_refit_value"]) for r in moves])[::-1]
        ax.hlines(y + offset, unaware, refit, color=colour, linewidth=0.7, alpha=0.6)
        ax.scatter(unaware, y + offset, s=13, color=colour, zorder=3)
        ax.scatter(refit, y + offset, s=13, marker="s", color="white", edgecolor=colour, linewidth=0.8, zorder=3)
    ax.axvline(base_f, color=FEATURE, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.axvline(base_s, color=SIGNAL, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.scatter([], [], s=13, color=fs.INK_2, label="model unaware")
    ax.scatter([], [], s=13, marker="s", color="white", edgecolor=fs.INK_2, linewidth=0.8, label="model refitted")
    ax.set_yticks(y, names, fontsize=6.0)
    ax.set_xlabel("Score, one electrode misplaced")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, handletextpad=0.3, borderaxespad=0.2, columnspacing=1.0)
    label(ax, "c", x=-0.3)
    save(fig, "figure4_robustness")


# ------------------------------------------------------------------ Figure 5: number of electrodes (context)
def figure_by_k() -> None:
    feature = read(OLD / "performance_by_k.csv")
    signal = read(P1 / "signal_by_k.csv")
    k = np.array([int(r["k"]) for r in feature])
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    f = np.array([float(r["test_composite"]) for r in feature])
    s = np.array([float(r["test_value"]) for r in signal])
    ax.plot(k, f / f[-1], color=FEATURE, marker="o", markersize=2.6, label="feature reconstruction (fraction of the 19-electrode value)")
    ax.plot(k, s, color=SIGNAL, marker="o", markersize=2.6, label="signal reproduction (fraction of variance)")
    ax.axvline(4, color=fs.NEUTRAL, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Fraction of the full montage")
    ax.set_xticks([2, 4, 6, 8, 12, 16, 19])
    ax.set_ylim(0.2, 1.02)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=1, fontsize=6.2, handlelength=1.6)
    label(ax, "a")
    ax = axes[1]
    gf = np.array([float(r["gain_over_k_minus_1"]) if r.get("gain_over_k_minus_1") else np.nan for r in feature]) / f[-1]
    gs = np.array([float(r["gain_value"]) if r.get("gain_value") else np.nan for r in signal])
    ax.bar(k - 0.2, gf, width=0.36, color=FEATURE, linewidth=0)
    ax.bar(k + 0.2, gs, width=0.36, color=SIGNAL, linewidth=0)
    ax.set_xlabel("Electrodes in the montage")
    ax.set_ylabel("Gain from the last electrode added")
    ax.set_xticks([3, 5, 7, 9, 11, 13, 15, 17, 19])
    label(ax, "b")
    save(fig, "figure5_number_of_electrodes")


# ------------------------------------------------------------------ Supplementary
def figure_subgroups() -> None:
    feature = {r["subgroup"]: r for r in read(P1 / "subgroups.csv")}
    signal = {r["group"]: r for r in read(P1 / "signal_robustness.csv") if r["analysis"] == "subgroup of test patients"}
    order = list(feature)[::-1]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for prefix, colour, offset, rows, keys in (("feature", FEATURE, 0.15, feature, ("composite_value", "composite_ci_low", "composite_ci_high")),
                                               ("signal", SIGNAL, -0.15, signal, ("value", "ci_low", "ci_high"))):
        ax.hlines(y + offset, [float(rows[g][keys[1]]) for g in order], [float(rows[g][keys[2]]) for g in order], color=colour, linewidth=0.9)
        ax.scatter([float(rows[g][keys[0]]) for g in order], y + offset, s=14, color=colour, zorder=3,
                   label="feature reconstruction" if prefix == "feature" else "signal reproduction")
    ax.set_yticks(y, [g.replace("artifact-free", "artifact-free signal") + (f"  (n = {feature[g]['n_recordings']})") for g in order], fontsize=6.3)
    ax.set_xlabel("Score of the representative montage (test patients, 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=6.0)
    save(fig, "figureS1_subgroups")


def figure_microstates() -> None:
    templates = np.load(HERE / "work" / "features" / "microstate_templates.npy")
    fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.7))
    for state, ax in enumerate(axes):
        values = templates[state] / np.abs(templates[state]).max()
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.plot(1.18 * np.cos(theta), 1.18 * np.sin(theta), color=fs.INK_2, linewidth=0.7)
        ax.plot([-0.1, 0, 0.1], [1.175, 1.31, 1.175], color=fs.INK_2, linewidth=0.7)
        ax.scatter(POSITIONS[:, 0], POSITIONS[:, 1], c=values, cmap=DIVERGING, vmin=-1, vmax=1, s=95, edgecolor=fs.INK_2, linewidth=0.3)
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.3, 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Class {'ABCD'[state]}", fontsize=8, pad=1)
    save(fig, "figureS2_microstate_classes")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representative", required=True)
    args = parser.parse_args()
    fs.apply()
    figure_design()
    figure_criteria(args.representative)
    figure_measures()
    figure_robustness(args.representative)
    figure_by_k()
    figure_subgroups()
    figure_microstates()


if __name__ == "__main__":
    main()
