"""Which measures of a standard 19-channel recording can a four-electrode device deliver?

The 773 full-montage features are put into 49 groups of like measures. For the given montage, each
feature is reconstructed in the test patients by the model fitted on the training patients; the R^2 of
every feature is bootstrapped over patients, and each group is reported with its mean R^2, a 95%
confidence interval and a category fixed before the results were seen:
    reliable          mean R^2 >= 0.80
    approximate       0.50 <= mean R^2 < 0.80
    not recoverable   mean R^2 < 0.50
For per-electrode spectral measures the mean is also given separately for the montage electrodes and
for the other electrodes.

Output: <out>/measure_table.csv, <out>/target_r2.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluate_montages import N_BOOT, bootstrap_weights, squared_errors, write
from features import target_columns
from montage_search import HERE, Problem, indices, load_dataset

BAND_LABEL = {"delta": "delta", "theta": "theta", "alpha": "alpha", "beta": "beta", "gamma": "gamma"}
METRIC_LABEL = {"coh": "Coherence", "wpli": "Weighted phase-lag index", "plv": "Phase-locking value"}
GRAPH_LABEL = {"clustering": "clustering coefficient", "efficiency": "global efficiency", "heterogeneity": "strength heterogeneity"}
DOMAIN_LABEL = {"spectral": "Spectral", "functional": "Functional connectivity", "directed": "Directed connectivity",
                "microstate": "Microstate", "graph": "Graph", "topography": "Topography"}


def group_of(family: str, name: str) -> str:
    """Group of like measures to which a target belongs (name as in features.target_columns)."""
    if family == "spectral":
        feature = name.split(".", 1)[1]
        if feature == "logpow_total":
            return "Total power"
        if feature.startswith("logpow_"):
            return f"Absolute power, {BAND_LABEL[feature[7:]]}"
        if feature.startswith("relpow_"):
            return f"Relative power, {BAND_LABEL[feature[7:]]}"
        return {"alpha_cog": "Alpha centre frequency", "mobility": "Hjorth mobility", "complexity": "Hjorth complexity"}[feature]
    if family == "functional":
        metric, band = name.split(".", 1)[0].split("_")
        return f"{METRIC_LABEL[metric]}, {BAND_LABEL[band]}"
    if family == "directed":
        return f"Phase-slope index, {BAND_LABEL[name.split('.', 1)[0].split('_')[1]]}"
    if family == "microstate":
        kind = name.split(".", 1)[0]
        return {"ms_duration": "Microstate duration", "ms_coverage": "Microstate coverage", "ms_occurrence": "Microstate occurrence",
                "ms_transition": "Microstate transition probabilities", "ms_gev": "Microstate explained variance"}[kind]
    if family == "graph":
        head, measure = name.split(".", 1)
        return f"{METRIC_LABEL[head.split('_')[0]]} network: {GRAPH_LABEL[measure]}"
    if family == "topography":
        if name.startswith("gradient_"):
            return "Anterior-posterior gradient"
        if name.startswith("asymmetry_"):
            return "Right-left asymmetry"
        if name.startswith("meanlog_"):
            return "Mean log power over the scalp"
        if name.startswith("alpha_cog_"):
            return "Alpha centre of gravity"
    raise ValueError((family, name))


def category(r2: float) -> str:
    return "reliable" if r2 >= 0.80 else "approximate" if r2 >= 0.50 else "not recoverable"


def bootstrap_r2(errors: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(replicates, targets) R^2 for every row of resampling weights (row 0 = the sample itself)."""
    total = weights.sum(axis=1, keepdims=True)
    sse = weights @ errors
    sst = weights @ (y ** 2) - (weights @ y) ** 2 / total
    return 1.0 - sse / np.maximum(sst, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--montage", required=True)
    parser.add_argument("--out", type=Path, default=HERE / "work" / "results_p1")
    args = parser.parse_args()
    data = load_dataset()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    problem = Problem(data, train, val)
    alpha = problem.evaluate(indices(args.montage))["alpha"]
    errors, y = squared_errors(problem, args.montage, alpha, test)
    r2 = bootstrap_r2(errors, y, bootstrap_weights([data.meta[i]["patient"] for i in test], N_BOOT))
    columns = target_columns()
    electrodes = set(args.montage.split("-"))
    groups: dict[tuple[str, str], list[int]] = {}
    for index, (family, name) in enumerate(columns):
        if problem.valid[index]:
            groups.setdefault((family, group_of(family, name)), []).append(index)
    rows = []
    for (family, group), members in groups.items():
        values = r2[:, members].mean(axis=1)
        row = {"domain": DOMAIN_LABEL[family], "measure": group, "n_features": len(members), "r2": round(float(values[0]), 4),
               "ci_low": round(float(np.percentile(values[1:], 2.5)), 4), "ci_high": round(float(np.percentile(values[1:], 97.5)), 4),
               "category": category(float(values[0]))}
        if family == "spectral":
            on = [i for i in members if columns[i][1].split(".", 1)[0] in electrodes]
            off = [i for i in members if columns[i][1].split(".", 1)[0] not in electrodes]
            row["r2_montage_electrodes"] = round(float(r2[0, on].mean()), 4)
            row["r2_other_electrodes"] = round(float(r2[0, off].mean()), 4)
        rows.append(row)
    write(args.out / "measure_table.csv", rows)
    write(args.out / "target_r2.csv", [{"domain": DOMAIN_LABEL[family], "measure": group_of(family, name), "target": name, "r2": round(float(r2[0, i]), 4)}
                                       for i, (family, name) in enumerate(columns) if problem.valid[i]])
    counts = {label: sum(row["category"] == label for row in rows) for label in ("reliable", "approximate", "not recoverable")}
    print(args.montage, counts, flush=True)
    for row in rows:
        print(f"  {row['domain']:<24} {row['measure']:<52} {row['r2']:.3f} ({row['ci_low']:.3f}-{row['ci_high']:.3f}) {row['category']}", flush=True)


if __name__ == "__main__":
    main()
