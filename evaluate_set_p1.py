"""Test-partition scores, by both criteria, of the recommended four-electrode montages and of named alternatives.

Reads work/results_p1/recommended_k4.csv (montages in the top 1% of both criteria on the validation patients).
Every montage is compared with the representative one on the same bootstrap resamples of patients.

Output: work/results_p1/montages_test.csv
"""
from __future__ import annotations

import argparse

import numpy as np

from evaluate_montages import N_BOOT, bootstrap_weights, fmt, scores, squared_errors, write
from montage_search import FAMILIES, HERE, Problem, indices, read_rows
from signal_criterion import load, pooled, recording_residuals, scores_from, weights

NAMED = {
    "best by feature reconstruction": "F3-F4-P3-T6",
    "second by feature reconstruction": "F7-F4-P3-T6",
    "best left-right symmetric (feature reconstruction)": "F3-F4-T5-T6",
    "forehead and posterior temporal": "Fp1-Fp2-T5-T6",
    "forehead and occipital": "Fp1-Fp2-O1-O2",
    "frontal and parietal": "F3-F4-P3-P4",
    "central and occipital": "C3-C4-O1-O2",
    "temporal chain": "T3-T4-T5-T6",
    "midline and O1": "Fz-Cz-Pz-O1",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representative", required=True)
    args = parser.parse_args()
    out = HERE / "work" / "results_p1"
    table = read_rows(out / "recommended_k4.csv")
    by_name = {row["montage"]: row for row in table}
    recommended = [row["montage"] for row in table if row["in_top_of_both"] == "1"]
    montages = [(name, "recommended set") for name in recommended] + [(name, label) for label, name in NAMED.items() if name not in recommended]

    data, cov = load()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    boot = bootstrap_weights([data.meta[i]["patient"] for i in test], N_BOOT)
    problem = Problem(data, train, val)
    p_fit, test_cov = pooled(cov, train), cov[np.sort(test)]

    def both(montage: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        subset = indices(montage)
        alpha = problem.evaluate(subset)["alpha"]
        feature = scores(problem, *squared_errors(problem, montage, alpha, test), boot)
        return feature, scores_from(recording_residuals(test_cov, weights(p_fit, subset), subset), boot)

    reference_feature, reference_signal = both(args.representative)
    rows = []
    for montage, label in montages:
        feature, signal = both(montage)
        row = {"montage": montage, "label": "representative" if montage == args.representative else label,
               "rank_feature": by_name[montage]["rank_feature"], "rank_signal": by_name[montage]["rank_signal"],
               "val_feature": by_name[montage]["feature_composite"], "val_signal": by_name[montage]["signal_score"]}
        row.update({f"feature_{key}": value for key, value in fmt(feature["composite"]).items()})
        row.update({f"feature_diff_{key}": value for key, value in fmt(feature["composite"] - reference_feature["composite"]).items()})
        row.update({f"signal_{key}": value for key, value in fmt(signal).items()})
        row.update({f"signal_diff_{key}": value for key, value in fmt(signal - reference_signal).items()})
        row.update({family: round(float(feature[family][0]), 4) for family in FAMILIES})
        rows.append(row)
        print(montage, label, row["feature_value"], row["signal_value"], flush=True)
    write(out / "montages_test.csv", rows)


if __name__ == "__main__":
    main()
