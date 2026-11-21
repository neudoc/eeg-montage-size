"""Further checks of the selected montage on the untouched test patients.

work/results/subgroups.csv      reconstruction score by age band, sex, artifact-free signal in the 60-s window and position of the window
work/results/longitudinal.csv   patients recorded on two or more days: does the reduced montage follow the
                                change of the full-montage features between consecutive visits?
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_montages import N_BOOT, best_by_k, bootstrap_weights, fmt, scores, squared_errors, write
from montage_search import FAMILIES, HERE, Problem, indices, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chosen-k", type=int, default=4)
    parser.add_argument("--montage", default=None, help="evaluate this montage instead of the best one of size --chosen-k")
    parser.add_argument("--out", type=Path, default=HERE / "work" / "results")
    args = parser.parse_args()
    out = args.out
    data = load_dataset()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    problem = Problem(data, train, val)
    best = best_by_k()
    chosen, alpha = best[args.chosen_k]["montage"], best[args.chosen_k]["alpha"]
    if args.montage:
        chosen, alpha = args.montage, problem.evaluate(indices(args.montage))["alpha"]
    full, full_alpha = best[19]["montage"], best[19]["alpha"]

    with (HERE / "work" / "demographics.csv").open(newline="", encoding="utf-8") as handle:
        demo = {row["rec_id"]: row for row in csv.DictReader(handle)}
    with (HERE / "work" / "extract_log.csv").open(newline="", encoding="utf-8") as handle:
        window = {row["rec_id"]: (int(row["n_clean"]) * 2, float(row["window_start_s"])) for row in csv.DictReader(handle) if row["status"] == "ok"}

    def age(i: int) -> float | None:
        value = demo.get(data.meta[i]["rec_id"], {}).get("age", "")
        return float(value) if value else None

    groups: dict[str, list[int]] = defaultdict(list)
    for i in test:
        years = age(i)
        if years is not None:
            groups["age under 18" if years < 18 else "age 18-39" if years < 40 else "age 40-64" if years < 65 else "age 65-79" if years < 80 else "age 80 or older"].append(i)
        sex = demo.get(data.meta[i]["rec_id"], {}).get("sex", "")
        if sex:
            groups["female" if sex == "F" else "male"].append(i)
        seconds, start = window[data.meta[i]["rec_id"]]
        groups["artifact-free 60 s" if seconds == 60 else "artifact-free 50-58 s"].append(i)
        groups["window from 30 s" if start == 30 else "window from 32-118 s" if start < 120 else "window from 120 s or later"].append(i)
    rows = []
    order = ["age under 18", "age 18-39", "age 40-64", "age 65-79", "age 80 or older", "female", "male",
             "artifact-free 60 s", "artifact-free 50-58 s", "window from 30 s", "window from 32-118 s", "window from 120 s or later"]
    for label in order:
        part = np.array(groups[label])
        weights = bootstrap_weights([data.meta[i]["patient"] for i in part], N_BOOT)
        selected = scores(problem, *squared_errors(problem, chosen, alpha, part), weights)
        ceiling = scores(problem, *squared_errors(problem, full, full_alpha, part), weights)
        row = {"subgroup": label, "n_recordings": len(part), "n_patients": len({data.meta[i]["patient"] for i in part}), "montage": chosen}
        row.update({f"composite_{key}": value for key, value in fmt(selected["composite"]).items()})
        row.update({f"fraction_of_19_{key}": value for key, value in fmt(selected["composite"] / ceiling["composite"]).items()})
        row.update({family: round(float(selected[family][0]), 4) for family in FAMILIES})
        row["all19_composite"] = round(float(ceiling["composite"][0]), 4)
        rows.append(row)
    write(out / "subgroups.csv", rows)

    # ---- change between consecutive visits of the same patient (test patients only)
    by_patient: dict[str, list[int]] = defaultdict(list)
    for i in test:
        if data.meta[i]["patient_known"] == "yes":
            by_patient[data.meta[i]["patient"]].append(i)
    first, second, owner, gap = [], [], [], []
    for patient, members in by_patient.items():
        members.sort(key=lambda i: float(data.meta[i]["days_since_first"] or 0))
        for a, b in zip(members[:-1], members[1:]):
            days = float(data.meta[b]["days_since_first"] or 0) - float(data.meta[a]["days_since_first"] or 0)
            if days >= 1:
                first.append(a), second.append(b), owner.append(patient), gap.append(days)
    first, second, gap = np.array(first), np.array(second), np.array(gap)
    weights = bootstrap_weights(owner, N_BOOT)
    measured = problem.standardise(second) - problem.standardise(first)
    rows = []
    for label, montage, a in (("selected", chosen, alpha), ("all 19", full, full_alpha)):
        predicted = problem.predict(indices(montage), second, a) - problem.predict(indices(montage), first, a)
        result = scores(problem, (measured - predicted) ** 2, measured, weights)
        row = {"montage": montage, "label": label, "visit_pairs": len(first), "patients": len(set(owner)),
               "days_between_median": float(np.median(gap)), "days_between_q1": float(np.percentile(gap, 25)), "days_between_q3": float(np.percentile(gap, 75))}
        row.update({f"change_composite_{key}": value for key, value in fmt(result["composite"]).items()})
        for family in FAMILIES:
            row.update({f"{family}_{key}": value for key, value in fmt(result[family]).items()})
        rows.append(row)
    write(out / "longitudinal.csv", rows)


if __name__ == "__main__":
    main()
