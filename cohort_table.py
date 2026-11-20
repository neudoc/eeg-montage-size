"""Cohort description for the manuscript (no identifiers): work/results/cohort_table.csv, cohort_flow.csv.

One row per data source group with recordings found / eligible / analysed, patients,
repeat visits, recording years, sampling rates, age, sex and the partition sizes.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = {
    "Heukseok, Natus NeuroWorks": ("heukseok_natus", "heukseok_edfplus"),
    "Heukseok, Grass-Telefactor TWin": ("heukseok_twin_raw", "heukseok_twin_edf"),
    "Gwangmyeong, Natus NeuroWorks": ("gwangmyeong_natus",),
    "CAUEEG (public; evaluation only)": ("caueeg",),
}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    manifest = read(HERE / "manifest" / "recordings.csv")
    status = {row["rec_id"]: row for row in read(HERE / "work" / "extract_log.csv")}
    demo = {row["rec_id"]: row for row in read(HERE / "work" / "demographics.csv")}
    rows, flow = [], []
    for group, sources in GROUPS.items():
        found = [row for row in manifest if row["source"] in sources]
        eligible = [row for row in found if row["usable"] == "yes" or row["exclude_reason"].startswith("held out")]
        analysed = [row for row in eligible if status.get(row["rec_id"], {}).get("status") == "ok"]
        development = [row for row in analysed if row["split"] in ("train", "val", "test")]
        used = development if group != "CAUEEG (public; evaluation only)" else analysed
        patients = {row["patient"] for row in used if row["patient"]}
        per_patient = Counter(row["patient"] for row in used if row["patient_known"] == "yes")
        ages = np.array([float(demo[row["rec_id"]]["age"]) for row in used if demo.get(row["rec_id"], {}).get("age")])
        sexes = Counter(demo.get(row["rec_id"], {}).get("sex", "") for row in used)
        years = sorted(int(row["year"]) for row in used if row["year"])
        rates = Counter(row["sample_rate"].split(".")[0] for row in used)
        clean = np.array([int(status[row["rec_id"]]["n_clean"]) for row in used]) * 2
        reasons = Counter(row["exclude_reason"] for row in found if row not in eligible) if len(found) < 50000 else Counter()
        failed = Counter(status.get(row["rec_id"], {}).get("status", "not processed") for row in eligible if row not in analysed)
        rows.append({
            "source": group,
            "recordings_found": len(found),
            "eligible": len(eligible),
            "analysed": len(analysed),
            "held_out_as_caueeg_overlap": sum(row["split"] not in ("train", "val", "test", "evaluation") for row in analysed),
            "used": len(used),
            "patients": len(patients),
            "patients_with_repeat_visits": sum(count > 1 for count in per_patient.values()),
            "recordings_from_repeat_visits": sum(count - 1 for count in per_patient.values() if count > 1),
            "years": f"{years[0]}-{years[-1]}" if years else "",
            "sampling_rates_hz": "; ".join(f"{rate} ({count})" for rate, count in rates.most_common()),
            "age_known": len(ages),
            "age_median": float(np.median(ages)) if len(ages) else "",
            "age_q1": float(np.percentile(ages, 25)) if len(ages) else "",
            "age_q3": float(np.percentile(ages, 75)) if len(ages) else "",
            "age_under_18": int((ages < 18).sum()) if len(ages) else "",
            "female": sexes.get("F", 0), "male": sexes.get("M", 0), "sex_unknown": sexes.get("", 0),
            "clean_seconds_median": float(np.median(clean)) if len(clean) else "",
            "clean_seconds_q1": float(np.percentile(clean, 25)) if len(clean) else "",
            "train": sum(row["split"] == "train" for row in used), "val": sum(row["split"] == "val" for row in used),
            "test": sum(row["split"] == "test" for row in used),
            "train_patients": len({row["patient"] for row in used if row["split"] == "train"}),
            "val_patients": len({row["patient"] for row in used if row["split"] == "val"}),
            "test_patients": len({row["patient"] for row in used if row["split"] == "test"}),
        })
        for reason, count in reasons.most_common():
            flow.append({"source": group, "stage": "not eligible", "reason": reason, "recordings": count})
        for reason, count in failed.most_common():
            flow.append({"source": group, "stage": "eligible but not analysed", "reason": reason, "recordings": count})
    out = HERE / "work" / "results"
    out.mkdir(parents=True, exist_ok=True)

    # flow of the development set (all hospital sources together)
    hospital = [row for row in manifest if row["source"] != "caueeg"]
    reason = Counter()
    for row in hospital:
        if row["usable"] == "yes":
            reason["analysed" if status[row["rec_id"]]["status"] == "ok" else "quality"] += 1
        elif row["exclude_reason"].startswith("held out"):
            reason["held_out"] += 1
        elif row["exclude_reason"].startswith("duplicate"):
            reason["duplicates"] += 1
        else:
            reason["technical"] += 1
    analysed = [row for row in hospital if row["usable"] == "yes" and status[row["rec_id"]]["status"] == "ok"]
    numbers = {"found": len(hospital), **reason, "patients": len({row["patient"] for row in analysed}),
               "patients_without_number": sum(row["patient_known"] != "yes" for row in analysed)}
    known = Counter(row["patient"] for row in analysed if row["patient_known"] == "yes")
    numbers["patients_with_repeat_visits"] = sum(count > 1 for count in known.values())
    numbers["recordings_of_those_patients"] = sum(count for count in known.values() if count > 1)
    for part in ("train", "val", "test"):
        numbers[part] = sum(row["split"] == part for row in analysed)
        numbers[part + "_patients"] = len({row["patient"] for row in analysed if row["split"] == part})
    with (out / "flow_numbers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "value"])
        writer.writerows(numbers.items())
    print(numbers)
    for name, table in (("cohort_table.csv", rows), ("cohort_flow.csv", flow)):
        with (out / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    for row in rows:
        print(row)
    by_stage: dict[tuple[str, str], int] = defaultdict(int)
    for row in flow:
        by_stage[(row["source"], row["stage"] + ": " + row["reason"])] += row["recordings"]
    for key, count in by_stage.items():
        print(key, count)


if __name__ == "__main__":
    main()
