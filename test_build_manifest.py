"""Tests for the manifest rules: repeat visits kept, same-day copies merged, split by patient."""
from __future__ import annotations

from collections import defaultdict

from build_manifest import build, natus_patient_number, recover_twin_patient, twin_folder_fields


def rec(source: str, number: str, when: str, name: str, fmt: str = "erd", size: int = 100, readable: str = "yes", fingerprint: str | None = None) -> dict[str, object]:
    return {"source": source, "format": fmt, "path": name, "bytes": size, "readable": readable, "datetime": when,
            "fingerprint": fingerprint or name, "patient_number": number, "patient_source": "folder name" if number else ""}


def by_path(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(row["path"]): row for row in rows}


def test_repeat_visits_on_different_days_are_all_kept_in_one_split() -> None:
    rows = [rec("heukseok_natus", "11", "2021-03-02 10:00", "a"), rec("heukseok_natus", "11", "2023-07-15 09:00", "b"),
            rec("heukseok_twin_raw", "11", "2016-01-20 14:00", "c", fmt="ref")]
    rows += [rec("heukseok_natus", str(100 + i), "2022-01-01 10:00", f"p{i}") for i in range(40)]
    build(rows, "salt")
    a, b, c = (by_path(rows)[k] for k in "abc")
    assert a["usable"] and b["usable"] and c["usable"]
    assert a["split"] == b["split"] == c["split"] != ""
    assert [c["visit_index"], a["visit_index"], b["visit_index"]] == [1, 2, 3]
    assert c["n_visits"] == 3 and b["days_since_first"] - a["days_since_first"] == 865


def test_same_day_copies_keep_one_and_prefer_raw_then_larger() -> None:
    rows = [rec("heukseok_natus", "11", "2021-03-02 10:00", "raw_small", size=50),
            rec("heukseok_natus", "11", "2021-03-02 10:40", "raw_large", size=90),
            rec("heukseok_edfplus", "11", "2021-03-02 10:00", "export", fmt="edf", size=500)]
    build(rows, "salt")
    assert [row["path"] for row in rows if row["usable"]] == ["raw_large"]
    assert by_path(rows)["export"]["exclude_reason"] == "duplicate: same patient, same day"


def test_unreadable_recording_does_not_displace_a_readable_one() -> None:
    rows = [rec("heukseok_natus", "11", "2021-03-02 10:00", "bad", size=900, readable="no: .ent missing"),
            rec("heukseok_natus", "11", "2021-03-02 10:00", "good", size=10)]
    build(rows, "salt")
    assert by_path(rows)["good"]["usable"] and not by_path(rows)["bad"]["usable"]
    assert by_path(rows)["bad"]["exclude_reason"] == "no: .ent missing"


def test_no_patient_in_two_splits_and_split_is_stratified_by_source() -> None:
    rows = []
    for patient in range(200):
        source = "heukseok_natus" if patient < 100 else "gwangmyeong_natus"
        for visit in range(1 + patient % 3):
            rows.append(rec(source, str(1000 + patient), f"202{visit}-01-01 10:00", f"r{patient}_{visit}"))
    build(rows, "salt")
    splits: dict[str, set[str]] = defaultdict(set)
    counts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        splits[str(row["patient"])].add(str(row["split"]))
        counts[(str(row["source"]), str(row["split"]))].add(str(row["patient"]))
    assert all(len(value) == 1 for value in splits.values())
    for source in ("heukseok_natus", "gwangmyeong_natus"):
        assert [len(counts[(source, label)]) for label in ("train", "val", "test")] == [60, 20, 20]


def test_caueeg_is_evaluation_only_and_its_patients_leave_development() -> None:
    rows = [rec("caueeg", "", "", "cau1", fmt="edf", fingerprint="same"),
            rec("heukseok_twin_edf", "11", "2016-05-01 10:00", "copy", fmt="edf", size=999, fingerprint="same"),
            rec("heukseok_twin_raw", "11", "2016-05-01 10:00", "raw_same_day", fmt="ref"),
            rec("heukseok_natus", "11", "2022-05-01 10:00", "later_visit"),
            rec("heukseok_twin_raw", "22", "2017-05-01 10:00", "matched_by_signal", fmt="ref"),
            rec("heukseok_natus", "22", "2023-05-01 10:00", "later_visit_2"),
            rec("heukseok_natus", "33", "2023-05-01 10:00", "unrelated")]
    stats = build(rows, "salt", {"matched_by_signal"})
    rows_by = by_path(rows)
    assert rows_by["cau1"]["usable"] and rows_by["cau1"]["split"] == "evaluation"
    assert rows_by["copy"]["exclude_reason"] == "held out: same recording as a CAUEEG file"
    assert rows_by["matched_by_signal"]["exclude_reason"] == "held out: same recording as a CAUEEG file"
    for name in ("raw_same_day", "later_visit", "later_visit_2"):
        assert rows_by[name]["exclude_reason"] == "held out: patient is in the CAUEEG evaluation set"
    assert rows_by["unrelated"]["usable"] and rows_by["unrelated"]["split"] in ("train", "val", "test")
    assert stats["held_out_patients"] == 2


def test_twin_edf_patient_lookup_needs_one_candidate() -> None:
    index = {"2016-05-01": [(600, "11"), (700, "22"), (701, "33")]}
    assert recover_twin_patient({"datetime": "2016-05-01 10:01"}, index) == "11"
    assert recover_twin_patient({"datetime": "2016-05-01 11:40"}, index) == ""  # two candidates
    assert recover_twin_patient({"datetime": "2016-05-02 10:00"}, index) == ""
    rows = [rec("heukseok_twin_raw", "11", "2016-05-01 10:00", "raw", fmt="ref"),
            rec("heukseok_twin_edf", "", "2016-05-01 10:00", "unnamed", fmt="edf"),
            rec("heukseok_twin_edf", "11", "2016-05-01 10:00", "named", fmt="edf")]
    stats = build(rows, "salt")
    assert stats["twin_id_recovery"] == {"recovered": 1, "agree": 1}
    assert [row["path"] for row in rows if row["usable"]] == ["raw"]


def test_folder_names() -> None:
    assert natus_patient_number("01234567~ Hong_3f2a9c10-aaaa-bbbb-cccc-0123456789ab") == "1234567"
    assert natus_patient_number("2024-05-01 ~ 12345678 Hong") == "12345678"
    assert natus_patient_number("Hong_3f2a9c10") == ""
    assert twin_folder_fields("Hong_12345678_100519_1617.000") == ("12345678", "2019-05-10 16:17")
    assert twin_folder_fields("12345678_Hong_310219_1617.000") == ("12345678", "")  # impossible date
    assert twin_folder_fields("Hong.000") == ("", "")
