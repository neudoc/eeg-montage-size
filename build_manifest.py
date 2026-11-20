"""Build the recording manifest for the resubmission analysis.

Scans the sources, attaches a hashed patient key and the recording date to every
recording, removes repeated copies of the same session, and assigns the split.

Design
- Development data: every recording that is not part of the public CAUEEG set
  (Heukseok Natus, Heukseok Grass-Telefactor TWin, Gwangmyeong Natus).
- Evaluation data: CAUEEG (1,379 recordings with diagnostic labels). CAUEEG was recorded
  on the Heukseok TWin machine, so any development recording that is the same
  recording as a CAUEEG file, and every other recording of that patient, is removed
  from development (see match_caueeg.py).

Rules
- Recordings of one patient made on different days are all kept as separate recordings.
- Recordings of one patient on the same day count as one session: one is kept
  (a readable one, raw before EDF export, then the largest).
- All recordings of one patient go to the same partition (train/val/test), so no
  patient contributes to both fitting and evaluation. The split is stratified by source.

Outputs (in --out)
  recordings.csv            de-identified manifest: hashed patient key, no paths, no dates
  manifest_summary.md       counts
  private/paths.csv         rec_id -> file path and recording date-time (identifiers!)
  private/salt.txt          salt of the patient hash
  private/scan_cache.jsonl  header scan cache (identifiers!)

Usage:
    python build_manifest.py --heukseok /data/hospital_a --gwangmyeong /data/hospital_b
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import secrets
import struct
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from census_sources import census_edf, census_erd
from natus_erd import HEADER_BYTES
from recording_io import STANDARD_19, split_label
from twin_ref import TwinFormatError, parse_twin_header, twin_files

KST = timezone(timedelta(hours=9))
SPLIT_SEED = 20261120
SPLIT_FRACTIONS = (("train", 0.6), ("val", 0.2), ("test", 0.2))
EVALUATION_SOURCE = "caueeg"
DEVICE = {
    "heukseok_natus": "Natus NeuroWorks (raw)",
    "heukseok_twin_raw": "Grass-Telefactor TWin (raw)",
    "heukseok_twin_edf": "Grass-Telefactor TWin (EDF export)",
    "heukseok_edfplus": "EDF+ export",
    "gwangmyeong_natus": "Natus NeuroWorks (raw)",
    "caueeg": "Grass-Telefactor TWin (EDF export, public CAUEEG)",
}
SITE = {"gwangmyeong_natus": "Gwangmyeong"}
FORMAT_RANK = {"erd": 0, "ref": 0, "edf": 1}


def _digits(text: str) -> str:
    return str(int(text)) if text.isdigit() else ""


def natus_patient_number(folder_name: str) -> str:
    """Registration number from 'NNNNNNNN~ name_GUID' or 'YYYY-MM-DD ~ NNNNNNNN name'."""
    match = re.match(r"\s*(\d{5,10})\s*~", folder_name) or re.match(r"\d{4}-\d{2}-\d{2}\s*~\s*(\d{5,10})", folder_name)
    return _digits(match.group(1)) if match else ""


def scan_natus_folder(folder: Path, source: str) -> dict[str, object] | None:
    erds = sorted(p for p in folder.iterdir() if p.is_file() and re.search(r"_\d{3}\.erd$", p.name, re.I))
    first = [p for p in erds if p.name.lower().endswith("_001.erd")]
    if not first:
        return None
    path = first[0]
    with path.open("rb") as handle:
        head = handle.read(HEADER_BYTES + 4096)
    row: dict[str, object] = {"source": source, "format": "erd", "path": str(path), "bytes": path.stat().st_size, "n_segments": len(erds)}
    row.update(census_erd(path))
    stamp = struct.unpack_from("<i", head, 20)[0] if len(head) >= 24 else 0
    if 946684800 < stamp < 1900000000:  # 2000..2030
        row["datetime"] = datetime.fromtimestamp(stamp, KST).strftime("%Y-%m-%d %H:%M")
    row["fingerprint"] = hashlib.sha1(head[:16] + head[HEADER_BYTES:]).hexdigest()
    number = natus_patient_number(folder.name) or natus_patient_number(folder.parent.name)
    row["patient_number"] = number
    row["patient_source"] = "folder name" if number else ""
    return row


def twin_folder_fields(name: str) -> tuple[str, str]:
    """(registration number, 'YYYY-MM-DD HH:MM') from 'name_NNNNNNNN_ddmmyy_hhmm.000'."""
    match = re.search(r"_(\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})\.\d{3}$", name)
    if not match:
        return "", ""
    numbers = re.findall(r"(?<!\d)(\d{7,9})(?!\d)", name[:match.start()])
    day, month, year, hour, minute = match.groups()
    stamp = f"20{year}-{month}-{day} {hour}:{minute}"
    try:
        datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    except ValueError:
        stamp = ""
    return (_digits(numbers[0]) if numbers else ""), stamp


def scan_twin_folder(folder: Path) -> dict[str, object] | None:
    files = twin_files(folder)
    if not files:
        return None
    sizes = [p.stat().st_size for p in files]
    row: dict[str, object] = {"source": "heukseok_twin_raw", "format": "ref", "path": str(folder), "bytes": sum(sizes), "n_segments": len(files)}
    number, stamp = twin_folder_fields(folder.name)
    row["patient_number"] = number
    row["patient_source"] = "folder name" if number else ""
    if stamp:
        row["datetime"] = stamp
    try:
        with files[0].open("rb") as handle:
            head = handle.read(32768)
        header = parse_twin_header(head)
    except (TwinFormatError, OSError) as error:
        row["readable"] = f"no: {error}"[:80]
        return row
    present = {split_label(label)[0] for label in header.names}
    missing = [name for name in STANDARD_19 if name not in present]
    samples = sum(max(0, size - header.header_bytes) // header.record_bytes for size in sizes)
    row.update({"sample_rate": header.sample_rate, "n_channels": header.n_channels, "reference": "amplifier",
                "minutes": round(samples / header.sample_rate / 60, 1),
                "readable": "yes" if not missing else "no: standard channels not in montage",
                "fingerprint": hashlib.sha1(head[header.header_bytes:header.header_bytes + 8192]).hexdigest()})
    birth = re.search(rb"\d{2}/\d{2}/(\d{4})", head[4250:4290])
    if birth and stamp and 1900 <= int(birth.group(1)) <= int(stamp[:4]):
        row["age"] = int(stamp[:4]) - int(birth.group(1))
    return row


def scan_edf(path: Path, source: str) -> dict[str, object]:
    row: dict[str, object] = {"source": source, "format": "edf", "path": str(path), "bytes": path.stat().st_size, "n_segments": 1}
    row.update(census_edf(path))
    try:
        with path.open("rb") as handle:
            fixed = handle.read(256)
            header_bytes = int(fixed[184:192].decode("latin1").strip() or 0)
            handle.seek(header_bytes)
            row["fingerprint"] = hashlib.sha1(handle.read(8192)).hexdigest()
    except (OSError, ValueError):
        return row
    writer = fixed[88:168].decode("latin1").strip()
    row["edf_writer"] = "EDF+" if writer.startswith("Startdate") else writer[:12]
    try:
        day, month, year = (int(v) for v in fixed[168:176].decode("latin1").split("."))
        hour, minute, _ = (int(v) for v in fixed[176:184].decode("latin1").split("."))
        year += 2000 if year < 85 else 1900
        if source != EVALUATION_SOURCE and 2005 <= year <= 2030:
            row["datetime"] = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}"
    except ValueError:
        pass
    match = re.match(r"(\d{8})(?!\d)", path.name) if source != EVALUATION_SOURCE else None
    row["patient_number"] = _digits(match.group(1)) if match else ""
    row["patient_source"] = "file name" if match else ""
    return row


def scan_all(heukseok: Path, gwangmyeong: Path, cache_path: Path) -> list[dict[str, object]]:
    cache: dict[str, dict[str, object] | None] = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                cache[item["key"]] = item["row"]
    rows: list[dict[str, object]] = []
    with cache_path.open("a", encoding="utf-8") as out:
        def add(key: str, make) -> None:
            if key not in cache:
                for attempt in range(6):   # the archive is on an external drive that can drop out briefly
                    try:
                        cache[key] = make()
                        break
                    except OSError:
                        if attempt == 5:
                            raise
                        time.sleep(10)
                out.write(json.dumps({"key": key, "row": cache[key]}, ensure_ascii=False) + "\n")
                if len(cache) % 1000 == 0:
                    print("scanned", len(cache), flush=True)
            if cache[key] is not None:
                rows.append(dict(cache[key]))

        for entry in sorted(os.scandir(heukseok), key=lambda e: e.name):
            name = entry.name.lower()
            if entry.is_file() and name.endswith(".edf"):
                add(entry.path, lambda: scan_edf(Path(entry.path), "heukseok_twin_edf"))
            elif entry.is_dir() and name.startswith("caueeg"):
                for item in sorted(os.scandir(Path(entry.path) / "signal"), key=lambda e: e.name):
                    if item.name.lower().endswith(".edf"):
                        add(item.path, lambda: scan_edf(Path(item.path), EVALUATION_SOURCE))
            elif entry.is_dir() and re.search(r"\.\d{3}$", name):
                add(entry.path, lambda: scan_twin_folder(Path(entry.path)))
            elif entry.is_dir():
                add(entry.path, lambda: scan_natus_folder(Path(entry.path), "heukseok_natus"))
        for entry in sorted(os.scandir(gwangmyeong), key=lambda e: e.name):
            if not entry.is_dir():
                continue

            def make_gwangmyeong(folder: Path = Path(entry.path)):
                row = scan_natus_folder(folder, "gwangmyeong_natus")
                if row is None:
                    for inner in folder.iterdir():
                        if inner.is_dir():
                            row = scan_natus_folder(inner, "gwangmyeong_natus")
                            if row is not None:
                                break
                return row

            add(entry.path, make_gwangmyeong)
    for row in rows:
        if row["source"] in ("heukseok_twin", "heukseok_twin_edf"):
            row["source"] = "heukseok_edfplus" if row.get("edf_writer") == "EDF+" else "heukseok_twin_edf"
    return rows


def twin_time_index(rows: list[dict[str, object]]) -> dict[str, list[tuple[int, str]]]:
    """Recording day -> [(start minute, registration number)] of the TWin raw folders."""
    index: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in rows:
        if row["source"] == "heukseok_twin_raw" and row.get("patient_number") and row.get("datetime"):
            day, clock = str(row["datetime"]).split(" ")
            index[day].append((int(clock[:2]) * 60 + int(clock[3:]), str(row["patient_number"])))
    return index


def recover_twin_patient(row: dict[str, object], index: dict[str, list[tuple[int, str]]]) -> str:
    """The machine records one patient at a time, so day + start minute identifies the patient."""
    stamp = str(row.get("datetime", ""))
    if not stamp:
        return ""
    day, clock = stamp.split(" ")
    minute = int(clock[:2]) * 60 + int(clock[3:])
    near = {number for start, number in index.get(day, []) if abs(start - minute) <= 1}
    return near.pop() if len(near) == 1 else ""


def build(rows: list[dict[str, object]], salt: str, caueeg_matched_paths: set[str] | None = None) -> dict[str, object]:
    """Fill rec_id, patient, usable, exclude_reason, visits and split in place."""
    stats: dict[str, object] = {}
    index = twin_time_index(rows)

    # Patient numbers for TWin EDF exports whose name carries none; the same lookup on
    # files that do carry one measures how reliable it is.
    check = Counter()
    for row in rows:
        if row["source"] != "heukseok_twin_edf":
            continue
        recovered = recover_twin_patient(row, index)
        if row["patient_number"]:
            if recovered:
                check["agree" if recovered == row["patient_number"] else "disagree"] += 1
        elif recovered:
            row["patient_number"] = recovered
            row["patient_source"] = "raw folder time"
            check["recovered"] += 1
        else:
            check["not recovered"] += 1
    stats["twin_id_recovery"] = dict(check)

    for row in rows:
        row["rec_id"] = "rec_" + hashlib.sha1((salt + str(row["path"])).encode()).hexdigest()[:12]
        known = bool(row["patient_number"]) and row["source"] != EVALUATION_SOURCE
        if known:
            row["patient"] = "pt_" + hashlib.sha256((salt + str(row["patient_number"])).encode()).hexdigest()[:12]
        else:
            row["patient"] = "un_" + str(row["rec_id"])[4:]
        row["patient_known"] = "yes" if known else "no"
        row["usable"] = row.get("readable") == "yes"
        row["exclude_reason"] = "" if row["usable"] else str(row.get("readable", "no: unreadable"))

    def preference(row: dict[str, object]) -> tuple:
        return (row["source"] != EVALUATION_SOURCE, not row["usable"], FORMAT_RANK[str(row["format"])], -int(row["bytes"]), str(row["rec_id"]))

    held_out_patients: set[str] = set()

    def hold_out(row: dict[str, object], reason: str) -> None:
        row["usable"] = False
        row["exclude_reason"] = reason
        if row["patient_known"] == "yes":
            held_out_patients.add(str(row["patient"]))

    # 1) identical copies of one file; a copy of a CAUEEG file is held out of development
    by_print: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row.get("fingerprint"):
            by_print[str(row["fingerprint"])].append(row)
    for group in by_print.values():
        ordered = sorted(group, key=preference)
        for row in ordered[1:]:
            if ordered[0]["source"] == EVALUATION_SOURCE and row["source"] != EVALUATION_SOURCE:
                hold_out(row, "held out: same recording as a CAUEEG file")
            else:
                row["usable"] = False
                row["exclude_reason"] = "duplicate: identical copy"
    # 2) recordings matched to a CAUEEG file by signal content
    for row in rows:
        if caueeg_matched_paths and str(row["path"]) in caueeg_matched_paths and row["source"] != EVALUATION_SOURCE:
            hold_out(row, "held out: same recording as a CAUEEG file")
    # 3) every other recording of those patients
    for row in rows:
        if row["usable"] and row["source"] != EVALUATION_SOURCE and str(row["patient"]) in held_out_patients:
            row["usable"] = False
            row["exclude_reason"] = "held out: patient is in the CAUEEG evaluation set"
    # 4) one session per patient per day
    by_day: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["patient_known"] == "yes" and row.get("datetime") and row["usable"]:
            by_day[(str(row["patient"]), str(row["datetime"])[:10])].append(row)
    for group in by_day.values():
        for row in sorted(group, key=preference)[1:]:
            row["usable"] = False
            row["exclude_reason"] = "duplicate: same patient, same day"
    stats["held_out_patients"] = len(held_out_patients)

    # visits
    by_patient: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["usable"]:
            by_patient[str(row["patient"])].append(row)
    for group in by_patient.values():
        group.sort(key=lambda r: (str(r.get("datetime", "")), str(r["rec_id"])))
        first = next((str(r["datetime"])[:10] for r in group if r.get("datetime")), "")
        for order, row in enumerate(group, 1):
            row["visit_index"] = order
            row["n_visits"] = len(group)
            if first and row.get("datetime"):
                row["days_since_first"] = (datetime.strptime(str(row["datetime"])[:10], "%Y-%m-%d") - datetime.strptime(first, "%Y-%m-%d")).days

    # split: by patient over all development sources, stratified by the source of the first visit
    strata: dict[str, list[str]] = defaultdict(list)
    for patient, group in by_patient.items():
        if group[0]["source"] != EVALUATION_SOURCE:
            strata[str(group[0]["source"])].append(patient)
    assignment: dict[str, str] = {}
    for source in sorted(strata):
        patients = sorted(strata[source])
        random.Random(f"{SPLIT_SEED}-{source}").shuffle(patients)
        start = 0
        for position, (label, fraction) in enumerate(SPLIT_FRACTIONS):
            stop = len(patients) if position == len(SPLIT_FRACTIONS) - 1 else start + round(fraction * len(patients))
            for patient in patients[start:stop]:
                assignment[patient] = label
            start = stop
    for row in rows:
        row["split"] = ""
        if row["usable"]:
            row["split"] = "evaluation" if row["source"] == EVALUATION_SOURCE else assignment[str(row["patient"])]
    return stats


PUBLIC_FIELDS = ["rec_id", "source", "site", "device", "format", "edf_writer", "sample_rate", "headbox", "reference", "minutes", "megabytes",
                 "n_segments", "patient", "patient_known", "patient_source", "year", "age", "visit_index", "n_visits", "days_since_first",
                 "usable", "exclude_reason", "split"]


def write_outputs(rows: list[dict[str, object]], stats: dict[str, object], out: Path) -> None:
    for row in rows:
        row["device"] = DEVICE[str(row["source"])]
        row["site"] = SITE.get(str(row["source"]), "Heukseok")
        row["megabytes"] = round(int(row["bytes"]) / 1e6, 1)
        row["year"] = str(row.get("datetime", ""))[:4]
        row["usable"] = "yes" if row["usable"] else "no"
    with (out / "recordings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PUBLIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "private" / "paths.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rec_id", "path", "datetime"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    sources = [s for s in DEVICE if any(r["source"] == s for r in rows)]
    lines = ["# Recording manifest", "",
             "Hashed patient keys; no paths or dates. `private/` holds the path map and must not be shared.", "",
             "## Sources", "",
             "| source | device | found | usable | patients | patients with 2+ visits | recordings from those | years |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for source in sources:
        subset = [r for r in rows if r["source"] == source]
        usable = [r for r in subset if r["usable"] == "yes"]
        visits = Counter(str(r["patient"]) for r in usable)
        repeat = {p for p, n in visits.items() if n > 1}
        years = sorted(str(r["year"]) for r in usable if r["year"])
        lines.append(f"| {source} | {DEVICE[source]} | {len(subset)} | {len(usable)} | {len(visits)} | {len(repeat)} | "
                     f"{sum(visits[p] for p in repeat)} | {years[0] + '-' + years[-1] if years else 'n/a'} |")
    development = [r for r in rows if r["usable"] == "yes" and r["source"] != EVALUATION_SOURCE]
    lines += ["", f"Development set: {len(development)} recordings from {len({r['patient'] for r in development})} patients "
              f"({sum(r['patient_known'] == 'no' for r in development)} recordings without a patient number are treated as separate patients)."]
    lines += ["", "## Not usable, by reason", ""]
    for source in sources:
        reasons = Counter(str(r["exclude_reason"]) for r in rows if r["source"] == source and r["usable"] == "no")
        if reasons:
            lines.append(f"- {source}: " + "; ".join(f"{reason} = {count}" for reason, count in reasons.most_common()))
    lines.append(f"- patients held out because they are in CAUEEG: {stats['held_out_patients']}")
    lines += ["", "## Sampling rate and reference of usable recordings", ""]
    for source in sources:
        usable = [r for r in rows if r["source"] == source and r["usable"] == "yes"]
        rates = Counter(str(r.get("sample_rate", "")) for r in usable)
        refs = Counter(str(r.get("reference", "")) for r in usable)
        lines.append(f"- {source}: rate " + ", ".join(f"{k}={v}" for k, v in rates.most_common(5)) + "; reference " + ", ".join(f"{k}={v}" for k, v in refs.most_common(6)))
    lines += ["", "## Patient key", ""]
    for source in sources:
        usable = [r for r in rows if r["source"] == source and r["usable"] == "yes"]
        known = Counter(str(r.get("patient_source") or "none") for r in usable)
        lines.append(f"- {source}: " + ", ".join(f"{k}={v}" for k, v in known.most_common()))
    lines.append(f"- TWin EDF lookup of the patient number by recording day and start minute: {stats['twin_id_recovery']}")
    lines += ["", f"## Split by patient, stratified by source, seed {SPLIT_SEED} (recordings / patients)", "",
              "| source | train | val | test |", "|---|---:|---:|---:|"]
    for source in sources + ["all development"]:
        if source == EVALUATION_SOURCE:
            continue
        cells = []
        for label, _ in SPLIT_FRACTIONS:
            subset = [r for r in development if r["split"] == label and (source == "all development" or r["source"] == source)]
            cells.append(f"{len(subset)} / {len({r['patient'] for r in subset})}")
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    crossing = defaultdict(set)
    for row in development:
        crossing[row["patient"]].add(row["split"])
    lines.append("")
    lines.append(f"Patients appearing in more than one partition: {sum(len(v) > 1 for v in crossing.values())}")
    visits = Counter(int(r["n_visits"]) for r in development if r.get("visit_index") == 1 and r["patient_known"] == "yes")
    lines += ["", "## Visits per patient (development set, known patients)", "",
              ", ".join(f"{n}: {count}" for n, count in sorted(visits.items()))]
    (out / "manifest_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heukseok", type=Path, required=True)
    parser.add_argument("--gwangmyeong", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "manifest")
    args = parser.parse_args()

    private = args.out / "private"
    private.mkdir(parents=True, exist_ok=True)
    salt_path = private / "salt.txt"
    if not salt_path.exists():
        salt_path.write_text(secrets.token_hex(16), encoding="utf-8")
    salt = salt_path.read_text(encoding="utf-8").strip()

    rows = scan_all(args.heukseok, args.gwangmyeong, private / "scan_cache.jsonl")
    matched: set[str] = set()
    match_file = private / "caueeg_matches.csv"
    if match_file.exists():
        with match_file.open(newline="", encoding="utf-8") as handle:
            matched = {row["matched_path"] for row in csv.DictReader(handle) if row.get("matched_path")}
    stats = build(rows, salt, matched)
    write_outputs(rows, stats, args.out)


if __name__ == "__main__":
    main()
