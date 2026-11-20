"""Census of every recording in a manifest: can it be read, and in what reference?

Reads headers only (no signal decoding). For raw Natus recordings it reports file
schema, headbox, sampling rate and whether the 19 standard channels are present and
recorded; for EDF files it reports the label/reference pattern.

Outputs (in --out): source_census.csv (case_id only, no paths) and source_census.md.

Usage:
    python census_sources.py --manifest manifest_cases.csv --drive /data
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from natus_erd import ErdFormatError, NO_FREQ_FACTOR, read_ent_channel_names, read_erd_header
from recording_io import STANDARD_19, _is_scalp_name, split_label


def census_erd(path: Path) -> dict[str, object]:
    row: dict[str, object] = {}
    try:
        header = read_erd_header(path)
    except (ErdFormatError, OSError) as error:
        row["readable"] = f"no: {error}"[:80]
        return row
    row.update({
        "schema": header.file_schema,
        "sample_rate": header.sample_rate,
        "n_channels": header.n_channels,
        "headbox": header.headbox_type,
        "discard_bits": header.discard_bits,
        "n_recorded": len(header.recorded_channels),
        "reduced_rate_channels": any(value != NO_FREQ_FACTOR for value in header.freq_factor),
        "data_megabytes": round(path.stat().st_size / 1e6, 1),
    })
    stem = path.name[:-8] if path.name.lower().endswith("_001.erd") else path.stem
    ent_path = path.with_name(stem + ".ent")
    if not ent_path.exists():
        row["readable"] = "no: .ent missing"
        return row
    names = read_ent_channel_names(ent_path)
    position: dict[str, int] = {}
    for index, label in enumerate(names):
        name, _ = split_label(label)
        if name in STANDARD_19 and name not in position:
            position[name] = index
    recorded = set(header.recorded_channels)
    missing = [name for name in STANDARD_19 if name not in position]
    shorted = [name for name in STANDARD_19 if name in position and position[name] not in recorded]
    if row["reduced_rate_channels"]:
        row["readable"] = "no: reduced-rate channels"
    elif missing:
        row["readable"] = "no: standard channels not in montage"
    elif shorted:
        row["readable"] = "no: standard channels not recorded"
    else:
        row["readable"] = "yes"
    row["reference"] = "headbox"
    return row


def census_edf(path: Path) -> dict[str, object]:
    row: dict[str, object] = {}
    try:
        with path.open("rb") as handle:
            fixed = handle.read(256)
            n_signals = int(fixed[252:256].decode("latin1").strip() or 0)
            record_seconds = float(fixed[244:252].decode("latin1").strip() or 1)
            n_records = int(fixed[236:244].decode("latin1").strip() or -1)
            block = handle.read(n_signals * 256)
    except (OSError, ValueError) as error:
        row["readable"] = f"no: {error}"[:80]
        return row
    labels = [block[i * 16:(i + 1) * 16].decode("latin1").strip() for i in range(n_signals)]
    samples_offset = n_signals * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
    samples = [int(block[samples_offset + i * 8:samples_offset + (i + 1) * 8].decode("latin1").strip() or 0) for i in range(n_signals)]
    position: dict[str, int] = {}
    suffixes: dict[str, str] = {}
    for index, label in enumerate(labels):
        name, suffix = split_label(label)
        if name in STANDARD_19 and name not in position:
            position[name] = index
            suffixes[name] = suffix.upper()
    distinct = set(suffixes.values())
    missing = [name for name in STANDARD_19 if name not in position]
    row.update({
        "n_channels": n_signals,
        "sample_rate": samples[next(iter(position.values()))] / record_seconds if position and record_seconds else "",
        "minutes": round(n_records * record_seconds / 60, 1) if n_records > 0 else "",
    })
    if len(distinct) > 1:
        row["readable"] = "no: channels on different references"
        row["reference"] = "mixed"
        return row
    reference = next(iter(distinct), "")
    if reference and _is_scalp_name(reference):
        missing = [name for name in missing if name != split_label(reference)[0]]
    row["reference"] = reference or "unlabelled"
    row["readable"] = "yes" if not missing else "no: standard channels missing"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--drive", default="", help="replace the drive letter stored in the manifest, e.g. J:")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "census")
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    rows: list[dict[str, object]] = []
    for index, item in enumerate(manifest, 1):
        path_text = item["path"]
        if args.drive:
            path_text = args.drive + path_text[2:]
        path = Path(path_text)
        row: dict[str, object] = {"case_id": item["case_id"], "source_format": item["source_format"]}
        if not path.exists():
            row["readable"] = "no: file not found"
        elif item["source_format"] == "erd":
            row.update(census_erd(path))
        else:
            row.update(census_edf(path))
        rows.append(row)
        if index % 1000 == 0:
            print(index, "of", len(manifest), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (args.out / "source_census.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Source census", "", f"- Recordings in manifest: {len(rows)}"]
    for fmt in ("erd", "edf"):
        subset = [row for row in rows if row["source_format"] == fmt]
        lines += ["", f"## {fmt} ({len(subset)})", ""]
        for title, key in (("Readable", "readable"), ("Reference", "reference"), ("Sampling rate", "sample_rate"), ("Headbox", "headbox"), ("File schema", "schema")):
            counts = Counter(str(row.get(key, "")) for row in subset if key in row)
            if counts:
                lines.append(f"- {title}: " + ", ".join(f"{value}={count}" for value, count in counts.most_common(12)))
    (args.out / "source_census.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
