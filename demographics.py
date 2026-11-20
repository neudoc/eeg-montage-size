"""Age and sex of each usable recording, read from the study files (no names or numbers).

Natus:  <study>.eeg text keys "Age" (e.g. "63 Y") and "Gender".
TWin:   birth year (offset 4258) and sex (offset 4380) of the first TMSP file header;
        age = recording year - birth year.
CAUEEG: age from annotation.json (sex is not provided).

Output: work/demographics.csv with rec_id, age (years), sex (M/F/empty).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from twin_ref import twin_files

HERE = Path(__file__).resolve().parent
UNIT_YEARS = {"Y": 1.0, "M": 1.0 / 12.0, "W": 1.0 / 52.0, "D": 1.0 / 365.0}


def natus(path: Path) -> tuple[str, str]:
    files = [p for p in path.parent.iterdir() if p.suffix.lower() == ".eeg"]
    if not files:
        return "", ""
    text = files[0].read_bytes().decode("latin1", "ignore")
    age, sex = "", ""
    match = re.search(r'\(\."Age",\s*"\s*(\d+)\s*([YMWD])?', text)
    if match:
        age = f"{int(match.group(1)) * UNIT_YEARS.get(match.group(2) or 'Y', 1.0):.1f}"
    match = re.search(r'\(\."Gender",\s*"(Male|Female)"', text)
    if match:
        sex = match.group(1)[0]
    return age, sex


def twin(folder: Path, recording_year: str) -> tuple[str, str]:
    files = twin_files(folder)
    if not files:
        return "", ""
    with files[0].open("rb") as handle:
        head = handle.read(4400)
    age, sex = "", ""
    match = re.search(rb"\d{2}/\d{2}/(\d{4})", head[4250:4290])
    if match and recording_year and 1900 <= int(match.group(1)) <= int(recording_year):
        age = str(int(recording_year) - int(match.group(1)))
    if head[4380:4381] in (b"M", b"F"):
        sex = head[4380:4381].decode()
    return age, sex


def main() -> None:
    with (HERE / "manifest" / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        usable = [row for row in csv.DictReader(handle) if row["usable"] == "yes"]
    with (HERE / "manifest" / "private" / "paths.csv").open(newline="", encoding="utf-8") as handle:
        paths = {row["rec_id"]: row["path"] for row in csv.DictReader(handle)}
    caueeg_age: dict[str, str] = {}
    out_rows = []
    for number, row in enumerate(usable, 1):
        path = Path(paths[row["rec_id"]])
        age, sex = "", ""
        try:
            if row["format"] == "erd":
                age, sex = natus(path)
            elif row["format"] == "ref":
                age, sex = twin(path, row["year"])
            elif row["source"] == "caueeg":
                if not caueeg_age:
                    annotation = json.loads((path.parent.parent / "annotation.json").read_text(encoding="utf-8"))
                    caueeg_age = {item["serial"]: str(item["age"]) for item in annotation["data"]}
                age = caueeg_age.get(path.stem, "")
        except OSError:
            pass
        out_rows.append({"rec_id": row["rec_id"], "age": age, "sex": sex})
        if number % 2000 == 0:
            print(number, flush=True)
    with (HERE / "work" / "demographics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rec_id", "age", "sex"])
        writer.writeheader()
        writer.writerows(out_rows)
    print("done", len(out_rows))


if __name__ == "__main__":
    main()
