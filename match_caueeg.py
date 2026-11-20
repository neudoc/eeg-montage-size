"""Find hospital recordings that are the same recording as a CAUEEG file.

CAUEEG was recorded on the Heukseok Grass-Telefactor TWin machine and is de-identified,
so the overlap with the hospital archive can only be found from the signal itself.
Every recording has a stored probe (C3-P3, 10-70 s after the start, 1-45 Hz). For each
CAUEEG file its 30-50 s stretch is slid along the probe of every TWin recording; the
same recording gives a normalised cross-correlation near 1 (0.98 against the raw file,
because the vendor's EDF export is filtered), different recordings give values near 0.

Writes manifest/private/caueeg_matches.csv; build_manifest.py then removes the matched
recordings and all other recordings of those patients from the development set.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
THRESHOLD = 0.85
SOS = signal.butter(4, [3.0, 20.0], btype="band", fs=200.0, output="sos")
STEP = 4            # 200 Hz -> 50 Hz
N_FFT = 4096
SEGMENT = slice(1000, 2000)   # 30-50 s of the recording, in 50-Hz samples of the probe (which starts at 10 s)


def reduce(probe: np.ndarray) -> np.ndarray:
    return signal.sosfiltfilt(SOS, probe.astype(np.float64))[::STEP].astype(np.float32)


def best_matches(queries: np.ndarray, candidates: np.ndarray, hits: list | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every query (reduced probe) the best candidate, its correlation and the runner-up correlation.

    If `hits` is given, (query, candidate, correlation) of every pair at or above THRESHOLD is appended to it:
    the archive can hold the same recording twice (raw file and vendor export, or a copied folder).
    """
    length = SEGMENT.stop - SEGMENT.start
    spectrum = np.fft.rfft(candidates, n=N_FFT, axis=1).astype(np.complex64)
    energy = np.cumsum(np.c_[np.zeros(len(candidates)), candidates.astype(np.float64) ** 2], axis=1)
    lags = candidates.shape[1] - length + 1
    window = np.sqrt(np.maximum(energy[:, length:length + lags] - energy[:, :lags], 1e-12))
    best = np.zeros(len(queries), dtype=np.int64)
    top = np.zeros(len(queries))
    second = np.zeros(len(queries))
    for number, query in enumerate(queries):
        piece = query[SEGMENT].astype(np.float64)
        norm = np.linalg.norm(piece)
        if norm == 0:
            continue
        cross = np.fft.irfft(spectrum * np.conj(np.fft.rfft(piece, n=N_FFT)), n=N_FFT, axis=1)[:, :lags]
        score = np.abs(cross / (window * norm)).max(axis=1)
        order = np.argsort(score)
        best[number], top[number], second[number] = order[-1], score[order[-1]], score[order[-2]]
        if hits is not None:
            hits.extend((number, int(c), float(score[c])) for c in np.flatnonzero(score >= THRESHOLD))
    return best, top, second


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest")
    parser.add_argument("--work", type=Path, default=HERE / "work")
    args = parser.parse_args()
    with (args.manifest / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        manifest = {row["rec_id"]: row for row in csv.DictReader(handle)}
    with (args.manifest / "private" / "paths.csv").open(newline="", encoding="utf-8") as handle:
        paths = {row["rec_id"]: row["path"] for row in csv.DictReader(handle)}
    with (args.work / "extract_log.csv").open(newline="", encoding="utf-8") as handle:
        ok = [row["rec_id"] for row in csv.DictReader(handle) if row["status"] == "ok" and row["rec_id"] in manifest]

    def probes(rec_ids: list[str]) -> np.ndarray:
        out = []
        for rec in rec_ids:
            with np.load(args.work / "npz" / f"{rec}.npz") as data:
                out.append(reduce(data["probe"]))
        return np.stack(out)

    queries = [rec for rec in ok if manifest[rec]["source"] == "caueeg"]
    candidates = [rec for rec in ok if manifest[rec]["source"] in ("heukseok_twin_raw", "heukseok_twin_edf")]
    hits: list[tuple[int, int, float]] = []
    best, top, second = best_matches(probes(queries), probes(candidates), hits)
    rows = []
    for number, rec in enumerate(queries):
        if top[number] < THRESHOLD:
            rows.append({"caueeg_rec_id": rec, "matched_rec_id": "", "matched_path": "",
                         "correlation": round(float(top[number]), 4), "runner_up": round(float(second[number]), 4)})
    for number, candidate, value in hits:
        rows.append({"caueeg_rec_id": queries[number], "matched_rec_id": candidates[candidate], "matched_path": paths[candidates[candidate]],
                     "correlation": round(value, 4), "runner_up": round(float(second[number]), 4)})
    with (args.manifest / "private" / "caueeg_matches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matched = [row for row in rows if row["matched_rec_id"]]
    unmatched_top = [row["correlation"] for row in rows if not row["matched_rec_id"]]
    lines = ["# CAUEEG recordings found in the hospital archive", "",
             f"- CAUEEG recordings compared: {len(queries)} against {len(candidates)} TWin recordings",
             f"- matched (correlation >= {THRESHOLD}): {len({row['caueeg_rec_id'] for row in matched})} CAUEEG recordings; hospital recordings matched: {len({row['matched_rec_id'] for row in matched})} (the archive holds some recordings twice)",
             f"- correlation of the matches: median {np.median([row['correlation'] for row in matched]):.3f}, minimum {min(row['correlation'] for row in matched):.3f}" if matched else "- no matches",
             f"- best correlation of the unmatched files: median {np.median(unmatched_top):.3f}, maximum {max(unmatched_top):.3f}" if unmatched_top else "- every file matched",
             f"- best correlation with a different recording (runner-up), unmatched and singly matched files: median {np.median(second[second < THRESHOLD]):.3f}, maximum {second[second < THRESHOLD].max():.3f}"]
    (args.manifest / "caueeg_match_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
