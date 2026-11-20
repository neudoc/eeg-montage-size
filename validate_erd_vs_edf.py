"""Validate the .erd reader against EDF exports of the same recordings.

For each recording that exists both as a Natus raw folder and as an EDF file, the
script decodes both, aligns them in time, and compares 18 bipolar derivations
(reference-free, so the comparison holds whatever reference the EDF was exported in).

Outputs (in --out): erd_vs_edf_pairs.csv and erd_vs_edf_summary.md.
Recordings are identified by a hash; no patient identifiers are written.

Usage:
    python validate_erd_vs_edf.py --root /data/hospital_a --n 40 --out validation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from natus_erd import decode_erd, read_ent_channel_names  # noqa: E402
from recording_io import UnsupportedRecording, load_edf_standard19, load_erd_standard19  # noqa: E402

ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
STANDARD_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
CANON = {name.upper(): name for name in STANDARD_19}
DERIVATIONS = [
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
    ("Fz", "Cz"), ("Cz", "Pz"),
]
CHUNK_SECONDS = 60.0


def normalize_label(label: str) -> tuple[str, str]:
    """Return (10-20 name, reference suffix) for labels such as 'EEG Fp1-AVG'."""
    value = label.strip()
    if value.upper().startswith("EEG "):
        value = value[4:].strip()
    name, _, suffix = value.partition("-")
    name = name.strip()
    name = ALIASES.get(name.upper(), name)
    return CANON.get(name.upper(), name), suffix.strip()


def index_by_standard_name(labels: list[str]) -> tuple[dict[str, int], set[str]]:
    mapping: dict[str, int] = {}
    suffixes: set[str] = set()
    for idx, label in enumerate(labels):
        name, suffix = normalize_label(label)
        if name in STANDARD_19 and name not in mapping:
            mapping[name] = idx
            suffixes.add(suffix)
    return mapping, suffixes


def read_edf(path: Path) -> tuple[np.ndarray, list[str], float]:
    import mne

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    return raw.get_data() * 1e6, list(raw.ch_names), float(raw.info["sfreq"])


def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    sos = signal.butter(4, [1.0, 40.0], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def derivations(data: np.ndarray, mapping: dict[str, int]) -> np.ndarray:
    return np.stack([data[mapping[a]] - data[mapping[b]] for a, b in DERIVATIONS])


def best_lag(template: np.ndarray, target: np.ndarray) -> tuple[int, float]:
    """Lag (samples into target) maximising the mean normalised correlation across rows."""
    length = template.shape[1]
    n_lags = target.shape[1] - length + 1
    if n_lags <= 0:
        return 0, float("nan")
    score = np.zeros(n_lags)
    for row in range(template.shape[0]):
        t = template[row] - template[row].mean()
        t_norm = np.linalg.norm(t)
        x = target[row]
        num = signal.correlate(x, t, mode="valid", method="fft")
        csum = np.concatenate([[0.0], np.cumsum(x)])
        csum2 = np.concatenate([[0.0], np.cumsum(x * x)])
        win_sum = csum[length:] - csum[:-length]
        win_sum2 = csum2[length:] - csum2[:-length]
        x_norm = np.sqrt(np.maximum(win_sum2 - win_sum**2 / length, 1e-12))
        score += num / (x_norm * max(t_norm, 1e-12))
    score /= template.shape[0]
    lag = int(np.argmax(np.abs(score)))  # sign-agnostic, so a polarity error shows up as r = -1
    return lag, float(score[lag])


def compare_pair(folder: Path, edf_path: Path) -> dict[str, object]:
    row: dict[str, object] = {"pair_id": hashlib.sha1(folder.name.encode("utf-8")).hexdigest()[:12], "status": "ok"}
    erd_files = sorted(folder.glob("*_001.erd"))
    ent_files = sorted(folder.glob("*.ent"))
    if not erd_files or not ent_files:
        row["status"] = "missing_erd_or_ent"
        return row
    started = time.time()
    erd = decode_erd(erd_files[0])
    row.update({
        "erd_fs": erd.header.sample_rate,
        "erd_n_channels": erd.header.n_channels,
        "erd_headbox": erd.header.headbox_type,
        "erd_minutes": round(erd.counts.shape[1] / erd.header.sample_rate / 60, 2),
        "erd_parsed_to_eof": erd.complete,
        "erd_decode_seconds": round(time.time() - started, 1),
    })
    names = read_ent_channel_names(ent_files[0])
    erd_labels = [names[ch] if ch < len(names) else "" for ch in erd.channel_index]
    erd_map, _ = index_by_standard_name(erd_labels)
    edf_data, edf_labels, edf_fs = read_edf(edf_path)
    edf_map, edf_suffixes = index_by_standard_name(edf_labels)
    row.update({
        "edf_fs": edf_fs,
        "edf_minutes": round(edf_data.shape[1] / edf_fs / 60, 2),
        "edf_reference_suffix": "|".join(sorted(edf_suffixes)),
        "erd_std19_found": len(erd_map),
        "edf_std19_found": len(edf_map),
    })
    if len(erd_map) < 19 or len(edf_map) < 19:
        row["status"] = "std19_incomplete"
        return row

    fs = erd.header.sample_rate
    erd_uv = erd.microvolts()
    if abs(edf_fs - fs) > 1e-6:
        ratio = Fraction(fs / edf_fs).limit_denominator(1000)
        edf_data = signal.resample_poly(edf_data, ratio.numerator, ratio.denominator, axis=-1)
    erd_der = bandpass(derivations(erd_uv, erd_map), fs)
    edf_der = bandpass(derivations(edf_data, edf_map), fs)

    chunk = int(CHUNK_SECONDS * fs)
    if edf_der.shape[1] < chunk or erd_der.shape[1] < chunk:
        row["status"] = "too_short"
        return row
    search_rows = [0, 6, 13]
    chunk_r: list[float] = []
    chunk_slope: list[float] = []
    offsets: list[int] = []
    per_derivation: list[np.ndarray] = []
    for fraction in (0.15, 0.5, 0.8):
        start = int(fraction * (edf_der.shape[1] - chunk))
        template = edf_der[:, start:start + chunk]
        lag, _ = best_lag(template[search_rows], erd_der[search_rows])
        matched = erd_der[:, lag:lag + chunk]
        r = np.array([np.corrcoef(template[i], matched[i])[0, 1] for i in range(len(DERIVATIONS))])
        slope = np.array([
            float(np.dot(matched[i], template[i]) / max(np.dot(matched[i], matched[i]), 1e-12))
            for i in range(len(DERIVATIONS))
        ])
        chunk_r.append(float(np.median(r)))
        chunk_slope.append(float(np.median(slope)))
        offsets.append(lag - start)
        per_derivation.append(r)
    all_r = np.concatenate(per_derivation)

    # How is the EDF referenced? Regress one EDF channel on the 19 raw channels.
    lag0 = offsets[1] + int(0.5 * (edf_der.shape[1] - chunk))
    start0 = int(0.5 * (edf_der.shape[1] - chunk))
    if 0 <= lag0 and lag0 + chunk <= erd_uv.shape[1]:
        raw19 = bandpass(erd_uv[[erd_map[name] for name in STANDARD_19]], fs)[:, lag0:lag0 + chunk].T
        target = bandpass(edf_data[edf_map["C3"]], fs)[start0:start0 + chunk]
        weights = np.linalg.lstsq(raw19, target, rcond=None)[0]
        residual = target - raw19 @ weights
        self_idx = STANDARD_19.index("C3")
        row.update({
            "edf_c3_fit_r2": round(float(1 - residual.var() / max(target.var(), 1e-12)), 4),
            "edf_c3_self_weight": round(float(weights[self_idx]), 3),
            "edf_c3_mean_other_weight": round(float(np.delete(weights, self_idx).mean()), 3),
        })
    # End to end: the loaders used by the analysis pipeline (19 channels, average-of-19
    # reference) must give the same signal from either source.
    try:
        a = load_erd_standard19(erd_files[0])
        b = load_edf_standard19(edf_path)
        b_data = b.data_uv
        if abs(b.sample_rate - a.sample_rate) > 1e-6:
            ratio = Fraction(a.sample_rate / b.sample_rate).limit_denominator(1000)
            b_data = signal.resample_poly(b_data, ratio.numerator, ratio.denominator, axis=-1)
        if 0 <= lag0 and lag0 + chunk <= a.data_uv.shape[1]:
            xa = bandpass(a.data_uv, fs)[:, lag0:lag0 + chunk]
            xb = bandpass(b_data, fs)[:, start0:start0 + chunk]
            channel_r = np.array([np.corrcoef(xa[i], xb[i])[0, 1] for i in range(19)])
            rms_error = np.sqrt(np.mean((xa - xb) ** 2, axis=1))
            row.update({
                "loader_channel_r_median": round(float(np.median(channel_r)), 4),
                "loader_channel_r_min": round(float(channel_r.min()), 4),
                "loader_rms_error_uv_median": round(float(np.median(rms_error)), 3),
                "loader_rms_signal_uv_median": round(float(np.median(np.sqrt(np.mean(xb ** 2, axis=1)))), 3),
            })
    except UnsupportedRecording as error:
        row["loader_status"] = str(error)[:120]

    row.update({
        "median_r": round(float(np.median(chunk_r)), 4),
        "min_derivation_r": round(float(np.min(all_r)), 4),
        "median_scale_edf_over_erd": round(float(np.median(chunk_slope)), 4),
        "offset_seconds": "|".join(f"{offset / fs:.2f}" for offset in offsets),
        "worst_derivation": "-".join(DERIVATIONS[int(np.argmin(np.vstack(per_derivation).min(axis=0)))]),
    })
    return row


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    folders: dict[str, str] = {}
    edfs: dict[str, str] = {}
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                folders[entry.name.lower()] = entry.name
            elif entry.name.lower().endswith(".edf"):
                edfs[entry.name[:-4].lower()] = entry.name
    return sorted((root / folders[key], root / edfs[key]) for key in edfs if key in folders)


def write_summary(rows: list[dict[str, object]], path: Path) -> None:
    ok = [row for row in rows if row["status"] == "ok" and "median_r" in row]
    lines = ["# .erd reader validation against EDF exports", ""]
    lines.append(f"- Pairs attempted: {len(rows)}")
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[str(row["status"])] = statuses.get(str(row["status"]), 0) + 1
    lines.append("- Status counts: " + ", ".join(f"{key}={value}" for key, value in sorted(statuses.items())))
    if ok:
        med = np.array([float(row["median_r"]) for row in ok])
        low = np.array([float(row["min_derivation_r"]) for row in ok])
        scale = np.array([float(row["median_scale_edf_over_erd"]) for row in ok])
        lines += [
            f"- Compared pairs: {len(ok)}",
            f"- Median correlation per pair (18 bipolar derivations, 1-40 Hz): median {np.median(med):.4f}, min {med.min():.4f}",
            f"- Pairs with median r >= 0.99: {(med >= 0.99).sum()} | >= 0.95: {(med >= 0.95).sum()} | < 0.90: {(med < 0.90).sum()} | negative (polarity): {(med < 0).sum()}",
            f"- Lowest single-derivation r per pair: median {np.median(low):.4f}, min {low.min():.4f}",
            f"- Amplitude scale EDF/ERD: median {np.median(scale):.4f}, range {scale.min():.4f}-{scale.max():.4f}",
            f"- ERD streams parsed exactly to end of file: {sum(1 for row in ok if row['erd_parsed_to_eof'])}/{len(ok)}",
        ]
        loaded = [row for row in ok if "loader_channel_r_min" in row]
        if loaded:
            lr = np.array([float(row["loader_channel_r_min"]) for row in loaded])
            err = np.array([float(row["loader_rms_error_uv_median"]) for row in loaded])
            sig = np.array([float(row["loader_rms_signal_uv_median"]) for row in loaded])
            lines += [
                f"- Pipeline loaders (19 channels, average-of-19 reference), pairs compared: {len(loaded)}",
                f"- Lowest per-channel r between raw-derived and EDF-derived signal: median {np.median(lr):.4f}, min {lr.min():.4f}; pairs with all 19 channels r >= 0.99: {(lr >= 0.99).sum()}",
                f"- RMS difference: median {np.median(err):.2f} uV against a median signal RMS of {np.median(sig):.2f} uV",
            ]
        headboxes = sorted({str(row.get("erd_headbox")) for row in ok})
        refs = {}
        for row in ok:
            key = "same as raw" if abs(float(row.get("edf_c3_mean_other_weight", 0))) < 0.01 else "average-referenced"
            refs[key] = refs.get(key, 0) + 1
        lines += [f"- Headbox types covered: {', '.join(headboxes)}", "- EDF export reference (inferred by regression): " + ", ".join(f"{k}={v}" for k, v in refs.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "validation")
    parser.add_argument("--n", type=int, default=40, help="number of pairs, spread evenly over all pairs found")
    args = parser.parse_args()

    pairs = find_pairs(args.root)
    step = max(1, len(pairs) // args.n)
    chosen = pairs[::step][:args.n]
    print(f"pairs found: {len(pairs)}, evaluating {len(chosen)}", flush=True)
    rows: list[dict[str, object]] = []
    for idx, (folder, edf_path) in enumerate(chosen, 1):
        try:
            row = compare_pair(folder, edf_path)
        except Exception as error:  # report every failure; never skip silently
            row = {"pair_id": hashlib.sha1(folder.name.encode("utf-8")).hexdigest()[:12], "status": f"error:{type(error).__name__}:{error}"[:160]}
        rows.append(row)
        print(idx, {k: row[k] for k in ("pair_id", "status", "median_r", "min_derivation_r", "median_scale_edf_over_erd", "offset_seconds", "erd_headbox", "edf_reference_suffix", "edf_c3_mean_other_weight", "loader_channel_r_min", "loader_rms_error_uv_median", "loader_status") if k in row}, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (args.out / "erd_vs_edf_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, args.out / "erd_vs_edf_summary.md")
    print((args.out / "erd_vs_edf_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
