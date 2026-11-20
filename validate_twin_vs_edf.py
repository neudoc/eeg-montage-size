"""Validate the TWin raw reader against the vendor's EDF exports of the same recordings.

Pairs are found by registration number and recording day in the folder / file names.
The EDF export is filtered by the vendor software (the raw data are wide-band), so the
comparison is made in the 3-30 Hz band where both are flat.

For each pair, at three 60 s positions:
  - lag between raw and EDF from a reference-free derivation (C3-P3),
  - correlation and amplitude ratio of 18 bipolar derivations (reference-free),
  - end-to-end comparison of the two loaders after re-referencing both to the
    average of the 19 standard channels.

Pair IDs are written as hashes; no patient identifiers are written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import re
from pathlib import Path

import numpy as np
from scipy import signal

from recording_io import STANDARD_19, UnsupportedRecording, load_edf_standard19, load_twin_standard19
from twin_ref import TwinFormatError

FS = 200.0
CHAINS = [["Fp1", "F7", "T3", "T5", "O1"], ["Fp1", "F3", "C3", "P3", "O1"], ["Fz", "Cz", "Pz"],
          ["Fp2", "F4", "C4", "P4", "O2"], ["Fp2", "F8", "T4", "T6", "O2"]]
PAIRS = [(a, b) for chain in CHAINS for a, b in zip(chain, chain[1:])]
SOS = signal.butter(4, [3, 30], btype="band", fs=FS, output="sos")


def find_pairs(root: Path) -> list[tuple[Path, Path]]:
    folders: dict[tuple[str, str], Path] = {}
    edfs: list[tuple[tuple[str, str], Path]] = []
    for entry in os.scandir(root):
        if entry.is_dir() and entry.name.lower().endswith(".000"):
            match = re.search(r"_(\d{6})_(\d{4})\.000$", entry.name)
            numbers = re.findall(r"(?<!\d)(\d{8})(?!\d)", entry.name[:-16]) if match else []
            if numbers:
                folders[(numbers[0], match.group(1))] = Path(entry.path)
        elif entry.is_file():
            match = re.match(r"(\d{8})_(\d{6})\.edf$", entry.name, re.I)
            if match:
                edfs.append(((match.group(1), match.group(2)), Path(entry.path)))
    return sorted((edf, folders[key]) for key, edf in edfs if key in folders)


def compare_pair(edf_path: Path, folder: Path) -> dict[str, object]:
    row: dict[str, object] = {"pair": hashlib.sha1(folder.name.encode()).hexdigest()[:10]}
    try:
        raw = load_twin_standard19(folder)
        edf = load_edf_standard19(edf_path)
    except (TwinFormatError, UnsupportedRecording, OSError, ValueError) as error:
        row["status"] = f"skipped: {error}"[:90]
        return row
    row.update({"status": "compared", "edf_reference": edf.source_reference,
                "raw_minutes": round(raw.data_uv.shape[1] / FS / 60, 1), "edf_minutes": round(edf.data_uv.shape[1] / FS / 60, 1)})
    index = {name: i for i, name in enumerate(STANDARD_19)}
    n = min(raw.data_uv.shape[1], edf.data_uv.shape[1])
    length, pad, search = int(60 * FS), int(5 * FS), int(15 * FS)
    lags, deriv_r, deriv_ratio, chan_r, err, sig = [], [], [], [], [], []
    for fraction in (0.15, 0.5, 0.8):
        start = int(fraction * n)
        if start - pad - search < 0 or start + length + pad + search > n:
            continue
        a = signal.sosfiltfilt(SOS, raw.data_uv[:, start - pad:start + length + pad], axis=1)[:, pad:-pad]
        wide = signal.sosfiltfilt(SOS, edf.data_uv[:, start - pad - search:start + length + pad + search], axis=1)[:, pad:-pad]
        probe = a[index["C3"]] - a[index["P3"]]
        score = signal.correlate(wide[index["C3"]] - wide[index["P3"]], probe, mode="valid")
        shift = int(np.argmax(np.abs(score)))
        lags.append(shift - search)
        b = wide[:, shift:shift + length]
        for first, second in PAIRS:
            x = a[index[first]] - a[index[second]]
            y = b[index[first]] - b[index[second]]
            deriv_r.append(np.corrcoef(x, y)[0, 1])
            deriv_ratio.append(np.dot(x, y) / np.dot(x, x))
        for channel in range(19):
            chan_r.append(np.corrcoef(a[channel], b[channel])[0, 1])
            err.append(np.sqrt(np.mean((a[channel] - b[channel]) ** 2)))
            sig.append(np.sqrt(np.mean(b[channel] ** 2)))
    if not lags:
        row["status"] = "skipped: recording too short"
        return row
    # Unfiltered spectral comparison over the middle of the recording: coherence shows
    # whether the two are the same signal up to a linear filter; the transfer function
    # shows that filter (gain and delay of the vendor's export).
    span = slice(int(0.2 * n), int(0.7 * n))
    coherence, gain, delay = [], [], []
    for first, second in PAIRS:
        x = raw.data_uv[index[first], span] - raw.data_uv[index[second], span]
        y = edf.data_uv[index[first], span] - edf.data_uv[index[second], span]
        freqs, pxy = signal.csd(x, y, fs=FS, nperseg=400)
        _, pxx = signal.welch(x, fs=FS, nperseg=400)
        _, pyy = signal.welch(y, fs=FS, nperseg=400)
        band = (freqs >= 2) & (freqs <= 30)
        coherence.append(np.median(np.abs(pxy[band]) ** 2 / (pxx[band] * pyy[band])))
        transfer = pxy / pxx
        gain.append(np.median(np.abs(transfer[(freqs >= 4) & (freqs <= 20)])))
        phase = np.unwrap(np.angle(transfer[(freqs >= 5) & (freqs <= 30)]))
        delay.append(-np.polyfit(freqs[(freqs >= 5) & (freqs <= 30)], phase, 1)[0] / (2 * np.pi) * FS)
    row.update({
        "coherence_2_30hz_median": round(float(np.median(coherence)), 5),
        "coherence_2_30hz_min": round(float(np.min(coherence)), 5),
        "export_gain_4_20hz": round(float(np.median(gain)), 4),
        "export_delay_samples": round(float(np.median(delay)), 3),
    })
    row.update({
        "lag_samples": ";".join(str(v) for v in lags),
        "derivation_r_median": round(float(np.median(deriv_r)), 5),
        "derivation_r_min": round(float(np.min(deriv_r)), 5),
        "amplitude_ratio_median": round(float(np.median(deriv_ratio)), 5),
        "channel_r_median": round(float(np.median(chan_r)), 5),
        "channel_r_min": round(float(np.min(chan_r)), 5),
        "rms_error_uv_median": round(float(np.median(err)), 3),
        "rms_signal_uv_median": round(float(np.median(sig)), 3),
    })
    return row


def write_summary(rows: list[dict[str, object]], out: Path) -> None:
    done = [r for r in rows if r["status"] == "compared"]
    lines = ["# TWin raw reader vs EDF export", "", f"- Pairs attempted: {len(rows)}", f"- Pairs compared: {len(done)}"]
    skipped: dict[str, int] = {}
    for r in rows:
        if r["status"] != "compared":
            skipped[str(r["status"])] = skipped.get(str(r["status"]), 0) + 1
    lines += [f"- {reason}: {count}" for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1])]
    if done:
        def col(name: str) -> np.ndarray:
            return np.array([float(r[name]) for r in done])
        lines += ["",
                  f"- Coherence raw vs EDF, 2-30 Hz, 18 bipolar derivations (unaligned, unfiltered): median {np.median(col('coherence_2_30hz_median')):.4f}; "
                  f"pairs with median >= 0.99: {int(np.sum(col('coherence_2_30hz_median') >= 0.99))}; >= 0.95: {int(np.sum(col('coherence_2_30hz_median') >= 0.95))}",
                  f"- Vendor export relative to raw: gain {np.median(col('export_gain_4_20hz')):.3f} (4-20 Hz), delay {np.median(col('export_delay_samples')):.2f} samples",
                  f"- Bipolar derivations (reference-free), correlation: median {np.median(col('derivation_r_median')):.4f}; "
                  f"pairs with all 18 derivations r >= 0.99: {int(np.sum(col('derivation_r_min') >= 0.99))}; r >= 0.95: {int(np.sum(col('derivation_r_min') >= 0.95))}",
                  f"- Amplitude ratio EDF / raw reader: median {np.median(col('amplitude_ratio_median')):.4f}, "
                  f"5th-95th percentile {np.percentile(col('amplitude_ratio_median'), 5):.4f} to {np.percentile(col('amplitude_ratio_median'), 95):.4f}",
                  f"- 19 channels after average-of-19 re-reference, correlation: median {np.median(col('channel_r_median')):.4f}; "
                  f"pairs with all channels r >= 0.99: {int(np.sum(col('channel_r_min') >= 0.99))}; r >= 0.95: {int(np.sum(col('channel_r_min') >= 0.95))}",
                  f"- RMS difference: median {np.median(col('rms_error_uv_median')):.2f} uV against a signal RMS of {np.median(col('rms_signal_uv_median')):.2f} uV (3-30 Hz)"]
    (out / "twin_vs_edf_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "validation")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()
    pairs = find_pairs(args.root)
    random.Random(0).shuffle(pairs)
    rows = []
    for number, (edf, folder) in enumerate(pairs[:args.n], 1):
        rows.append(compare_pair(edf, folder))
        if number % 10 == 0:
            print(number, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with (args.out / "twin_vs_edf_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, args.out)


if __name__ == "__main__":
    main()
