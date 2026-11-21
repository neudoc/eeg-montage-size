"""Stage A: read each recording once and store compact per-recording statistics.

Per recording (first 100 s of stored signal, 19 standard channels):
  1. load in microvolts, re-reference to the average of the 19 channels
  2. resample to 200 Hz, zero-phase band-pass 1-45 Hz
  3. cut the 30-90 s window into 2-s epochs (30 epochs); reject an epoch when
       - any channel exceeds +-100 uV,
       - any channel is flat (SD < 0.1 uV),
       - it contains a discontinuity (recording pause)
     recordings with fewer than 15 clean epochs (30 s) are excluded
  4. from the clean epochs store
       csd    cross-spectral density, 1-45 Hz in 0.5-Hz bins (89 x 19 x 19, complex64, uV^2/Hz)
       wpli   weighted phase-lag index per band (5 x 19 x 19)
       plv    phase-locking value per band (5 x 19 x 19)
       maps   scalp maps at the peaks of global field power of the 2-20 Hz signal,
              with their epoch number and sample offset (for microstate analysis)
       probe  C3-P3 between 10 and 70 s (used only to find recordings that are also in CAUEEG)

Everything downstream (features of the full montage, features of any reduced montage
re-referenced to its own electrodes) is computed from these arrays; the raw signal is
not read again.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from recording_io import UnsupportedRecording, load_standard19
from natus_erd import ErdFormatError
from twin_ref import TwinFormatError

FS = 200.0
LOAD_SECONDS = 100.0   # 10 s beyond the window, so that the end transient of the zero-phase filter lies outside it
WINDOW = (30.0, 90.0)
EPOCH_SECONDS = 2.0
EPOCH_SAMPLES = int(EPOCH_SECONDS * FS)
AMPLITUDE_LIMIT_UV = 100.0
FLAT_SD_UV = 0.1
MIN_CLEAN_EPOCHS = 15
N_EPOCHS = int((WINDOW[1] - WINDOW[0]) / EPOCH_SECONDS)
TOO_SHORT = f"excluded: shorter than {int(WINDOW[0] + MIN_CLEAN_EPOCHS * EPOCH_SECONDS)} s"
TOO_NOISY = f"excluded: fewer than {int(MIN_CLEAN_EPOCHS * EPOCH_SECONDS)} s artifact-free"
FREQS = np.arange(2, 91) * 0.5  # 1.0 .. 45.0 Hz
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
SOS_BROAD = signal.butter(4, [1.0, 45.0], btype="band", fs=FS, output="sos")
SOS_MICROSTATE = signal.butter(4, [2.0, 20.0], btype="band", fs=FS, output="sos")
HANN = signal.get_window("hann", EPOCH_SAMPLES, fftbins=True)
PSD_SCALE = 2.0 / (FS * np.sum(HANN ** 2))


def band_mask(name: str) -> np.ndarray:
    low, high = BANDS[name]
    return (FREQS >= low) & ((FREQS < high) if name != "gamma" else (FREQS <= high))


def find_discontinuities(data: np.ndarray) -> np.ndarray:
    """Samples where most channels jump at once, as happens when a paused recording resumes."""
    step = np.median(np.abs(np.diff(data, axis=1)), axis=0)
    typical = np.median(step)
    if typical <= 0:
        return np.array([], dtype=int)
    return np.flatnonzero(step > 20.0 * typical) + 1


def to_200hz(data: np.ndarray, sample_rate: float) -> np.ndarray:
    if abs(sample_rate - FS) < 1e-6:
        return data
    ratio = Fraction(FS / sample_rate).limit_denominator(1000)
    return signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=1)


def analyse(data_uv: np.ndarray, sample_rate: float) -> dict[str, object]:
    """data_uv: (19, n) average-referenced microvolts at the native rate, from the start of the recording."""
    breaks = find_discontinuities(data_uv) / sample_rate
    data = to_200hz(data_uv, sample_rate)
    if data.shape[1] < int((WINDOW[0] + MIN_CLEAN_EPOCHS * EPOCH_SECONDS) * FS):
        return {"status": TOO_SHORT}
    broad = signal.sosfiltfilt(SOS_BROAD, data, axis=1)
    micro = signal.sosfiltfilt(SOS_MICROSTATE, data, axis=1)

    first = int(WINDOW[0] * FS)
    last = min(data.shape[1], int(WINDOW[1] * FS))
    n_epochs = (last - first) // EPOCH_SAMPLES
    starts = first + np.arange(n_epochs) * EPOCH_SAMPLES
    epochs = np.stack([broad[:, s:s + EPOCH_SAMPLES] for s in starts])  # (E, 19, 400)
    too_large = np.abs(epochs).max(axis=(1, 2)) > AMPLITUDE_LIMIT_UV
    # flatness is judged before filtering, so that filter ringing cannot hide a dead stretch
    flat = np.array([data[:, s:s + EPOCH_SAMPLES].std(axis=1).min() < FLAT_SD_UV for s in starts])
    paused = np.zeros(n_epochs, dtype=bool)
    for moment in breaks:
        paused |= (starts / FS - 1.0 <= moment) & (moment <= starts / FS + EPOCH_SECONDS + 1.0)
    clean = ~(too_large | flat | paused)
    info = {"n_epochs": int(n_epochs), "n_clean": int(clean.sum()), "n_amplitude": int(too_large.sum()),
            "n_flat": int(flat.sum()), "n_paused": int(paused.sum())}
    if clean.sum() < MIN_CLEAN_EPOCHS:
        return {"status": TOO_NOISY, **info}

    good = epochs[clean]
    spectrum = np.fft.rfft(good * HANN, axis=2)[:, :, 2:91].astype(np.complex64)  # (E, 19, 89)
    cross = np.einsum("eif,ejf->efij", spectrum, np.conj(spectrum))      # (E, 89, 19, 19)
    csd = (cross.mean(axis=0) * PSD_SCALE).astype(np.complex64)
    wpli = np.zeros((len(BANDS), 19, 19), dtype=np.float32)
    plv = np.zeros((len(BANDS), 19, 19), dtype=np.float32)
    magnitude = np.abs(cross)
    unit = np.divide(cross, magnitude, out=np.zeros_like(cross), where=magnitude > 0)
    for number, name in enumerate(BANDS):
        mask = band_mask(name)
        imaginary = cross[:, mask].imag
        denominator = np.abs(imaginary).sum(axis=(0, 1))
        wpli[number] = np.divide(np.abs(imaginary.sum(axis=(0, 1))), denominator, out=np.zeros((19, 19)), where=denominator > 0)
        plv[number] = np.abs(unit[:, mask].mean(axis=(0, 1)))

    maps, map_epoch, map_offset = [], [], []
    for number, start in enumerate(starts[clean]):
        segment = micro[:, start:start + EPOCH_SAMPLES]
        gfp = segment.std(axis=0)
        peaks = signal.argrelmax(gfp)[0]
        maps.append(segment[:, peaks].T)
        map_epoch.append(np.full(len(peaks), number, dtype=np.uint16))
        map_offset.append(peaks.astype(np.uint16))
    probe = (broad[8, 2000:14000] - broad[13, 2000:14000]).astype(np.float32)  # C3 - P3, 10-70 s

    return {"status": "ok", **info, "csd": csd, "wpli": wpli, "plv": plv,
            "maps": np.concatenate(maps).astype(np.float32), "map_epoch": np.concatenate(map_epoch),
            "map_offset": np.concatenate(map_offset), "epoch_index": np.flatnonzero(clean).astype(np.uint16), "probe": probe}


ARRAY_KEYS = ("csd", "wpli", "plv", "maps", "map_epoch", "map_offset", "epoch_index", "probe")


def process(rec_id: str, path: str, out_dir: str) -> dict[str, object]:
    row: dict[str, object] = {"rec_id": rec_id}
    started = time.time()
    try:
        recording = load_standard19(Path(path), max_seconds=LOAD_SECONDS)
        row["sample_rate"] = recording.sample_rate
        result = analyse(recording.data_uv, recording.sample_rate)
    except (UnsupportedRecording, ErdFormatError, TwinFormatError, OSError, ValueError) as error:
        row["status"] = f"failed: {type(error).__name__}: {error}"[:120]
        return row
    except Exception:  # keep the batch alive, record what happened
        row["status"] = "failed: " + traceback.format_exc(limit=1).strip().splitlines()[-1][:110]
        return row
    arrays = {key: result.pop(key) for key in ARRAY_KEYS if key in result}
    row.update(result)
    if arrays:
        np.savez(os.path.join(out_dir, rec_id + ".npz"), **arrays)
    row["seconds"] = round(time.time() - started, 2)
    return row


LOG_FIELDS = ["rec_id", "status", "sample_rate", "n_epochs", "n_clean", "n_amplitude", "n_flat", "n_paused", "seconds"]


def main() -> None:
    from joblib import Parallel, delayed

    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--manifest", type=Path, default=here / "manifest")
    parser.add_argument("--out", type=Path, default=here / "work")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="process only this many recordings per source (for checks)")
    args = parser.parse_args()

    with (args.manifest / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        usable = [row for row in csv.DictReader(handle) if row["usable"] == "yes" and row["split"] in ("train", "val", "test")]
    with (args.manifest / "private" / "paths.csv").open(newline="", encoding="utf-8") as handle:
        paths = {row["rec_id"]: row["path"] for row in csv.DictReader(handle)}
    npz_dir = args.out / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "extract_log.csv"
    done: set[str] = set()
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as handle:
            # read errors (external drive dropping out) are retried on the next run
            done = {row["rec_id"] for row in csv.DictReader(handle) if not row["status"].startswith("failed: OSError")}
    todo = [row for row in usable if row["rec_id"] not in done]
    if args.limit:
        seen: dict[str, int] = {}
        picked = []
        for row in todo:
            seen[row["source"]] = seen.get(row["source"], 0) + 1
            if seen[row["source"]] <= args.limit:
                picked.append(row)
        todo = picked
    print("to process", len(todo), "already done", len(done), flush=True)

    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        batch = 240
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            results = Parallel(n_jobs=args.jobs)(delayed(process)(row["rec_id"], paths[row["rec_id"]], str(npz_dir)) for row in chunk)
            writer.writerows(results)
            handle.flush()
            print(start + len(chunk), "of", len(todo), flush=True)


if __name__ == "__main__":
    main()
