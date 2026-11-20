"""Load a recording as the standard 19 channels, in microvolts, in one common reference.

Raw Natus recordings are stored against the headbox reference, while EDF exports in
this archive are either referential or average-referenced. Re-referencing both to the
average of the 19 standard channels removes that difference: for any recording
exported against a common reference, the result is identical (validated against paired
raw/EDF recordings in validate_erd_vs_edf.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from natus_erd import decode_erd, read_ent_channel_names, read_erd_header
from twin_ref import read_twin_recording

STANDARD_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
_CANON = {name.upper(): name for name in STANDARD_19}


class UnsupportedRecording(ValueError):
    pass


@dataclass(frozen=True)
class Standard19:
    data_uv: np.ndarray  # (19, n_samples), rows in STANDARD_19 order, average-of-19 reference
    sample_rate: float
    source_format: str
    source_reference: str  # how the source file was referenced before re-referencing


def split_label(label: str) -> tuple[str, str]:
    """('Fp1', 'AVG') for 'EEG Fp1-AVG'; names are normalised to the 10-20 set."""
    value = label.strip()
    if value.upper().startswith("EEG "):
        value = value[4:].strip()
    name, _, suffix = value.partition("-")
    name = ALIASES.get(name.strip().upper(), name.strip())
    return _CANON.get(name.upper(), name), suffix.strip()


def _is_scalp_name(text: str) -> bool:
    return ALIASES.get(text.upper(), text).upper() in _CANON


def average_reference(data: np.ndarray) -> np.ndarray:
    return data - data.mean(axis=0, keepdims=True)


def load_erd_standard19(erd_path: Path, max_seconds: float | None = None) -> Standard19:
    erd_path = Path(erd_path)
    stem = erd_path.name[:-8] if erd_path.name.lower().endswith("_001.erd") else erd_path.stem
    ent_path = erd_path.with_name(stem + ".ent")
    if not ent_path.exists():
        raise UnsupportedRecording("no .ent montage file next to the .erd")
    names = read_ent_channel_names(ent_path)
    position: dict[str, int] = {}
    for index, label in enumerate(names):
        name, _ = split_label(label)
        if name in _CANON.values() and name not in position:
            position[name] = index
    missing = [name for name in STANDARD_19 if name not in position]
    if missing:
        raise UnsupportedRecording(f"standard channels missing in .ent: {missing}")

    header = read_erd_header(erd_path)
    max_samples = None if max_seconds is None else int(round(max_seconds * header.sample_rate))
    erd = decode_erd(erd_path, max_samples=max_samples)
    rows = erd.rows_for([position[name] for name in STANDARD_19])
    data = erd.microvolts()[rows]
    return Standard19(average_reference(data), erd.header.sample_rate, "erd", "headbox")


def load_edf_standard19(edf_path: Path, max_seconds: float | None = None) -> Standard19:
    import mne

    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
    position: dict[str, int] = {}
    suffixes: dict[str, str] = {}
    for index, label in enumerate(raw.ch_names):
        name, suffix = split_label(label)
        if name in _CANON.values() and name not in position:
            position[name] = index
            suffixes[name] = suffix
    distinct = {suffix.upper() for suffix in suffixes.values()}
    if len(distinct) > 1:
        # e.g. Fp1-F3, F3-C3 ...: a bipolar montage cannot be turned back into 19 channels.
        raise UnsupportedRecording(f"channels do not share one reference: {sorted(distinct)[:6]}")
    reference = next(iter(distinct), "")
    missing = [name for name in STANDARD_19 if name not in position]
    scalp_reference = _is_scalp_name(reference) if reference else False
    if scalp_reference:
        ref_name = split_label(reference)[0]
        # A channel used as the common reference is identically zero and may be absent.
        missing = [name for name in missing if name != ref_name]
    if missing:
        raise UnsupportedRecording(f"standard channels missing in EDF: {missing}")

    fs = float(raw.info["sfreq"])
    stop = None if max_seconds is None else int(round(max_seconds * fs))
    present = [name for name in STANDARD_19 if name in position]
    loaded = raw.get_data(picks=[position[name] for name in present], stop=stop) * 1e6
    data = np.zeros((len(STANDARD_19), loaded.shape[1]))
    for row, name in enumerate(present):
        data[STANDARD_19.index(name)] = loaded[row]
    return Standard19(average_reference(data), fs, "edf", reference or "unlabelled")


def load_twin_standard19(folder: Path, max_seconds: float | None = None) -> Standard19:
    """Grass-Telefactor TWin raw recording (folder of TMSPnnnn.REF files)."""
    max_samples = None if max_seconds is None else int(round(max_seconds * 200.0))
    twin = read_twin_recording(Path(folder), max_samples=max_samples)
    position: dict[str, int] = {}
    for index, label in enumerate(twin.header.names):
        name, _ = split_label(label)
        if name in _CANON.values() and name not in position:
            position[name] = index
    missing = [name for name in STANDARD_19 if name not in position]
    if missing:
        raise UnsupportedRecording(f"standard channels missing in TWin recording: {missing}")
    data = twin.microvolts([position[name] for name in STANDARD_19])
    return Standard19(average_reference(data), twin.header.sample_rate, "twin", "amplifier reference")


def load_standard19(path: Path, max_seconds: float | None = None) -> Standard19:
    if Path(path).is_dir():
        return load_twin_standard19(Path(path), max_seconds)
    suffix = Path(path).suffix.lower()
    if suffix == ".erd":
        return load_erd_standard19(Path(path), max_seconds)
    if suffix == ".edf":
        return load_edf_standard19(Path(path), max_seconds)
    raise UnsupportedRecording(f"unsupported file type: {suffix}")
