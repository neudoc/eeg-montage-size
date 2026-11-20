"""Reader for Grass-Telefactor TWin raw EEG recordings (folder ``*.000`` with TMSPnnnn.REF files).

Layout, established on this archive and validated against the vendor's EDF exports of
the same recordings (validate_twin_vs_edf.py):

    one recording  = folder of consecutive files TMSP0000.REF, TMSP0001.REF, ... (2 min each)
    file header    = 5164 + 46 * n_channels + 42 + 16 * n_montage_pairs bytes
        offset 0     "Telefactor Corp"
        offset 16    "Referential"   (data are stored against the amplifier reference)
        offset 5150  uint16 n_channels, uint16 bits per sample
        offset 5160  uint16 number of montage pairs stored after the channel table
        offset 5164  channel table, 46 bytes per channel:
                         +0  uint32 flags
                         +4  uint16 sampling rate
                         +6  float32 calibration factor
                         +14 name (8 bytes, zero padded)
    samples        = little-endian int16, (n_channels + 2) words per sample:
                         word 0 running sample counter, word 1 unused, then the channels

The patient name, registration number and birth date at offsets 4150-4300 are never
returned by this module except through ``read_twin_birth_year``.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"Telefactor Corp"
TABLE_OFFSET = 5164
ENTRY_BYTES = 46
TAIL_FIXED_BYTES = 42
PAIR_BYTES = 16
# microvolts = POLARITY * UV_PER_UNIT * calibration factor * stored count.
# Both constants are fitted against EDF exports of the same recordings (see validation/).
UV_PER_UNIT = 0.03
POLARITY = -1.0
_FILE_RE = re.compile(r"TMSP(\d{4})\.REF$", re.I)


class TwinFormatError(ValueError):
    pass


@dataclass(frozen=True)
class TwinHeader:
    n_channels: int
    sample_rate: float
    names: tuple[str, ...]
    calibration: tuple[float, ...]
    header_bytes: int

    @property
    def record_bytes(self) -> int:
        return (self.n_channels + 2) * 2


def parse_twin_header(raw: bytes) -> TwinHeader:
    if len(raw) < TABLE_OFFSET or raw[:len(MAGIC)] != MAGIC:
        raise TwinFormatError("not a Telefactor file")
    kind = raw[16:32].split(b"\x00")[0]
    if kind != b"Referential":
        raise TwinFormatError(f"unsupported recording type {kind!r}")
    n_channels, bits = struct.unpack_from("<HH", raw, 5150)
    n_pairs = struct.unpack_from("<H", raw, 5160)[0]
    if not 0 < n_channels <= 128 or bits != 16:
        raise TwinFormatError(f"unsupported layout: {n_channels} channels, {bits} bits")
    header_bytes = TABLE_OFFSET + ENTRY_BYTES * n_channels + TAIL_FIXED_BYTES + PAIR_BYTES * n_pairs
    if len(raw) < header_bytes:
        raise TwinFormatError("header truncated")
    names, calibration, rates = [], [], set()
    for index in range(n_channels):
        offset = TABLE_OFFSET + index * ENTRY_BYTES
        rates.add(struct.unpack_from("<H", raw, offset + 4)[0])
        calibration.append(struct.unpack_from("<f", raw, offset + 6)[0])
        names.append(raw[offset + 14:offset + 22].split(b"\x00")[0].decode("latin1").strip())
    if len(rates) != 1:
        raise TwinFormatError(f"channels with different sampling rates: {sorted(rates)}")
    return TwinHeader(n_channels, float(rates.pop()), tuple(names), tuple(calibration), header_bytes)


def twin_files(folder: Path) -> list[Path]:
    found = sorted((int(m.group(1)), p) for p in Path(folder).iterdir() if (m := _FILE_RE.match(p.name)))
    return [path for _, path in found]


@dataclass(frozen=True)
class TwinData:
    counts: np.ndarray            # int16, (n_channels, n_samples)
    header: TwinHeader
    file_samples: tuple[int, ...]  # samples contributed by each file
    counter_breaks: tuple[int, ...]  # sample indices where the running counter is not continuous

    def microvolts(self, rows: list[int]) -> np.ndarray:
        scale = np.array([self.header.calibration[row] for row in rows]) * (POLARITY * UV_PER_UNIT)
        return self.counts[rows].astype(np.float64) * scale[:, None]


def read_twin_recording(folder: Path, max_samples: int | None = None) -> TwinData:
    files = twin_files(folder)
    if not files:
        raise TwinFormatError("no TMSPnnnn.REF files")
    header: TwinHeader | None = None
    blocks: list[np.ndarray] = []
    total = 0
    for path in files:
        raw = path.read_bytes()
        current = parse_twin_header(raw)
        if header is None:
            header = current
        elif (current.n_channels, current.names, current.sample_rate) != (header.n_channels, header.names, header.sample_rate):
            raise TwinFormatError("channel layout changes within the recording")
        body = len(raw) - current.header_bytes
        if body % current.record_bytes:
            raise TwinFormatError(f"{path.name}: data size is not a whole number of samples")
        block = np.frombuffer(raw, dtype="<i2", offset=current.header_bytes).reshape(-1, current.n_channels + 2)
        blocks.append(block)
        total += len(block)
        if max_samples is not None and total >= max_samples:
            break
    assert header is not None
    data = np.concatenate(blocks)
    if max_samples is not None:
        data = data[:max_samples]
    step = np.diff(data[:, 0].astype(np.int64))
    # The counter runs 0..199 within each second.
    breaks = np.flatnonzero((step != 1) & (step != 1 - int(header.sample_rate))) + 1
    return TwinData(np.ascontiguousarray(data[:, 2:].T), header, tuple(len(b) for b in blocks), tuple(int(i) for i in breaks))


def read_twin_birth_year(folder: Path) -> int | None:
    """Birth year from the first file header (for age at recording); nothing else is read."""
    files = twin_files(folder)
    if not files:
        return None
    with files[0].open("rb") as handle:
        raw = handle.read(4300)
    match = re.search(rb"(\d{2})/(\d{2})/(\d{4})", raw[4250:4290])
    year = int(match.group(3)) if match else 0
    return year if 1900 <= year <= 2025 else None
