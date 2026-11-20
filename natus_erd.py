"""Reader for Natus/XLTEK NeuroWorks raw EEG data (.erd, file schema 8/9).

Replaces ``eeg19select.neurospeed_reader.decode_erd``, which read sample deltas as
unsigned values and therefore produced monotone ramps instead of EEG.

Sample packet layout (schema 8/9), per sample:
    event byte            1 byte, 0x00 or 0x01
    delta mask            ceil(n_channels / 8) bytes, bit i (LSB first) = channel i
    delta information     per non-shorted channel: int8, or int16 LE if its mask bit is set
    absolute values       int32 LE for each channel whose int16 delta was 0xFFFF

Layout reference: wonambi.ioeeg.ktlx (BSD-3), which follows the Natus file-format
manual. Shorted-channel handling and the microvolt scale are validated here against
EDF exports of the same recordings (see validate_erd_vs_edf.py).
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER_BYTES = 8656
NO_FREQ_FACTOR = 32767
# Counts -> microvolts for EEG inputs: 8711 uV full scale over 22 bits, times 2**discardbits.
EEG_UV_PER_COUNT = 8711.0 / (2**21 - 0.5)
# Stored counts have the opposite sign to the vendor's EDF export of the same
# recording (EDF = -counts * scale, confirmed by regression, weight -1.000).
# Applying it makes decoded data identical to the EDF export up to the reference.
POLARITY = -1.0


@dataclass(frozen=True)
class ErdHeader:
    file_schema: int
    sample_rate: float
    n_channels: int
    delta_bits: int
    headbox_type: int
    discard_bits: int
    shorted: tuple[bool, ...]
    freq_factor: tuple[int, ...]

    @property
    def recorded_channels(self) -> list[int]:
        return [i for i, is_shorted in enumerate(self.shorted) if not is_shorted]

    @property
    def uv_per_count(self) -> float:
        return EEG_UV_PER_COUNT * (2**self.discard_bits)


class ErdFormatError(ValueError):
    pass


def parse_erd_header(raw: bytes) -> ErdHeader:
    if len(raw) < HEADER_BYTES:
        raise ErdFormatError(f"ERD header too short ({len(raw)} bytes)")
    file_schema, base_schema = struct.unpack_from("<HH", raw, 16)
    if file_schema not in (8, 9):
        raise ErdFormatError(f"unsupported ERD file schema {file_schema}")
    sample_rate = struct.unpack_from("<d", raw, 352)[0]
    n_channels, delta_bits = struct.unpack_from("<ii", raw, 360)
    if not 0 < n_channels <= 1024:
        raise ErdFormatError(f"invalid channel count {n_channels}")
    if delta_bits != 8:
        raise ErdFormatError(f"unsupported delta width {delta_bits} bits")
    headbox_type = struct.unpack_from("<i", raw, 4464)[0]
    discard_bits = struct.unpack_from("<i", raw, 4556)[0]
    shorted = struct.unpack_from(f"<{n_channels}h", raw, 4560)
    freq_factor = struct.unpack_from(f"<{n_channels}h", raw, 6608)
    return ErdHeader(
        file_schema=file_schema,
        sample_rate=float(sample_rate),
        n_channels=n_channels,
        delta_bits=delta_bits,
        headbox_type=headbox_type,
        discard_bits=discard_bits,
        shorted=tuple(value != 0 for value in shorted),
        freq_factor=tuple(freq_factor),
    )


def read_erd_header(path: Path) -> ErdHeader:
    with Path(path).open("rb") as handle:
        return parse_erd_header(handle.read(HEADER_BYTES))


@dataclass(frozen=True)
class ErdData:
    """Decoded samples in raw counts for the recorded (non-shorted) channels only."""

    counts: np.ndarray  # int32, shape (len(channel_index), n_samples)
    channel_index: list[int]  # ERD channel index of each row
    header: ErdHeader
    complete: bool  # True if decoding consumed the file exactly to its end

    def microvolts(self) -> np.ndarray:
        """Microvolts against the headbox (recording) reference, EDF-export polarity."""
        return self.counts.astype(np.float64) * (POLARITY * self.header.uv_per_count)

    def rows_for(self, erd_channel_indices: list[int]) -> list[int]:
        lookup = {ch: row for row, ch in enumerate(self.channel_index)}
        missing = [ch for ch in erd_channel_indices if ch not in lookup]
        if missing:
            raise ErdFormatError(f"channels not recorded (shorted): {missing}")
        return [lookup[ch] for ch in erd_channel_indices]


def decode_erd(path: Path, max_samples: int | None = None) -> ErdData:
    """Decode one .erd segment sequentially from its first sample.

    With max_samples only the beginning of the file is read from disk. Raises
    ErdFormatError when the stream does not parse (bad event byte), instead of
    returning plausible-looking numbers.
    """
    path = Path(path)
    if max_samples is None:
        return _decode_bytes(path.read_bytes(), None)
    file_size = path.stat().st_size
    header = read_erd_header(path)
    packet = 1 + (header.n_channels + 7) // 8 + len(header.recorded_channels)
    want = HEADER_BYTES + int(1.5 * packet * max_samples) + 65536
    while True:
        with path.open("rb") as handle:
            raw = handle.read(want)
        data = _decode_bytes(raw, max_samples)
        if data.counts.shape[1] >= max_samples or len(raw) >= file_size:
            return ErdData(data.counts, data.channel_index, data.header, data.complete and len(raw) >= file_size)
        want *= 2


def _decode_bytes(raw: bytes, max_samples: int | None) -> ErdData:
    header = parse_erd_header(raw)
    if any(value != NO_FREQ_FACTOR for value in header.freq_factor):
        raise ErdFormatError("per-channel frequency factors (reduced-rate channels) are not supported")

    channels = header.recorded_channels
    n_rows = len(channels)
    mask_len = (header.n_channels + 7) // 8
    size = len(raw)
    # Smallest possible packet: event byte + mask + one byte per recorded channel.
    cap = (size - HEADER_BYTES) // (1 + mask_len + n_rows) + 1
    if max_samples is not None:
        cap = min(cap, max_samples)

    out = np.empty((cap, n_rows), dtype=np.int32)
    last = [0] * n_rows
    row_of_bit = list(enumerate(channels))
    int16 = struct.Struct("<h").unpack_from
    int32 = struct.Struct("<i").unpack_from

    pos = HEADER_BYTES
    n = 0
    complete = False
    while n < cap:
        if pos >= size:
            complete = pos == size
            break
        if pos + 1 + mask_len > size:
            break  # truncated final packet
        event = raw[pos]
        if event > 1:
            raise ErdFormatError(f"invalid event byte 0x{event:02x} at sample {n} (offset {pos})")
        mask = int.from_bytes(raw[pos + 1:pos + 1 + mask_len], "little")
        pos += 1 + mask_len
        absolute: list[int] = []
        try:
            if mask == 0:
                for row in range(n_rows):
                    value = raw[pos + row]
                    last[row] += value - 256 if value > 127 else value
                pos += n_rows
            else:
                for row, channel in row_of_bit:
                    if (mask >> channel) & 1:
                        value = int16(raw, pos)[0]
                        pos += 2
                        if value == -1:
                            absolute.append(row)
                        else:
                            last[row] += value
                    else:
                        value = raw[pos]
                        pos += 1
                        last[row] += value - 256 if value > 127 else value
            for row in absolute:
                last[row] = int32(raw, pos)[0]
                pos += 4
        except (IndexError, struct.error):
            break  # truncated final packet
        out[n] = last
        n += 1
    else:
        complete = pos == size

    return ErdData(counts=np.ascontiguousarray(out[:n].T), channel_index=channels, header=header, complete=complete)


_CHAN_NAMES_RE = re.compile(r'\."ChanNames",\s*\((.*?)\)\)', re.S)


def read_ent_channel_names(ent_path: Path) -> list[str]:
    """Channel names from the last montage note of a .ent file, by ERD channel index.

    Positions are preserved (empty names are kept), because the list index is the
    ERD channel index.
    """
    text = Path(ent_path).read_text("latin1", errors="ignore")
    matches = _CHAN_NAMES_RE.findall(text)
    if not matches:
        return []
    return [item.strip().strip('"').strip() for item in matches[-1].split(",")]
