"""Round-trip tests for the .erd decoder using a synthetic schema-9 stream."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from natus_erd import HEADER_BYTES, NO_FREQ_FACTOR, ErdFormatError, decode_erd


def build_erd(samples: np.ndarray, shorted: list[bool], discard_bits: int = 6) -> bytes:
    """Encode samples (n_samples, n_recorded) the way NeuroWorks does."""
    n_channels = len(shorted)
    recorded = [i for i, s in enumerate(shorted) if not s]
    header = bytearray(HEADER_BYTES)
    struct.pack_into("<HH", header, 16, 9, 1)
    struct.pack_into("<d", header, 352, 256.0)
    struct.pack_into("<ii", header, 360, n_channels, 8)
    struct.pack_into("<i", header, 4464, 28)
    struct.pack_into("<i", header, 4556, discard_bits)
    struct.pack_into(f"<{n_channels}h", header, 4560, *[1 if s else 0 for s in shorted])
    struct.pack_into(f"<{n_channels}h", header, 6608, *[NO_FREQ_FACTOR] * n_channels)

    body = bytearray()
    mask_len = (n_channels + 7) // 8
    previous = [0] * len(recorded)
    for sample in samples:
        mask = 0
        deltas = bytearray()
        absolutes = bytearray()
        for row, channel in enumerate(recorded):
            delta = int(sample[row]) - previous[row]
            if -128 <= delta <= 127:
                deltas += struct.pack("<b", delta)
            elif -32768 <= delta <= 32767 and delta != -1:
                mask |= 1 << channel
                deltas += struct.pack("<h", delta)
            else:
                mask |= 1 << channel
                deltas += b"\xff\xff"
                absolutes += struct.pack("<i", int(sample[row]))
            previous[row] = int(sample[row])
        body += b"\x00" + mask.to_bytes(mask_len, "little") + deltas + absolutes
    return bytes(header) + bytes(body)


@pytest.fixture
def samples() -> np.ndarray:
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.integers(-60, 60, size=(500, 5)), axis=0)
    walk[100, 1] += 5000        # needs a 2-byte delta
    walk[101:, 1] += 5000
    walk[200:, 2] -= 20000      # negative 2-byte delta
    walk[300:, 3] += 3_000_000  # needs an absolute value
    walk[400:, 4] -= 3_000_000
    return walk


def test_round_trip_with_shorted_channels(tmp_path: Path, samples: np.ndarray) -> None:
    shorted = [False, True, False, False, True, True, False, True, True, False, True]
    path = tmp_path / "x_001.erd"
    path.write_bytes(build_erd(samples, shorted))
    decoded = decode_erd(path)
    assert decoded.complete
    assert decoded.channel_index == [0, 2, 3, 6, 9]
    np.testing.assert_array_equal(decoded.counts, samples.T)


def test_negative_deltas_are_signed(tmp_path: Path) -> None:
    falling = -np.arange(1, 301).reshape(-1, 1) * 3
    path = tmp_path / "x_001.erd"
    path.write_bytes(build_erd(falling, [False]))
    decoded = decode_erd(path)
    assert decoded.counts[0, -1] == -900


def test_microvolts_scale_and_polarity(tmp_path: Path) -> None:
    path = tmp_path / "x_001.erd"
    path.write_bytes(build_erd(np.array([[100]]), [False], discard_bits=6))
    value = decode_erd(path).microvolts()[0, 0]
    assert value == pytest.approx(-100 * 64 * 8711.0 / (2**21 - 0.5))


def test_max_samples_and_truncation(tmp_path: Path, samples: np.ndarray) -> None:
    data = build_erd(samples, [False] * 5)
    path = tmp_path / "x_001.erd"
    path.write_bytes(data)
    assert decode_erd(path, max_samples=120).counts.shape == (5, 120)
    path.write_bytes(data[:-3])
    truncated = decode_erd(path)
    assert not truncated.complete
    np.testing.assert_array_equal(truncated.counts, samples.T[:, :truncated.counts.shape[1]])


def test_corrupt_stream_is_rejected(tmp_path: Path, samples: np.ndarray) -> None:
    data = bytearray(build_erd(samples, [False] * 5))
    data[HEADER_BYTES] = 0x7F
    path = tmp_path / "x_001.erd"
    path.write_bytes(bytes(data))
    with pytest.raises(ErdFormatError):
        decode_erd(path)
