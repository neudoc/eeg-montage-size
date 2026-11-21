"""Tests of the per-recording statistics on synthetic signals with known properties."""
from __future__ import annotations

import numpy as np
from scipy import signal

from extract import BANDS, FREQS, N_EPOCHS, TOO_NOISY, TOO_SHORT, analyse, band_mask


def make(seconds: float = 310.0, rate: float = 256.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    time = np.arange(n) / rate
    data = rng.normal(0, 3.0, size=(19, n))
    return data, time


def test_power_scale_and_frequency_axis_after_resampling() -> None:
    data, time = make()
    data[0] += 10.0 * np.sin(2 * np.pi * 10.0 * time)  # 50 uV^2 at 10 Hz
    result = analyse(data, 256.0)
    assert result["status"] == "ok" and result["n_clean"] == N_EPOCHS == 30
    psd = result["csd"][:, 0, 0].real
    assert FREQS[int(np.argmax(psd))] == 10.0
    near = (FREQS >= 9.0) & (FREQS <= 11.0)
    noise_floor = np.median(psd)
    assert abs(np.sum(psd[near] - noise_floor) * 0.5 - 50.0) < 5.0


def test_lagged_and_unrelated_channels() -> None:
    data, _ = make(rate=200.0, seed=1)
    rng = np.random.default_rng(2)
    sos = signal.butter(4, [8, 13], btype="band", fs=200.0, output="sos")
    rhythm = signal.sosfiltfilt(sos, rng.normal(0, 60.0, size=data.shape[1]))
    analytic = signal.hilbert(rhythm)
    data[3] += analytic.real
    data[5] += analytic.imag          # same rhythm, a quarter cycle later
    result = analyse(data, 200.0)
    alpha = list(BANDS).index("alpha")
    assert result["wpli"][alpha, 3, 5] > 0.95 and result["plv"][alpha, 3, 5] > 0.9
    assert result["wpli"][alpha, 3, 7] < 0.4 and result["plv"][alpha, 3, 7] < 0.3
    mask = band_mask("alpha")
    csd = result["csd"]
    coherence = np.abs(csd[mask, 3, 5].sum()) ** 2 / (csd[mask, 3, 3].real.sum() * csd[mask, 5, 5].real.sum())
    assert coherence > 0.9
    assert np.allclose(csd[:, 3, 5], np.conj(csd[:, 5, 3]))


def test_artifact_and_pause_epochs_are_rejected() -> None:
    data, _ = make(rate=200.0, seed=3)
    data[4, int(51.0 * 200)] += 4000.0                 # a spike in the epoch 50-52 s
    data[:, int(70.5 * 200):] += np.linspace(300, 900, 19)[:, None]   # recording resumes at 70.5 s
    data[9, int(80 * 200):int(86 * 200)] = 0.0         # flat channel for three epochs
    result = analyse(data, 200.0)
    lost = set(range(N_EPOCHS)) - set(result["epoch_index"].tolist())
    assert (50 - 30) // 2 in lost and (70 - 30) // 2 in lost
    assert {25, 26, 27} <= lost
    assert result["n_paused"] >= 1 and result["n_flat"] == 3
    assert result["n_clean"] >= 20


def test_short_or_noisy_recordings_are_excluded() -> None:
    data, _ = make(seconds=55.0, rate=200.0)
    assert analyse(data, 200.0)["status"] == TOO_SHORT == "excluded: shorter than 60 s"
    data, _ = make(rate=200.0)
    assert analyse(data * 40.0, 200.0)["status"] == TOO_NOISY == "excluded: fewer than 30 s artifact-free"


def test_microstate_maps_are_taken_at_field_power_peaks() -> None:
    data, time = make(rate=200.0, seed=4)
    topography = np.linspace(-1, 1, 19)
    data += 20.0 * topography[:, None] * np.sin(2 * np.pi * 10.0 * time)
    result = analyse(data, 200.0)
    maps = result["maps"]
    assert maps.shape[1] == 19 and len(maps) == len(result["map_epoch"]) == len(result["map_offset"])
    assert 15 < len(maps) / (result["n_clean"] * 2.0) < 25     # two peaks per 10-Hz cycle
    similarity = np.abs(maps @ topography) / (np.linalg.norm(maps, axis=1) * np.linalg.norm(topography))
    assert np.median(similarity) > 0.95
