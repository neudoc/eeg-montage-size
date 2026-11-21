"""Tests of the per-recording statistics on synthetic signals with known properties."""
from __future__ import annotations

import numpy as np
from scipy import signal

from extract import BANDS, FREQS, MIN_CLEAN_EPOCHS, TOO_NOISY, TOO_SHORT, WINDOW_EPOCHS, analyse, band_mask, select_window


def make(seconds: float = 310.0, rate: float = 256.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    time = np.arange(n) / rate
    data = rng.normal(0, 3.0, size=(19, n))
    return data, time


def spike(data: np.ndarray, epoch: int, rate: float = 200.0) -> None:
    """A large deflection in the middle of the given 2-s epoch (epoch 0 starts 30 s after the start of the recording)."""
    data[4, int((31.0 + 2.0 * epoch) * rate)] += 4000.0


def test_select_window_takes_the_earliest_entirely_clean_run() -> None:
    clean = np.ones(135, dtype=bool)
    assert select_window(clean) == (0, 30)
    clean[[10, 34, 35]] = False
    assert select_window(clean) == (36, 30)          # 0-9 and 11-33 are too short
    clean[40:] = False
    assert select_window(clean) == (0, 29)           # no clean run: the cleanest window, the earliest of equals
    clean[:] = False
    clean[100:128] = True
    assert select_window(clean) == (98, 28)
    assert select_window(np.ones(30, dtype=bool)) == (0, 30)


def test_power_scale_and_frequency_axis_after_resampling() -> None:
    data, time = make()
    data[0] += 10.0 * np.sin(2 * np.pi * 10.0 * time)  # 50 uV^2 at 10 Hz
    result = analyse(data, 256.0)
    assert result["status"] == "ok" and result["n_clean"] == WINDOW_EPOCHS == 30
    assert result["window_start_s"] == 30.0 and result["n_epochs"] == result["n_clean_all"] == 135
    assert result["epoch_index"].tolist() == list(range(30))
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


def test_artifact_and_pause_epochs_are_rejected_and_the_window_moves_past_them() -> None:
    data, _ = make(rate=200.0, seed=3)
    spike(data, 10)                                    # the epoch 50-52 s
    data[:, int(100.5 * 200):] += np.linspace(300, 900, 19)[:, None]  # recording resumes at 100.5 s: epochs 34 and 35
    data[9, int(200 * 200):int(206 * 200)] = 0.0       # flat channel for three epochs (85-87)
    result = analyse(data, 200.0)
    assert result["status"] == "ok"
    assert result["n_amplitude"] >= 1 and result["n_paused"] >= 1 and result["n_flat"] == 3
    assert 120 <= result["n_clean_all"] <= 129
    # clean runs before the pause are 10 and 23 epochs long; the first run of 30 starts with epoch 36 (102 s)
    assert result["window_start_s"] == 102.0 and result["n_clean"] == 30
    assert result["epoch_index"].tolist() == list(range(36, 66))


def test_statistics_come_from_the_selected_window_only() -> None:
    data, time = make(rate=200.0, seed=5)
    data[0] += 10.0 * np.sin(2 * np.pi * 10.0 * time) * (time < 140.0)    # 10 Hz only before the window
    data[0] += 10.0 * np.sin(2 * np.pi * 20.0 * time) * (time >= 140.0)   # 20 Hz from then on
    for epoch in (10, 40, 55):
        spike(data, epoch)
    result = analyse(data, 200.0)
    assert result["window_start_s"] == 142.0 and result["n_clean"] == 30   # runs of 10, 29 and 14 clean epochs come first
    psd = result["csd"][:, 0, 0].real
    assert FREQS[int(np.argmax(psd))] == 20.0
    assert psd[FREQS == 10.0][0] < 3.0 * np.median(psd)
    assert len(np.unique(result["map_epoch"])) == 30


def test_without_a_clean_minute_the_cleanest_window_is_used() -> None:
    data, _ = make(rate=200.0, seed=6)
    for epoch in range(5, 135, 20):                    # one bad epoch every 40 s: no 30 clean epochs in a row
        spike(data, epoch)
    result = analyse(data, 200.0)
    assert result["status"] == "ok"
    # windows starting with epochs 0-5 hold two bad epochs (5 and 25); the one starting with epoch 6 holds one
    assert result["window_start_s"] == 42.0 and result["n_clean"] == 29 >= MIN_CLEAN_EPOCHS
    assert result["epoch_index"].tolist() == [e for e in range(6, 36) if e != 25]
    assert len(np.unique(result["map_epoch"])) == 29


def test_short_or_noisy_recordings_are_excluded() -> None:
    data, _ = make(seconds=80.0, rate=200.0)
    assert analyse(data, 200.0)["status"] == TOO_SHORT == "excluded: shorter than 90 s"
    data, _ = make(rate=200.0)
    assert analyse(data * 40.0, 200.0)["status"] == TOO_NOISY
    data, _ = make(rate=200.0, seed=7)
    for epoch in range(2, 135, 5):                     # one bad epoch every 10 s: every 60-s window holds six
        spike(data, epoch)
    result = analyse(data, 200.0)
    assert MIN_CLEAN_EPOCHS == 25 and TOO_NOISY == "excluded: no 60-s window with at least 50 s artifact-free"
    assert result["status"] == TOO_NOISY and result["n_clean"] == 24 and "csd" not in result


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
