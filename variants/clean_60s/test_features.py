"""Tests of the feature definitions against direct time-domain calculations."""
from __future__ import annotations

import numpy as np
from scipy import signal

from extract import analyse
from features import (BAND_NAMES, CHANNEL_FEATURES, POSITIONS, aggregate_csd, band_phase_slope, channel_features, fit_templates, graph_metrics,
                      input_columns, microstate_stats, montage_inputs, phase_slope_index, recording_targets, rereference,
                      target_columns, unit_maps)
from recording_io import STANDARD_19


def recording(seed: int = 0, seconds: float = 310.0) -> np.ndarray:
    """Spatially mixed coloured noise, average-referenced."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 200)
    sources = signal.sosfiltfilt(signal.butter(2, [2, 30], btype="band", fs=200.0, output="sos"), rng.normal(size=(8, n)), axis=1)
    data = 6.0 * rng.normal(size=(19, 8)) @ sources + rng.normal(0, 1.0, size=(19, n))
    return data - data.mean(axis=0, keepdims=True)


def test_rereferencing_the_cross_spectrum_equals_rereferencing_the_signal() -> None:
    data = recording()
    full = analyse(data, 200.0)
    subset = [3, 6, 13, 16]
    filler = np.random.default_rng(9).normal(size=data.shape)   # keeps the unused rows from being flat
    reduced = filler.copy()
    reduced[subset] = data[subset] - data[subset].mean(axis=0, keepdims=True)
    direct = analyse(reduced, 200.0)
    assert full["n_clean"] == direct["n_clean"] == 30 and full["n_clean_all"] == 135
    expected = aggregate_csd(direct["csd"])[:, subset][:, :, subset]
    got = rereference(aggregate_csd(full["csd"]), subset)
    assert np.allclose(got, expected, rtol=2e-3, atol=1e-3 * np.abs(expected).max())
    first = rereference(aggregate_csd(full["csd"]), subset, mode="first")
    bipolar = filler.copy()
    bipolar[subset[1:]] = data[subset[1:]] - data[subset[0]]
    expected_first = aggregate_csd(analyse(bipolar, 200.0)["csd"])[:, subset[1:]][:, :, subset[1:]]
    assert np.allclose(first, expected_first, rtol=2e-3, atol=1e-3 * np.abs(expected_first).max())


def test_spectral_features_match_time_domain_values() -> None:
    rng = np.random.default_rng(1)
    n = 310 * 200
    data = rng.normal(0, 0.5, size=(19, n))
    narrow = signal.sosfiltfilt(signal.butter(4, [6, 14], btype="band", fs=200.0, output="sos"), rng.normal(0, 40.0, size=n))
    data[2] += narrow
    result = analyse(data, 200.0)
    features = channel_features(aggregate_csd(result["csd"])[None])[0, 2]
    named = dict(zip(CHANNEL_FEATURES, features))
    x = signal.sosfiltfilt(signal.butter(4, [1, 45], btype="band", fs=200.0, output="sos"), data[2])[6000:60000]
    dx = np.gradient(x) * 200.0
    ddx = np.gradient(dx) * 200.0
    mobility = np.sqrt(dx.var() / x.var())
    assert abs(named["logpow_total"] - np.log10(x.var())) < 0.03
    assert abs(named["mobility"] / mobility - 1) < 0.05
    assert abs(named["complexity"] / (np.sqrt(ddx.var() / dx.var()) / mobility) - 1) < 0.08
    assert 9.0 < named["alpha_cog"] < 11.0
    assert named["relpow_theta"] + named["relpow_alpha"] + named["relpow_beta"] > 0.9
    assert abs(sum(named[f"relpow_{band}"] for band in BAND_NAMES) - 1.0) < 0.02


def test_full_montage_inputs_reproduce_the_spectral_targets() -> None:
    result = analyse(recording(seed=2), 200.0)
    stats = microstate_stats(result["maps"], result["map_epoch"], result["map_offset"], unit_maps(np.eye(4, 19) + 0.01))
    targets, agg = recording_targets(result["csd"], result["wpli"], result["plv"], stats)
    columns = target_columns()
    assert len(columns) == len(targets) == 773
    assert np.isfinite(targets).all()
    inputs = montage_inputs(agg[None], list(range(19)))[0]
    assert len(input_columns(list(range(19)))) == len(inputs)
    assert np.allclose(inputs[:19 * 14], targets[:19 * 14], rtol=1e-4, atol=1e-5)
    assert len(input_columns([3, 6, 13, 16])) == montage_inputs(agg[None], [3, 6, 13, 16]).shape[1] == 4 * 14 + 6 * 15
    assert len(input_columns([3, 6, 13, 16], "first")) == montage_inputs(agg[None], [3, 6, 13, 16], "first").shape[1] == 3 * 14 + 3 * 15
    families = {family for family, _ in columns}
    assert families == {"spectral", "functional", "directed", "microstate", "graph", "topography"}


def test_graph_metrics_on_known_networks() -> None:
    complete = np.ones((1, 19, 19))
    clustering, efficiency, heterogeneity = graph_metrics(complete)[0]
    assert abs(clustering - 1) < 1e-9 and abs(efficiency - 1) < 1e-9 and heterogeneity < 1e-9
    modules = np.full((19, 19), 0.05)
    modules[:9, :9] = 1.0
    modules[9:, 9:] = 1.0
    weak = graph_metrics(modules[None])[0]
    assert weak[0] < 0.6 and weak[1] < 0.7 and weak[2] > 0.02
    ring = np.zeros((19, 19))
    for i in range(19):
        ring[i, (i + 1) % 19] = ring[(i + 1) % 19, i] = 1.0
    assert graph_metrics(ring[None])[0][0] == 0.0          # no triangles
    assert abs(graph_metrics(ring[None])[0][1] - np.mean([1 / min(d, 19 - d) for d in range(1, 19)])) < 1e-9


def test_phase_slope_index_sign_follows_the_delay() -> None:
    rng = np.random.default_rng(3)
    n = 310 * 200
    driver = signal.sosfiltfilt(signal.butter(2, [5, 25], btype="band", fs=200.0, output="sos"), rng.normal(0, 60.0, size=n))
    data = rng.normal(0, 2.0, size=(19, n))
    data[4] += driver
    data[14] += np.roll(driver, 3)        # Pz receives Fz 15 ms later
    psi = phase_slope_index(analyse(data, 200.0)["csd"])
    alpha, beta = BAND_NAMES.index("alpha"), BAND_NAMES.index("beta")
    assert psi[alpha, 4, 14] > 0.02 and psi[beta, 4, 14] > 0.02
    assert np.allclose(psi, -psi.transpose(0, 2, 1), atol=1e-6)
    assert abs(psi[alpha, 0, 1]) < psi[alpha, 4, 14] / 4


def test_phase_slope_term_of_a_montage_has_the_sign_of_the_phase_slope_index() -> None:
    rng = np.random.default_rng(5)
    n = 310 * 200
    driver = signal.sosfiltfilt(signal.butter(2, [5, 25], btype="band", fs=200.0, output="sos"), rng.normal(0, 60.0, size=n))
    data = rng.normal(0, 2.0, size=(19, n))
    data[4] += driver
    data[14] += np.roll(driver, 3)        # Pz receives Fz 15 ms later
    agg = aggregate_csd(analyse(data, 200.0)["csd"])
    alpha, beta = BAND_NAMES.index("alpha"), BAND_NAMES.index("beta")
    full = band_phase_slope(agg[None])[0]
    assert full[alpha, 4, 14] > 0.01 and full[beta, 4, 14] > 0.01
    assert np.allclose(full, -full.transpose(0, 2, 1), atol=1e-6)
    assert abs(full[alpha, 0, 1]) < full[alpha, 4, 14] / 4
    # a montage of Fp1, Fz, Pz keeps the direction, whether referenced to Fp1 or to its own average
    bipolar = band_phase_slope(rereference(agg, [0, 4, 14], mode="first")[None])[0]
    assert bipolar[alpha, 0, 1] > 0.01 and bipolar[beta, 0, 1] > 0.01
    average = band_phase_slope(rereference(agg, [0, 4, 14])[None])[0]
    assert average[alpha, 1, 2] > 0.01 and average[beta, 1, 2] > 0.01
    names = input_columns([0, 4, 14])
    values = montage_inputs(agg[None], [0, 4, 14])[0]
    assert values[names.index("slope_alpha.Fz~Pz")] > 0.01


def test_microstate_templates_and_statistics() -> None:
    rng = np.random.default_rng(4)
    x, y = POSITIONS[:, 0], POSITIONS[:, 1]
    truth = unit_maps(np.stack([x + y, -x + y, y, -(x ** 2 + (y - 0.25) ** 2)]))
    labels = rng.integers(0, 4, size=20000)
    maps = truth[labels] * rng.uniform(2, 10, size=(20000, 1)) * rng.choice([-1, 1], size=(20000, 1)) + rng.normal(0, 0.15, size=(20000, 19))
    templates, gev = fit_templates(maps, n_init=5)
    assert gev > 0.9
    assert np.all(np.abs(np.sum(templates * truth, axis=1)) > 0.97)   # recovered and in the order A-D

    # one epoch of 2 s: state A for 100 ms, B for 300 ms, repeated; peaks every 20 ms
    offsets = np.arange(2, 400, 4)
    sequence = np.where((offsets // 20) % 4 == 0, 0, 1)
    epoch_maps = truth[sequence] * 5.0
    stats = microstate_stats(np.tile(epoch_maps, (3, 1)), np.repeat(np.arange(3), len(offsets)), np.tile(offsets, 3), truth)
    duration, coverage, occurrence = stats[0:4], stats[4:8], stats[8:12]
    assert abs(duration[0] - 100) < 1 and abs(duration[1] - 300) < 1 and duration[2] == 0
    assert abs(coverage[0] - 0.25) < 0.01 and abs(coverage[1] - 0.75) < 0.01
    assert abs(occurrence[0] - 2.5) < 0.01 and abs(occurrence[1] - 2.5) < 0.01
    transitions = stats[12:24]          # AB AC AD BA BC BD ...
    assert transitions[0] == 1.0 and transitions[3] == 1.0 and transitions[1] == 0.0
    assert abs(stats[24] - 1.0) < 1e-6


def test_names_follow_the_standard_order() -> None:
    assert STANDARD_19[8] == "C3" and STANDARD_19[13] == "P3"
    assert input_columns([8, 13])[0] == "C3.logpow_delta" and input_columns([8, 13], "first")[0] == "P3-C3.logpow_delta"
