"""The signal-reproduction score must equal an ordinary least-squares regression done on the signals themselves."""
from __future__ import annotations

import numpy as np

from signal_criterion import contrasts, recording_residuals, residual_matrix, score_subsets, weights


def covariances(seed: int = 0, n: int = 4000):
    """Two sets of 19-channel average-referenced samples sharing one mixing matrix, and their trace-normalised covariances."""
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(19, 6))
    out = []
    for _ in range(2):
        y = rng.normal(size=(n, 6)) @ mixing.T + 0.3 * rng.normal(size=(n, 19))
        y -= y.mean(axis=1, keepdims=True)
        cov = y.T @ y / n
        out.append((y, cov / np.trace(cov)))
    return out


def test_matches_time_domain_least_squares() -> None:
    (y_fit, p), (y_new, q) = covariances()
    subset = [3, 5, 13, 16]
    d = contrasts(4)
    assert np.allclose(d @ np.ones(4), 0) and np.allclose(d @ d.T, np.eye(3))
    x_fit, x_new = y_fit[:, subset] @ d.T, y_new[:, subset] @ d.T
    beta = np.linalg.lstsq(x_fit, y_fit, rcond=None)[0]
    expected = ((y_new - x_new @ beta) ** 2).sum() / (y_new ** 2).sum()
    m = residual_matrix(weights(p[None], subset)[0], subset)
    assert abs(np.sum((m @ q) * m) - expected) < 1e-9


def test_all_electrodes_reproduce_everything_and_reference_is_irrelevant() -> None:
    (_, p), (_, q) = covariances(1)
    full = list(range(19))
    m = residual_matrix(weights(p[None], full)[0], full)
    assert abs(np.sum((m @ q) * m)) < 1e-9
    # the same montage described as "the others against the first electrode" spans the same signals
    subset = [0, 4, 14, 17]
    first = np.array([[-1.0, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])
    a = residual_matrix(weights(p[None], subset)[0], subset)
    b = residual_matrix(weights(p[None], subset, derivations=first)[0], subset, derivations=first)
    assert np.allclose(a, b, atol=1e-9)


def test_exhaustive_scores_equal_single_evaluations() -> None:
    (_, p), (_, q) = covariances(2)
    p5, q5 = np.stack([p] * 5), np.stack([q] * 5)
    table = score_subsets(p5, q5, 3)
    assert len(table["subsets"]) == 969 and table["band_residual"].shape == (969, 5)
    i = int(np.flatnonzero((table["subsets"] == [2, 9, 16]).all(axis=1))[0])
    m = residual_matrix(weights(p5, [2, 9, 16])[0], [2, 9, 16])
    assert abs(table["band_residual"][i, 0] - np.sum((m @ q) * m)) < 1e-9
    assert abs(table["score"][i] - (1 - table["band_residual"][i].mean())) < 1e-12
    # channel-equalised variant: mean over channels of 1 - residual variance / variance of the channel
    channel = 1 - np.einsum("ij,ij->i", m @ q, m) / np.diag(q)
    assert abs(table["score_equal"][i] - channel.mean()) < 1e-9


def test_recording_residuals_average_to_the_pooled_residual() -> None:
    (_, p), _ = covariances(3)
    rng = np.random.default_rng(4)
    recordings = []
    for _ in range(6):
        y = rng.normal(size=(500, 19))
        y -= y.mean(axis=1, keepdims=True)
        cov = y.T @ y / len(y)
        recordings.append(np.stack([cov / np.trace(cov)] * 5))
    cov = np.stack(recordings)                      # (6, 5, 19, 19)
    subset = [1, 7, 12, 18]
    w = weights(np.stack([p] * 5), subset)
    per_recording = recording_residuals(cov, w, subset)
    assert per_recording.shape == (6, 5)
    m = residual_matrix(w[0], subset)
    pooled_q = cov[:, 0].mean(axis=0)
    assert abs(per_recording[:, 0].mean() - np.sum((m @ pooled_q) * m)) < 1e-12
