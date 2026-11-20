import numpy as np

from robustness_p1 import NEIGHBOURS, displaced
from signal_criterion import contrasts, recording_residuals, residual_matrix, weights


def test_neighbour_table() -> None:
    assert all(a in NEIGHBOURS[b] for a, others in NEIGHBOURS.items() for b in others)      # symmetric
    assert NEIGHBOURS["C3"] == {"F3", "T3", "Cz", "P3"}
    assert NEIGHBOURS["Fp1"] == {"Fp2", "F7", "F3", "Fz"}
    assert len(NEIGHBOURS) == 19 and all(len(others) >= 3 for others in NEIGHBOURS.values())


def test_displaced_montages_keep_the_slot_order() -> None:
    moves = displaced(["F3", "F4", "P3", "T6"])
    assert ("F3", "F7", ["F7", "F4", "P3", "T6"]) in moves
    assert all(len(set(montage)) == 4 for _, _, montage in moves)
    assert not any(new in ("F3", "F4", "P3", "T6") for _, new, _ in moves)


def test_feeding_the_intended_electrodes_is_no_displacement() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=(3000, 6)) @ rng.normal(size=(19, 6)).T
    y -= y.mean(axis=1, keepdims=True)
    cov = (y.T @ y / len(y))[None]
    cov = cov / np.trace(cov[0])
    subset = [3, 5, 13, 16]
    w = weights(cov, subset)
    same = recording_residuals(cov[None], w, subset)
    explicit = recording_residuals(cov[None], w, subset, signal_from=subset)
    assert np.allclose(same, explicit)
    moved = recording_residuals(cov[None], w, subset, signal_from=[2, 5, 13, 16])     # F7 worn where F3 should be
    assert moved[0, 0] > same[0, 0]
    m = residual_matrix(w[0], subset)
    expected = np.eye(19)
    expected[:, subset] -= w[0] @ contrasts(4)
    assert np.allclose(m, expected)
