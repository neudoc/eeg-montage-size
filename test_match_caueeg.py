import numpy as np

from match_caueeg import best_matches, reduce


def test_same_recording_is_found_despite_shift_and_noise():
    rng = np.random.default_rng(0)
    candidates = rng.standard_normal((30, 12000)).cumsum(axis=1)
    candidates -= candidates.mean(axis=1, keepdims=True)
    # query 0 = candidate 7 shifted by 3.5 s with export noise and inverted polarity; query 1 = unrelated
    shifted = -np.roll(candidates[7], -700) + 0.2 * rng.standard_normal(12000)
    unrelated = rng.standard_normal(12000).cumsum()
    queries = np.stack([reduce(shifted), reduce(unrelated)])
    best, top, second = best_matches(queries, np.stack([reduce(c) for c in candidates]))
    assert best[0] == 7
    assert top[0] > 0.95
    assert second[0] < 0.6
    assert top[1] < 0.6
