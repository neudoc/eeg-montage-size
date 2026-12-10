"""The search must find the electrodes that actually carry the information."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from features import montage_inputs
from montage_search import FAMILIES, Dataset, Problem, indices, names, split_rows


def synthetic(n: int = 400, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, 15, 19, 6)) + 1j * rng.normal(size=(n, 15, 19, 6))
    agg = np.einsum("nbik,nbjk->nbij", factors, np.conj(factors)).astype(np.complex64)
    informative = montage_inputs(agg, [2, 5, 11])
    informative = (informative - informative.mean(axis=0)) / informative.std(axis=0)
    targets = informative @ rng.normal(size=(informative.shape[1], 60)) + 0.05 * rng.normal(size=(n, 60))
    family_of = [FAMILIES[i % 6] for i in range(60)]
    meta = [{"split": "train" if i < 0.6 * n else "val" if i < 0.8 * n else "test",
             "source": "a" if i % 2 else "b", "patient": f"p{i // 2}"} for i in range(n)]
    return Dataset(agg, targets.astype(np.float32), family_of, meta)


def test_exhaustive_search_recovers_the_informative_electrodes() -> None:
    data = synthetic()
    fit, score = split_rows(data, {})
    assert len(fit) == 240 and len(score) == 80
    problem = Problem(data, fit, score)
    scores = {subset: problem.evaluate(list(subset))["composite"] for subset in combinations(range(19), 3)
              if 2 in subset or len(set(subset) & {5, 11}) == 2 or subset[0] > 15}
    best = max(scores, key=scores.get)
    assert best == (2, 5, 11) and scores[best] > 0.95
    others = [value for subset, value in scores.items() if subset != best]
    assert max(others) < scores[best] - 0.2
    # the fitted model generalises to rows it has never seen
    test_rows = data.rows(split={"test"})
    result = problem.evaluate([2, 5, 11])
    prediction = problem.predict([2, 5, 11], test_rows, result["alpha"])
    assert problem.summarise(problem.r2(problem.standardise(test_rows), prediction))["composite"] > 0.95
    # one penalty per feature domain, and a single value is still accepted
    assert len(result["alpha"].split("/")) == len(FAMILIES)
    assert np.allclose(problem.predict([2, 5, 11], test_rows, 10.0), problem.predict([2, 5, 11], test_rows, "/".join(["10.0"] * 6)))


def test_resplit_keeps_patients_together_and_never_uses_test() -> None:
    data = synthetic()
    fit, score = split_rows(data, {"resplit": 3})
    patients_fit = {data.meta[i]["patient"] for i in fit}
    patients_score = {data.meta[i]["patient"] for i in score}
    assert not patients_fit & patients_score
    assert all(data.meta[i]["split"] != "test" for i in np.r_[fit, score])
    only_a, _ = split_rows(data, {"sources": ["a"]})
    assert {data.meta[i]["source"] for i in only_a} == {"a"}


def test_montage_names_round_trip() -> None:
    assert names([15, 3, 12, 1]) == "Fp2-F3-T5-P4"
    assert indices("Fp2-F3-T5-P4") == [1, 3, 12, 15]
