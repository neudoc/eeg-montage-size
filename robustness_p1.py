"""What a four-electrode device loses when an electrode fails or is worn in the wrong place.

Both criteria (feature reconstruction, signal reproduction), test patients, 95% CI by resampling patients.

  electrode drop    each of the four three-electrode montages left when one electrode is lost; the
                    model for those three electrodes is fitted anew (the device knows the electrode is gone)
  displacement      one electrode is worn at a neighbouring 10-20 position
                      unaware  the model fitted for the intended montage is fed the displaced signals
                      refit    the model is fitted for the displaced montage (what a redesign would give)
                    Neighbouring 10-20 positions are several centimetres apart, so this bounds from above
                    the effect of a realistic placement error.

Output: <out>/electrode_drop.csv, <out>/displacement.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluate_montages import N_BOOT, bootstrap_weights, fmt, scores, write
from features import POSITIONS
from montage_search import HERE, Problem, load_dataset, names
from recording_io import STANDARD_19
from signal_criterion import load, pooled, recording_residuals, scores_from, weights

NEIGHBOUR_DISTANCE = 0.63
NEIGHBOURS = {a: {b for j, b in enumerate(STANDARD_19) if j != i and np.linalg.norm(POSITIONS[i] - POSITIONS[j]) <= NEIGHBOUR_DISTANCE}
              for i, a in enumerate(STANDARD_19)}


def displaced(montage: list[str]) -> list[tuple[str, str, list[str]]]:
    """(electrode, neighbour it is moved to, montage with that slot replaced) for every neighbour outside the montage."""
    return [(old, new, [new if name == old else name for name in montage])
            for old in montage for new in sorted(NEIGHBOURS[old], key=STANDARD_19.index) if new not in montage]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--montage", required=True)
    parser.add_argument("--out", type=Path, default=HERE / "work" / "results_p1")
    args = parser.parse_args()
    data, cov = load()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    boot = bootstrap_weights([data.meta[i]["patient"] for i in test], N_BOOT)
    problem = Problem(data, train, val)
    montage = sorted(args.montage.split("-"), key=STANDARD_19.index)
    slots = [STANDARD_19.index(name) for name in montage]
    y = problem.standardise(test)

    # ---- the intended montage
    alpha = problem.evaluate(slots)["alpha"]
    scale, values, vectors, projected = problem.fit(slots)
    coefficients = projected / (values[:, None] + problem.alpha_vector(alpha)[None, :])

    def feature_score(order: list[int]) -> np.ndarray:
        """Composite when the model of the intended montage receives the signals of the electrodes in `order`."""
        x, _ = problem.inputs(order, test, scale)
        return scores(problem, (y - (x @ vectors) @ coefficients) ** 2, y, boot)["composite"]

    def refit_feature(subset: list[int]) -> np.ndarray:
        best = problem.evaluate(sorted(subset))["alpha"]
        return scores(problem, (y - problem.predict(sorted(subset), test, best)) ** 2, y, boot)["composite"]

    p_fit, test_cov = pooled(cov, train), cov[np.sort(test)]
    w = weights(p_fit, slots)

    def signal_score(order: list[int]) -> np.ndarray:
        return scores_from(recording_residuals(test_cov, w, slots, signal_from=order), boot)

    def refit_signal(subset: list[int]) -> np.ndarray:
        subset = sorted(subset)
        return scores_from(recording_residuals(test_cov, weights(p_fit, subset), subset), boot)

    base_feature, base_signal = feature_score(slots), signal_score(slots)
    print(args.montage, "feature", fmt(base_feature), "signal", fmt(base_signal), flush=True)

    def columns(prefix: str, values_: np.ndarray, base: np.ndarray) -> dict[str, float]:
        out = {f"{prefix}_{key}": value for key, value in fmt(values_).items()}
        out.update({f"{prefix}_change_{key}": value for key, value in fmt(values_ - base).items()})
        return out

    # ---- one electrode lost
    rows = [{"removed": "none", "montage": names(slots), **columns("feature", base_feature, base_feature), **columns("signal", base_signal, base_signal)}]
    for removed in slots:
        rest = [e for e in slots if e != removed]
        rows.append({"removed": STANDARD_19[removed], "montage": names(rest), **columns("feature", refit_feature(rest), base_feature),
                     **columns("signal", refit_signal(rest), base_signal)})
        print("drop", rows[-1]["removed"], rows[-1]["feature_value"], rows[-1]["signal_value"], flush=True)
    write(args.out / "electrode_drop.csv", rows)

    # ---- one electrode worn at a neighbouring position
    rows = []
    for old, new, moved in displaced(montage):
        order = [STANDARD_19.index(name) for name in moved]
        rows.append({"electrode": old, "worn_at": new, "montage": "-".join(moved),
                     **columns("feature_unaware", feature_score(order), base_feature), **columns("feature_refit", refit_feature(order), base_feature),
                     **columns("signal_unaware", signal_score(order), base_signal), **columns("signal_refit", refit_signal(order), base_signal)})
        print("move", old, "->", new, rows[-1]["feature_unaware_value"], rows[-1]["feature_refit_value"],
              rows[-1]["signal_unaware_value"], rows[-1]["signal_refit_value"], flush=True)
    write(args.out / "displacement.csv", rows)


if __name__ == "__main__":
    main()
