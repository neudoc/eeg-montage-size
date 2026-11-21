"""Criterion 2: how much of the 19-channel scalp potential a reduced montage reproduces.

A device with k electrodes records the potential differences among them (k-1 independent
derivations). For every frequency band, those derivations are mapped linearly onto the 19
average-referenced channels; the map is estimated from the pooled band covariance of the
training patients and scored on patients it has not seen:

    covariance of a recording in a band   C = Re(band cross-spectrum), divided by its trace
    derivations of montage S              x = D y_S,   D = (k-1, k) orthonormal, rows sum to zero
    map                                   W = P[:, S] D' (D P[S, S] D')^-1        (P pooled over training recordings)
    unexplained fraction of held-out Q    tr(M Q M'),  M = I - W D E_S
    score                                 1 - mean over the five bands

Nothing outside the montage enters x, the result does not depend on which electrode a device
uses as reference (any full set of derivations spans the same signals), and because the
residual is linear in Q, a whole partition is scored from its pooled covariance, so every
montage of every size can be evaluated.

    python signal_criterion.py                         exhaustive search, sizes 2-19
    python signal_criterion.py robustness --montage F3-F4-P3-T6
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from montage_search import HERE, indices, load_dataset, names

OUT = HERE / "work" / "results_p1"
BANDS = ("delta", "theta", "alpha", "beta", "gamma")


# ---------------------------------------------------------------- core

def contrasts(k: int) -> np.ndarray:
    """(k-1, k) orthonormal rows that sum to zero: every potential difference among k electrodes is a combination of them."""
    out = np.zeros((k - 1, k))
    for i in range(1, k):
        out[i - 1, :i] = 1.0 / np.sqrt(i * (i + 1))
        out[i - 1, i] = -i / np.sqrt(i * (i + 1))
    return out


def weights(pooled: np.ndarray, subset, derivations: np.ndarray | None = None) -> np.ndarray:
    """(bands, 19, k-1) least-squares maps from the montage derivations to the 19 channels. pooled: (bands, 19, 19)."""
    s = list(subset)
    d = contrasts(len(s)) if derivations is None else derivations
    cross = pooled[:, :, s] @ d.T
    return cross @ np.linalg.inv(d @ pooled[:, s][:, :, s] @ d.T)


def residual_matrix(w: np.ndarray, subset, derivations: np.ndarray | None = None) -> np.ndarray:
    """M = I - W D E_S for one band; the unexplained fraction of a covariance Q with unit trace is sum((M @ Q) * M)."""
    s = list(subset)
    d = contrasts(len(s)) if derivations is None else derivations
    m = np.eye(19)
    m[:, s] -= w @ d
    return m


def recording_residuals(cov: np.ndarray, w: np.ndarray, subset, signal_from=None) -> np.ndarray:
    """Unexplained fraction per recording and band. cov: (n, bands, 19, 19) with unit traces; w from weights().

    `signal_from` lists the electrodes whose signals are actually fed to the map (same slots as `subset`);
    it differs from `subset` only when an electrode has been misplaced.
    """
    out = np.empty(cov.shape[:2])
    for band in range(cov.shape[1]):
        m = residual_matrix(w[band], subset if signal_from is None else signal_from)
        out[:, band] = np.einsum("ik,nkj,ij->n", m, cov[:, band], m)
    return out


def score_subsets(pooled_fit: np.ndarray, pooled_score: np.ndarray, k: int, chunk: int = 20000) -> dict[str, np.ndarray]:
    """Every montage of k electrodes: unexplained fraction per band and score = 1 - mean over bands.

    `score` weights the channels by their variance (fraction of the total potential variance explained).
    `score_equal` is the sensitivity variant in which every channel counts equally (mean over the 19
    channels of the fraction of that channel's variance explained), so that high-amplitude sites such as
    the frontal pole do not dominate.
    """
    subsets = np.array(list(combinations(range(19), k)))
    d = contrasts(k)
    residual = np.empty((len(subsets), pooled_fit.shape[0]))
    residual_equal = np.empty_like(residual)
    for start in range(0, len(subsets), chunk):
        part = subsets[start:start + chunk]
        columns = np.broadcast_to(part[:, None, :], (len(part), 19, k))
        for band in range(pooled_fit.shape[0]):
            p, q = pooled_fit[band], pooled_score[band]
            cross = p[:, part].transpose(1, 0, 2) @ d.T                       # (n, 19, k-1)
            inner = d @ p[part[:, :, None], part[:, None, :]] @ d.T            # (n, k-1, k-1)
            update = (cross @ np.linalg.inv(inner)) @ d                        # (n, 19, k)
            m = np.broadcast_to(np.eye(19), (len(part), 19, 19)).copy()
            np.put_along_axis(m, columns, np.take_along_axis(m, columns, axis=2) - update, axis=2)
            per_channel = np.einsum("nij,nij->ni", m @ q, m)
            residual[start:start + len(part), band] = per_channel.sum(axis=1)
            residual_equal[start:start + len(part), band] = (per_channel / np.diag(q)).mean(axis=1)
    return {"subsets": subsets, "band_residual": residual, "score": 1.0 - residual.mean(axis=1),
            "score_equal": 1.0 - residual_equal.mean(axis=1)}


# ---------------------------------------------------------------- data

def load():
    """Dataset (manifest rows in feature order) and trace-normalised band covariances (N, 5, 19, 19)."""
    data = load_dataset()
    cov = np.real(np.asarray(data.agg[:, :5])).astype(np.float64)
    cov /= np.trace(cov, axis1=2, axis2=3)[:, :, None, None]
    return data, cov


def pooled(cov: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return cov[np.sort(rows)].mean(axis=0)


def bootstrap_weights(groups: list[str], n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """(n_boot + 1, n_rows) resampling weights by patient; row 0 is the original sample."""
    labels, inverse = np.unique(np.array(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.ones((n_boot + 1, len(labels)))
    for b in range(1, n_boot + 1):
        counts[b] = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
    return counts[:, inverse]


def scores_from(residuals: np.ndarray, boot: np.ndarray) -> np.ndarray:
    """Score for every bootstrap replicate from per-recording residuals (n, bands)."""
    return 1.0 - (boot @ residuals.mean(axis=1)) / boot.sum(axis=1)


def interval(values: np.ndarray) -> dict[str, float]:
    return {"value": round(float(values[0]), 4), "ci_low": round(float(np.percentile(values[1:], 2.5)), 4),
            "ci_high": round(float(np.percentile(values[1:], 97.5)), 4)}


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path.name, len(rows), flush=True)


# ---------------------------------------------------------------- search

def search() -> None:
    data, cov = load()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    p_fit, p_val = pooled(cov, train), pooled(cov, val)
    boot = bootstrap_weights([data.meta[i]["patient"] for i in test])
    test_cov = cov[test]
    rows, previous = [], None
    for k in range(2, 20):
        table = score_subsets(p_fit, p_val, k)
        order = np.argsort(-table["score"])
        if k == 4:
            write(OUT / "signal_exhaustive_k4.csv",
                  [{"montage": names(table["subsets"][i]), "score": round(float(table["score"][i]), 5),
                    "score_equal": round(float(table["score_equal"][i]), 5),
                    **{f"residual_{band}": round(float(table["band_residual"][i, b]), 5) for b, band in enumerate(BANDS)}} for i in order])
        best = [int(e) for e in table["subsets"][order[0]]]
        residuals = recording_residuals(test_cov, weights(p_fit, best), best)
        values = scores_from(residuals, boot)
        equal = int(np.argmax(table["score_equal"]))
        row = {"k": k, "montage": names(best), "n_montages": len(order), "val_score": round(float(table["score"][order[0]]), 5),
               "val_score_equal": round(float(table["score_equal"][order[0]]), 5),
               "best_equal_montage": names(table["subsets"][equal]), "best_equal_score": round(float(table["score_equal"][equal]), 5),
               **{f"test_{key}": value for key, value in interval(values).items()},
               **{f"test_{band}": round(float(1.0 - residuals[:, b].mean()), 4) for b, band in enumerate(BANDS)}}
        if previous is not None:
            row.update({f"gain_{key}": value for key, value in interval(values - previous).items()})
        previous = values
        rows.append(row)
        print(k, row["montage"], "val", row["val_score"], "test", row["test_value"], flush=True)
    write(OUT / "signal_by_k.csv", rows)


# ---------------------------------------------------------------- robustness

def robustness(montage: str) -> None:
    from evaluate_montages import SOURCE_GROUPS

    data, cov = load()
    subset = indices(montage)
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    patient = lambda rows: [data.meta[i]["patient"] for i in rows]
    w = weights(pooled(cov, train), subset)

    def score(rows: np.ndarray, w_used=None, montage_used=None) -> dict[str, float]:
        rows = np.sort(np.asarray(rows))
        residuals = recording_residuals(cov[rows], w if w_used is None else w_used, subset if montage_used is None else montage_used)
        return interval(scores_from(residuals, bootstrap_weights(patient(rows))))

    out = [{"analysis": "all test patients", "group": "", "n_recordings": len(test), "montage": montage, **score(test)}]
    for group, sources in SOURCE_GROUPS.items():
        part = np.array([i for i in test if data.meta[i]["source"] in sources])
        out.append({"analysis": "test patients of the source", "group": group, "n_recordings": len(part), "montage": montage, **score(part)})
    for group, sources in SOURCE_GROUPS.items():
        other = lambda rows: np.array([i for i in rows if data.meta[i]["source"] not in sources])
        held = data.rows(source=set(sources), split={"train", "val", "test"})
        p_fit, p_sel = pooled(cov, other(train)), pooled(cov, other(val))
        table = score_subsets(p_fit, p_sel, len(subset))
        order = np.argsort(-table["score"])
        ranking = [names(table["subsets"][i]) for i in order]
        winner = indices(ranking[0])
        out.append({"analysis": "source withheld from fitting", "group": group, "n_recordings": len(held), "montage": montage,
                    "rank_without_source": ranking.index(montage) + 1, **score(held, weights(p_fit, subset))})
        out.append({"analysis": "source withheld; montage chosen without it", "group": group, "n_recordings": len(held), "montage": ranking[0],
                    "rank_without_source": 1, **score(held, weights(p_fit, winner), winner)})
    natus = {"heukseok_natus", "gwangmyeong_natus"}
    early = np.array([i for i in train if data.meta[i]["source"] in natus and data.meta[i]["year"] and int(data.meta[i]["year"]) <= 2023])
    late = np.array([i for i in test if data.meta[i]["source"] in natus and data.meta[i]["year"] and int(data.meta[i]["year"]) >= 2025])
    out.append({"analysis": "fitted on recordings up to 2023, tested on 2025-2026", "group": f"fit {len(early)}", "n_recordings": len(late),
                "montage": montage, **score(late, weights(pooled(cov, early), subset))})

    with (HERE / "work" / "demographics.csv").open(newline="", encoding="utf-8") as handle:
        demo = {row["rec_id"]: row for row in csv.DictReader(handle)}
    with (HERE / "work" / "extract_log.csv").open(newline="", encoding="utf-8") as handle:
        window = {row["rec_id"]: (int(row["n_clean"]) * 2, float(row["window_start_s"])) for row in csv.DictReader(handle) if row["status"] == "ok"}
    groups: dict[str, list[int]] = defaultdict(list)
    for i in test:
        rec = data.meta[i]["rec_id"]
        age = demo.get(rec, {}).get("age", "")
        if age:
            years = float(age)
            groups["age under 18" if years < 18 else "age 18-39" if years < 40 else "age 40-64" if years < 65 else "age 65-79" if years < 80 else "age 80 or older"].append(i)
        sex = demo.get(rec, {}).get("sex", "")
        if sex:
            groups["female" if sex == "F" else "male"].append(i)
        seconds, start = window[rec]
        groups["artifact-free 60 s" if seconds == 60 else "artifact-free 50-58 s"].append(i)
        groups["window from 30 s" if start == 30 else "window from 32-118 s" if start < 120 else "window from 120 s or later"].append(i)
    for label in ("age under 18", "age 18-39", "age 40-64", "age 65-79", "age 80 or older", "female", "male",
                  "artifact-free 60 s", "artifact-free 50-58 s", "window from 30 s", "window from 32-118 s", "window from 120 s or later"):
        out.append({"analysis": "subgroup of test patients", "group": label, "n_recordings": len(groups[label]), "montage": montage, **score(groups[label])})
    write(OUT / "signal_robustness.csv", out)

    # stability: patients of the training and validation partitions re-divided 75/25, 100 times
    keep = np.r_[train, val]
    patients = sorted({data.meta[i]["patient"] for i in keep})
    owner = np.array([data.meta[i]["patient"] for i in keep])
    winners, electrodes, ranks = Counter(), Counter(), []
    for seed in range(1, 101):
        shuffled = patients.copy()
        random.Random(seed).shuffle(shuffled)
        held = np.isin(owner, shuffled[:len(shuffled) // 4])
        table = score_subsets(pooled(cov, keep[~held]), pooled(cov, keep[held]), len(subset))
        ranking = [names(table["subsets"][i]) for i in np.argsort(-table["score"])]
        winners[ranking[0]] += 1
        electrodes.update(ranking[0].split("-"))
        ranks.append(ranking.index(montage) + 1)
    rows = [{"item": "re-divisions", "value": 100}, {"item": f"{montage} chosen", "value": winners[montage]},
            {"item": f"{montage} rank: median (maximum)", "value": f"{np.median(ranks):.0f} ({max(ranks)})"}]
    rows += [{"item": f"chosen montage: {name}", "value": count} for name, count in winners.most_common()]
    rows += [{"item": f"electrode {name} in the chosen montage", "value": count} for name, count in electrodes.most_common()]
    write(OUT / "signal_stability.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="search", choices=["search", "robustness"])
    parser.add_argument("--montage", default="F3-F4-P3-T6")
    args = parser.parse_args()
    if args.command == "search":
        search()
    else:
        robustness(args.montage)


if __name__ == "__main__":
    main()
