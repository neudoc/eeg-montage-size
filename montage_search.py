"""Stage C: score reduced montages by how well they recover the full-montage features.

For a montage S (electrodes re-referenced to their own average):
    inputs   X_S  = montage_inputs(...)                (per-electrode spectra, per-pair coherence)
    model    ridge regression X_S -> all full-montage targets, fitted on training patients
    score    R^2 of every target on held-out patients; the mean R^2 within each feature
             family; composite = unweighted mean of the six family scores
The ridge penalty is chosen per montage and per feature family from a small grid on the
same held-out patients used for montage selection; reported performance comes from the
untouched test patients (evaluate_montages.py).

Search: exhaustive for k <= 5, then forward selection, backward elimination and
pairwise-swap refinement for larger k.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from features import montage_inputs
from recording_io import STANDARD_19

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
CLIP = 6.0
FAMILIES = ("spectral", "functional", "directed", "microstate", "graph", "topography")
HERE = Path(__file__).resolve().parent


@dataclass
class Dataset:
    agg: np.ndarray            # (N, 10, 19, 19) memmap
    targets: np.ndarray        # (N, T)
    family_of: list[str]       # per target
    meta: list[dict[str, str]]  # per row: manifest fields

    def rows(self, **conditions) -> np.ndarray:
        """Row numbers whose manifest fields are in the given collections."""
        keep = [i for i, row in enumerate(self.meta) if all(row[key] in allowed for key, allowed in conditions.items())]
        return np.array(keep, dtype=np.int64)


def load_dataset(work: Path = HERE / "work", manifest: Path = HERE / "manifest") -> Dataset:
    features = work / "features"
    with (manifest / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        by_id = {row["rec_id"]: row for row in csv.DictReader(handle)}
    with (features / "index.csv").open(newline="", encoding="utf-8") as handle:
        meta = [by_id[row["rec_id"]] for row in csv.DictReader(handle)]
    with (features / "target_columns.csv").open(newline="", encoding="utf-8") as handle:
        family_of = [row["family"] for row in csv.DictReader(handle)]
    return Dataset(np.load(features / "agg.npy", mmap_mode="r"), np.load(features / "targets.npy", mmap_mode="r"), family_of, meta)


def take(agg: np.ndarray, rows: np.ndarray, subset: list[int]) -> np.ndarray:
    """agg[rows][:, :, subset][:, :, :, subset] without copying the other electrodes."""
    s = np.asarray(subset)
    return np.asarray(agg[rows[:, None, None, None], np.arange(agg.shape[1])[None, :, None, None], s[None, None, :, None], s[None, None, None, :]])


class Problem:
    """Fit on `fit_rows`, score on `score_rows`."""

    def __init__(self, data: Dataset, fit_rows: np.ndarray, score_rows: np.ndarray, mode: str = "average"):
        self.data, self.fit_rows, self.score_rows, self.mode = data, np.sort(fit_rows), np.sort(score_rows), mode
        y_fit = np.asarray(data.targets[self.fit_rows], dtype=np.float64)
        y_score = np.asarray(data.targets[self.score_rows], dtype=np.float64)
        self.y_mean = y_fit.mean(axis=0)
        self.y_sd = y_fit.std(axis=0)
        self.valid = self.y_sd > 1e-9
        self.y_sd[~self.valid] = 1.0
        self.y_fit = np.clip((y_fit - self.y_mean) / self.y_sd, -CLIP, CLIP)
        self.y_score = np.clip((y_score - self.y_mean) / self.y_sd, -CLIP, CLIP)
        self.y_fit32 = np.ascontiguousarray(self.y_fit, dtype=np.float32)      # X'Y of the fit is the costly step
        self.yy_score = (self.y_score ** 2).sum(axis=0)
        self.sst_score = ((self.y_score - self.y_score.mean(axis=0)) ** 2).sum(axis=0)
        self.family_index = {family: np.array([i for i, f in enumerate(data.family_of) if f == family and self.valid[i]]) for family in FAMILIES}

    def inputs(self, subset: list[int], rows: np.ndarray, scale: tuple[np.ndarray, np.ndarray] | None = None):
        full = list(range(19)) if len(subset) == 19 else None
        agg = np.asarray(self.data.agg[rows]) if full else take(self.data.agg, rows, subset)
        x = montage_inputs(agg, list(range(len(subset))), self.mode).astype(np.float64)
        if scale is None:
            mean, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-9] = np.inf
            scale = (mean, sd)
        return np.clip((x - scale[0]) / scale[1], -CLIP, CLIP), scale

    def fit(self, subset: list[int]):
        """Returns (scale, eigenvalues, eigenvectors, projected X'Y) for the ridge path."""
        x, scale = self.inputs(subset, self.fit_rows)
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        values, vectors = np.linalg.eigh((x32.T @ x32).astype(np.float64))
        return scale, values, vectors, vectors.T @ (x32.T @ self.y_fit32).astype(np.float64)

    def r2(self, y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        sse = ((y - prediction) ** 2).sum(axis=0)
        sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
        return 1.0 - sse / np.maximum(sst, 1e-12)

    def summarise(self, r2: np.ndarray) -> dict[str, float]:
        scores = {family: float(r2[index].mean()) for family, index in self.family_index.items()}
        scores["composite"] = float(np.mean([scores[family] for family in FAMILIES]))
        return scores

    def evaluate(self, subset: list[int]) -> dict[str, float]:
        scale, values, vectors, projected = self.fit(subset)
        x, _ = self.inputs(subset, self.score_rows, scale)
        rotated = x @ vectors
        gram, cross = rotated.T @ rotated, rotated.T @ self.y_score
        best: dict[str, float] = {}
        chosen: dict[str, float] = {}
        for alpha in ALPHAS:
            # squared error of every target without forming the predictions: y'y - 2 b'X'y + b'X'Xb
            coefficients = projected / (values + alpha)[:, None]
            sse = self.yy_score - 2.0 * (coefficients * cross).sum(axis=0) + (coefficients * (gram @ coefficients)).sum(axis=0)
            scores = self.summarise(1.0 - sse / np.maximum(self.sst_score, 1e-12))
            for family in FAMILIES:            # each feature family keeps the penalty that suits it
                if family not in best or scores[family] > best[family]:
                    best[family], chosen[family] = scores[family], alpha
        best["composite"] = float(np.mean([best[family] for family in FAMILIES]))
        return {**best, "alpha": "/".join(str(chosen[family]) for family in FAMILIES)}

    def alpha_vector(self, alpha) -> np.ndarray:
        """Penalty of every target from a single value or from 'a/b/c/d/e/f' (one per family, in FAMILIES order)."""
        parts = [float(part) for part in str(alpha).split("/")]
        out = np.full(self.data.targets.shape[1], parts[0])
        if len(parts) == len(FAMILIES):
            for family, value in zip(FAMILIES, parts):
                out[self.family_index[family]] = value
        return out

    def predict(self, subset: list[int], rows: np.ndarray, alpha) -> np.ndarray:
        """Standardised predictions for arbitrary rows (model fitted on fit_rows)."""
        scale, values, vectors, projected = self.fit(subset)
        x, _ = self.inputs(subset, np.asarray(rows), scale)
        return (x @ vectors) @ (projected / (values[:, None] + self.alpha_vector(alpha)[None, :]))

    def standardise(self, rows: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(self.data.targets[rows], dtype=np.float64) - self.y_mean) / self.y_sd, -CLIP, CLIP)


def names(subset) -> str:
    return "-".join(STANDARD_19[i] for i in sorted(subset))


def indices(text: str) -> list[int]:
    return sorted(STANDARD_19.index(name) for name in text.split("-"))


# ---------------------------------------------------------------- parallel evaluation

_PROBLEM: dict[tuple, Problem] = {}


def split_rows(data: Dataset, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows used to fit and to score during the search.

    config keys: sources (list or None), resplit (int or None), mode.
    Default: fit on the 'train' partition and score on 'val'. With resplit=r the
    patients of train+val are re-divided 75/25 with seed r (test is never touched).
    """
    sources = config.get("sources")
    keep = [i for i, row in enumerate(data.meta) if row["split"] in ("train", "val") and (not sources or row["source"] in sources)]
    if config.get("resplit") is None:
        fit = [i for i in keep if data.meta[i]["split"] == "train"]
        score = [i for i in keep if data.meta[i]["split"] == "val"]
    else:
        patients = sorted({data.meta[i]["patient"] for i in keep})
        random.Random(int(config["resplit"])).shuffle(patients)
        held = set(patients[:len(patients) // 4])
        fit = [i for i in keep if data.meta[i]["patient"] not in held]
        score = [i for i in keep if data.meta[i]["patient"] in held]
    return np.array(fit), np.array(score)


def _problem(config: dict) -> Problem:
    key = (tuple(config.get("sources") or ()), config.get("resplit"), config.get("mode", "average"))
    if key not in _PROBLEM:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        data = load_dataset()
        fit, score = split_rows(data, config)
        _PROBLEM.clear()
        _PROBLEM[key] = Problem(data, fit, score, config.get("mode", "average"))
    return _PROBLEM[key]


def _evaluate_chunk(config: dict, subsets: list[tuple[int, ...]]) -> list[dict[str, object]]:
    problem = _problem(config)
    return [{"montage": names(subset), "k": len(subset), **problem.evaluate(list(subset))} for subset in subsets]


def evaluate_many(config: dict, subsets: list[tuple[int, ...]], jobs: int) -> list[dict[str, object]]:
    from joblib import Parallel, delayed

    if len(subsets) <= 2 or jobs == 1:
        return _evaluate_chunk(config, subsets)
    size = max(1, min(40, len(subsets) // jobs + 1))
    chunks = [subsets[i:i + size] for i in range(0, len(subsets), size)]
    results = Parallel(n_jobs=jobs)(delayed(_evaluate_chunk)(config, chunk) for chunk in chunks)
    return [row for chunk in results for row in chunk]


FIELDS = ["montage", "k", "composite", *FAMILIES, "alpha"]


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: -float(r["composite"])):
            writer.writerow({key: (round(value, 5) if isinstance(value, float) else value) for key, value in row.items()})


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main")
    parser.add_argument("--exhaustive", type=int, nargs="*", default=[], help="montage sizes to search exhaustively")
    parser.add_argument("--greedy", action="store_true", help="forward/backward/swap search for k = 6..19")
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--resplit", type=int, default=None)
    parser.add_argument("--mode", default="average")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    config = {"sources": args.sources, "resplit": args.resplit, "mode": args.mode}
    out = HERE / "work" / "search" / args.tag

    for k in args.exhaustive:
        subsets = list(combinations(range(19), k))
        rows = evaluate_many(config, subsets, args.jobs)
        write_rows(out / f"exhaustive_k{k}.csv", rows)
        best = max(rows, key=lambda r: r["composite"])
        print(f"k={k}: {len(rows)} montages, best {best['montage']} composite {best['composite']:.4f}", flush=True)

    if args.greedy:
        found: dict[int, dict[str, object]] = {}

        def consider(rows: list[dict[str, object]]) -> None:
            for row in rows:
                k = int(row["k"])
                if k not in found or row["composite"] > found[k]["composite"]:
                    found[k] = row

        start_k = 5
        start = read_rows(out / f"exhaustive_k{start_k}.csv")[0]["montage"]
        current = indices(start)
        for k in range(start_k + 1, 20):       # forward selection
            rows = evaluate_many(config, [tuple(sorted(current + [e])) for e in range(19) if e not in current], args.jobs)
            consider(rows)
            current = indices(max(rows, key=lambda r: r["composite"])["montage"])
            print("forward", k, names(current), round(found[k]["composite"], 4), flush=True)
        current = list(range(19))
        for k in range(18, start_k, -1):        # backward elimination
            rows = evaluate_many(config, [tuple(e for e in current if e != drop) for drop in current], args.jobs)
            consider(rows)
            current = indices(max(rows, key=lambda r: r["composite"])["montage"])
            print("backward", k, names(current), round(found[k]["composite"], 4), flush=True)
        for k in range(start_k + 1, 19):        # swap refinement of the best montage of each size
            improved = True
            while improved:
                current = indices(str(found[k]["montage"]))
                swaps = [tuple(sorted([e for e in current if e != out_e] + [in_e])) for out_e in current for in_e in range(19) if in_e not in current]
                before = found[k]["composite"]
                consider(evaluate_many(config, swaps, args.jobs))
                improved = found[k]["composite"] > before + 1e-6
            print("refined", k, found[k]["montage"], round(found[k]["composite"], 4), flush=True)
        write_rows(out / "greedy_k6_19.csv", list(found.values()))


if __name__ == "__main__":
    main()
