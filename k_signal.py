"""Signal-reproduction criterion at every montage size (the search is exhaustive for all sizes).

    python k_signal.py ties        near-ties, electrode frequencies, and montages good by both criteria (sizes 2-5)
    python k_signal.py stability   which montage wins when the training/validation patients are re-divided
    python k_signal.py cross       score of each criterion's best montage under the other criterion

Outputs in work/results_k/: signal_near_ties.csv, signal_electrode_frequency.csv, recommended_by_k.csv,
signal_stability_by_k.csv, cross_criterion_by_k.csv
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter

import numpy as np

from evaluate_montages import best_by_k, write
from montage_search import HERE, indices, names, read_rows
from recording_io import STANDARD_19
from signal_criterion import load, pooled, score_subsets

OUT = HERE / "work" / "results_k"
SIZES = range(2, 19)


def main_tables():
    data, cov = load()
    train, val = (data.rows(split={name}) for name in ("train", "val"))
    return data, cov, train, val


def position(subsets: np.ndarray, montage: str) -> int:
    return int(np.flatnonzero((subsets == np.array(indices(montage))).all(axis=1))[0])


def ties() -> None:
    data, cov, train, val = main_tables()
    p_fit, p_val = pooled(cov, train), pooled(cov, val)
    feature_best = best_by_k()
    near, frequency, recommended = [], [], []
    for k in SIZES:
        table = score_subsets(p_fit, p_val, k)
        score, subsets = table["score"], table["subsets"]
        order = np.argsort(-score)
        best, top = float(score[order[0]]), math.ceil(len(order) / 100)
        near.append({"k": k, "n_montages": len(order), "best": names(subsets[order[0]]), "best_score": round(best, 5),
                     "second": names(subsets[order[1]]), "gap_to_second": round(best - float(score[order[1]]), 5),
                     "within_0.005": int((best - score <= 0.005).sum()), "within_0.010": int((best - score <= 0.010).sum()),
                     "median_all": round(float(np.median(score)), 5), "worst": round(float(score.min()), 5),
                     "top_1pct_n": top, "top_1pct_lowest": round(float(score[order[top - 1]]), 5)})
        counts = np.bincount(subsets[order[:top]].ravel(), minlength=19) / top
        for e, electrode in enumerate(STANDARD_19):
            frequency.append({"k": k, "electrode": electrode, "in_best": int(e in subsets[order[0]]), "share_of_top_1pct": round(float(counts[e]), 3)})
        path = HERE / "work" / "search" / "main" / f"exhaustive_k{k}.csv"
        if path.exists():                          # both criteria are exhaustive: montages in the best 1% of both
            feature = read_rows(path)
            rank_feature = {row["montage"]: i + 1 for i, row in enumerate(feature)}
            rank_signal = {names(subsets[i]): r + 1 for r, i in enumerate(order)}
            both = sorted((m for m in rank_feature if rank_feature[m] <= top and rank_signal[m] <= top),
                          key=lambda m: (rank_feature[m] + rank_signal[m], rank_feature[m]))
            f_rank = np.array([rank_feature[names(s)] for s in subsets])
            s_rank = np.empty(len(order)); s_rank[order] = np.arange(1, len(order) + 1)
            rho = float(np.corrcoef(f_rank, s_rank)[0, 1])
            recommended.append({"k": k, "n_montages": len(order), "top_1pct_n": top, "in_top_1pct_of_both": len(both),
                                "representative": both[0] if both else "", "rank_feature": rank_feature[both[0]] if both else "",
                                "rank_signal": rank_signal[both[0]] if both else "", "members": " ".join(both),
                                "rank_correlation": round(rho, 3),
                                "feature_best": feature[0]["montage"], "feature_best_rank_signal": rank_signal[feature[0]["montage"]],
                                "signal_best": names(subsets[order[0]]), "signal_best_rank_feature": rank_feature[names(subsets[order[0]])]})
        print(k, near[-1]["best"], near[-1]["within_0.010"], flush=True)
    write(OUT / "signal_near_ties.csv", near)
    write(OUT / "signal_electrode_frequency.csv", frequency)
    write(OUT / "recommended_by_k.csv", recommended)


def stability(n_seeds: int, budget: float) -> None:
    started = time.time()
    data, cov, train, val = main_tables()
    keep = np.r_[train, val]
    patients = sorted({data.meta[i]["patient"] for i in keep})
    owner = np.array([data.meta[i]["patient"] for i in keep])
    reference = {int(row["k"]): row["montage"] for row in read_rows(HERE / "work" / "results_p1" / "signal_by_k.csv")}
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for seed in range(1, n_seeds + 1):
        path = parts / f"signal_resplit_{seed}.json"
        if path.exists():
            continue
        if time.time() - started > budget:
            break
        shuffled = patients.copy()
        random.Random(seed).shuffle(shuffled)
        held = np.isin(owner, shuffled[:len(shuffled) // 4])
        p_fit, p_score = pooled(cov, keep[~held]), pooled(cov, keep[held])
        result = {}
        for k in SIZES:
            table = score_subsets(p_fit, p_score, k)
            score = table["score"]
            mine = score[position(table["subsets"], reference[k])]
            result[k] = {"winner": names(table["subsets"][int(np.argmax(score))]), "rank_of_main": int((score > mine).sum()) + 1,
                         "shortfall_of_main": round(float(score.max() - mine), 5)}
        path.write_text(json.dumps(result))
        print("seed", seed, round(time.time() - started), "s", flush=True)
    done = [json.loads(path.read_text()) for path in sorted(parts.glob("signal_resplit_*.json"))]
    rows = []
    for k in SIZES:
        winners = Counter(d[str(k)]["winner"] for d in done)
        ranks = [d[str(k)]["rank_of_main"] for d in done]
        short = [d[str(k)]["shortfall_of_main"] for d in done]
        electrodes = Counter(e for d in done for e in d[str(k)]["winner"].split("-"))
        rows.append({"k": k, "re_divisions": len(done), "main_montage": reference[k], "times_first": winners[reference[k]],
                     "rank_median": float(np.median(ranks)), "rank_max": max(ranks), "shortfall_max": max(short),
                     "distinct_winners": len(winners), "winners": "; ".join(f"{name} x{count}" for name, count in winners.most_common(4)),
                     "electrodes_in_every_winner": " ".join(e for e in STANDARD_19 if electrodes[e] == len(done))})
    write(OUT / "signal_stability_by_k.csv", rows)


def cross() -> None:
    from montage_search import Problem
    from k_measures import ChunkedProblem
    data, cov, train, val = main_tables()
    p_fit, p_val = pooled(cov, train), pooled(cov, val)
    problem = ChunkedProblem(data, train, val)
    feature_best = best_by_k()
    rows = []
    for k in SIZES:
        table = score_subsets(p_fit, p_val, k)
        score, subsets = table["score"], table["subsets"]
        order = np.argsort(-score)
        signal_best, f_best = names(subsets[order[0]]), feature_best[k]["montage"]
        here = position(subsets, f_best)
        feature_of_signal_best = problem.evaluate(indices(signal_best))["composite"]
        rows.append({"k": k, "feature_best": f_best, "feature_best_composite": float(feature_best[k]["composite"]),
                     "feature_best_signal_score": round(float(score[here]), 5), "feature_best_signal_rank": int((score > score[here]).sum()) + 1,
                     "n_montages": len(order), "signal_best": signal_best, "signal_best_score": round(float(score[order[0]]), 5),
                     "signal_best_feature_composite": round(float(feature_of_signal_best), 5),
                     "feature_shortfall_of_signal_best": round(float(feature_best[k]["composite"]) - float(feature_of_signal_best), 5),
                     "signal_shortfall_of_feature_best": round(float(score[order[0]] - score[here]), 5),
                     "shared_electrodes": len(set(signal_best.split("-")) & set(f_best.split("-")))})
        print(rows[-1], flush=True)
    write(OUT / "cross_criterion_by_k.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ties", "stability", "cross"])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budget", type=float, default=1e9)
    args = parser.parse_args()
    {"ties": ties, "cross": cross}.get(args.command, lambda: stability(args.seeds, args.budget))()
