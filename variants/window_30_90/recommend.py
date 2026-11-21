"""Recommended four-electrode layouts: montages that are among the best 1% by BOTH criteria.

Criterion 1 (feature reconstruction): work/search/main/exhaustive_k<k>.csv, column `composite`.
Criterion 2 (signal reproduction):    work/results_p1/signal_exhaustive_k<k>.csv, column `score`.
Both are scores on the validation patients. The representative montage is the member of the
intersection with the best mean rank. If the intersection is empty, the Pareto set (montages
not beaten on both criteria by any other) is what gets reported.

Output: work/results_p1/recommended_k<k>.csv
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from montage_search import HERE, read_rows


def ranks(scores: dict[str, float]) -> dict[str, int]:
    return {name: position + 1 for position, name in enumerate(sorted(scores, key=lambda name: (-scores[name], name)))}


def recommend(feature: dict[str, float], signal: dict[str, float], top: int) -> dict[str, object]:
    rank_feature, rank_signal = ranks(feature), ranks(signal)
    both = sorted((name for name in feature if rank_feature[name] <= top and rank_signal[name] <= top),
                  key=lambda name: (rank_feature[name] + rank_signal[name], rank_feature[name]))
    by_feature = sorted(feature, key=lambda name: rank_feature[name])
    pareto, best_signal = [], -np.inf
    for name in by_feature:                      # walking down criterion 1, keep each montage that improves criterion 2
        if signal[name] > best_signal:
            pareto.append(name)
            best_signal = signal[name]
    return {"both": both, "representative": both[0] if both else None, "pareto": pareto, "rank_feature": rank_feature, "rank_signal": rank_signal}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    args = parser.parse_args()
    feature = {row["montage"]: float(row["composite"]) for row in read_rows(HERE / "work" / "search" / "main" / f"exhaustive_k{args.k}.csv")}
    signal = {row["montage"]: float(row["score"]) for row in read_rows(HERE / "work" / "results_p1" / f"signal_exhaustive_k{args.k}.csv")}
    assert set(feature) == set(signal)
    top = int(len(feature) * args.top_fraction)
    result = recommend(feature, signal, top)
    rank_feature, rank_signal = result["rank_feature"], result["rank_signal"]
    order = sorted(feature, key=lambda name: (rank_feature[name] + rank_signal[name], rank_feature[name]))
    with (HERE / "work" / "results_p1" / f"recommended_k{args.k}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["montage", "feature_composite", "signal_score", "rank_feature", "rank_signal", "mean_rank", "in_top_of_both", "pareto"])
        for name in order:
            writer.writerow([name, feature[name], signal[name], rank_feature[name], rank_signal[name], (rank_feature[name] + rank_signal[name]) / 2,
                             int(name in result["both"]), int(name in result["pareto"])])
    a = np.array([rank_feature[name] for name in order])
    b = np.array([rank_signal[name] for name in order])
    print(f"montages {len(order)}; top {top} of each criterion; Spearman correlation of the two rankings {np.corrcoef(a, b)[0, 1]:.3f}")
    print("in the top of both:", len(result["both"]))
    for name in result["both"]:
        print(f"  {name}: feature rank {rank_feature[name]} ({feature[name]:.4f}), signal rank {rank_signal[name]} ({signal[name]:.4f})")
    print("representative:", result["representative"])
    chosen = result["representative"] or order[0]      # empty intersection: the montage with the best mean rank
    (HERE / "work" / "results_p1" / "representative.txt").write_text(chosen, encoding="utf-8")
    print("Pareto set:", [(name, rank_feature[name], rank_signal[name]) for name in result["pareto"]])
    for name in (min(feature, key=rank_feature.get), min(signal, key=rank_signal.get)):
        print(f"best of one criterion {name}: feature rank {rank_feature[name]}, signal rank {rank_signal[name]}")


if __name__ == "__main__":
    main()
