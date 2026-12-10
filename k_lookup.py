"""Montage size as the variable: what the exhaustive tables already say (no model fitting).

Reads work/search/main/exhaustive_k{2..5}.csv (validation patients) and writes to work/results_k/:
  feature_near_ties.csv          how many montages of each size are practically as good as the best
  feature_electrode_frequency.csv  how often each electrode occurs among the best 1% of each size
  family_best_k2_5.csv           best montage of each size for each feature domain taken alone
  stepwise_check.csv             does stepwise search find the exhaustive optimum where both exist?
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

from evaluate_montages import write
from montage_search import FAMILIES, HERE, read_rows
from recording_io import STANDARD_19

OUT = HERE / "work" / "results_k"
SIZES = (2, 3, 4, 5, 6, 7)


def tables() -> dict[int, list[dict[str, str]]]:
    folder = HERE / "work" / "search" / "main"
    return {k: read_rows(folder / f"exhaustive_k{k}.csv") for k in SIZES if (folder / f"exhaustive_k{k}.csv").exists()}


def main() -> None:
    data = tables()
    near, frequency, family_rows, stepwise = [], [], [], []
    for k, rows in data.items():
        composite = [float(row["composite"]) for row in rows]
        best, top = composite[0], math.ceil(len(rows) / 100)
        near.append({"k": k, "n_montages": len(rows), "best": rows[0]["montage"], "best_composite": best,
                     "second": rows[1]["montage"], "gap_to_second": round(best - composite[1], 5),
                     "within_0.005": sum(best - value <= 0.005 for value in composite),
                     "within_0.010": sum(best - value <= 0.010 for value in composite),
                     "median_all": round(sorted(composite)[len(composite) // 2], 5), "worst": composite[-1],
                     "top_1pct_n": top, "top_1pct_lowest": composite[top - 1]})
        counts = Counter(e for row in rows[:top] for e in row["montage"].split("-"))
        tied = Counter(e for row, value in zip(rows, composite) if best - value <= 0.010 for e in row["montage"].split("-"))
        n_tied = sum(best - value <= 0.010 for value in composite)
        for electrode in STANDARD_19:
            frequency.append({"k": k, "electrode": electrode, "in_best": int(electrode in rows[0]["montage"].split("-")),
                              "share_of_top_1pct": round(counts[electrode] / top, 3), "share_within_0.010": round(tied[electrode] / n_tied, 3)})
        rank = {row["montage"]: position + 1 for position, row in enumerate(rows)}
        for family in FAMILIES:
            winner = max(rows, key=lambda row: float(row[family]))
            family_rows.append({"k": k, "family": family, "family_best": winner["montage"], "family_best_score": float(winner[family]),
                                "composite_best": rows[0]["montage"], "composite_best_score": float(rows[0][family]),
                                "validation_gain": round(float(winner[family]) - float(rows[0][family]), 5),
                                "family_best_rank_by_composite": rank[winner["montage"]],
                                "same_montage": int(winner["montage"] == rows[0]["montage"])})
    # stepwise search replayed on the exhaustive tables
    by_name = {k: {row["montage"]: float(row["composite"]) for row in rows} for k, rows in data.items()}
    order = {k: {row["montage"]: position + 1 for position, row in enumerate(rows)} for k, rows in data.items()}
    sizes = sorted(data)
    current = set(data[sizes[0]][0]["montage"].split("-"))
    for k in sizes[1:]:
        options = ["-".join(e for e in STANDARD_19 if e in current | {extra}) for extra in STANDARD_19 if extra not in current]
        pick = max(options, key=lambda name: by_name[k][name])
        stepwise.append({"direction": "forward from the best pair", "k": k, "found": pick, "found_composite": by_name[k][pick], "rank": order[k][pick],
                         "exhaustive_best": data[k][0]["montage"], "shortfall": round(float(data[k][0]["composite"]) - by_name[k][pick], 5)})
        current = set(pick.split("-"))
    current = set(data[sizes[-1]][0]["montage"].split("-"))
    for k in reversed(sizes[:-1]):
        options = ["-".join(e for e in STANDARD_19 if e in current - {drop}) for drop in current]
        pick = max(options, key=lambda name: by_name[k][name])
        stepwise.append({"direction": f"backward from the best of {sizes[-1]}", "k": k, "found": pick, "found_composite": by_name[k][pick], "rank": order[k][pick],
                         "exhaustive_best": data[k][0]["montage"], "shortfall": round(float(data[k][0]["composite"]) - by_name[k][pick], 5)})
        current = set(pick.split("-"))
    write(OUT / "feature_near_ties.csv", near)
    write(OUT / "feature_electrode_frequency.csv", frequency)
    write(OUT / "family_best_k2_5.csv", family_rows)
    write(OUT / "stepwise_check.csv", stepwise)


if __name__ == "__main__":
    main()
