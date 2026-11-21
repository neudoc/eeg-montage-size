"""Stability of the four-electrode choice under the feature criterion when the training and
validation patients are re-divided (work/search/resplit_<seed>/exhaustive_k4.csv).

Reports, for the given montages, how often each is first and where it ranks, and which
montages win. Output: work/results_p1/feature_stability.csv
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from evaluate_montages import write
from montage_search import HERE, read_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--montages", nargs="+", required=True)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    args.montages = list(dict.fromkeys(args.montages))  # the pipeline passes the representative and the best montage again by name
    winners, electrodes = Counter(), Counter()
    ranks: dict[str, list[int]] = {montage: [] for montage in args.montages}
    paths = sorted((HERE / "work" / "search").glob(f"resplit_*/exhaustive_k{args.k}.csv"))
    for path in paths:
        order = [row["montage"] for row in read_rows(path)]
        winners[order[0]] += 1
        electrodes.update(order[0].split("-"))
        for montage in args.montages:
            ranks[montage].append(order.index(montage) + 1)
    rows = [{"item": "re-divisions", "value": len(paths)}]
    for montage, values in ranks.items():
        rows.append({"item": f"{montage}: times first", "value": sum(v == 1 for v in values)})
        rows.append({"item": f"{montage}: rank median (minimum-maximum)", "value": f"{np.median(values):.0f} ({min(values)}-{max(values)})"})
        rows.append({"item": f"{montage}: times among the best 38 (1%)", "value": sum(v <= 38 for v in values)})
    rows += [{"item": f"chosen montage: {name}", "value": count} for name, count in winners.most_common()]
    rows += [{"item": f"electrode {name} in the chosen montage", "value": count} for name, count in electrodes.most_common()]
    write(HERE / "work" / "results_p1" / "feature_stability.csv", rows)
    for row in rows:
        print(row["item"], ":", row["value"])


if __name__ == "__main__":
    main()
