"""Montages chosen for one domain of measures at a time.

For each of the six domains: the best montage of 2-5 electrodes is read from the exhaustive tables, and
montages of 6-12 electrodes are grown from the best of 5 by forward selection on that domain's validation R^2.
Their test-patient R^2 in the domain is compared with that of the general-purpose (representative) montage
of the same size, and the 49 groups of measures are scored for the montage of their own domain.

    python k_domain.py search [--budget s]   -> work/results_k/domain_specific_montages.csv
    python k_domain.py test [--budget s]     -> work/results_k/domain_specific_test.csv, measure_by_k_domain_specific.csv
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from evaluate_montages import N_BOOT, interval, scores, squared_errors, write
from k_measures import DOMAIN_LABEL, OUT, bootstrap_r2, category, montages_of, setup
from k_recommend import append_cache, read_cache
from montage_search import FAMILIES, HERE, indices, names, read_rows

LARGEST = 12


def search(budget: float) -> None:
    started = time.time()
    data, problem, test, boot, groups = setup()
    cache = read_cache()
    rows = [{"k": int(row["k"]), "domain": row["family"], "montage": row["family_best"], "validation_r2": float(row["family_best_score"]),
             "search": "exhaustive"} for row in read_rows(OUT / "family_best_k2_5.csv")]
    complete = True
    for family in FAMILIES:
        current = indices(next(row["montage"] for row in rows if row["domain"] == family and row["k"] == 5))
        for k in range(6, LARGEST + 1):
            options = [names(sorted(current + [e])) for e in range(19) if e not in current]
            for name in options:
                if name not in cache:
                    if time.time() - started > budget:
                        complete = False
                        break
                    row = {"montage": name, "k": k, **problem.evaluate(indices(name))}
                    append_cache(row)
                    cache[name] = {key: str(value) for key, value in row.items()}
            if not complete:
                break
            pick = max(options, key=lambda name: float(cache[name][family]))
            rows.append({"k": k, "domain": family, "montage": pick, "validation_r2": float(cache[pick][family]), "search": "forward selection"})
            current = indices(pick)
        if not complete:
            print("time budget reached in", family, "- run again to continue", flush=True)
            break
        print(family, "done", round(time.time() - started), "s", flush=True)
    if complete:
        write(OUT / "domain_specific_montages.csv", sorted(rows, key=lambda row: (FAMILIES.index(row["domain"]), row["k"])))


def test(budget: float) -> None:
    started = time.time()
    data, problem, test_rows, boot, groups = setup()
    cache = read_cache()
    general = montages_of("representative")
    parts = OUT / "parts"
    memo: dict[str, tuple] = {}

    def result(montage: str, alpha: str = ""):
        if montage not in memo:
            alpha = alpha or cache.get(montage, {}).get("alpha") or problem.evaluate(indices(montage))["alpha"]
            errors, y = squared_errors(problem, montage, alpha, test_rows)
            memo[montage] = (scores(problem, errors, y, boot), bootstrap_r2(errors, y, boot))
        return memo[montage]

    complete = True
    table = read_rows(OUT / "domain_specific_montages.csv")
    for k in sorted({int(row["k"]) for row in table}):
        path = parts / f"domain_k{k}.json"
        if path.exists():
            continue
        if time.time() - started > budget:
            complete = False
            print("time budget reached at k =", k, "- run again to continue", flush=True)
            break
        memo.clear()
        base, _ = result(general[k]["montage"], general[k]["alpha"])
        summary, detail = [], []
        for row in (row for row in table if int(row["k"]) == k):
            family = row["domain"]
            special, r2 = result(row["montage"])
            point, low, high = interval(special[family])
            g_point, g_low, g_high = interval(base[family])
            d_point, d_low, d_high = interval(special[family] - base[family])
            c_point, c_low, c_high = interval(special["composite"] - base["composite"])
            summary.append({"k": k, "domain": DOMAIN_LABEL[family], "domain_specific_montage": row["montage"], "search": row["search"],
                            "general_montage": general[k]["montage"],
                            "r2_specific": round(point, 4), "specific_lo": round(low, 4), "specific_hi": round(high, 4),
                            "r2_general": round(g_point, 4), "general_lo": round(g_low, 4), "general_hi": round(g_high, 4),
                            "gain": round(d_point, 4), "gain_lo": round(d_low, 4), "gain_hi": round(d_high, 4),
                            "composite_change": round(c_point, 4), "composite_change_lo": round(c_low, 4), "composite_change_hi": round(c_high, 4)})
            for (fam, group), members in groups.items():
                if fam == family:
                    values = r2[:, members].mean(axis=1)
                    detail.append({"k": k, "montage": row["montage"], "domain": DOMAIN_LABEL[fam], "measure": group, "n_features": len(members),
                                   "r2": round(float(values[0]), 4), "ci_low": round(float(np.percentile(values[1:], 2.5)), 4),
                                   "ci_high": round(float(np.percentile(values[1:], 97.5)), 4), "category": category(float(values[0]))})
        path.write_text(json.dumps({"summary": summary, "detail": detail}))
        print(k, round(time.time() - started), "s", flush=True)
    if complete:
        done = [json.loads(path.read_text()) for path in sorted(parts.glob("domain_k*.json"), key=lambda p: int(p.stem.split("k")[1]))]
        write(OUT / "domain_specific_test.csv", [row for part in done for row in part["summary"]])
        write(OUT / "measure_by_k_domain_specific.csv", [row for part in done for row in part["detail"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["search", "test"])
    parser.add_argument("--budget", type=float, default=1e9)
    args = parser.parse_args()
    (search if args.command == "search" else test)(args.budget)
