"""One recommended montage for every size: the montage with the smallest mean relative shortfall from the
best montage under the two criteria (validation patients). The montage with the smallest worse shortfall
(minimax) is recorded as a sensitivity choice.

  feature criterion  composite R^2 of the 773 reconstructed features (montage_search.Problem)
  signal criterion   fraction of the 19-channel potential variance reproduced (signal_criterion)

Sizes 2-5 (or every size with an exhaustive feature table): all montages are candidates.
Larger sizes: the candidates are the POOL best montages by the signal criterion (exhaustive at every size)
plus the best montage found by the stepwise feature search; the feature criterion is computed for them.

    python k_recommend.py select [--budget s]     -> work/results_k/representative_by_k.csv (+ candidates_by_k.csv)
    python k_recommend.py test                    -> work/results_k/representative_test.csv
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from evaluate_montages import N_BOOT, best_by_k, bootstrap_weights, interval, scores, squared_errors, write
from k_measures import ChunkedProblem
from montage_search import FAMILIES, HERE, indices, names, read_rows
from signal_criterion import BANDS, load, pooled, recording_residuals, score_subsets, scores_from, weights

OUT = HERE / "work" / "results_k"
POOL = 25
CACHE = OUT / "parts" / "feature_cache.csv"


def read_cache() -> dict[str, dict[str, str]]:
    return {row["montage"]: row for row in read_rows(CACHE)} if CACHE.exists() else {}


def append_cache(row: dict[str, object]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    new = not CACHE.exists()
    with CACHE.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["montage", "k", "composite", *FAMILIES, "alpha"])
        if new:
            writer.writeheader()
        writer.writerow({key: (round(value, 5) if isinstance(value, float) else value) for key, value in row.items()})


def select(budget: float) -> None:
    started = time.time()
    data, cov = load()
    train, val = (data.rows(split={name}) for name in ("train", "val"))
    p_fit, p_val = pooled(cov, train), pooled(cov, val)
    problem = ChunkedProblem(data, train, val)
    feature_best = best_by_k()
    cache = read_cache()
    chosen, candidates, complete = [], [], True
    for k in range(2, 19):
        table = score_subsets(p_fit, p_val, k)
        signal = {names(s): float(v) for s, v in zip(table["subsets"], table["score"])}
        exhaustive = HERE / "work" / "search" / "main" / f"exhaustive_k{k}.csv"
        if exhaustive.exists():
            feature = {row["montage"]: float(row["composite"]) for row in read_rows(exhaustive)}
            pool, search = list(feature), "all montages"
        else:
            pool = sorted(signal, key=lambda name: -signal[name])[:POOL]
            if feature_best[k]["montage"] not in pool:
                pool.append(feature_best[k]["montage"])
            feature = {feature_best[k]["montage"]: float(feature_best[k]["composite"])}
            search = f"best {POOL} by signal reproduction and the best found by feature reconstruction"
            for name in pool:
                if name in feature:
                    continue
                if name not in cache:
                    if time.time() - started > budget:
                        complete = False
                        break
                    row = {"montage": name, "k": k, **problem.evaluate(indices(name))}
                    append_cache(row)
                    cache[name] = {key: str(value) for key, value in row.items()}
                feature[name] = float(cache[name]["composite"])
            if not complete:
                print("time budget reached at k =", k, "- run again to continue", flush=True)
                break
        best_f, best_s = max(feature[name] for name in pool), max(signal.values())
        short_f = {name: (best_f - feature[name]) / best_f for name in pool}
        short_s = {name: (best_s - signal[name]) / best_s for name in pool}
        regret = {name: max(short_f[name], short_s[name]) for name in pool}
        mean_short = {name: (short_f[name] + short_s[name]) / 2 for name in pool}
        order = sorted(pool, key=lambda name: (mean_short[name], name))
        pick = order[0]
        minimax = min(pool, key=lambda name: (regret[name], name))
        f_winner = max(pool, key=lambda name: feature[name])
        s_winner = max(signal, key=lambda name: signal[name])
        f_rank = 1 + sum(feature[name] > feature[pick] for name in pool)
        s_rank = 1 + sum(value > signal[pick] for value in signal.values())
        chosen.append({"k": k, "representative": pick, "candidates": search, "n_candidates": len(pool),
                       "feature_composite": round(feature[pick], 5), "feature_best_found": f_winner, "feature_best_composite": round(best_f, 5),
                       "feature_shortfall_pct": round(100 * (best_f - feature[pick]) / best_f, 2), "feature_rank_among_candidates": f_rank,
                       "signal_score": round(signal[pick], 5), "signal_best": s_winner, "signal_best_score": round(best_s, 5),
                       "signal_shortfall_pct": round(100 * (best_s - signal[pick]) / best_s, 2), "signal_rank": s_rank, "n_montages": len(signal),
                       "minimax_choice": minimax, "minimax_feature_shortfall_pct": round(100 * short_f[minimax], 2),
                       "minimax_signal_shortfall_pct": round(100 * short_s[minimax], 2),
                       "within_1pct_of_both": sum(value <= 0.01 for value in regret.values()),
                       "within_2pct_of_both": sum(value <= 0.02 for value in regret.values())})
        for position, name in enumerate(order[:10]):
            candidates.append({"k": k, "position": position + 1, "montage": name, "feature_composite": round(feature[name], 5),
                               "signal_score": round(signal[name], 5), "feature_shortfall_pct": round(100 * short_f[name], 2),
                               "signal_shortfall_pct": round(100 * short_s[name], 2), "mean_shortfall_pct": round(100 * mean_short[name], 2)})
        print(k, pick, chosen[-1]["feature_shortfall_pct"], chosen[-1]["signal_shortfall_pct"], round(time.time() - started), "s", flush=True)
    if complete:
        write(OUT / "representative_by_k.csv", chosen)
        write(OUT / "candidates_by_k.csv", candidates)


def test(budget: float) -> None:
    """Test-patient performance, by both criteria, of the representative and of each criterion's own best montage.

    Finished sizes are kept in work/results_k/parts/ so that the command can be repeated until every size is done.
    """
    import json
    started = time.time()
    data, cov = load()
    train, val, test_rows = (data.rows(split={name}) for name in ("train", "val", "test"))
    problem = ChunkedProblem(data, train, val)
    boot = bootstrap_weights([data.meta[i]["patient"] for i in test_rows], N_BOOT)
    p_fit, test_cov = pooled(cov, train), cov[np.sort(test_rows)]
    cache = read_cache()
    best = best_by_k()
    known = {row["montage"]: row["alpha"] for row in best.values()}
    known.update({name: row["alpha"] for name, row in cache.items()})
    memo: dict[str, tuple] = {}
    parts = OUT / "parts"

    def both(montage: str):
        if montage not in memo:
            subset = indices(montage)
            if montage not in known:
                known[montage] = problem.evaluate(subset)["alpha"]
            feature = scores(problem, *squared_errors(problem, montage, known[montage], test_rows), boot)
            residuals = recording_residuals(test_cov, weights(p_fit, subset), subset)
            memo[montage] = (feature, scores_from(residuals, boot), residuals)
        return memo[montage]

    full_path = parts / "test_full19.npz"
    if not full_path.exists():
        feature, _, _ = both(best[19]["montage"])
        np.savez(full_path, **{name: feature[name] for name in ("composite", *FAMILIES)})
    full = np.load(full_path)
    lines = read_rows(OUT / "representative_by_k.csv")
    complete = True
    for line in lines:
        k = int(line["k"])
        if (parts / f"test_k{k}.json").exists():
            continue
        if time.time() - started > budget:
            complete = False
            print("time budget reached at k =", k, "- run again to continue", flush=True)
            break
        rows = []
        for role, montage in (("representative", line["representative"]), ("best by feature reconstruction", line["feature_best_found"]),
                              ("best by signal reproduction", line["signal_best"])):
            feature, signal, residuals = both(montage)
            row: dict[str, object] = {"k": k, "role": role, "montage": montage}
            for name in ("composite", *FAMILIES):
                point, low, high = interval(feature[name])
                row.update({f"feature_{name}": round(point, 4), f"feature_{name}_lo": round(low, 4), f"feature_{name}_hi": round(high, 4)})
            point, low, high = interval(feature["composite"] / full["composite"])
            row.update({"fraction_of_19": round(point, 4), "fraction_lo": round(low, 4), "fraction_hi": round(high, 4)})
            point, low, high = interval(signal)
            row.update({"signal": round(point, 4), "signal_lo": round(low, 4), "signal_hi": round(high, 4)})
            row.update({f"signal_{band}": round(float(1.0 - residuals[:, b].mean()), 4) for b, band in enumerate(BANDS)})
            rows.append(row)
            if role == "representative":
                np.savez(parts / f"test_k{k}.npz", feature=feature["composite"], signal=signal)
        (parts / f"test_k{k}.json").write_text(json.dumps(rows))
        memo.clear()
        print(k, line["representative"], rows[0]["feature_composite"], rows[0]["signal"], round(time.time() - started), "s", flush=True)
    if not complete:
        return
    out, previous = [], None
    for line in lines:
        k = int(line["k"])
        rows = json.loads((parts / f"test_k{k}.json").read_text())
        now = np.load(parts / f"test_k{k}.npz")
        if previous is not None:
            for label in ("feature", "signal"):
                point, low, high = interval(now[label] - previous[label])
                rows[0].update({f"{label}_gain": round(point, 4), f"{label}_gain_lo": round(low, 4), f"{label}_gain_hi": round(high, 4)})
        previous = now
        out += rows
    row = {"k": 19, "role": "all electrodes", "montage": best[19]["montage"]}
    for name in ("composite", *FAMILIES):
        point, low, high = interval(full[name])
        row.update({f"feature_{name}": round(point, 4), f"feature_{name}_lo": round(low, 4), f"feature_{name}_hi": round(high, 4)})
    row.update({"fraction_of_19": 1.0, "signal": 1.0})
    for label, values in (("feature", full["composite"] - previous["feature"]), ("signal", 1.0 - previous["signal"])):
        point, low, high = interval(values)
        row.update({f"{label}_gain": round(point, 4), f"{label}_gain_lo": round(low, 4), f"{label}_gain_hi": round(high, 4)})
    out.append(row)
    write(OUT / "representative_test.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["select", "test"])
    parser.add_argument("--budget", type=float, default=1e9)
    args = parser.parse_args()
    select(args.budget) if args.command == "select" else test(args.budget)
