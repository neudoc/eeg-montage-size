"""What can be measured with k electrodes? Test-patient R^2 of the 49 groups of measures for the best montage of every size.

    python k_measures.py measures      best montage of each size (feature criterion) -> work/results_k/measure_by_k.csv
    python k_measures.py family        best montage for each single domain, sizes 2-5 -> work/results_k/family_specific_test.csv
    python k_measures.py summary       smallest montage that delivers each measure   -> work/results_k/measure_min_k.csv

The model of each montage is fitted on the training patients with the ridge penalties chosen on the
validation patients; scores are from the test patients, bootstrapped over patients (1000 resamples).
`measures` can be interrupted: finished sizes are kept in work/results_k/parts/ and are not recomputed.
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from evaluate_montages import N_BOOT, best_by_k, bootstrap_weights, interval, scores, squared_errors, write
from features import montage_inputs, target_columns
from measure_table import DOMAIN_LABEL, bootstrap_r2, category, group_of
from montage_search import CLIP, FAMILIES, HERE, Problem, indices, load_dataset, read_rows, take

OUT = HERE / "work" / "results_k"
THRESHOLDS = (0.50, 0.80)


class ChunkedProblem(Problem):
    """Same numbers as Problem; the inputs of large montages are formed in blocks of rows to limit memory."""

    def inputs(self, subset, rows, scale=None):
        blocks = []
        for start in range(0, len(rows), 1500):
            part = rows[start:start + 1500]
            agg = np.asarray(self.data.agg[part]) if len(subset) == 19 else take(self.data.agg, part, subset)
            blocks.append(montage_inputs(agg, list(range(len(subset))), self.mode))
        x = np.concatenate(blocks).astype(np.float64)
        if scale is None:
            mean, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-9] = np.inf
            scale = (mean, sd)
        return np.clip((x - scale[0]) / scale[1], -CLIP, CLIP), scale


def setup():
    data = load_dataset()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    problem = ChunkedProblem(data, train, val)
    boot = bootstrap_weights([data.meta[i]["patient"] for i in test], N_BOOT)
    columns = target_columns()
    groups: dict[tuple[str, str], list[int]] = {}
    for index, (family, name) in enumerate(columns):
        if problem.valid[index]:
            groups.setdefault((family, group_of(family, name)), []).append(index)
    return data, problem, test, boot, groups


def montages_of(which: str) -> dict[int, dict[str, str]]:
    """Montage (and ridge penalties, if already known) of every size: the best by feature reconstruction, or the representative."""
    best = best_by_k()
    if which == "feature":
        return best
    cache_path = OUT / "parts" / "feature_cache.csv"
    known = {row["montage"]: row["alpha"] for row in best.values()}
    if cache_path.exists():
        known.update({row["montage"]: row["alpha"] for row in read_rows(cache_path)})
    out = {int(row["k"]): {"montage": row["representative"], "alpha": known.get(row["representative"], "")} for row in read_rows(OUT / "representative_by_k.csv")}
    out[19] = best[19]
    return out


def measures(sizes: list[int] | None, budget: float, which: str = "feature") -> None:
    started = time.time()
    data, problem, test, boot, groups = setup()
    best = montages_of(which)
    tag = "" if which == "feature" else "_representative"
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for k in sorted(best):
        path = parts / f"measure{tag}_k{k}.csv"
        if path.exists() or (sizes and k not in sizes):
            continue
        if time.time() - started > budget:
            print("time budget reached before k =", k, flush=True)
            break
        montage = best[k]["montage"]
        alpha = best[k]["alpha"] or problem.evaluate(indices(montage))["alpha"]
        errors, y = squared_errors(problem, montage, alpha, test)
        r2 = bootstrap_r2(errors, y, boot)
        rows = []
        for (family, group), members in groups.items():
            values = r2[:, members].mean(axis=1)
            rows.append({"k": k, "montage": montage, "domain": DOMAIN_LABEL[family], "measure": group, "n_features": len(members),
                         "r2": round(float(values[0]), 4), "ci_low": round(float(np.percentile(values[1:], 2.5)), 4),
                         "ci_high": round(float(np.percentile(values[1:], 97.5)), 4), "category": category(float(values[0]))})
        write(path, rows)
        print(k, montage, {label: sum(row["category"] == label for row in rows) for label in ("reliable", "approximate", "not recoverable")},
              round(time.time() - started), "s", flush=True)
    done = sorted(parts.glob(f"measure{tag}_k*.csv"), key=lambda p: int(p.stem.rsplit("k", 1)[1]))
    write(OUT / f"measure_by_k{tag}.csv", [row for path in done for row in read_rows(path)])


def family_specific() -> None:
    data, problem, test, boot, _ = setup()
    table = read_rows(OUT / "family_best_k2_5.csv")
    cache: dict[str, dict[str, np.ndarray]] = {}

    def result(montage: str) -> dict[str, np.ndarray]:
        if montage not in cache:
            alpha = problem.evaluate(indices(montage))["alpha"]
            cache[montage] = scores(problem, *squared_errors(problem, montage, alpha, test), boot)
        return cache[montage]

    rows = []
    for row in table:
        family, special, general = row["family"], result(row["family_best"]), result(row["composite_best"])
        point, low, high = interval(special[family])
        g_point, g_low, g_high = interval(general[family])
        d_point, d_low, d_high = interval(special[family] - general[family])
        c_point, c_low, c_high = interval(special["composite"] - general["composite"])
        rows.append({"k": row["k"], "domain": DOMAIN_LABEL[family], "domain_specific_montage": row["family_best"], "general_montage": row["composite_best"],
                     "domain_r2_specific": round(point, 4), "specific_lo": round(low, 4), "specific_hi": round(high, 4),
                     "domain_r2_general": round(g_point, 4), "general_lo": round(g_low, 4), "general_hi": round(g_high, 4),
                     "gain": round(d_point, 4), "gain_lo": round(d_low, 4), "gain_hi": round(d_high, 4),
                     "composite_change": round(c_point, 4), "composite_change_lo": round(c_low, 4), "composite_change_hi": round(c_high, 4)})
        print(rows[-1], flush=True)
    write(OUT / "family_specific_test.csv", rows)


def summary(which: str = "feature") -> None:
    tag = "" if which == "feature" else "_representative"
    rows = read_rows(OUT / f"measure_by_k{tag}.csv")
    sizes = sorted({int(row["k"]) for row in rows})
    table: dict[tuple[str, str], dict[int, dict[str, str]]] = {}
    for row in rows:
        table.setdefault((row["domain"], row["measure"]), {})[int(row["k"])] = row
    out = []
    for (domain, measure), by_k in table.items():
        line: dict[str, object] = {"domain": domain, "measure": measure, "n_features": by_k[sizes[0]]["n_features"]}
        for threshold in THRESHOLDS:
            # smallest size from which the measure stays at or above the threshold for every larger size
            reached = [k for k in sizes if all(float(by_k[j]["r2"]) >= threshold for j in sizes if j >= k)]
            sure = [k for k in sizes if all(float(by_k[j]["ci_low"]) >= threshold for j in sizes if j >= k)]
            line[f"min_k_r2_{threshold:.2f}"] = reached[0] if reached else ""
            line[f"min_k_ci_{threshold:.2f}"] = sure[0] if sure else ""
        line.update({f"r2_k{k}": by_k[k]["r2"] for k in sizes})
        out.append(line)
    write(OUT / f"measure_min_k{tag}.csv", out)
    counts = []
    for k in sizes:
        cats = [by_k[k]["category"] for by_k in table.values()]
        counts.append({"k": k, "montage": next(iter(table.values()))[k]["montage"], **{label: cats.count(label) for label in ("reliable", "approximate", "not recoverable")}})
    write(OUT / f"measure_counts_by_k{tag}.csv", counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["measures", "family", "summary"])
    parser.add_argument("--sizes", type=int, nargs="*", default=None)
    parser.add_argument("--budget", type=float, default=1e9, help="seconds after which no new size is started")
    parser.add_argument("--which", choices=["feature", "representative"], default="feature")
    args = parser.parse_args()
    if args.command == "measures":
        measures(args.sizes, args.budget, args.which)
    elif args.command == "family":
        family_specific()
    else:
        summary(args.which)


if __name__ == "__main__":
    main()
