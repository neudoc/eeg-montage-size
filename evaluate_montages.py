"""Stage D: performance of the selected montages on the untouched test patients.

Reads the search tables in work/search/<tag>/ and writes to work/results/:
  performance_by_k.csv      best montage of every size: test R^2 per family and composite,
                            patient-level bootstrap CIs, fraction of the 19-channel value,
                            gain over the next smaller montage
  performance_by_source.csv the same model evaluated separately per device / hospital
  k4_comparators.csv        selected 4-electrode montage vs named alternatives
  weight_sensitivity.csv    does the choice depend on the family weights?
  reference_sensitivity.csv reduced montage referenced to its average vs to one of its electrodes
  leave_one_source_out.csv  montage chosen without one device/hospital, tested on it
  selection_stability.csv   montages chosen in resampled train/validation divisions
  temporal_validation.csv   model fitted on recordings up to 2023, tested on 2025-2026
  target_r2_<montage>.csv   R^2 of every individual target
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from montage_search import FAMILIES, HERE, Dataset, Problem, indices, load_dataset, names, read_rows
from recording_io import STANDARD_19

N_BOOT = 1000
SOURCE_GROUPS = {
    "Heukseok Natus": ("heukseok_natus", "heukseok_edfplus"),
    "Heukseok TWin": ("heukseok_twin_raw", "heukseok_twin_edf"),
    "Gwangmyeong Natus": ("gwangmyeong_natus",),
}
NAMED_K4 = {
    "frontal-temporal headband (Fp1, Fp2, T5, T6)": "Fp1-Fp2-T5-T6",
    "frontal-occipital (Fp1, Fp2, O1, O2)": "Fp1-Fp2-O1-O2",
    "central-occipital (C3, C4, O1, O2)": "C3-C4-O1-O2",
    "frontal-parietal (F3, F4, P3, P4)": "F3-F4-P3-P4",
    "temporal (T3, T4, T5, T6)": "T3-T4-T5-T6",
    "midline (Fz, Cz, Pz) + O1": "Fz-Cz-Pz-O1",
}
MIRROR = {"Fp1": "Fp2", "F7": "F8", "F3": "F4", "T3": "T4", "C3": "C4", "T5": "T6", "P3": "P4", "O1": "O2", "Fz": "Fz", "Cz": "Cz", "Pz": "Pz"}
MIRROR.update({v: k for k, v in list(MIRROR.items())})


def is_symmetric(montage: str) -> bool:
    electrodes = set(montage.split("-"))
    return {MIRROR[e] for e in electrodes} == electrodes


def squared_errors(problem: Problem, montage: str, alpha, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = problem.standardise(rows)
    return (y - problem.predict(indices(montage), rows, alpha)) ** 2, y


def bootstrap_weights(groups: list[str], n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot + 1, n_rows) resampling weights by patient; row 0 is the original sample."""
    labels, inverse = np.unique(np.array(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.ones((n_boot + 1, len(labels)))
    for b in range(1, n_boot + 1):
        counts[b] = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
    return counts[:, inverse]


def scores(problem: Problem, errors: np.ndarray, y: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Family scores and composite for every row of `weights` (first row = point estimate)."""
    total = weights.sum(axis=1, keepdims=True)
    sse = weights @ errors
    sst = weights @ (y ** 2) - (weights @ y) ** 2 / total
    r2 = 1.0 - sse / np.maximum(sst, 1e-12)
    out = {family: r2[:, index].mean(axis=1) for family, index in problem.family_index.items()}
    out["composite"] = np.mean([out[family] for family in FAMILIES], axis=0)
    out["_r2"] = r2[0]
    return out


def interval(values: np.ndarray) -> tuple[float, float, float]:
    return float(values[0]), float(np.percentile(values[1:], 2.5)), float(np.percentile(values[1:], 97.5))


def fmt(values: np.ndarray) -> dict[str, float]:
    point, low, high = interval(values)
    return {"value": round(point, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def best_by_k(tag: str = "main") -> dict[int, dict[str, str]]:
    folder = HERE / "work" / "search" / tag
    best: dict[int, dict[str, str]] = {}
    for path in sorted(folder.glob("exhaustive_k*.csv")) + [folder / "greedy_k6_19.csv"]:
        if not path.exists():
            continue
        for row in read_rows(path):
            k = int(row["k"])
            if k not in best or float(row["composite"]) > float(best[k]["composite"]):
                best[k] = row
    return best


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


def alpha_for(problem: Problem, montage: str, known: dict[str, str]) -> str:
    if montage not in known:
        known[montage] = problem.evaluate(indices(montage))["alpha"]
    return known[montage]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chosen-k", type=int, default=4)
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument("--montage", default=None, help="evaluate this montage instead of the best one of size --chosen-k")
    parser.add_argument("--out", type=Path, default=HERE / "work" / "results")
    args = parser.parse_args()
    out = args.out
    data = load_dataset()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    problem = Problem(data, train, val)
    best = best_by_k()
    alphas = {row["montage"]: row["alpha"] for row in best.values()}
    chosen = args.montage or best[args.chosen_k]["montage"]
    alpha_for(problem, chosen, alphas)
    groups = [data.meta[i]["patient"] for i in test]
    weights = bootstrap_weights(groups, N_BOOT)
    print("test recordings", len(test), "patients", len(set(groups)), "chosen", chosen, flush=True)

    # ---- performance by montage size
    by_k: dict[int, dict[str, np.ndarray]] = {}
    for k in sorted(best):
        errors, y = squared_errors(problem, best[k]["montage"], alphas[best[k]["montage"]], test)
        by_k[k] = scores(problem, errors, y, weights)
        if k == args.chosen_k:
            with (HERE / "work" / "features" / "target_columns.csv").open(newline="", encoding="utf-8") as handle:
                columns = list(csv.DictReader(handle))
            write(out / f"target_r2_{chosen}.csv", [{"family": c["family"], "target": c["name"], "r2": round(float(by_k[k]["_r2"][i]), 4)}
                                                    for i, c in enumerate(columns) if problem.valid[i]])
    rows = []
    for k in sorted(by_k):
        row: dict[str, object] = {"k": k, "montage": best[k]["montage"], "alpha": alphas[best[k]["montage"]],
                                  "val_composite": float(best[k]["composite"])}
        for name in ("composite", *FAMILIES):
            point, low, high = interval(by_k[k][name])
            row.update({f"test_{name}": round(point, 4), f"test_{name}_lo": round(low, 4), f"test_{name}_hi": round(high, 4)})
        if 19 in by_k:
            point, low, high = interval(by_k[k]["composite"] / by_k[19]["composite"])
            row.update({"fraction_of_19": round(point, 4), "fraction_lo": round(low, 4), "fraction_hi": round(high, 4)})
        if k - 1 in by_k:
            point, low, high = interval(by_k[k]["composite"] - by_k[k - 1]["composite"])
            row.update({"gain_over_k_minus_1": round(point, 4), "gain_lo": round(low, 4), "gain_hi": round(high, 4)})
        rows.append(row)
    write(out / "performance_by_k.csv", rows)

    # ---- per device / hospital (test patients of each source group)
    rows = []
    for k in sorted(best):
        montage = best[k]["montage"]
        for group, sources in SOURCE_GROUPS.items():
            part = np.array([i for i in test if data.meta[i]["source"] in sources])
            errors, y = squared_errors(problem, montage, alphas[montage], part)
            result = scores(problem, errors, y, bootstrap_weights([data.meta[i]["patient"] for i in part], 300 if k != args.chosen_k else N_BOOT))
            row = {"k": k, "montage": montage, "source": group, "n_recordings": len(part)}
            for name in ("composite", *FAMILIES):
                point, low, high = interval(result[name])
                row.update({name: round(point, 4), f"{name}_lo": round(low, 4), f"{name}_hi": round(high, 4)})
            rows.append(row)
    write(out / "performance_by_source.csv", rows)

    # ---- named 4-electrode alternatives and the validation ranking
    k = args.chosen_k
    table = read_rows(HERE / "work" / "search" / "main" / f"exhaustive_k{k}.csv")
    rank = {row["montage"]: position + 1 for position, row in enumerate(table)}
    candidates = {"selected": chosen}
    symmetric = [row["montage"] for row in table if is_symmetric(row["montage"])]
    if symmetric:
        candidates["best left-right symmetric"] = symmetric[0]
    if k == 4:
        candidates.update(NAMED_K4)
    reference = scores(problem, *squared_errors(problem, chosen, alphas[chosen], test), weights)
    rows = []
    for label, montage in candidates.items():
        result = scores(problem, *squared_errors(problem, montage, alpha_for(problem, montage, alphas), test), weights)
        row = {"label": label, "montage": montage, "val_rank": rank[montage], "of": len(table), "val_composite": float(table[rank[montage] - 1]["composite"])}
        row.update({f"test_{key}": value for key, value in fmt(result["composite"]).items()})
        row.update({f"diff_vs_selected_{key}": value for key, value in fmt(result["composite"] - reference["composite"]).items()})
        row.update({f"test_{family}": round(float(result[family][0]), 4) for family in FAMILIES})
        rows.append(row)
    composite_all = np.array([float(row["composite"]) for row in table])
    rows.append({"label": f"all {len(table)} montages (validation)", "montage": "", "val_composite": round(float(np.median(composite_all)), 4),
                 "test_value": "", "val_rank": f"min {composite_all.min():.4f}, 5% {np.percentile(composite_all, 5):.4f}, 95% {np.percentile(composite_all, 95):.4f}, max {composite_all.max():.4f}"})
    write(out / "k4_comparators.csv", rows)

    # ---- family weights
    family_scores = np.array([[float(row[family]) for family in FAMILIES] for row in table])
    rng = np.random.default_rng(0)
    draws = rng.dirichlet(np.ones(len(FAMILIES)), size=5000)
    weighted = family_scores @ draws.T                         # (montages, draws)
    order = np.argsort(-weighted, axis=0)
    chosen_row = rank[chosen] - 1
    position = np.argmax(order == chosen_row, axis=0) + 1
    winners = Counter(table[i]["montage"] for i in order[0])
    rows = [{"analysis": "random family weights (Dirichlet, 5000 draws)", "selected_is_first": round(float(np.mean(position == 1)), 4),
             "selected_in_top_10": round(float(np.mean(position <= 10)), 4), "selected_in_top_1_percent": round(float(np.mean(position <= len(table) / 100)), 4),
             "median_rank": float(np.median(position)), "most_frequent_winners": "; ".join(f"{m} ({c / 50:.1f}%)" for m, c in winners.most_common(5))}]
    unequal_weights = np.array([0.25, 0.20, 0.15, 0.15, 0.15, 0.10])
    for label, w in [("unequal weights (0.25, 0.20, 0.15, 0.15, 0.15, 0.10)", unequal_weights)] + [(f"without {family}", np.array([0.0 if f == family else 1.0 for f in FAMILIES])) for family in FAMILIES]:
        value = family_scores @ (w / w.sum())
        ranking = np.argsort(-value)
        rows.append({"analysis": label, "winner": table[ranking[0]]["montage"], "selected_rank": int(np.argmax(ranking == chosen_row)) + 1,
                     "selected_score": round(float(value[chosen_row]), 4), "winner_score": round(float(value[ranking[0]]), 4)})
    write(out / "weight_sensitivity.csv", rows)

    # ---- reference of the reduced montage
    rows = [{"reference": "average of the montage", **{f"test_{key}": value for key, value in fmt(reference["composite"]).items()},
             **{family: round(float(reference[family][0]), 4) for family in FAMILIES}}]
    first_problem = Problem(data, train, val, mode="first")
    for electrode in indices(chosen):
        order_ = [electrode] + [e for e in indices(chosen) if e != electrode]
        first_problem_eval = first_problem.evaluate(order_)
        y = first_problem.standardise(test)
        result = scores(first_problem, (y - first_problem.predict(order_, test, first_problem_eval["alpha"])) ** 2, y, weights)
        rows.append({"reference": f"{STANDARD_19[electrode]} (other electrodes against it)", **{f"test_{key}": value for key, value in fmt(result["composite"]).items()},
                     **{family: round(float(result[family][0]), 4) for family in FAMILIES}})
    write(out / "reference_sensitivity.csv", rows)

    # ---- leave one device / hospital out
    rows = []
    for group, sources in SOURCE_GROUPS.items():
        tag = "loso_" + group.lower().replace(" ", "_")
        path = HERE / "work" / "search" / tag / f"exhaustive_k{k}.csv"
        if not path.exists():
            continue
        loso_table = read_rows(path)
        others = [s for g, members in SOURCE_GROUPS.items() if g != group for s in members]
        held = data.rows(source=set(sources), split={"train", "val", "test"})
        loso_problem = Problem(data, data.rows(source=set(others), split={"train"}), data.rows(source=set(others), split={"val"}))
        held_weights = bootstrap_weights([data.meta[i]["patient"] for i in held], N_BOOT)
        loso_rank = {row["montage"]: position + 1 for position, row in enumerate(loso_table)}
        results = {}
        for label, montage in (("chosen without this source", loso_table[0]["montage"]), ("chosen with all sources", chosen)):
            alpha = loso_problem.evaluate(indices(montage))["alpha"]
            results[label] = scores(loso_problem, *squared_errors(loso_problem, montage, alpha, held), held_weights)
            rows.append({"held_out": group, "n_recordings": len(held), "montage_origin": label, "montage": montage,
                         "rank_without_this_source": loso_rank[montage],
                         **{f"heldout_{key}": value for key, value in fmt(results[label]["composite"]).items()},
                         **{family: round(float(results[label][family][0]), 4) for family in FAMILIES}})
        own_test = np.array([i for i in test if data.meta[i]["source"] in sources])
        result = scores(problem, *squared_errors(problem, chosen, alphas[chosen], own_test),
                        bootstrap_weights([data.meta[i]["patient"] for i in own_test], N_BOOT))
        rows.append({"held_out": group, "n_recordings": len(own_test), "montage_origin": "model trained with this source (its test patients)", "montage": chosen,
                     **{f"heldout_{key}": value for key, value in fmt(result["composite"]).items()},
                     **{family: round(float(result[family][0]), 4) for family in FAMILIES}})
    if rows:
        write(out / "leave_one_source_out.csv", rows)

    # ---- stability of the selection
    winners, electrode_count, top10, n_runs = Counter(), Counter(), Counter(), 0
    chosen_ranks = []
    for path in sorted((HERE / "work" / "search").glob(f"resplit_*/exhaustive_k{k}.csv")):
        resplit = read_rows(path)
        n_runs += 1
        winners[resplit[0]["montage"]] += 1
        electrode_count.update(resplit[0]["montage"].split("-"))
        top10.update(row["montage"] for row in resplit[:10])
        chosen_ranks.append(next(position + 1 for position, row in enumerate(resplit) if row["montage"] == chosen))
    if n_runs:
        rows = [{"item": "resampled divisions", "value": n_runs},
                {"item": "selected montage is the winner", "value": winners[chosen]},
                {"item": "selected montage rank: median (max)", "value": f"{np.median(chosen_ranks):.0f} ({max(chosen_ranks)})"},
                {"item": "selected montage in the top 10", "value": top10[chosen]}]
        rows += [{"item": f"winner {montage}", "value": count} for montage, count in winners.most_common()]
        rows += [{"item": f"electrode {electrode} in the winner", "value": count} for electrode, count in electrode_count.most_common()]
        write(out / "selection_stability.csv", rows)

    # ---- temporal validation (Natus sources carry reliable dates)
    natus = {"heukseok_natus", "gwangmyeong_natus"}
    early = np.array([i for i in np.r_[train, val] if data.meta[i]["source"] in natus and data.meta[i]["year"] and int(data.meta[i]["year"]) <= 2023])
    late = np.array([i for i in test if data.meta[i]["source"] in natus and data.meta[i]["year"] and int(data.meta[i]["year"]) >= 2025])
    if len(early) and len(late):
        fit = np.array([i for i in early if data.meta[i]["split"] == "train"])
        tune = np.array([i for i in early if data.meta[i]["split"] == "val"])
        temporal = Problem(data, fit, tune)
        late_weights = bootstrap_weights([data.meta[i]["patient"] for i in late], N_BOOT)
        rows = []
        for label, montage in (("selected", chosen), ("all 19", best[19]["montage"] if 19 in best else names(range(19)))):
            alpha = temporal.evaluate(indices(montage))["alpha"]
            result = scores(temporal, *squared_errors(temporal, montage, alpha, late), late_weights)
            rows.append({"montage": montage, "label": label, "fit_recordings_2018_2023": len(fit), "test_recordings_2025_2026": len(late),
                         **{f"test_{key}": value for key, value in fmt(result["composite"]).items()},
                         **{family: round(float(result[family][0]), 4) for family in FAMILIES}})
        write(out / "temporal_validation.csv", rows)


if __name__ == "__main__":
    main()
