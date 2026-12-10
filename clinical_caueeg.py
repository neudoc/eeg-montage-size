"""Clinical-task evaluation on CAUEEG: does a reduced montage keep diagnostic information?

CAUEEG is never used to choose the montage or to fit the reconstruction model.
Tasks (the dataset's own benchmark definitions and splits):
    abnormal   normal vs abnormal
    dementia   normal vs MCI vs dementia
For each montage three feature sets are compared with the full 19-channel features:
    native          features computed from the reduced montage alone
    reconstructed   full-montage features predicted from the reduced montage by the ridge
                    model fitted on the development training patients (CAUEEG unseen)
    full19          the measured full-montage features (reference)
Classifier: standardisation + L2 logistic regression, penalty chosen by inner cross-validation.
Reported: AUC on the benchmark test split (bootstrap CI) and repeated stratified 5-fold
cross-validation over all labelled recordings.
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from montage_search import HERE, Problem, indices, load_dataset, names

TASKS = {"abnormal": "task1.json", "dementia": "task2.json"}


def caueeg_patients(data) -> dict[int, str]:
    """Patient of every CAUEEG row. The public files carry no identifier, but most recordings were located in the
    hospital archive (match_caueeg.py), whose hashed patient key then groups the recordings of one person.
    Recordings that were not located form their own group."""
    by_id = {row["rec_id"]: row for row in data.meta}
    with (HERE / "manifest" / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        manifest = {row["rec_id"]: row for row in csv.DictReader(handle)}
    patient: dict[str, str] = {}
    with (HERE / "manifest" / "private" / "caueeg_matches.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            match = manifest.get(row["matched_rec_id"])
            if match and match["patient_known"] == "yes":
                patient.setdefault(row["caueeg_rec_id"], match["patient"])
    return {i: patient.get(row["rec_id"], "single_" + row["rec_id"]) for i, row in enumerate(data.meta) if row["source"] == "caueeg"}


def load_tasks(caueeg_dir: Path, serial_to_row: dict[str, int], patient_of: dict[int, str] | None = None) -> dict[str, dict[str, object]]:
    tasks = {}
    for task, file_name in TASKS.items():
        spec = json.loads((caueeg_dir / file_name).read_text(encoding="utf-8"))
        rows, labels, parts = [], [], []
        for part in ("train", "validation", "test"):
            for item in spec[f"{part}_split"]:
                if item["serial"] in serial_to_row:
                    rows.append(serial_to_row[item["serial"]])
                    labels.append(int(item["class_label"]))
                    parts.append(part)
        listed = sum(len(spec[f"{part}_split"]) for part in ("train", "validation", "test"))
        groups = np.array([patient_of[row] if patient_of else str(row) for row in rows])
        tasks[task] = {"rows": np.array(rows), "y": np.array(labels), "part": np.array(parts), "listed": listed,
                       "classes": spec["class_label_to_name"], "groups": groups}
    return tasks


def auc(y: np.ndarray, probability: np.ndarray) -> float:
    if probability.shape[1] == 2:
        return float(roc_auc_score(y, probability[:, 1]))
    return float(roc_auc_score(y, probability, multi_class="ovr", average="macro"))


def classifier(inner_cv: bool = True):
    if inner_cv:
        model = LogisticRegressionCV(Cs=np.logspace(-4, 0, 5), cv=3, max_iter=3000, scoring="neg_log_loss")
    else:
        model = LogisticRegression(C=0.01, max_iter=3000)
    return make_pipeline(StandardScaler(), model)


def benchmark_split(x: np.ndarray, task: dict[str, object], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float, np.ndarray]:
    part, y = task["part"], task["y"]
    fit = part != "test"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = classifier().fit(x[fit], y[fit])
    probability = model.predict_proba(x[~fit])
    truth = y[~fit]
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < n_boot:
        pick = rng.integers(0, len(truth), len(truth))
        if len(np.unique(truth[pick])) == len(np.unique(truth)):
            values.append(auc(truth[pick], probability[pick]))
    return auc(truth, probability), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)), probability


def cross_validated(x: np.ndarray, y: np.ndarray, groups: np.ndarray, repeats: int = 5, inner_cv: bool = True) -> tuple[float, float]:
    """Stratified five-fold cross-validation in which all recordings of a patient share a fold."""
    values = []
    for repeat in range(repeats):
        for fit, test in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=repeat).split(x, y, groups):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = classifier(inner_cv).fit(x[fit], y[fit])
            values.append(auc(y[test], model.predict_proba(x[test])))
    per_repeat = np.array(values).reshape(repeats, 5).mean(axis=1)
    return float(per_repeat.mean()), float(per_repeat.std())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caueeg", type=Path, required=True, help="folder of the CAUEEG data set")
    parser.add_argument("--montages", nargs="+", required=True, help="e.g. Fp2-F3-T5-P4; use 'best' to read work/search/main")
    parser.add_argument("--out", type=Path, default=HERE / "work" / "results" / "clinical_caueeg.csv")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()

    data = load_dataset()
    with (HERE / "manifest" / "private" / "paths.csv").open(newline="", encoding="utf-8") as handle:
        stem_of = {row["rec_id"]: Path(row["path"]).stem for row in csv.DictReader(handle)}
    serial_to_row = {stem_of[row["rec_id"]]: i for i, row in enumerate(data.meta) if row["source"] == "caueeg"}
    tasks = load_tasks(args.caueeg, serial_to_row, caueeg_patients(data))
    problem = Problem(data, data.rows(split={"train"}), data.rows(split={"val"}))

    montages = []
    for item in args.montages:
        if item == "best":
            search = HERE / "work" / "search" / "main"
            for file in sorted(search.glob("exhaustive_k*.csv")) + [search / "greedy_k6_19.csv"]:
                if file.exists():
                    with file.open(newline="", encoding="utf-8") as handle:
                        rows = list(csv.DictReader(handle))
                    best_by_k: dict[int, dict[str, str]] = {}
                    for row in rows:
                        if int(row["k"]) not in best_by_k:
                            best_by_k[int(row["k"])] = row
                    montages += [(row["montage"], row["alpha"]) for row in best_by_k.values()]
        else:
            montages.append((item, None))

    results = []
    for task_name, task in tasks.items():
        rows, y = task["rows"], task["y"]
        test_groups = set(task["groups"][task["part"] == "test"])
        shared = sum(group in test_groups for group in task["groups"][task["part"] != "test"])
        print(task_name, "recordings with features", len(rows), "of", task["listed"], "classes", task["classes"], "patients", len(set(task["groups"])),
              "| benchmark test recordings", int((task["part"] == "test").sum()), "training recordings of the same patients", shared, flush=True)
        full = problem.standardise(rows)
        entries = [("full19", "all 19", 19, full)]
        for montage, alpha in montages:
            subset = indices(montage)
            if alpha is None:
                alpha = problem.evaluate(subset)["alpha"]
            native, _ = problem.inputs(subset, rows, problem.fit(subset)[0])
            reconstructed = problem.predict(subset, rows, alpha)
            entries += [("native", montage, len(subset), native), ("reconstructed", montage, len(subset), reconstructed)]

        def run(kind: str, montage: str, k: int, x: np.ndarray) -> dict[str, object]:
            test_auc, low, high, _ = benchmark_split(x, task)
            cv_mean, cv_sd = cross_validated(x, y, task["groups"], args.repeats)
            return {"task": task_name, "features": kind, "montage": montage, "k": k, "n": len(rows), "n_features": x.shape[1],
                    "test_auc": round(test_auc, 4), "test_ci_low": round(low, 4), "test_ci_high": round(high, 4),
                    "cv_auc": round(cv_mean, 4), "cv_sd": round(cv_sd, 4)}

        done = Parallel(n_jobs=args.jobs)(delayed(run)(*entry) for entry in entries)
        results += done
        for row in done:
            print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
