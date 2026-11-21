"""Supplementary table: the whole analysis repeated with 60 s of signal per recording.

Reads the result files of the main analysis (this folder, window 30-300 s) and of two repetitions that
differ only in extract.py (fixed window 30-90 s; the cleanest 60 s within 30-300 s), and writes
paper1/parts/supplementary_table_windows.md and paper1/numbers_windows.txt.

    python window_sensitivity_p1.py --fixed ../window_30_90 --cleanest ../clean_60s
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from table_helpers import ci, f2, f3, n, p1, read, spaced, table

HERE = Path(__file__).resolve().parent
PARTS = HERE / "paper1" / "parts"
DOMAINS = ["spectral", "functional", "directed", "microstate", "graph", "topography"]
SOURCES = ["Heukseok Natus", "Heukseok TWin", "Gwangmyeong Natus"]


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def span(values: list[float]) -> str:
    return f"{f3(min(values))}–{f3(max(values))}"


def load(folder: Path) -> dict[str, object]:
    p1_dir, old = folder / "work" / "results_p1", folder / "work" / "results"
    data: dict[str, object] = {"flow": {r["item"]: r["value"] for r in read(old / "flow_numbers.csv")}}
    data["ranking"] = {r["montage"]: r for r in read(p1_dir / "recommended_k4.csv")}
    montages = read(p1_dir / "montages_test.csv")
    data["rep"] = next(r for r in montages if r["label"] == "representative")
    data["all19"] = next(r for r in read(old / "performance_by_k.csv") if r["k"] == "19")
    data["measures"] = read(p1_dir / "measure_table.csv")
    data["drop"] = read(p1_dir / "electrode_drop.csv")[1:]
    data["moves"] = read(p1_dir / "displacement.csv")
    data["loso"] = read(p1_dir / "leave_one_source_out.csv")
    data["signal_robustness"] = read(p1_dir / "signal_robustness.csv")
    data["feature_stability"] = {r["item"]: r["value"] for r in read(p1_dir / "feature_stability.csv")}
    data["signal_stability"] = {r["item"]: r["value"] for r in read(p1_dir / "signal_stability.csv")}
    development = {r["rec_id"] for r in read(folder / "manifest" / "recordings.csv") if r["split"] in ("train", "val", "test")}
    seconds = np.array([2.0 * int(r["n_clean"]) for r in read(folder / "work" / "extract_log.csv") if r["status"] == "ok" and r["rec_id"] in development])
    assert len(seconds) == int(data["flow"]["analysed"]), (folder, len(seconds))
    data["seconds"] = seconds
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", type=Path, default=HERE.parent / "window_30_90")
    parser.add_argument("--cleanest", type=Path, default=HERE.parent / "clean_60s")
    args = parser.parse_args()
    names = ["Main analysis: 30–300 s", "Fixed window: 30–90 s", "Cleanest 60 s within 30–300 s"]
    runs = [load(HERE), load(args.fixed), load(args.cleanest)]
    main_run = runs[0]
    order = sorted(main_run["ranking"])
    numbers: list[str] = []

    def column(fn) -> list[object]:
        return [fn(run) for run in runs]

    def members(run) -> set[str]:
        return {m for m, r in run["ranking"].items() if r["in_top_of_both"] == "1"}

    def agreement(run, key: str) -> str:
        if run is main_run:
            return "–"
        return f3(spearman(np.array([float(main_run["ranking"][m][key]) for m in order]), np.array([float(run["ranking"][m][key]) for m in order])))

    def seconds(run) -> str:
        q1, median, q3 = np.percentile(run["seconds"], [25, 50, 75])
        return f"{median:.0f} ({q1:.0f}–{q3:.0f})"

    def recommended(run) -> str:
        own = members(run)
        return str(len(own)) if run is main_run else f"{len(own)} ({len(own & members(main_run))})"

    def rank_of(run, key: str) -> str:
        return run["ranking"][run["rep"]["montage"]][key]

    def withheld(run, kind: str) -> str:
        if kind == "feature":
            values = [next(float(r["heldout_value"]) for r in run["loso"] if r["held_out"] == s and r["montage_origin"] == "chosen with all sources") for s in SOURCES]
        else:
            values = [next(float(r["value"]) for r in run["signal_robustness"] if r["analysis"] == "source withheld from fitting" and r["group"] == s) for s in SOURCES]
        return ", ".join(f3(v) for v in values)

    def count(run, label: str) -> int:
        return sum(r["category"] == label for r in run["measures"])

    def fraction(run) -> str:
        return p1(float(run["rep"]["feature_value"]) / float(run["all19"]["test_composite"]))

    def stability(run, which: str) -> str:
        rep = run["rep"]["montage"]
        if which == "signal":
            return run["signal_stability"][f"{rep} chosen"]
        return run["feature_stability"][f"{rep}: rank median (minimum-maximum)"].replace("-", "–")

    rows = [
        ["Recordings analysed (patients)", *column(lambda r: f"{n(r['flow']['analysed'])} ({n(r['flow']['patients'])})")],
        ["Recordings excluded by quality control", *column(lambda r: n(r["flow"]["quality"]))],
        ["Artifact-free signal per recording, s: median (IQR)", *column(seconds)],
        ["Representative montage (rule of section 2.8)", *column(lambda r: spaced(r["rep"]["montage"]))],
        ["Its rank by feature reconstruction / signal reproduction", *column(lambda r: f"{rank_of(r, 'rank_feature')} / {rank_of(r, 'rank_signal')}")],
        ["Montages in the recommended set (also in that of the main analysis)", *column(recommended)],
        ["Rank correlation with the main analysis, 3876 montages: feature reconstruction", *column(lambda r: agreement(r, "feature_composite"))],
        ["Rank correlation with the main analysis, 3876 montages: signal reproduction", *column(lambda r: agreement(r, "signal_score"))],
        ["Feature reconstruction, composite (95% CI)", *column(lambda r: ci(r["rep"], "feature_value", "feature_ci_low", "feature_ci_high"))],
        ["Signal reproduction (95% CI)", *column(lambda r: ci(r["rep"], "signal_value", "signal_ci_low", "signal_ci_high"))],
        ["Feature reconstruction with all 19 electrodes", *column(lambda r: f3(r["all19"]["test_composite"]))],
        ["Representative montage as % of 19 electrodes", *column(fraction)],
        *[[f"Feature reconstruction, {domain} domain", *column(lambda r, domain=domain: f2(r["rep"][domain]))] for domain in DOMAINS],
        ["Groups of measures: reliable / approximate / not recoverable", *column(lambda r: f"{count(r, 'reliable')} / {count(r, 'approximate')} / {count(r, 'not recoverable')}")],
        ["Source withheld from fitting, feature reconstruction (A Natus, A TWin, B)", *column(lambda r: withheld(r, "feature"))],
        ["Source withheld from fitting, signal reproduction (A Natus, A TWin, B)", *column(lambda r: withheld(r, "signal"))],
        ["One electrode lost: feature reconstruction", *column(lambda r: span([float(x["feature_value"]) for x in r["drop"]]))],
        ["One electrode lost: signal reproduction", *column(lambda r: span([float(x["signal_value"]) for x in r["drop"]]))],
        ["One electrode misplaced, model unaware: feature reconstruction", *column(lambda r: span([float(x["feature_unaware_value"]) for x in r["moves"]]))],
        ["One electrode misplaced, model unaware: signal reproduction", *column(lambda r: span([float(x["signal_unaware_value"]) for x in r["moves"]]))],
        ["One electrode misplaced, model refitted: feature reconstruction", *column(lambda r: span([float(x["feature_refit_value"]) for x in r["moves"]]))],
        ["Re-divisions of the patients: rank by feature reconstruction, median (range) of 20", *column(lambda r: stability(r, "feature"))],
        ["Re-divisions of the patients: first by signal reproduction, of 100", *column(lambda r: stability(r, "signal"))],
    ]
    text = ["**Table S7.** The analysis repeated with 60 s of signal per recording. Recordings, patient partition and all steps after the extraction of the "
            "cross-spectra are those of the main analysis; the representative montage was derived anew in each analysis by the rule of section 2.8. "
            "Ranks are from the validation partition, scores from the test partition.", "", table(["", *names], rows), ""]
    (PARTS / "supplementary_table_windows.md").write_text("\n".join(text), encoding="utf-8")

    for name, run in zip(names, runs):
        rep = run["rep"]
        numbers.append(f"{name}: analysed {run['flow']['analysed']} patients {run['flow']['patients']} excluded {run['flow']['quality']} test {run['flow']['test']} "
                       f"clean seconds {seconds(run)} fully clean 60 s {int((run['seconds'] >= 60).sum())}")
        numbers.append(f"{name}: representative {rep['montage']} ranks {rank_of(run, 'rank_feature')}/{rank_of(run, 'rank_signal')} feature {rep['feature_value']} "
                       f"[{rep['feature_ci_low']},{rep['feature_ci_high']}] signal {rep['signal_value']} [{rep['signal_ci_low']},{rep['signal_ci_high']}] "
                       f"all19 {run['all19']['test_composite']} fraction {float(rep['feature_value']) / float(run['all19']['test_composite']):.4f} "
                       + " ".join(f"{d}={rep[d]}" for d in DOMAINS))
        numbers.append(f"{name}: recommended set {sorted(members(run))}; in common with main {len(members(run) & members(main_run))}; "
                       f"rank correlation with main feature {agreement(run, 'feature_composite')} signal {agreement(run, 'signal_score')}")
        numbers.append(f"{name}: measures {count(run, 'reliable')}/{count(run, 'approximate')}/{count(run, 'not recoverable')}; "
                       f"stability feature {stability(run, 'feature')} signal {stability(run, 'signal')}; "
                       f"signal winners {[(k, v) for k, v in run['signal_stability'].items() if k.startswith('chosen montage')]}")
    category = [{(r["domain"], r["measure"]): (r["category"], r["r2"]) for r in run["measures"]} for run in runs]
    for key in category[0]:
        if len({c[key][0] for c in category}) > 1:
            numbers.append(f"category differs: {key[0]} | {key[1]}: " + "; ".join(f"{c[key][1]} {c[key][0]}" for c in category))
    (HERE / "paper1" / "numbers_windows.txt").write_text("\n".join(numbers) + "\n", encoding="utf-8")
    print("\n".join(text))
    print("\n".join(numbers))


if __name__ == "__main__":
    main()
