"""Tables of the study-1 manuscript (design basis of a four-electrode device), as Markdown.

Every number comes from a result file in work/results_p1 (or work/results for the cohort and the
feature criterion by number of electrodes). Output: paper1/parts/tables.md,
paper1/parts/supplementary_tables.md, paper1/numbers.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from table_helpers import SOURCE_LABEL, ci, f2, f3, half_up, n, p1, read, spaced, table

HERE = Path(__file__).resolve().parent
P1 = HERE / "work" / "results_p1"
OLD = HERE / "work" / "results"
PARTS = HERE / "paper1" / "parts"
DOMAINS = ["spectral", "functional", "directed", "microstate", "graph", "topography"]
LABELS = {"representative": "Representative", "recommended set": "Recommended set", "best by feature reconstruction": "Best by feature reconstruction",
          "second by feature reconstruction": "Second by feature reconstruction",
          "best left-right symmetric (feature reconstruction)": "Best left–right symmetric montage", "forehead and posterior temporal": "Forehead and posterior temporal",
          "forehead and occipital": "Forehead and occipital", "frontal and parietal": "Frontal and parietal", "central and occipital": "Central and occipital",
          "temporal chain": "Temporal chain", "midline and O1": "Midline and O1"}
SUBGROUP = {"age under 18": "Age under 18 years", "age 18-39": "Age 18–39 years", "age 40-64": "Age 40–64 years", "age 65-79": "Age 65–79 years",
            "age 80 or older": "Age 80 years or older", "female": "Female", "male": "Male", "artifact-free 60 s": "Window entirely artifact-free (60 s)",
            "artifact-free 50-58 s": "Window with 50–58 s artifact-free", "window from 30 s": "Window starting 30 s after the start of the recording",
            "window from 32-118 s": "Window starting after 32–118 s", "window from 120 s or later": "Window starting after 120 s or later"}
CATEGORY = {"reliable": "reliable", "approximate": "approximate", "not recoverable": "not recoverable"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representative", required=True)
    args = parser.parse_args()
    rep = args.representative
    out: list[str] = []
    sup: list[str] = []
    numbers: list[str] = []

    # ---------------- Table 1: recordings
    cohort = [row for row in read(OLD / "cohort_table.csv") if row["train"] != "0"]
    flow = {row["item"]: row["value"] for row in read(OLD / "flow_numbers.csv")}
    spec = [("Archive entries", lambda r: n(r["recordings_found"])), ("Recordings analysed", lambda r: n(r["used"])), ("Patients", lambda r: n(r["patients"])),
            ("Patients with two or more examinations", lambda r: n(r["patients_with_repeat_visits"])),
            ("Recording years", lambda r: r["years"].replace("-", "–")),
            ("Sampling rate, Hz (recordings)", lambda r: r["sampling_rates_hz"].replace(";", ",")),
            ("Age, years: median (IQR)", lambda r: f"{float(r['age_median']):.0f} ({float(r['age_q1']):.0f}–{float(r['age_q3']):.0f})"),
            ("Younger than 18 years", lambda r: n(r["age_under_18"])),
            ("Female / male / not recorded", lambda r: f"{n(r['female'])} / {n(r['male'])} / {n(r['sex_unknown'])}"),
            ("Artifact-free signal, s: median (lower quartile)", lambda r: f"{float(r['clean_seconds_median']):.0f} ({float(r['clean_seconds_q1']):.0f})"),
            ("Training: recordings / patients", lambda r: f"{n(r['train'])} / {n(r['train_patients'])}"),
            ("Validation: recordings / patients", lambda r: f"{n(r['val'])} / {n(r['val_patients'])}"),
            ("Test: recordings / patients", lambda r: f"{n(r['test'])} / {n(r['test_patients'])}")]
    out += ["**Table 1.** Recordings and patients. A patient recorded with both systems of hospital A is counted under each system but belongs to one partition; "
            f"in all there are {n(flow['analysed'])} recordings of {n(flow['patients'])} patients ({n(flow['train_patients'])} training, {n(flow['val_patients'])} validation, "
            f"{n(flow['test_patients'])} test patients). Recording years of hospital A include 13 TWin recordings with dates before 2012 and four Natus recordings from 2018. IQR, interquartile range.", "",
            table(["", *[SOURCE_LABEL[row["source"]] for row in cohort]], [[label, *[fn(row) for row in cohort]] for label, fn in spec]), ""]
    numbers.append("flow: " + ", ".join(f"{k}={v}" for k, v in flow.items()))

    # ---------------- Table 2: the 773 features (static)
    out += ["**Table 2.** The 773 quantitative features of the full 19-channel recording that the feature-reconstruction criterion asks a reduced montage to predict.", "",
            table(["Feature domain", "Features", "Number"], [
                ["Spectral", "per electrode: log power and relative power in five bands, log total power, alpha centre frequency, Hjorth mobility and complexity", 266],
                ["Functional connectivity", "coherence, weighted phase-lag index and phase-locking value in five bands: node strength of each electrode and global mean", 300],
                ["Directed connectivity", "phase-slope index in five bands: net outflow of each electrode and anterior-to-posterior flow", 100],
                ["Microstate", "four classes: mean duration, coverage, occurrence; transition probabilities; global explained variance", 25],
                ["Graph", "coherence and weighted phase-lag networks in five bands: clustering coefficient, global efficiency, strength heterogeneity", 30],
                ["Topography", "per band: anterior–posterior gradient, right–left asymmetry of eight homologous pairs, mean log power; centre of gravity of alpha power", 52]]), ""]

    # ---------------- Table 3: recommended set and alternatives
    montages = read(P1 / "montages_test.csv")
    rows = []
    for r in montages:
        is_rep = r["montage"] == rep
        rows.append([LABELS[r["label"]], spaced(r["montage"]), r["rank_feature"], r["rank_signal"], ci(r, "feature_value", "feature_ci_low", "feature_ci_high"),
                     "—" if is_rep else ci(r, "feature_diff_value", "feature_diff_ci_low", "feature_diff_ci_high"),
                     ci(r, "signal_value", "signal_ci_low", "signal_ci_high"),
                     "—" if is_rep else ci(r, "signal_diff_value", "signal_diff_ci_low", "signal_diff_ci_high")])
        numbers.append(f"montage {r['label']} {r['montage']} ranks {r['rank_feature']}/{r['rank_signal']} val {r['val_feature']}/{r['val_signal']} "
                       f"feature {r['feature_value']} [{r['feature_ci_low']},{r['feature_ci_high']}] diff {r['feature_diff_value']} [{r['feature_diff_ci_low']},{r['feature_diff_ci_high']}] "
                       f"signal {r['signal_value']} [{r['signal_ci_low']},{r['signal_ci_high']}] diff {r['signal_diff_value']} [{r['signal_diff_ci_low']},{r['signal_diff_ci_high']}] "
                       + " ".join(f"{d}={r[d]}" for d in DOMAINS))
    n_recommended = sum(r["label"] in ("representative", "recommended set") for r in montages)
    out += [f"**Table 3.** Four-electrode montages. The recommended set comprises the {n_recommended} montages that were among the best 1% (38 of 3876) by both criteria on the validation "
            "patients; the representative montage has the best mean rank. Ranks are on the validation patients; scores and differences from the representative montage are on "
            "the test patients (95% confidence interval; patients resampled jointly).", "",
            table(["", "Montage", "Rank, feature reconstruction", "Rank, signal reproduction", "Feature reconstruction (composite)", "Difference", "Signal reproduction", "Difference"], rows), ""]

    # ---------------- Table 4: what a four-electrode device can measure
    measures = read(P1 / "measure_table.csv")
    rows = [[r["domain"], r["measure"], r["n_features"], ci(r, "r2", "ci_low", "ci_high"),
             f"{f2(r['r2_montage_electrodes'])} / {f2(r['r2_other_electrodes'])}" if r.get("r2_montage_electrodes") else "", CATEGORY[r["category"]]] for r in measures]
    counts = {label: sum(r["category"] == label for r in measures) for label in CATEGORY}
    out += [f"**Table 4.** Measures of the 19-channel recording reconstructed from the representative four-electrode montage ({spaced(rep)}) in the test patients: mean $R^2$ of "
            "the features of each group (95% confidence interval). For per-electrode spectral measures the mean is also given separately for the four montage electrodes and "
            "the fifteen others. Categories were fixed in advance: reliable, $R^2 \\geq 0.80$; approximate, 0.50–0.80; not recoverable, below 0.50.", "",
            table(["Domain", "Measure", "Features", "$R^2$", "Montage / other electrodes", "Category"], rows), ""]
    numbers.append(f"measures: {counts}")
    for r in measures:
        numbers.append(f"measure {r['domain']} | {r['measure']} n={r['n_features']} r2={r['r2']} [{r['ci_low']},{r['ci_high']}] {r['category']} on/off {r.get('r2_montage_electrodes')}/{r.get('r2_other_electrodes')}")
    for domain in dict.fromkeys(r["domain"] for r in measures):
        part = [r for r in measures if r["domain"] == domain]
        numbers.append(f"measures {domain}: " + ", ".join(f"{label} {sum(r['category'] == label for r in part)}" for label in CATEGORY))

    # ---------------- Table 5: robustness of the representative montage, both criteria
    signal = read(P1 / "signal_robustness.csv")
    loso = read(P1 / "leave_one_source_out.csv")
    temporal = read(P1 / "temporal_validation.csv")[0]
    subgroups = {r["subgroup"]: r for r in read(P1 / "subgroups.csv")}
    rep_row = next(r for r in montages if r["montage"] == rep)
    sig = lambda analysis, group="": next(r for r in signal if r["analysis"] == analysis and r["group"] == group)
    rows = [["All test patients", n(sig("all test patients")["n_recordings"]), ci(rep_row, "feature_value", "feature_ci_low", "feature_ci_high"),
             ci(sig("all test patients"), "value", "ci_low", "ci_high")]]
    for source in ("Heukseok Natus", "Heukseok TWin", "Gwangmyeong Natus"):
        own = next(r for r in loso if r["held_out"] == source and r["montage_origin"].startswith("model trained with this source"))
        s = sig("test patients of the source", source)
        rows.append([f"Test patients of {SOURCE_LABEL[source]}", n(own["n_recordings"]), ci(own, "heldout_value", "heldout_ci_low", "heldout_ci_high"), ci(s, "value", "ci_low", "ci_high")])
        numbers.append(f"source {source}: feature {own['heldout_value']} [{own['heldout_ci_low']},{own['heldout_ci_high']}] signal {s['value']} [{s['ci_low']},{s['ci_high']}]")
    for source in ("Heukseok Natus", "Heukseok TWin", "Gwangmyeong Natus"):
        held = next(r for r in loso if r["held_out"] == source and r["montage_origin"] == "chosen with all sources")
        s = sig("source withheld from fitting", source)
        rows.append([f"{SOURCE_LABEL[source]} withheld from model fitting: all its recordings", n(held["n_recordings"]),
                     ci(held, "heldout_value", "heldout_ci_low", "heldout_ci_high"), ci(s, "value", "ci_low", "ci_high")])
        without_f = next(r for r in loso if r["held_out"] == source and r["montage_origin"] == "chosen without this source")
        without_s = sig("source withheld; montage chosen without it", source)
        numbers.append(f"withheld {source}: feature {held['heldout_value']} [{held['heldout_ci_low']},{held['heldout_ci_high']}] rank {held['rank_without_this_source']} "
                       f"(chosen without: {without_f['montage']} {without_f['heldout_value']}) | signal {s['value']} [{s['ci_low']},{s['ci_high']}] rank {s['rank_without_source']} "
                       f"(chosen without: {without_s['montage']} {without_s['value']})")
    late = next(r for r in signal if r["analysis"].startswith("fitted on recordings up to 2023"))
    rows.append([f"Fitted on recordings up to 2023 ({n(temporal['fit_recordings_2018_2023'])}), tested on 2025–2026", n(temporal["test_recordings_2025_2026"]),
                 ci(temporal, "test_value", "test_ci_low", "test_ci_high"), ci(late, "value", "ci_low", "ci_high")])
    numbers.append(f"temporal: feature {temporal['test_value']} [{temporal['test_ci_low']},{temporal['test_ci_high']}] signal {late['value']} [{late['ci_low']},{late['ci_high']}]")
    for key, label in SUBGROUP.items():
        f, s = subgroups[key], sig("subgroup of test patients", key)
        rows.append([label, n(f["n_recordings"]), ci(f, "composite_value", "composite_ci_low", "composite_ci_high"), ci(s, "value", "ci_low", "ci_high")])
        numbers.append(f"subgroup {key} n={f['n_recordings']}: feature {f['composite_value']} [{f['composite_ci_low']},{f['composite_ci_high']}] signal {s['value']} [{s['ci_low']},{s['ci_high']}]")
    out += [f"**Table 5.** Robustness of the representative montage ({spaced(rep)}): feature-reconstruction composite and signal-reproduction score with 95% confidence intervals.", "",
            table(["Evaluation", "Recordings", "Feature reconstruction", "Signal reproduction"], rows), ""]

    # ---------------- Table 6: electrode loss and displacement
    drop = read(P1 / "electrode_drop.csv")
    rows = [["Intended montage", spaced(drop[0]["montage"]), ci(drop[0], "feature_value", "feature_ci_low", "feature_ci_high"), "—",
             ci(drop[0], "signal_value", "signal_ci_low", "signal_ci_high"), "—"]]
    for r in drop[1:]:
        rows.append([f"{r['removed']} lost", spaced(r["montage"]), ci(r, "feature_value", "feature_ci_low", "feature_ci_high"),
                     ci(r, "feature_change_value", "feature_change_ci_low", "feature_change_ci_high"),
                     ci(r, "signal_value", "signal_ci_low", "signal_ci_high"), ci(r, "signal_change_value", "signal_change_ci_low", "signal_change_ci_high")])
        numbers.append(f"drop {r['removed']}: feature {r['feature_value']} change {r['feature_change_value']} | signal {r['signal_value']} change {r['signal_change_value']}")
    out += ["**Table 6.** Loss of one electrode. Scores of the three remaining electrodes, with a model fitted for those three, and change from the intended montage "
            "(test patients, 95% confidence interval).", "",
            table(["", "Electrodes", "Feature reconstruction", "Change", "Signal reproduction", "Change"], rows), ""]
    moves = read(P1 / "displacement.csv")
    rows = []
    for r in moves:
        rows.append([f"{r['electrode']} worn at {r['worn_at']}", ci(r, "feature_unaware_value", "feature_unaware_ci_low", "feature_unaware_ci_high"), f3(r["feature_refit_value"]),
                     ci(r, "signal_unaware_value", "signal_unaware_ci_low", "signal_unaware_ci_high"), f3(r["signal_refit_value"])])
        numbers.append(f"move {r['electrode']}->{r['worn_at']}: feature unaware {r['feature_unaware_value']} refit {r['feature_refit_value']} | signal unaware {r['signal_unaware_value']} refit {r['signal_refit_value']}")
    fu = np.array([float(r["feature_unaware_value"]) for r in moves]); fr = np.array([float(r["feature_refit_value"]) for r in moves])
    su = np.array([float(r["signal_unaware_value"]) for r in moves]); sr = np.array([float(r["signal_refit_value"]) for r in moves])
    numbers.append(f"displacement summary: feature unaware {fu.min():.4f}-{fu.max():.4f} (median {np.median(fu):.4f}), refit {fr.min():.4f}-{fr.max():.4f} (median {np.median(fr):.4f}); "
                   f"signal unaware {su.min():.4f}-{su.max():.4f} (median {np.median(su):.4f}), refit {sr.min():.4f}-{sr.max():.4f} (median {np.median(sr):.4f})")
    out += ["**Table 7.** One electrode worn at a neighbouring 10–20 position. *Model unaware*: the model fitted for the intended montage receives the signals of the displaced "
            "electrode (95% confidence interval). *Model refitted*: score when the model is fitted for the displaced montage. Test patients.", "",
            table(["Displacement", "Feature reconstruction, model unaware", "Model refitted", "Signal reproduction, model unaware", "Model refitted"], rows), ""]

    # ---------------- Table 8: by number of electrodes
    feature_k = {int(r["k"]): r for r in read(OLD / "performance_by_k.csv")}
    signal_k = {int(r["k"]): r for r in read(P1 / "signal_by_k.csv")}
    def by_k(sizes):
        rows = []
        for k in sizes:
            f, s = feature_k[k], signal_k[k]
            rows.append([k, spaced(f["montage"]) if k <= 8 else "", ci(f, "test_composite", "test_composite_lo", "test_composite_hi"), p1(f["fraction_of_19"]),
                         ci(f, "gain_over_k_minus_1", "gain_lo", "gain_hi") if f.get("gain_over_k_minus_1") else "—",
                         spaced(s["montage"]) if k <= 8 else "", ci(s, "test_value", "test_ci_low", "test_ci_high"),
                         ci(s, "gain_value", "gain_ci_low", "gain_ci_high") if s.get("gain_value") else "—"])
        return rows
    header = ["Electrodes", "Best montage, feature reconstruction", "Composite", "% of 19 electrodes", "Gain from last electrode",
              "Best montage, signal reproduction", "Score", "Gain from last electrode"]
    out += ["**Table 8.** Performance of the best montage of each size on the test patients, for context. Feature reconstruction: exhaustive search for 2–5 electrodes, stepwise "
            "search above; composite with all 19 electrodes is the ceiling of the method. Signal reproduction: exhaustive search at every size; the score with 19 electrodes is 1 "
            "by definition. Montages are listed up to eight electrodes (table S1 gives all sizes).", "", table(header, by_k([2, 3, 4, 5, 6, 8, 10, 12, 16, 19])), ""]
    for k in range(2, 20):
        f, s = feature_k[k], signal_k[k]
        numbers.append(f"k={k}: feature {f['montage']} {f['test_composite']} [{f['test_composite_lo']},{f['test_composite_hi']}] frac {f['fraction_of_19']} gain {f.get('gain_over_k_minus_1')} | "
                       f"signal {s['montage']} {s['test_value']} [{s['test_ci_low']},{s['test_ci_high']}] gain {s.get('gain_value')} [{s.get('gain_ci_low')},{s.get('gain_ci_high')}] "
                       + " ".join(f"{band}={s[f'test_{band}']}" for band in ("delta", "theta", "alpha", "beta", "gamma")))

    # ---------------- Supplementary
    sup += ["**Table S1.** Best montage of every size (test patients).", "",
            table(["Electrodes", "Feature reconstruction: montage", "Composite", "Signal reproduction: montage", "Score"],
                  [[k, spaced(feature_k[k]["montage"]) if k < 19 else "all", ci(feature_k[k], "test_composite", "test_composite_lo", "test_composite_hi"),
                    spaced(signal_k[k]["montage"]) if k < 19 else "all", ci(signal_k[k], "test_value", "test_ci_low", "test_ci_high")] for k in range(2, 20)]), ""]
    fs_, ss_ = read(P1 / "feature_stability.csv"), read(P1 / "signal_stability.csv")
    sup += ["**Table S2.** Stability of the four-electrode choice when the training and validation patients are re-divided at random (75% for fitting, 25% for selection).", "",
            table(["Feature reconstruction (20 re-divisions)", "Value"], [[r["item"].replace("-", ", ") if "electrode" not in r["item"] and "re-divisions" not in r["item"] else r["item"], r["value"]] for r in fs_]), "",
            table(["Signal reproduction (100 re-divisions)", "Value"], [[r["item"].replace("-", ", ") if "electrode" not in r["item"] and "re-divisions" not in r["item"] else r["item"], r["value"]] for r in ss_]), ""]
    numbers += [f"feature stability {r['item']}: {r['value']}" for r in fs_] + [f"signal stability {r['item']}: {r['value']}" for r in ss_]
    weights = read(P1 / "weight_sensitivity.csv")
    first = weights[0]
    numbers.append("weights: " + str({k: v for k, v in first.items() if v}))
    rows = [["5000 random weightings of the six domains",
             f"first in {p1(first['selected_is_first'])}%, among the best 10 in {p1(first['selected_in_top_10'])}%, among the best 1% in {p1(first['selected_in_top_1_percent'])}%; median rank {float(first['median_rank']):.0f}",
             first["most_frequent_winners"].replace("-", ", ")]]
    for r in weights[1:]:
        if r["analysis"].startswith("without"):
            rows.append([r["analysis"].replace("without ", "Without the ") + " domain", f"rank {r['selected_rank']}", spaced(r["winner"])])
            numbers.append(f"weights {r['analysis']}: winner {r['winner']} representative rank {r['selected_rank']}")
    sup += ["**Table S3.** Feature reconstruction: dependence of the ranking of the representative montage on the weighting of the six feature domains (validation patients).", "",
            table(["Weighting", "Position of the representative montage", "Best montage(s) under this weighting"], rows), ""]
    reference = read(P1 / "reference_sensitivity.csv")
    sup += ["**Table S4.** Feature reconstruction with the montage referenced to its own average or to one of its electrodes (test patients). "
            "The signal-reproduction score does not depend on this choice, because every full set of derivations of the montage spans the same signals.", "",
            table(["Reference of the montage", "Composite"], [[r["reference"].replace("average of the montage", "Average of the four electrodes"), ci(r, "test_value", "test_ci_low", "test_ci_high")] for r in reference]), ""]
    numbers += [f"reference {r['reference']}: {r['test_value']} [{r['test_ci_low']},{r['test_ci_high']}]" for r in reference]
    # channel-equalised variant of the signal criterion
    exhaustive = read(P1 / "signal_exhaustive_k4.csv")
    feature_rank = {r["montage"]: int(r["rank_feature"]) for r in read(P1 / "recommended_k4.csv")}
    names_ = [r["montage"] for r in exhaustive]
    total = np.array([float(r["score"]) for r in exhaustive]); equal = np.array([float(r["score_equal"]) for r in exhaustive])
    rank = lambda v: np.argsort(np.argsort(-v)) + 1
    rt, re_ = rank(total), rank(equal)
    rf = np.array([feature_rank[m] for m in names_])
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    numbers.append(f"equal variant: spearman feature-signal {corr(rf, rt):.3f}, feature-equal {corr(rf, re_):.3f}, signal-equal {corr(rt, re_):.3f}; "
                   f"in top 38 of all three: {[m for i, m in enumerate(names_) if rt[i] <= 38 and re_[i] <= 38 and rf[i] <= 38]}")
    show = list(np.argsort(-equal)[:5]) + [names_.index(m) for m in (rep, "Fp1-F4-P3-T6", "F3-F4-P3-T6") if names_.index(m) not in np.argsort(-equal)[:5]]
    sup += ["**Table S5.** Sensitivity of the signal-reproduction criterion to the weighting of the channels (validation patients). *Variance-weighted* (main analysis): fraction of "
            "the total potential variance reproduced. *Channel-equalised*: mean over the 19 channels of the fraction of each channel's variance reproduced.", "",
            table(["Montage", "Channel-equalised score (rank)", "Variance-weighted score (rank)", "Rank, feature reconstruction"],
                  [[spaced(names_[i]), f"{f3(equal[i])} ({re_[i]})", f"{f3(total[i])} ({rt[i]})", rf[i]] for i in show]), ""]
    for i in show:
        numbers.append(f"equal variant {names_[i]}: equal {equal[i]:.4f} rank {re_[i]}; total {total[i]:.4f} rank {rt[i]}; feature rank {rf[i]}")
    longitudinal = read(P1 / "longitudinal.csv")
    sup += ["**Table S6.** Repeat examinations of test patients: $R^2$ of the change of the full-montage features between consecutive examinations, predicted by the change of their reconstruction.", "",
            table(["Montage", "Pairs of examinations (patients)", "Days between: median (IQR)", "Composite", "Spectral", "Functional", "Directed", "Microstate", "Graph", "Topography"],
                  [["Representative four electrodes" if r["label"] == "selected" else "All 19 electrodes", f"{n(r['visit_pairs'])} ({n(r['patients'])})",
                    f"{float(r['days_between_median']):.0f} ({float(r['days_between_q1']):.0f}–{float(r['days_between_q3']):.0f})",
                    ci(r, "change_composite_value", "change_composite_ci_low", "change_composite_ci_high"), *[f2(r[f"{d}_value"]) for d in DOMAINS]] for r in longitudinal]), ""]
    numbers += [f"longitudinal {r['label']}: pairs {r['visit_pairs']} patients {r['patients']} days {r['days_between_median']} ({r['days_between_q1']}-{r['days_between_q3']}) composite {r['change_composite_value']} "
                f"[{r['change_composite_ci_low']},{r['change_composite_ci_high']}] " + " ".join(f"{d}={r[f'{d}_value']}" for d in DOMAINS) for r in longitudinal]
    # distribution of all four-electrode montages and agreement of the criteria
    recommended = read(P1 / "recommended_k4.csv")
    fc = np.array([float(r["feature_composite"]) for r in recommended]); sc = np.array([float(r["signal_score"]) for r in recommended])
    numbers.append(f"all 3876: feature min {fc.min():.4f} median {np.median(fc):.4f} max {fc.max():.4f}; signal min {sc.min():.4f} median {np.median(sc):.4f} max {sc.max():.4f}; "
                   f"in both: {sum(r['in_top_of_both'] == '1' for r in recommended)}; pareto: {[r['montage'] for r in recommended if r['pareto'] == '1']}")

    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "tables.md").write_text("\n".join(out), encoding="utf-8")
    (PARTS / "supplementary_tables.md").write_text("\n".join(sup), encoding="utf-8")
    (HERE / "paper1" / "numbers.txt").write_text("\n".join(numbers) + "\n", encoding="utf-8")
    print("tables written;", len(numbers), "number lines; measures", counts)


if __name__ == "__main__":
    main()
