"""Tables of the montage-size manuscript: paper_k/parts/tables.md, supplementary_tables.md and paper_k/numbers.txt.

Tables that are unchanged from the four-electrode analysis are taken from paper1/parts and renumbered.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "work" / "results_k"
P1 = HERE / "paper1" / "parts"
OUT = HERE / "paper_k"
SOURCE_LABEL = {"Heukseok Natus": "Hospital A, Natus", "Heukseok TWin": "Hospital A, TWin", "Gwangmyeong Natus": "Hospital B, Natus"}
SHOWN = (2, 4, 6, 8, 12, 19)
numbers: list[str] = []


def read(name: str, folder: Path = RES) -> list[dict[str, str]]:
    with (folder / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def montage(text: str) -> str:
    return text.replace("-", ", ")


def count(value) -> str:
    return f"{int(float(value)):,}".replace(",", " ")


def num(value, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}".replace("-", "−")


def ci(point, low, high, digits: int = 3) -> str:
    low_text, high_text = num(low, digits), num(high, digits)
    joiner = " to " if "−" in low_text or "−" in high_text else "–"
    return f"{num(point, digits)} ({low_text}{joiner}{high_text})"


def pct(value, digits: int = 1) -> str:
    return f"{100 * float(value):.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def block_of(text: str, label: str) -> str:
    """The table that starts with **Table <label>.** in a paper1 part, up to the next table."""
    match = re.search(rf"\*\*Table {re.escape(label)}\.\*\*.*?(?=\n\*\*Table |\Z)", text, flags=re.S)
    assert match, label
    return match.group(0).strip()


def finalise(main_tables: list[str], supp: list[str]) -> tuple[list[str], list[str]]:
    """Edits made after the review of 10 December 2026: tables numbered in the order of first citation
    (old 4, 5, 6 -> 5, 6, 4), clearer row and caption wording."""
    renumber = {"4": "5", "5": "6", "6": "4"}
    out = []
    for block in main_tables:
        match = re.match(r"\*\*Table (\d+)\.\*\*", block)
        if match and match.group(1) in renumber:
            block = block.replace(match.group(0), f"**Table {renumber[match.group(1)]}.**", 1)
        out.append(block)
    out.sort(key=lambda block: int(re.match(r"\*\*Table (\d+)", block).group(1)))
    edits = [("| Patients with two or more examinations |", "| Patients with two or more examinations (within source) |"),
             ("and with all 19.", "and with all 19. Categories were assigned before rounding.")]
    for old, new in edits:
        hits = [i for i, block in enumerate(out) if old in block]
        assert len(hits) == 1, old
        out[hits[0]] = out[hits[0]].replace(old, new, 1)
    old = "The montages are those ranked first by feature reconstruction in the stepwise search of each size."
    new = (old + " The row *19, measured features* uses the 773 features measured on the full recording; the row for 19 electrodes "
           "uses the 2831 inputs computed from the same recording (section 2.6), as for every reduced montage.")
    hits = [i for i, block in enumerate(supp) if old in block]
    assert len(hits) == 1
    supp[hits[0]] = supp[hits[0]].replace(old, new, 1)
    return out, supp


def main() -> None:
    test = read("representative_test.csv")
    rep = [r for r in test if r["role"] in ("representative", "all electrodes")]
    chosen = {int(r["k"]): r for r in read("representative_by_k.csv")}
    p1_tables = (P1 / "tables.md").read_text(encoding="utf-8")
    p1_supp = (P1 / "supplementary_tables.md").read_text(encoding="utf-8") + "\n\n" + (P1 / "supplementary_table_windows.md").read_text(encoding="utf-8")
    main_tables, supp = [], []

    # ---- Tables 1 and 2: unchanged
    main_tables += [block_of(p1_tables, "1"), block_of(p1_tables, "2")]

    # ---- Table 3: representative montage of every size
    weighted = {int(r["k"]): float(r["all_r2"]) for r in read("feature_weighted_by_k.csv") if r["k"].isdigit()}  # k_measure_types.py
    rows = []
    for r in rep:
        k = int(r["k"])
        gain = f"{num(r['feature_gain'])} / {num(r['signal_gain'])}" if r.get("feature_gain") else "—"
        rows.append([k, montage(r["montage"]) if k < 19 else "all", ci(r["feature_composite"], r["feature_composite_lo"], r["feature_composite_hi"]),
                     f"{pct(r['fraction_of_19'])} ({pct(r['fraction_lo'])}–{pct(r['fraction_hi'])})" if k < 19 else "100",
                     f"{weighted[k]:.3f} ({100 * weighted[k] / weighted[19]:.1f})" if k < 19 else f"{weighted[19]:.3f} (100)",
                     f"{pct(r['signal'])} ({pct(r['signal_lo'])}–{pct(r['signal_hi'])})" if k < 19 else "100", gain])
        numbers.append(f"table3 k={k} {r['montage']} feature {r['feature_composite']} [{r['feature_composite_lo']},{r['feature_composite_hi']}] fraction {r['fraction_of_19']} "
                       f"signal {r['signal']} gains {r.get('feature_gain', '')} {r.get('signal_gain', '')} domains "
                       + " ".join(f"{d}={r['feature_' + d]}" for d in ("spectral", "functional", "directed", "microstate", "graph", "topography"))
                       + " bands " + " ".join(r.get(f"signal_{b}", "") for b in ("delta", "theta", "alpha", "beta", "gamma")))
    main_tables.append("**Table 3.** The representative montage of every size and its performance on the test patients (95% confidence interval). "
                       "Feature reconstruction: composite $R^2$ of the 773 features (unweighted mean of the six domain scores), and its percentage of the composite obtained with all 19 electrodes; "
                       "*all features*: mean $R^2$ of the 773 features weighted equally, and its percentage of the value with all 19 electrodes (point estimate). "
                       "Signal reproduction: percentage of the variance of the 19-channel potentials. Gain: increase of the composite and of the signal-reproduction score "
                       "over the representative montage with one electrode fewer.\n\n"
                       + table(["Electrodes", "Representative montage", "Feature reconstruction (composite)", "% of 19 electrodes", "All features, $R^2$ (% of 19)", "Signal reproduction, %", "Gain (feature / signal)"], rows))

    # ---- Table 4: the choice of the montage
    near_signal = {int(r["k"]): r for r in read("signal_near_ties.csv")}
    near_feature = {int(r["k"]): r for r in read("feature_near_ties.csv")}
    stability = {int(r["k"]): r for r in read("signal_stability_by_k.csv")}
    rows = []
    for k, r in chosen.items():
        rows.append([k, count(r["n_montages"]), f"{montage(r['feature_best_found'])} ({num(r['feature_best_composite'])})" + ("" if k <= 5 else "*"),
                     f"{montage(r['signal_best'])} ({num(r['signal_best_score'])})", f"{num(r['feature_shortfall_pct'], 1)} / {num(r['signal_shortfall_pct'], 1)}",
                     f"{near_feature[k]['within_0.005'] if k in near_feature else '—'} / {near_signal[k]['within_0.005']}",
                     f"{stability[k]['times_first']}"])
        numbers.append(f"table4 k={k} rep {r['representative']} shortfall feature {r['feature_shortfall_pct']}% signal {r['signal_shortfall_pct']}% ranks {r['feature_rank_among_candidates']}/{r['n_candidates']} {r['signal_rank']}/{r['n_montages']} "
                       f"minimax {r['minimax_choice']} within1 {r['within_1pct_of_both']} within2 {r['within_2pct_of_both']} stability {stability[k]['times_first']}/20 winners {stability[k]['winners']} rank max {stability[k]['rank_max']}")
    main_tables.append("**Table 4.** Choice of the montage on the validation patients. For each size: the number of possible montages; the best montage by each criterion "
                       "(score in parentheses; * best found, because the feature criterion was computed for a subset of the montages of six or more electrodes); the shortfall of the "
                       "representative montage from each of them, in per cent of the best score; the number of montages within 0.005 of the best score by each criterion; "
                       "and the number of 20 random re-divisions of the training and validation patients in which the montage ranked first by signal reproduction was again first.\n\n"
                       + table(["Electrodes", "Montages", "Best by feature reconstruction", "Best by signal reproduction", "Shortfall of the representative, % (feature / signal)",
                                "Within 0.005 of the best (feature / signal)", "Signal best again first, of 20"], rows))

    # ---- Table 5: smallest montage for each measure
    least = read("measure_min_k_representative.csv")
    specific = read("measure_by_k_domain_specific.csv")
    spec_value: dict[tuple[str, str], dict[int, float]] = {}
    for r in specific:
        spec_value.setdefault((r["domain"], r["measure"]), {})[int(r["k"])] = float(r["r2"])
    rows = []
    for r in least:
        key = (r["domain"], r["measure"])
        special = spec_value.get(key, {})
        # smallest size (2-12) at which a montage chosen for the domain delivers the measure reliably
        sizes = sorted(special)
        early = next((k for k in sizes if all(special[j] >= 0.80 for j in sizes if j >= k)), None)
        rows.append([r["domain"], r["measure"], r["min_k_r2_0.50"] or "not reached", r["min_k_r2_0.80"] or "not reached",
                     r["min_k_ci_0.80"] or "not reached",
                     str(early) if early else ("—" if r["min_k_r2_0.80"] and int(r["min_k_r2_0.80"]) <= 12 else "not by 12"),
                     *[num(r[f"r2_k{k}"], 2) for k in SHOWN]])
        numbers.append(f"table5 {r['domain']} | {r['measure']} min50 {r['min_k_r2_0.50']} min80 {r['min_k_r2_0.80']} ci80 {r['min_k_ci_0.80']} domain-specific80 {early} "
                       + " ".join(f"k{k}={r['r2_k' + str(k)]}" for k in range(2, 20)))
    main_tables.append("**Table 5.** Number of electrodes needed for each of 49 groups of measures of the 19-channel recording. *Approximate from* and *reliable from*: the smallest "
                       "representative montage from which the mean $R^2$ of the group in the test patients is at least 0.50 and at least 0.80 and stays so for every larger montage; "
                       "*lower limit*: the same for the lower limit of the 95% confidence interval of the mean $R^2$. The sizes refer to the representative montages evaluated "
                       "(for six or more electrodes the best found, section 2.8). "
                       "*Domain montage*: the same for $R^2 \\geq 0.80$ when the montage of each size (2–12 electrodes) is chosen for the measure's own domain. "
                       "The last columns give the $R^2$ with the representative montages of 2, 4, 6, 8 and 12 electrodes and with all 19.\n\n"
                       + table(["Domain", "Measure", "Approximate from", "Reliable from", "Reliable from, lower limit", "Reliable from, domain montage", *[f"{k}" for k in SHOWN]], rows))

    # ---- Table 6: domains and number of deliverable measures by size
    counts = {int(r["k"]): r for r in read("measure_counts_by_k_representative.csv")}
    rows = []
    for r in rep:
        k = int(r["k"])
        rows.append([k, *[num(r[f"feature_{d}"], 2) for d in ("spectral", "functional", "directed", "microstate", "graph", "topography")],
                     counts[k]["reliable"], counts[k]["approximate"], counts[k]["not recoverable"]])
        numbers.append(f"table6 k={k} reliable {counts[k]['reliable']} approximate {counts[k]['approximate']} not {counts[k]['not recoverable']}")
    main_tables.append("**Table 6.** Feature domains by montage size: mean $R^2$ of the features of each domain with the representative montage (test patients), and the number of the "
                       "49 groups of measures in each category (reliable, $R^2 \\geq 0.80$; approximate, 0.50–0.80; not recoverable, below 0.50).\n\n"
                       + table(["Electrodes", "Spectral", "Functional connectivity", "Directed connectivity", "Microstate", "Graph", "Topography", "Reliable", "Approximate", "Not recoverable"], rows))

    # ---- Table 7: sources
    sources = read("sources_nooverlap_by_k.csv")
    rows = []
    for k in (2, 3, 4, 5, 6, 8, 10, 12, 16):
        for analysis, label in (("test patients of the source", "test patients"), ("source withheld, test patients", "withheld, same patients"),
                                ("source withheld from fitting", "withheld, all recordings")):
            part = {r["source"]: r for r in sources if int(r["k"]) == k and r["analysis"] == analysis}
            rows.append([k if label == "test patients" else "", label, *[num(part[s]["feature"]) for s in SOURCE_LABEL], *[num(part[s]["signal"]) for s in SOURCE_LABEL]])
            numbers.append(f"table7 k={k} {label} feature " + " ".join(part[s]["feature"] for s in SOURCE_LABEL) + " signal " + " ".join(part[s]["signal"] for s in SOURCE_LABEL))
    spread_f = max(max(float(r["feature"]) for r in sources if int(r["k"]) == k and r["analysis"] == "test patients of the source") -
                   min(float(r["feature"]) for r in sources if int(r["k"]) == k and r["analysis"] == "test patients of the source") for k in range(2, 20))
    spread_s = max(max(float(r["signal"]) for r in sources if int(r["k"]) == k and r["analysis"] == "test patients of the source") -
                   min(float(r["signal"]) for r in sources if int(r["k"]) == k and r["analysis"] == "test patients of the source") for k in range(2, 19))
    drop = [float(a["feature"]) - float(b["feature"]) for a in sources if a["analysis"] == "test patients of the source"
            for b in sources if b["analysis"] == "source withheld from fitting" and b["k"] == a["k"] and b["source"] == a["source"]]
    drop_s = [float(a["signal"]) - float(b["signal"]) for a in sources if a["analysis"] == "test patients of the source" and int(a["k"]) < 19
              for b in sources if b["analysis"] == "source withheld from fitting" and b["k"] == a["k"] and b["source"] == a["source"]]
    drop_same = [float(a["feature"]) - float(b["feature"]) for a in sources if a["analysis"] == "test patients of the source"
                 for b in sources if b["analysis"] == "source withheld, test patients" and b["k"] == a["k"] and b["source"] == a["source"]]
    drop_same_s = [float(a["signal"]) - float(b["signal"]) for a in sources if a["analysis"] == "test patients of the source" and int(a["k"]) < 19
                   for b in sources if b["analysis"] == "source withheld, test patients" and b["k"] == a["k"] and b["source"] == a["source"]]
    numbers.append(f"sources, same test patients: fitted-with minus withheld feature min {min(drop_same):.4f} max {max(drop_same):.4f} "
                   f"signal min {min(drop_same_s):.4f} max {max(drop_same_s):.4f}")
    numbers.append(f"sources: largest spread between sources, feature {spread_f:.4f} signal {spread_s:.4f}; fitted-with minus withheld feature min {min(drop):.4f} max {max(drop):.4f} signal min {min(drop_s):.4f} max {max(drop_s):.4f}")
    main_tables.append("**Table 7.** Recording system and hospital. Feature-reconstruction composite and signal-reproduction score of the representative montage of selected sizes: "
                       "in the test patients of each source, with models fitted on the training patients of all sources; and, with models fitted without that source and without "
                       "any patient who also had recordings in it, in the same test patients and in all recordings of the source. All sizes are shown in figure 5.\n\n"
                       + table(["Electrodes", "", *[f"Feature: {v}" for v in SOURCE_LABEL.values()], *[f"Signal: {v}" for v in SOURCE_LABEL.values()]], rows))

    # ---- Table 8: loss of one electrode of the four-electrode montage (from the four-electrode analysis)
    main_tables.append(block_of(p1_tables, "6").replace("**Table 6.** Loss of one electrode.", "**Table 8.** Loss of one electrode of the representative four-electrode montage."))

    # ================= supplementary
    full = read("measure_by_k_representative.csv")
    value = {(r["domain"], r["measure"], int(r["k"])): r["r2"] for r in full}
    order = []
    for r in full:
        if (r["domain"], r["measure"]) not in order:
            order.append((r["domain"], r["measure"]))
    supp.append("**Table S1.** Mean $R^2$ of each of the 49 groups of measures with the representative montage of every size (test patients).\n\n"
                + table(["Domain", "Measure", *[str(k) for k in range(2, 20)]], [[d, m, *[num(value[(d, m, k)], 2) for k in range(2, 20)]] for d, m in order]))

    rows = []
    for r in test:
        if r["role"].startswith("best by"):
            rows.append([r["k"], r["role"].replace("best by ", ""), montage(r["montage"]), ci(r["feature_composite"], r["feature_composite_lo"], r["feature_composite_hi"]),
                         pct(r["fraction_of_19"]), f"{pct(r['signal'])} ({pct(r['signal_lo'])}–{pct(r['signal_hi'])})"])
    supp.append("**Table S2.** The best montage of every size by each criterion alone, on the test patients (95% confidence interval). For six or more electrodes the best montage "
                "by feature reconstruction is the best that was found.\n\n"
                + table(["Electrodes", "Best by", "Montage", "Feature reconstruction (composite)", "% of 19 electrodes", "Signal reproduction, %"], rows))

    cand = read("candidates_by_k.csv")
    rows = [[r["k"], r["position"], montage(r["montage"]), num(r["feature_composite"]), num(r["signal_score"]), num(r["feature_shortfall_pct"], 1), num(r["signal_shortfall_pct"], 1),
             num(r["mean_shortfall_pct"], 1)] for r in cand if int(r["position"]) <= 3]
    supp.append("**Table S3.** The three montages of every size with the smallest mean relative shortfall from the best montage of the two criteria (validation patients). "
                "The first of each size is the representative montage.\n\n"
                + table(["Electrodes", "Position", "Montage", "Feature composite", "Signal score", "Feature shortfall, %", "Signal shortfall, %", "Mean shortfall, %"], rows))

    rows = [[r["k"], r["representative"].replace("-", ", "), r["minimax_choice"].replace("-", ", ") if r["minimax_choice"] != r["representative"] else "same",
             num(r["minimax_feature_shortfall_pct"], 1), num(r["minimax_signal_shortfall_pct"], 1), r["within_1pct_of_both"], r["within_2pct_of_both"]] for r in chosen.values()]
    supp.append("**Table S4.** Sensitivity of the representative montage to the decision rule: the montage with the smallest *larger* shortfall from the best of the two criteria, "
                "and the number of candidate montages within 1% and within 2% of the best score by both criteria (validation patients).\n\n"
                + table(["Electrodes", "Representative (smallest mean shortfall)", "Smallest larger shortfall", "Its feature shortfall, %", "Its signal shortfall, %", "Within 1% by both", "Within 2% by both"], rows))

    rows = [[r["k"], count(r["n_montages"]), montage(r["best"]), num(r["best_score"]), montage(r["second"]), num(r["gap_to_second"], 4), r["within_0.005"], r["within_0.010"],
             num(r["median_all"]), num(r["worst"]), stability[int(r["k"])]["times_first"], stability[int(r["k"])]["rank_max"]] for r in near_signal.values()]
    supp.append("**Table S5.** Signal reproduction: all montages of every size (validation patients). Number of montages within 0.005 and 0.010 of the best score, median and worst "
                "score, and stability of the first rank in 20 random re-divisions of the training and validation patients (number of re-divisions in which the best montage was again "
                "first, and its lowest rank).\n\n"
                + table(["Electrodes", "Montages", "Best", "Score", "Second", "Difference", "Within 0.005", "Within 0.010", "Median", "Worst", "Again first, of 20", "Lowest rank"], rows))

    rows = [[r["k"], count(r["n_montages"]), montage(r["best"]), num(r["best_composite"]), montage(r["second"]), num(r["gap_to_second"], 4), r["within_0.005"], r["within_0.010"],
             num(r["median_all"]), num(r["worst"])] for r in near_feature.values()]
    step = read("stepwise_check.csv")
    supp.append("**Table S6.** Feature reconstruction: all montages of two to five electrodes (validation patients), and a check of stepwise search against them. "
                "Upper part: number of montages within 0.005 and 0.010 of the best composite. Lower part: the montage that forward selection (from the best pair) and backward "
                "elimination (from the best montage of five) would have found, its rank among all montages of that size and its shortfall from the best.\n\n"
                + table(["Electrodes", "Montages", "Best", "Composite", "Second", "Difference", "Within 0.005", "Within 0.010", "Median", "Worst"], rows) + "\n\n"
                + table(["Search", "Electrodes", "Montage found", "Rank", "Shortfall from the best"], [[r["direction"], r["k"], montage(r["found"]), r["rank"], num(r["shortfall"], 4)] for r in step]))
    numbers.append("stepwise check: " + "; ".join(f"{r['direction']} k={r['k']} rank {r['rank']} shortfall {r['shortfall']}" for r in step))
    for r in near_feature.values():
        numbers.append(f"feature near ties k={r['k']} best {r['best']} {r['best_composite']} second {r['second']} gap {r['gap_to_second']} within005 {r['within_0.005']} within010 {r['within_0.010']} median {r['median_all']} worst {r['worst']}")
    for r in near_signal.values():
        numbers.append(f"signal near ties k={r['k']} best {r['best']} {r['best_score']} gap {r['gap_to_second']} within005 {r['within_0.005']} within010 {r['within_0.010']} median {r['median_all']} worst {r['worst']}")

    dom = read("domain_specific_test.csv")
    rows = [[r["k"], r["domain"], montage(r["domain_specific_montage"]), num(r["r2_specific"]), num(r["r2_general"]), ci(r["gain"], r["gain_lo"], r["gain_hi"]),
             ci(r["composite_change"], r["composite_change_lo"], r["composite_change_hi"])] for r in dom]
    supp.append("**Table S7.** Montages chosen for a single feature domain (exhaustive search for 2–5 electrodes, forward selection from the best montage of five for 6–12). "
                "Mean $R^2$ of the domain in the test patients with the domain's own montage and with the representative montage of the same size, their difference, and the "
                "difference in the composite of all six domains (95% confidence interval).\n\n"
                + table(["Electrodes", "Domain", "Montage chosen for the domain", "$R^2$ of the domain", "With the representative montage", "Gain", "Change of the composite"], rows))
    for d in sorted({r["domain"] for r in dom}):
        part = [r for r in dom if r["domain"] == d]
        numbers.append(f"domain-specific {d}: gains " + " ".join(f"k{r['k']}={r['gain']}" for r in part) + f" | max {max(float(r['gain']) for r in part)} min {min(float(r['gain']) for r in part)}")

    clinical = read("clinical_caueeg.csv", HERE / "work" / "results")
    best_feature = {r["montage"] for r in read("performance_by_k.csv", HERE / "work" / "results")}
    rows = []
    for task, label in (("abnormal", "Normal v abnormal EEG"), ("dementia", "Normal v MCI v dementia")):
        full19 = next(r for r in clinical if r["task"] == task and r["features"] == "full19")
        rows.append([label, "19, measured features", "all", f"{num(full19['cv_auc'])} ({num(full19['cv_sd'])})", "", ci(full19["test_auc"], full19["test_ci_low"], full19["test_ci_high"]), ""])
        numbers.append(f"clinical {task} full19 cv {full19['cv_auc']} test {full19['test_auc']} n {full19['n']}")
        for k in range(2, 20):
            own = next((r for r in clinical if r["task"] == task and r["features"] == "native" and int(r["k"]) == k and r["montage"] in best_feature), None)
            rec = next((r for r in clinical if r["task"] == task and r["features"] == "reconstructed" and int(r["k"]) == k and r["montage"] in best_feature), None)
            if own:
                rows.append([label, k, montage(own["montage"]) if k < 19 else "all", f"{num(own['cv_auc'])} ({num(own['cv_sd'])})", f"{num(rec['cv_auc'])} ({num(rec['cv_sd'])})",
                             ci(own["test_auc"], own["test_ci_low"], own["test_ci_high"]), ci(rec["test_auc"], rec["test_ci_low"], rec["test_ci_high"])])
                numbers.append(f"clinical {task} k={k} {own['montage']} own cv {own['cv_auc']} sd {own['cv_sd']} test {own['test_auc']} [{own['test_ci_low']},{own['test_ci_high']}] reconstructed cv {rec['cv_auc']} test {rec['test_auc']}")
    supp.append("**Table S8.** Two clinical tasks on a public, diagnostically labelled data set that took no part in fitting or in the choice of montages. Area under the ROC curve "
                "with the montage's own features and with the 773 features reconstructed from the montage: stratified five-fold cross-validation grouped by patient and repeated three "
                "times (mean, standard deviation over repetitions), and the data set's own test division (95% confidence interval by bootstrap resampling of recordings). The montages are those ranked first by "
                "feature reconstruction in the stepwise search of each size.\n\n"
                + table(["Task", "Electrodes", "Montage", "Cross-validated AUC, own features", "Reconstructed features", "Benchmark test division, own features", "Reconstructed features"], rows))

    # four-electrode analyses carried over from the four-electrode study, renumbered
    carried = [("3", p1_tables, "S9"), ("5", p1_tables, "S10"), ("7", p1_tables, "S11"), ("S2", p1_supp, "S12"), ("S3", p1_supp, "S13"), ("S4", p1_supp, "S14"),
               ("S5", p1_supp, "S15"), ("S6", p1_supp, "S16"), ("S7", p1_supp, "S17")]
    for old, source, new in carried:
        text = block_of(source, old)
        text = text.replace(f"**Table {old}.**", f"**Table {new}.**", 1)
        text = text.replace("was derived anew in each analysis by the rule of section 2.8.",
                            "was derived anew in each analysis by the rule of the four-electrode analysis (best mean rank among the montages in the best 1% by both criteria; section 2.8).")
        supp.append(text)
    main_tables, supp = finalise(main_tables, supp)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    (OUT / "parts" / "tables.md").write_text("\n\n".join(main_tables) + "\n", encoding="utf-8")
    (OUT / "parts" / "supplementary_tables.md").write_text("\n\n".join(supp) + "\n", encoding="utf-8")
    (OUT / "numbers.txt").write_text("\n".join(numbers) + "\n", encoding="utf-8")
    print("tables", len(main_tables), "supplementary", len(supp), "numbers", len(numbers))


if __name__ == "__main__":
    main()
