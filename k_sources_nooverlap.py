"""Recording system and hospital, for the representative montage of every size.

For each source (Natus and TWin systems of hospital A, Natus system of hospital B) and both criteria:
  - the test patients of the source, with models fitted on the training patients of all sources;
  - all recordings of the source, with models fitted without that source.

    python k_sources_nooverlap.py [--budget s]   -> work/results_k/sources_nooverlap_by_k.csv

Revision of 11 December 2026: patients with recordings in the withheld source are removed from the fitting and
tuning recordings of the other sources, and the withheld-source model is also scored on the test patients of the
source, so that both models are compared on the same recordings.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from evaluate_montages import SOURCE_GROUPS, bootstrap_weights, interval, scores, squared_errors, write
from k_measures import OUT, ChunkedProblem, montages_of
from montage_search import indices
from signal_criterion import load, pooled, recording_residuals, scores_from, weights

N_BOOT = 300


def main(budget: float) -> None:
    started = time.time()
    data, cov = load()
    train, val, test = (data.rows(split={name}) for name in ("train", "val", "test"))
    montages = montages_of("representative")
    problem = ChunkedProblem(data, train, val)
    settings = {}
    overlap = {}
    for group, sources in SOURCE_GROUPS.items():
        others = [s for g, members in SOURCE_GROUPS.items() if g != group for s in members]
        held = data.rows(source=set(sources), split={"train", "val", "test"})
        own = np.array([i for i in test if data.meta[i]["source"] in sources])
        held_patients = {data.meta[i]["patient"] for i in held}
        fit = np.array([i for i in data.rows(source=set(others), split={"train"}) if data.meta[i]["patient"] not in held_patients])
        tune = np.array([i for i in data.rows(source=set(others), split={"val"}) if data.meta[i]["patient"] not in held_patients])
        overlap[group] = {"held_patients": len(held_patients),
                          "removed_fit": int(len(data.rows(source=set(others), split={"train"})) - len(fit)),
                          "removed_tune": int(len(data.rows(source=set(others), split={"val"})) - len(tune)),
                          "fit": int(len(fit)), "tune": int(len(tune))}
        settings[group] = {"held": held, "own": own, "problem": ChunkedProblem(data, fit, tune), "p_fit": pooled(cov, fit),
                           "held_boot": bootstrap_weights([data.meta[i]["patient"] for i in held], N_BOOT),
                           "own_boot": bootstrap_weights([data.meta[i]["patient"] for i in own], N_BOOT)}
    p_all = pooled(cov, train)
    print(json.dumps(overlap), flush=True)
    (OUT / "sources_nooverlap_counts.json").write_text(json.dumps(overlap, indent=1))
    parts = OUT / "parts_nooverlap"
    parts.mkdir(exist_ok=True)
    complete = True
    for k in sorted(montages):
        path = parts / f"sources_k{k}.json"
        if path.exists():
            continue
        if time.time() - started > budget:
            complete = False
            print("time budget reached at k =", k, "- run again to continue", flush=True)
            break
        montage = montages[k]["montage"]
        subset = indices(montage)
        alpha = montages[k]["alpha"] or problem.evaluate(subset)["alpha"]
        rows = []
        for group, s in settings.items():
            for label, rows_used, boot, model, p_fit in (("test patients of the source", s["own"], s["own_boot"], problem, p_all),
                                                         ("source withheld, test patients", s["own"], s["own_boot"], s["problem"], s["p_fit"]),
                                                         ("source withheld from fitting", s["held"], s["held_boot"], s["problem"], s["p_fit"])):
                a = alpha if model is problem else model.evaluate(subset)["alpha"]
                feature = scores(model, *squared_errors(model, montage, a, rows_used), boot)
                signal = scores_from(recording_residuals(cov[np.sort(rows_used)], weights(p_fit, subset), subset), boot)
                f_point, f_low, f_high = interval(feature["composite"])
                s_point, s_low, s_high = interval(signal)
                rows.append({"k": k, "montage": montage, "source": group, "analysis": label, "n_recordings": int(len(rows_used)),
                             "feature": round(f_point, 4), "feature_lo": round(f_low, 4), "feature_hi": round(f_high, 4),
                             "signal": round(s_point, 4), "signal_lo": round(s_low, 4), "signal_hi": round(s_high, 4)})
        path.write_text(json.dumps(rows))
        print(k, montage, round(time.time() - started), "s", flush=True)
    if complete:
        done = sorted(parts.glob("sources_k*.json"), key=lambda p: int(p.stem.split("k")[1]))
        write(OUT / "sources_nooverlap_by_k.csv", [row for path in done for row in json.loads(path.read_text())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=1e9)
    main(parser.parse_args().budget)
