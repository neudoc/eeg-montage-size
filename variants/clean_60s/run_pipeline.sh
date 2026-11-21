#!/usr/bin/env bash
# Whole analysis for the earliest artifact-free 60 s of every recording, one step after another (run from this folder).
# The manifest (recordings, patient partition) is the one of the 30-300 s analysis, so the two are comparable.
export PYTHONIOENCODING=utf-8
step() { echo "=== $(date +%H:%M:%S) $*"; }

step "extraction (development recordings only)"
python extract.py --jobs 5 || exit 1
python extract.py --jobs 5 || exit 1          # second pass retries recordings that failed when the external drive dropped out

step "features"
python features.py --jobs 5 || exit 1

step "criterion 1: main search"
python montage_search.py --tag main --exhaustive 2 3 4 5 --jobs 6 || exit 1
python montage_search.py --tag main --greedy --jobs 3 || exit 1

step "criterion 1: one source withheld"
python montage_search.py --tag loso_heukseok_natus --exhaustive 4 --jobs 6 --sources heukseok_twin_raw heukseok_twin_edf gwangmyeong_natus || exit 1
python montage_search.py --tag loso_heukseok_twin --exhaustive 4 --jobs 6 --sources heukseok_natus heukseok_edfplus gwangmyeong_natus || exit 1
python montage_search.py --tag loso_gwangmyeong_natus --exhaustive 4 --jobs 6 --sources heukseok_natus heukseok_edfplus heukseok_twin_raw heukseok_twin_edf || exit 1

step "criterion 1: twenty re-divisions of the patients"
for seed in $(seq 1 20); do
    python montage_search.py --tag resplit_$seed --resplit $seed --exhaustive 4 --jobs 6 || exit 1
done

step "criterion 1 by number of electrodes; criterion 2; recommended layout"
python evaluate_montages.py || exit 1
python signal_criterion.py || exit 1
python recommend.py || exit 1
REP=$(cat work/results_p1/representative.txt)
BEST=$(head -2 work/search/main/exhaustive_k4.csv | tail -1 | cut -d, -f1)
echo "representative montage: $REP   best by feature reconstruction: $BEST"

step "evaluation of the representative montage"
python evaluate_set_p1.py --representative "$REP" || exit 1
python measure_table.py --montage "$REP" || exit 1
python robustness_p1.py --montage "$REP" || exit 1
python signal_criterion.py robustness --montage "$REP" || exit 1
python evaluate_montages.py --montage "$REP" --out work/results_p1 || exit 1
python extra_analyses.py --montage "$REP" --out work/results_p1 || exit 1
python stability_p1.py --montages "$REP" "$BEST" Fp2-F3-T5-P4 Fp1-F4-P3-T6 F3-F4-P3-T6 F7-F4-P3-T6 || exit 1

step "tables and figures"
python cohort_table.py || exit 1
python make_tables_p1.py --representative "$REP" || exit 1
python make_figures_p1.py --representative "$REP" || exit 1
step "pipeline finished"
