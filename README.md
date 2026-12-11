# How many EEG electrodes, and where

Analysis code for two connected analyses of standard 19-channel clinical EEG recordings of 13 194
patients:

- *The number of EEG channels needed depends on the measure: channel selection for spectral power,
  functional connectivity and microstates* — montages of every size from 2 to 18 electrodes: how
  much of the recording each size retains, the best positions at each size, and how many electrodes
  each kind of quantitative measure needs (scripts `k_*.py`, `make_tables_k.py`, `make_figures_k.py`).
- The detailed analysis of four-electrode montages (scripts `*_p1.py`), which the montage-size
  analysis builds on and reports as an example of a small montage (section 3.7 and supplementary
  tables S9–S17 of the manuscript).

Every reduced montage is given only its own electrodes, re-referenced among themselves, and
patients (not recordings) are partitioned.

No recordings, patient identifiers or derived patient-level data are part of this repository.

## What is here

| Step | Module | What it does |
|---|---|---|
| Readers | `natus_erd.py`, `twin_ref.py`, `recording_io.py` | Read raw Natus NeuroWorks (`.erd`) and Grass-Telefactor TWin (`.REF`) recordings and EDF files; return the 19 standard channels in microvolts, average-referenced |
| Reader validation | `validate_erd_vs_edf.py`, `validate_twin_vs_edf.py` | Compare the raw readers with the vendors' own EDF exports of the same recordings |
| Cohort | `census_sources.py`, `build_manifest.py`, `match_caueeg.py`, `demographics.py`, `cohort_table.py` | De-identified manifest with hashed patient keys, removal of duplicates and of a reserved public data set, partition by patient |
| Extraction | `extract.py` | Per recording: 30–300 s window, 2-s epochs, artifact rejection, cross-spectra 1–45 Hz, phase statistics, microstate maps |
| Features | `features.py` | 773 features of the full montage in six domains; inputs of any reduced montage computed from its re-referenced cross-spectra |
| Criterion 1 | `montage_search.py` | Feature reconstruction: ridge regression from the montage's inputs to the 773 features; exhaustive and stepwise search |
| Criterion 2 | `signal_criterion.py` | Signal reproduction: linear map from the potential differences within the montage to the 19-channel potentials; exhaustive search at every size |
| Decision | `recommend.py` | Montages among the best 1% by both criteria; representative montage |
| Evaluation | `evaluate_montages.py`, `evaluate_set_p1.py`, `extra_analyses.py`, `stability_p1.py` | Test-partition scores with confidence intervals by resampling patients; sources, time, subgroups, weights, reference, repeat examinations |
| Specification | `measure_table.py` | Which of 49 groups of measures four electrodes deliver reliably, approximately or not at all |
| Robustness | `robustness_p1.py` | Loss of an electrode; an electrode worn at a neighbouring position |
| Output | `make_tables_p1.py`, `make_figures_p1.py`, `table_helpers.py`, `figstyle.py` | Tables and figures of the manuscript, generated from the result files |
| Sensitivity to the length of the recording | `variants/`, `window_sensitivity_p1.py` | The whole analysis repeated with 60 s of signal per recording (fixed window 30–90 s; cleanest 60 s within 30–300 s), and the table that compares the three analyses |
| Montage size: exhaustive tables | `k_lookup.py` | Near-ties, electrode frequencies, single-domain bests and a check of stepwise search, from the exhaustive feature tables (2–5 electrodes) |
| Montage size: signal criterion | `k_signal.py` | Near-ties, electrode frequencies, stability under re-division, and cross-criterion scores at every size |
| Montage size: representative montage | `k_recommend.py` | One montage per size with the smallest mean relative shortfall from the best by the two criteria; test scores |
| Montage size: measures | `k_measures.py`, `k_measure_types.py` | Test R² of the 49 groups of measures for the montage of every size; smallest size that delivers each group; means by kind of measure and over all 773 features |
| Montage size: single domains | `k_domain.py` | Montages chosen for one feature domain at a time, compared with the representative montage |
| Montage size: sources | `k_sources.py` | Both criteria by recording system and hospital, and with each source withheld from fitting |
| Montage size: sources, reported | `k_sources_nooverlap.py` | As `k_sources.py`, with patients who also had recordings in the withheld source removed from fitting and tuning, and the withheld-source model also scored on the same test patients (table 7, figure 5) |
| Clinical tasks (secondary) | `clinical_caueeg.py` | Two diagnostic tasks on the reserved public data set, with a montage's own and reconstructed features |
| Montage size: output | `make_tables_k.py`, `make_figures_k.py` | Tables and figures of the montage-size manuscript, generated from the result files |

## Requirements

Python 3.12 or later with the packages in `requirements.txt`.

```
pip install -r requirements.txt
```

## Tests

The readers, the feature definitions and both criteria are covered by unit tests that need no
patient data (synthetic signals only).

```
python -m pytest -q
```

## Running the analysis

The steps are run in this order from the repository folder. Paths to the recordings are given on
the command line; intermediate files are written to `manifest/` and `work/`.

```
python build_manifest.py --heukseok <hospital A archive> --gwangmyeong <hospital B archive>
python extract.py --jobs 8
python match_caueeg.py                      # locate recordings of the reserved public data set
python build_manifest.py --heukseok <...> --gwangmyeong <...>   # final partition
python demographics.py
python features.py --jobs 8
python montage_search.py --tag main --exhaustive 2 3 4 5 --jobs 12
python montage_search.py --tag main --greedy --jobs 5
python signal_criterion.py
python recommend.py
python evaluate_set_p1.py --representative Fp2-F3-T5-P4
python measure_table.py --montage Fp2-F3-T5-P4
python robustness_p1.py --montage Fp2-F3-T5-P4
python signal_criterion.py robustness --montage Fp2-F3-T5-P4
python evaluate_montages.py                                   # best montage of every size -> work/results
python evaluate_montages.py --montage Fp2-F3-T5-P4 --out work/results_p1
python extra_analyses.py --montage Fp2-F3-T5-P4 --out work/results_p1
python cohort_table.py
python make_tables_p1.py --representative Fp2-F3-T5-P4
python make_figures_p1.py --representative Fp2-F3-T5-P4
```

`evaluate_montages.py` also expects the leave-one-source-out and re-division searches
(`montage_search.py --tag loso_<source> --sources ...` and `--tag resplit_<n> --resplit <n>`),
and `cohort_table.py` writes the cohort summary that the tables and the design figure read.

## Running the analysis by montage size

After the main steps above (the exhaustive feature tables for 2–5 electrodes, the stepwise search
and the signal criterion), the analysis by montage size is run in this order. The longer steps can
be interrupted and repeated with `--budget <seconds>`; finished parts are kept in `work/results_k/parts/`.

```
python k_lookup.py
python k_signal.py ties
python k_signal.py stability --seeds 20
python k_signal.py cross
python k_recommend.py select
python k_recommend.py test
python k_measures.py measures --which representative
python k_measures.py summary
python k_measure_types.py
python k_domain.py search
python k_domain.py test
python k_sources_nooverlap.py
python clinical_caueeg.py --caueeg <folder of the public data set> --montages best   # needs scikit-learn
python make_tables_k.py
python make_figures_k.py
```

## Sensitivity analysis: 60 s of signal

`variants/` holds the files that differ from the main analysis in two repetitions with 60 s of
signal per recording, and `variants/README.md` describes how each was run. The repository root is
the main analysis (window 30–300 s). Supplementary table S17 of the manuscript is written by

```
python window_sensitivity_p1.py --fixed <folder of the 30-90 s analysis> --cleanest <folder of the cleanest-60-s analysis>
```

## Data

The hospital recordings contain identifiable health information and cannot be shared. Files under
`manifest/private/` (file paths, the hashing salt) are never to be committed; `.gitignore` excludes
them together with all intermediate results.

## Licence

MIT; see `LICENSE`.
