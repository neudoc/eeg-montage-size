# Sensitivity analysis: 60 s of signal per recording

The main analysis uses the window 30–300 s after the start of each recording. The whole analysis
was repeated twice with 60 s of signal per recording, to see whether the choice of the layout
depends on the length of the recording (manuscript: section 2.10 "Length of the recording",
section 3.8 and supplementary table S7).

| Folder | Analysis window | A recording is analysed if |
|---|---|---|
| `window_30_90/` | fixed, 30–90 s after the start of the recording | at least 30 s of the window are artifact-free |
| `clean_60s/` | the 60-s stretch within 30–300 s with the most artifact-free 2-s epochs (the earliest such stretch if several are equal) | at least 50 s of the stretch are artifact-free |

Each folder holds only the files that differ from the code in the repository root, exactly as
they were run, and the script that ran the whole analysis:

| File | Difference from the main analysis |
|---|---|
| `extract.py` | the analysis window and the rule for analysing a recording |
| `signal_criterion.py`, `extra_analyses.py`, `make_tables_p1.py` | subgroups by amount of artifact-free signal adapted to a 60-s window (and, in `clean_60s`, by position of the window) |
| `make_figures_p1.py` | wording of the design figure |
| `recommend.py` | also writes the representative montage to `work/results_p1/representative.txt`, which `run_pipeline.sh` reads |
| `stability_p1.py` | ignores a montage that is named twice on the command line |
| `test_extract.py`, `test_features.py` | tests adapted to the window |
| `run_pipeline.sh` | the whole analysis, one step after another |

Everything else — the recordings, the partition of the patients, the features, both criteria, the
decision rule and the evaluation — is the code of the repository root, unchanged.

## Running a variant

A variant is run in a folder of its own, next to the folder of the main analysis, with the same
manifest (so that the patients are partitioned identically):

```
cp -r four-electrode-eeg-montage window_30_90          # a copy of the repository root
cp four-electrode-eeg-montage/variants/window_30_90/* window_30_90/
cp -r <main analysis>/manifest window_30_90/manifest    # recordings.csv and the private paths
cp <main analysis>/work/demographics.csv window_30_90/work/
cd window_30_90
python -m pytest -q
bash run_pipeline.sh
```

The representative montage is derived anew by the decision rule in each variant; it is not taken
from the main analysis.

## Comparing the three analyses

`window_sensitivity_p1.py` in the repository root reads the result files of the main analysis and
of the two variants and writes supplementary table S7:

```
python window_sensitivity_p1.py --fixed ../window_30_90 --cleanest ../clean_60s
```
