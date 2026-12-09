# Subgroup and error analysis of the fixed V2 model

This Git checkout includes source code for the primary and supplementary analyses, Bash entry points, descriptions of methods and findings, and selected **aggregate statistics**. Record-level joined tables, cached predictions, original metadata, waveforms, figures, XLSX/ZIP files, the complete production manifest, and historical audit logs are not published in Git. The included CSV files can be read directly; recalculation, validation, and plotting require restoration of the corresponding external artifacts first.

The fixed model is V2, seed 44, epoch 11. The original primary analysis includes 1,798 records from PTB-XL fold 10, 8,795 from Chapman, and 8,486 from Georgia primary. Analyses of age/sex, PTB quality/site/device, label multiplicity, and Georgia sensitivity cover 94 groups and 1,880 metric rows. The 1,000 bootstrap replicates sample patients for PTB and records for the external datasets. Subgroup comparisons describe exploratory associations and do not establish causality.

- [Primary report](REPORT.md) and [frozen analysis plan](PLAN.md).
- [Aggregate metrics](results/subgroup_metrics.csv), [between-group differences](results/subgroup_differences.csv), [confusion rates](results/confusion_rates.csv), and [class distributions](results/class_distribution.csv).
- [Failure-cause review](FAILURE_CAUSES.md), [CD waveform comparison](CD_WAVEFORM_COMPARISON.md), and [HPO table documentation](HYPERPARAMETER_TABLES.md). Unpublished figures and run paths referenced in these reports become available after the corresponding artifacts are restored.

## Primary analysis: dependencies and entry point

`analyze.py` reuses the top-level `baseline_bench/benchmark.py`; it is not a standalone package that can be copied and run independently. Before running it, restore the following at their original paths:

1. The three prediction NPZ files and evaluation metrics for the run referenced by the top-level `model/configs/best_hyperpara.selection.json`. A checkpoint alone is insufficient.
2. `data/manifests/ptbxl_database.csv`, the frozen BenchMD split CSV and provenance, the `records.jsonl` files and manifests for both external cohorts, and the training NPZ manifest.
3. `subgroup_analysis/results/subgroup_metadata_audit_20261208.json`, which pins the prediction hashes. Checking the original production results also requires the original `results/manifest.json` and all outputs bound to it.

These record-level artifacts remain in the original TACC project archive and are not included in the 43-run HPO Release. After restoring them, run from the repository root:

```bash
export ECG_PROJECT_ROOT="$PWD"
PYTHON_BIN=/absolute/path/to/python \
  bash subgroup_analysis/run_analysis.slurm --validate-only
PYTHON_BIN=/absolute/path/to/python \
  bash subgroup_analysis/run_analysis.slurm \
  --output-root subgroup_analysis/reproduced_new
```

The primary entry point uses 1 CPU and NumPy; statistical plots also require Matplotlib. It uses no GPU and performs no training or inference. `--validate-only` checks mathematical rules, input hashes, and record joins without running the production bootstrap; it still requires the inputs listed above. New outputs include `results/`, `figures/`, and reports, with logs in `subgroup_analysis/logs/`. Completed results are not overwritten; recalculation must use a new output directory.

## Supplementary entry points and additional artifacts

| Subtask | Entry point | Additional inputs and outputs |
|---|---|---|
| Failure-cause review | `run_failure_causes.sh` / `reassess_failure_causes.py` | Original joined tables, header metadata, label-mapping audits, distribution/imbalance audit JSON files in `logs/`, and required historical source snapshots → findings report/audit JSON |
| CD waveform comparison | `run_cd_waveforms.sh` / `compare_cd_waveforms.py` | Historical signal-distribution feature archive, joined tables, and original production manifest; extract/cohort-moments also require frozen waveforms → comparison statistics, example/time-point arrays, and figures |
| Paper figures | `run_paper_figures.sh` | Complete original production outputs, manifest, and required record tables → figures and presentation package; the selected CSV files cannot support every mode |
| HPO table figures | `run_hyperparameter_paper_tables.sh` | The two published HPO CSV files and plotting dependencies → table figures; see the script for font options |
| XLSX/presentation export | `run_export.sh`, `run_hyperparameter_tables.sh` | Complete statistical/archive inputs, plus Node.js and `@oai/artifact-tool`; these are not provided by the Python requirements |

The CD program first looks for `transformer_eeg_normalization/results/signal_distributions_500hz/run_3646354/` and also supports `1_data_check/signal_distributions_500hz/run_3646354/`. This feature archive and this task's waveform figures/raw arrays must be restored externally. The stage entry points are below. Each stage uses 1 CPU, with 4 GB recommended; plotting requires Matplotlib.

```bash
# Run only after restoring all dependencies above; outputs go to this task's results/, figures/, and logs/.
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh prepare
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh extract --data-root /path/to/data_normalized_500hz
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh cohort-moments --data-root /path/to/data_normalized_500hz
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh render
```

CD is a frozen benchmark label. SVT belongs to the rhythm category in official PTB-XL annotations and should not be described as a clinical CD subtype. CD distribution differences provide descriptive evidence; they do not directly establish the cause of misclassification. Differences in label rules across datasets are distinct from predicting another originally positive label. The original values and interpretations are preserved in the published reports linked above.

Execution logs record commands, resources, environment/source hashes, start/end times, and exit status. Some audit files in `logs/` are inputs to later programs and must remain in the external archive; the entire directory cannot be treated as disposable cache. Missing artifacts in the current repository do not mean the historical computations were incomplete. Conversely, historical success records do not establish reproducibility of a fresh checkout.
