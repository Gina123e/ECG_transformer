# Matched Training Comparisons and Ablation Statistics

This Git checkout includes statistical programs, submission entry points, frozen protocols, run indices, and two sets of selected aggregate reports. Prediction caches, checkpoints, complete evaluation directories, historical logs, and the full collection of figures are not included in Git. The summaries can be read directly; recalculation requires restoring the artifacts referenced by each protocol.

- [Matched V2 / BiLSTM / ResNet comparison](comparisons/matched_best_hyperpara_valf1/reports/README.md): uses the training conditions of the currently designated V2, with seed44 for each model.
- [Full V2 and three module ablations](comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md): full model, no positional encoding, no CNN fusion, and no Transformer fusion, with seed44 for each model.

The corresponding `reports/` directories retain `metrics.csv`, `primary_metrics.csv`, `paired_differences.csv`, and confusion matrices. Other historical protocols and launchers retain their original names. Older train-loss-stopping runs, early matched protocols, and patch-size experiments must not be mixed into these current comparisons.

## Metrics and interpretation

Fixed inputs contain 12 leads at 500 Hz, cropped to the first five seconds, with Normal/CD/STTC/HYP as the four classes. PTB-XL fold10, Chapman, and Georgia use the original primary-analysis definitions. Models predict by argmax, without tuning thresholds on the test sets; AUC/AP use continuous probabilities.

The 95% CIs use 1,000 paired cluster bootstrap samples with shared resampling and seed42. PTB-XL and Chapman are sampled by patient, and Georgia by recording. Each model in the current comparison has only seed44. The CIs describe test-sample uncertainty for fixed trained models, not uncertainty across training seeds. The test sets had previously been inspected, and no multiple-comparison correction was applied. Retain the original numerical results and scientific limitations in the reports.

## Recalculation after restoring inputs

`benchmark.py` is the main statistical program; `benchmark.slurm` is its CPU/Bash entry point. Run from the repository root and use a new output directory:

```bash
export ECG_PROJECT_ROOT="$PWD"
PYTHON_BIN=python3 bash baseline_bench/benchmark.slurm \
  --runs baseline_bench/protocols/matched_best_hyperpara_valf1_runs.json \
  --protocol baseline_bench/protocols/matched_best_hyperpara_valf1.yaml \
  --output baseline_bench/comparisons/reproduced_matched_seed44 \
  --bootstrap-repetitions 1000 --bootstrap-seed 42
```

Restore each model's checkpoint, selection record, resolved config, evaluation manifest/metrics, and three prediction NPZ files at the relative paths in `*_runs.json`. The program checks model, data, and run identities; it does not merely read the published summary CSV files. For ablation recalculation, use `main_v2_ablation_v1_runs.json` and `main_v2_ablation_v1.yaml` while retaining their original statistical protocol. Resources are 1 CPU and NumPy, with no GPU. Logs are saved in `baseline_bench/logs/` and the new comparison directory.

These comparison and ablation prediction artifacts remain in the original TACC project archive and are not part of this 43-run HPO Release. Restoring HPO checkpoints cannot replace the baseline prediction caches. If inputs are missing, the existing summaries remain available for review, but a new checkout cannot be described as having successfully recalculated the results.

For training, use the [unified model entry point](../model/README.md), the corresponding configuration, and a new run ID. The `run_*.sh` files document the original experiment orchestration. Some reference historical allocations, host paths, and completion markers; inspect their arguments before migration. They are not commands for automatically restoring missing artifacts. Additional reporting programs such as `confusion_report.py` and `patch_sensitivity.py` likewise require their own complete inputs.
