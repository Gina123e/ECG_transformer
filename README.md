# ECG four-class models and benchmarks

## Task layout for GitHub

```text
1_data_check/ + scripts/normalization/  Data checks, normalization, NPZ export
model/                                 Current models, training, evaluation
hypersearch_bench/                      Search campaigns and report replay
baseline_bench/                         Matched baselines, metrics and CI
hypo1_ablation/                         Ablations, IG/occlusion, Grad-CAM
subgroup_analysis/                     Subgroup and error analysis
data/manifests/                        Frozen input/label identities
tests/ + .github/workflows/             CPU and metadata validation
provenance/                            Audit, environment, historical evidence
```

`2_transformer_implementation/`, `3_benchmarking/`, and `models/` retain legacy
experiments. Their original paths and frozen source bytes are preserved; use the
current task entries above for new work. The local Mac mirror additionally has
`IG/` and `hypo1_ablation/attention/`; these are absent from the audited TACC root.

> **GitHub handoff / reproducibility audit (2026-12-08):** [Task structure and per-task status](provenance/REPRODUCIBILITY.md) · [Environment dependencies](provenance/ENVIRONMENT.md) · [`requirements.txt`](requirements.txt). Existing task folders and frozen experiment identities are preserved. Run `ECG_PYTHON=python bash provenance/audit_repository.sh --checks` for a logged CPU audit. Waveforms/checkpoints must be restored separately; see the reproduction levels and remaining limitations in the audit.

> **Portable ablation handoff:** [hypo1_ablation/README.md](hypo1_ablation/README.md) contains the complete full-V2 plus three-ablation experiment: frozen code/configs, checkpoints, prediction caches, logs, results, figures and one portable reproduction entry. Original project records remain in place; the cancelled patch-embedding benchmark is excluded.

> **Latest completed work (2026-12-07):** all three current-best V2 module ablations have finished training and evaluation on PTB-XL fold10, Chapman and Georgia. [Results with 95% CI](baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md) · [Definitions, matched conditions, run/log mapping and reproduction](model/README.md#current-best-v2-three-controlled-module-ablations-2026-12-07). The reference is the user-designated strict-validation-F1 seed44 model in `model/configs/best_hyperpara.yaml`. Earlier execution-status notes below are historical.

This project separates model training, hyperparameter search, and matched-training baseline comparison. The task is single-label **Normal / CD / STTC / HYP** classification from 12-lead, 500 Hz, five-second ECGs. Existing unrelated coursework directories are retained and are outside this ECG workflow.

| Location | Responsibility |
|---|---|
| `model/` | New main V2, the frozen selected D256/W2 reference, all implemented alternatives, BiLSTM/ResNet; one `train.py` and `train.slurm`; canonical training and evaluation artifacts |
| `hypersearch_bench/` | The active V2 adaptive search; completed historical36-configuration /42-training search, source decisions/logs, report reconstruction and fixed-candidate replay |
| `baseline_bench/` | Same-input and same-training-protocol BiLSTM/ResNet/main comparison, all metrics and confidence intervals |
| `data/` | Frozen input/label/normalization manifests, acquisition and preparation instructions |
| `provenance/` | Original-to-new path mapping, hashes, source snapshots and artifact availability |

The new **main model V2** implements independent25-point patch encoding directly to256dimensions, positional encoding,256→256 CNN fusion, then the existing Transformer and four-class head. Its config is `model/configs/main_v2.yaml`; implementation, validation and final three-test-set results are documented in [model/README.md](model/README.md). The user-authorized seed42 run completed24epochs with early stopping; fold9 validation selected epoch12. That same frozen checkpoint has now been evaluated on PTB-XL test, Chapman-Shaoxing and Georgia. Final performance is reported on these three test sets; validation is used for hyperparameters, early stopping and checkpoint selection. Checkpoints, predictions and full run records are in `model/runs/main_v2/main_v2_user_v1_seed42/`. Existing selected-main benchmark scores still refer to the historical D256/W2 model.

The original `models/`, `3_benchmarking/` and `2_transformer_implementation/` remain preserved. New benchmark execution uses the new directories. Historical metadata is immutable; original absolute paths are explained by the migration map rather than rewritten. Large datasets, weights and predictions are excluded from Git and must be restored from the artifact store before the corresponding reproduction step.

## Historical execution status: initial V2 search and older baseline protocol

**Current user priority: full hyperparameter search on the modified main model V2, selected by fold9 Macro-F1. Baseline training remains paused.** The initial V2 seed42 run completed training in step3648681.5:24epochs, best epoch12, validation Macro-F1=0.45997960653656467; its later three-cohort evaluation is recorded separately under `model/runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/`. The new adaptive search uses the historical learning-rate/weight-decay/dropout/FFN/class-weight space and three-seed finalist confirmation, with documented reuse of equivalent completed V2 trials. See [the full V2 search protocol and run instructions](hypersearch_bench/campaigns/main_v2_sequential_search/README.md). Search selection never uses test scores. Its final result is pending.

The original approval covered six baseline fits under the frozen `matched_main_v1` protocol. ResNet seeds42/43/44 and BiLSTM seed42 completed training and all three-cohort evaluations. BiLSTM seed43 stopped after committed epoch3 and seed44 after epoch6 when the user prioritized V2; their checkpoints and all attempts remain preserved. The cancelled steps are3646472.12 and3648681.4. A prior planned scheduling change had resumed seed43 from epoch1; original and resumed attempt identities are retained separately. Per-run metadata last written before cancellation may still say `training`; the user pause and terminal Slurm records take precedence. See `provenance/logs/reorganization_execution.log`, per-run logs, and `model/logs/main_v2_implementation_2026-12-06.log`.

V2 currently uses lr0.001 and class weights `[1,9249/1383,9249/1630,9249/1942]`, whereas `matched_main_v1` uses lr0.0003 and `[1,5,2,9249/1942]`. The existing baseline results therefore **are not a matched comparison against V2**. Preserve this old protocol and its reference checkpoints; do not relabel them or automatically launch replacement experiments. A V2 baseline comparison requires the final V2 protocol and separately authorized runs.

Completed: historical metadata/source/log migration; 36-config/42-run hypersearch reconstruction with identical scientific values; frozen reference-model nine-cache metrics and1000-bootstrap CI; independent statistics checks; BiLSTM BF16/batch64 synthetic forward/backward/update check; strict alignment of the seven currently completed old-protocol model×seed runs. Each new training command automatically performs a timestamped synthetic preflight at its configured batch size before opening training data. The complete old-protocol comparison has not been produced because two runs remain paused. The existing main-only report is explicitly **INTERIM** in `baseline_bench/comparisons/matched_main_v1_interim/` and does not describe V2.

## Reproduce in an environment with the required artifacts

1. Read `AGENTS.md`, `data/README.md`, and `provenance/artifact_manifest.json`; restore and checksum the payloads needed for your chosen reproduction level. The recorded TACC location is owner-controlled, not a public download URL. Do not train against different data or rewrite hashes to bypass identity checks.
2. Use the reference Linux/CUDA environment, or create an isolated Python3.11 environment and install `requirements.txt` and `requirements.lock` together, then `python -m pip install --no-deps -e .`. The lock records observed direct dependencies; the full observed environment is in `provenance/logs/remote_environment_packages.txt`. Fresh-environment installation and cross-platform training are separate validations, not implied by successful reuse of the existing environment.
3. Run `python -m unittest discover -s tests -v` for repository/protocol checks. Optional training regressions use `ECG_PYTHON=/path/to/python sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION tests/validate.slurm` with one CPU, no GPU, and synthetic fixtures. The six checks passed in the recorded reference environment, including all 27 architecture configurations, independent weighted-loss updates and interrupted-run recovery; logs are in `model/reports/validation/`. They are skipped by ordinary metadata-only discovery. `hypersearch_bench/benchmark.slurm` needs only Python's standard library; the statistics entry needs NumPy. Training/evaluation needs PyTorch and scikit-learn plus allocated GPU resources.
4. Choose one of the commands below. Every compute command has a Bash/Slurm wrapper and persisted logs. Use a new run/output ID for a deliberate reproduction. Never overwrite a frozen historical run.

```bash
# Rebuild the original search tables; no training or waveform reads.
bash hypersearch_bench/benchmark.slurm

# All three models, all three seeds, complete matched report after training.
PYTHON_BIN=python3 bash baseline_bench/benchmark.slurm \
  --runs baseline_bench/protocols/matched_runs.json \
  --output baseline_bench/comparisons/matched_main_v1
```

The baseline command rejects incomplete run sets by default; `--allow-incomplete` is an explicitly labeled interim report, not a replacement for the complete comparison. See each benchmark README for exact modes and required artifacts. Hypersearch fixed-candidate replay is distinct from repeating the original adaptive candidate selection with fresh scores; no new hyperparameter search was authorized in this reorganization.

## Train and evaluate a model

Set `ECG_PROJECT_ROOT`, `ECG_PYTHON`, `ECG_DATA_DIR`, and `ECG_LABEL_DIR` as described in `configs/runtime.example.yaml`. The template documents explicit CLI/environment settings and is not silently auto-loaded.

```bash
export ECG_PROJECT_ROOT="$PWD"
export ECG_PYTHON=/absolute/path/to/environment/bin/python
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels

# Replace account/partition and add your site's GPU reservation flags if required.
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  model/train.slurm train --config model/configs/baselines/bilstm.yaml \
  --seeds 42 43 44 --run-prefix matched_main_v1 \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" --evaluate-after

# Submit ResNet with the same command and --config model/configs/baselines/resnet.yaml.
# Main/alternative deliberate new runs use their own configuration and new prefix.
```

An existing idle allocation can be reused with `ECG_ACCOUNT=... ECG_PARTITION=... bash model/train.slurm --on-allocation JOB_ID train ...`. The launcher refuses active compute steps and does not cancel the parent allocation. Direct GPU training without Slurm may invoke `python model/train.py` if resources are already appropriately allocated. Resume only after the old process has stopped, using the identical command plus `--resume`; model/config/source/environment identity must match. Completed selections are verified and reused rather than retrained.

Single-model reevaluation of runs created by the new trainer, or the compatible selected D256/W2 checkpoints, uses `model/train.py evaluate` with the same config/data paths and `--run-dir` plus frozen `--checkpoint` and `--selection` where needed. For an imported checkpoint, use a new output run directory so its historical manifest remains unchanged. Use a new `--evaluation-id` for a deliberate rerun. The two imported D128 multiscale checkpoints use older selection/checkpoint field names and require their preserved historical evaluation code or a separately validated adapter; they are not supported by this generic reevaluation command. New training and evaluation of these architectures use the current format. Predictions preserve record IDs, groups, labels, masks, checkpoint hash, and training fingerprint. Expanded metrics/CI are calculated by the baseline benchmark, so every model uses one definition.

## Current stopping rule and historical comparison protocol

**Current rule (2026-12-07): every model stops after12consecutive epochs without a strict decrease in train loss, or100epochs; no delta threshold.** Validation Macro-F1 continues to select the checkpoint and hyperparameters, independently of stopping. See [fresh V2 search](hypersearch_bench/campaigns/main_v2_loss_earlystop_search/README.md) and [active base config](model/configs/main_v2_loss_earlystop.yaml). The trainer rejects legacy stopping configurations. The following paragraph/list records the **superseded historical D256/W2 comparison**, not the current V2 protocol.

The historical selected main model is **D256/W2, 100patches, four heads, two serial encoder layers, CLS+Max**, not the earlier D128 parallel5/10/20 model. BiLSTM and ResNet retain their architecture, including their own classifier dropout. Its historical common settings were:

- Seeds42/43/44, batch64, AdamW lr0.0003, weight_decay0.01, betas0.9/0.999, eps1e-8; constant LR, no clipping, no augmentation, ordinary shuffle, keep final batch.
- Weighted training CE with weights `[1,5,2,9249/1942]`; per-batch mean normalized by the sum of target weights. Validation/test loss and reported metrics are unweighted.
- At most100 epochs; patience12; min_delta0.0001. Highest fold9 Macro-F1 selects the checkpoint with earlier ties. Patience uses a separate improvement anchor. Actual stopping epochs can differ.
- BF16 on A100, eight CPU threads, zero data workers; same deterministic flags and recorded nondeterministic-kernel warnings.
- PTB-XL folds1–8 train, fold9 selection, fold10 test; unchanged Chapman8795 and Georgia8486 primary records. No test-based seed/threshold selection.

This is a common-training-condition comparison using main-selected hyperparameters; it is not an equal-HPO-budget comparison of architecture-specific optima. Earlier model development already inspected the test cohorts, so they are not described as untouched final holdouts. Alternative designs retain their historical protocol labels; differences are not mislabeled as controlled ablations.

Primary metrics are four-class Macro-F1 and macro-ROC-AUC with95%CI, plus separate CD/STTC/HYP recall with95%CI. Full reports also retain accuracy, balanced accuracy, precision/recall/F1, AUC/AP, calibration, confusion and supports. Bootstrap resamples patients for PTB/Chapman and records for Georgia; models share the resamples. The three-seed mean CI describes test-sample uncertainty conditional on those three fitted models. Seed SD is separate and is not relabeled as95%CI.

Each `model/runs/<model>/<run_id>/` binds config, source/environment, command, job/step, epoch history, checkpoint selection, evaluation and logs. Failed attempts and retries are preserved. Historical shared search logs retain full original files and exact run references. No GitHub push or deletion of original directories is included in this task.

Model adaptations and original licenses are recorded in `model/architectures/REFERENCE_LICENSES.txt`; data licenses are under `data/manifests/original/`. Retain those notices when distributing the repository and artifacts.
