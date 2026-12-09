# Matched ECG baseline benchmark

> **Current instruction (2026-12-07):** the downstream comparison uses one validation-selected parameter set **including its seed**, then one new fit for each unchanged baseline. The frozen search still records its original three-seed-mean ranking, but the downstream best is the single highest-validation-F1 run across all fresh results. Earlier seed44/multi-seed comparison and search-only email/pause instructions below are historical and superseded by the final single-seed authorization section. Continue through the complete three-model test comparison before one completion email and pause.

## Corrected convergence protocol — 2026-12-07

The user's final explicit rule for **every model** is: monitor epoch **train loss**, reset patience on any strictly lower loss than the previous minimum, and stop after **12 consecutive epochs without a decrease, or 100 epochs**. There is **no delta threshold**. Training loss is the existing class-weighted cross entropy aggregated over the training epoch. Validation metrics cannot reset this patience counter.

Checkpoint selection retains the original rule: highest fold9 validation Macro-F1, keeping the earlier epoch on ties. Hyperparameters are ranked by validation Macro-F1, with three-seed means for finalists. This is separate from training termination. The assistant's intermediate validation-loss/min_delta interpretation was rejected before any replacement search was submitted.

Previous Macro-F1-stopped runs do not satisfy the requested stopping rule. Their snapshots, configurations, checkpoints, scores and logs remain preserved as historical evidence and are excluded from the replacement search. The active replacement is `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/`; every candidate starts from scratch using `model/configs/main_v2_loss_earlystop.yaml`. New training requires explicit train_loss/min early stopping and no delta. The former best pointer remains historical; no active best is claimed pending this fresh search.

The old BiLSTM step3646472.18 cancellation was requested at01:49 America/Chicago; its parent allocation and all artifacts are retained. The completed ResNet Macro-F1-stopped run is also historical. No parent GPU allocation was cancelled. The old comparison heartbeat stays paused during preparation. Exact commands, checksums, errors and exit states are logged in `hypersearch_bench/logs/main_v2_loss_earlystop_restart_2026-12-07.log`.

## Historical V2 seed44 comparison — superseded by corrected train-loss search and single-seed selection

The user selected **seed44** of the final validation-selected V2 hyperparameter group as the current best model. The active config is `model/configs/main_v2_best.yaml`; `model/configs/main_v2_best.selection.json` records the canonical run and frozen epoch11 checkpoint. AdamW, lr0.0003, weight_decay0.001, batch64, max100epochs, patience12, min_delta0.0001, and Normal/CD/STTC/HYP weights **[1,2,5,2]** are fixed. V2 dropout0.3/FFN2048 remain unchanged. The original search selection remains a three-seed mean decision; the user's later seed44 choice is recorded separately and used no test results.

The new `matched_main_v2_best_seed44` comparison was explicitly authorized by the user. It reuses the existing V2 seed44 fit and trains fresh BiLSTM and ResNet seed44 fits with exactly matching common training/data settings. Native baseline architectures and dropout0.25/0.5 are retained; Transformer FFN does not apply to those architectures. Previously interrupted `matched_main_v1` baseline runs stay preserved and are not resumed.

Training uses PTB-XL folds1–8; checkpoint selection and early stopping use only fold9 Macro-F1. The validation-selected checkpoint for each model is evaluated on PTB-XL fold10 (1798 records), Chapman-Shaoxing (8795), and primary Georgia (8486;58 zero-indicator records excluded). Report generation verifies exact record IDs, labels, patient/group IDs and primary masks. This is one seed44 comparison with point estimates, not separately optimized baselines or an estimate of training-seed variability.

Commands, from the remote project root (run only once on the named idle allocations):

```bash
bash baseline_bench/run_main_v2_best_seed44.sh bilstm 3646472
bash baseline_bench/run_main_v2_best_seed44.sh main_v2 3648681
# After V2 evaluation exits, use the freed allocation:
bash baseline_bench/run_main_v2_best_seed44.sh resnet 3648681
```

The Bash entry delegates to the existing trainer/Slurm wrapper: one A100 GPU,8CPUs,12h limit, pinned mosaic Python, frozen data/labels, per-node allocation/step logs. Baseline outputs are `model/runs/{bilstm,resnet}/matched_main_v2_best_seed44/`; V2 output stays in `model/runs/main_v2/main_v2_seq_v1_fb744004_trial_640073218b9217635774_seed44/`. Protocol and exact run references are `baseline_bench/protocols/matched_main_v2_best_seed44{.yaml,_runs.json}`. Final report target is `baseline_bench/comparisons/matched_main_v2_best_seed44/`. Commands, source/config hashes, scheduler status and errors are retained in `baseline_bench/logs/main_v2_best_seed44_comparison_2026-12-07.log`, plus canonical run attempt logs. V2 checkpoint/config and all six training-source hashes were verified before evaluation.

Status at01:29 America/Chicago: V2 step3648681.11 and ResNet step3648681.12 completed all three test evaluations with exit0; selected best checkpoints and prediction caches are synchronized locally. BiLSTM step3646472.18 on v330-001 remains in training and will automatically evaluate after early stopping. The existing heartbeat v2 now monitors this authorized comparison every5minutes, stays quiet during normal progress, finalizes the cached-prediction report after all3runs complete, and pauses after delivery. The user explicitly reconfirmed that baseline structures must remain unchanged; the running configs satisfy this.


Reproduce the final seed44 point-estimate report after all three evaluation caches are complete:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/benchmark.slurm \
  --protocol baseline_bench/protocols/matched_main_v2_best_seed44.yaml \
  --runs baseline_bench/protocols/matched_main_v2_best_seed44_runs.json \
  --output baseline_bench/comparisons/matched_main_v2_best_seed44 \
  --bootstrap-repetitions 0 --skip-secondary-georgia
```

**Historical matched_main_v1 status (2026-12-07): paused by the user to prioritize Main V2.** Under the frozen `matched_main_v1` protocol, ResNet seeds 42/43/44 and BiLSTM seed 42 completed. BiLSTM seed 43 (step `3646472.12`) was stopped at epoch 3, and seed 44 (step `3648681.4`) at epoch 6; their checkpoints are preserved. Do not automatically resume these runs or start additional baseline experiments.

Main V2 is defined in `../model/configs/main_v2.yaml`: learning rate **0.001** and class weights **[1, 9249/1383, 9249/1630, 9249/1942]**. Its seed-42 training-only run (step `3648681.5`) completed 24 epochs, with the best checkpoint at epoch 12. These settings differ from `matched_main_v1` below, so the existing baseline results are **not a matched comparison against V2**. Preserve the original protocol and results; the newly authorized seed44 comparison above uses its own frozen protocol.

This directory documents the frozen `matched_main_v1` comparison of D256/W2 with BiLSTM and ResNet. Its planned runs use seeds **42, 43, 44**, learning rate **0.0003**, batch size **64**, AdamW (weight decay 0.01, betas 0.9/0.999, epsilon 1e-8), no scheduler, and training weighted cross entropy with class weights **[1, 5, 2, 9249/1942]** in **Normal, CD, STTC, HYP** order. Validation/test loss is ordinary unweighted cross entropy.

All fits share a maximum of **100 epochs**, early-stop patience **12**, and minimum improvement **0.0001** on fold-9 Macro-F1. The patience reference and checkpoint maximum are separate: the best strictly higher Macro-F1 checkpoint is retained even if its improvement is smaller than min_delta. A model's actual stopping epoch may differ. BF16, no augmentation, ordinary shuffle, no gradient clipping, drop_last=False, workers=0, and 8 CPU threads are also aligned. Architecture-specific layers, widths and dropout remain part of the model definition; a Transformer's feedforward width is not imposed on BiLSTM or ResNet.

This is a common-training-protocol comparison using the main model's selected settings. It does not equalize hyperparameter-search budgets across architectures. Earlier development already examined these test cohorts; they are not fresh blinded holdouts.

## Entries and artifact ownership

- `../model/train.py` and `../model/train.slurm` train/evaluate models. Canonical weights, predictions and logs live once under `../model/runs/<model_id>/<run_id>/`.
- `benchmark.py` is the only statistical-report program. It reads saved predictions and provenance; it does not train, infer, or open waveforms.
- `benchmark.slurm` is a one-CPU, 4 GB, 30-minute Bash/Slurm launcher. Select site account/partition externally and activate the pinned project environment, or set `PYTHON_BIN`. All command output and exit status are retained in `logs/`.
- `protocols/matched.yaml` freezes the compared conditions. `matched_runs.json` names all nine expected runs. Paths are relative to the repository root; no user-specific absolute path is required.
- `comparisons/historical_reports/` preserves existing tables, figures and metric implementations byte-for-byte with a source/destination/SHA256 manifest. These results do not satisfy the newly aligned protocol.

## Rebuild the report from existing caches

The following is the reproduction command for `matched_main_v1`, usable only when all six baseline fits and their evaluations are complete. It is not an instruction to resume paused training. Run from the repository root:

```bash
PYTHON_BIN=python3 bash baseline_bench/benchmark.slurm \
  --runs baseline_bench/protocols/matched_runs.json \
  --output baseline_bench/comparisons/matched_main_v1
```

To rebuild only the already evaluated original D256/W2 model's interim statistics from its existing caches:

```bash
PYTHON_BIN=python3 bash baseline_bench/benchmark.slurm \
  --runs baseline_bench/protocols/main_interim_runs.json \
  --output baseline_bench/comparisons/matched_main_v1_interim_reproduction \
  --allow-incomplete
```

This explicitly produces an **INTERIM** report listing missing model/seed runs. An incomplete report is never labelled as a completed baseline comparison. For Slurm, replace `bash` with `sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION`; pass the same script and arguments. Data are the frozen NPZ caches, not waveform files. No GPU is needed.

The default is 1,000 bootstrap replicates with seed 42. Exact input hashes, source snapshot, environment version, command, bootstrap parameters, checkpoint identities, cohort alignment and execution status are recorded under each comparison. Completed reports are reused only after matching input/code fingerprints and verifying output hashes; changed inputs require a new output directory. A failed attempt's directory/logs are preserved.

## Data and statistical definitions

The training data are PTB-XL folds 1–8 (14,204 records), with validation fold 9 (1,787). Normalization statistics, recorded split hashes and common training fields must match the selected main model. Input preprocessing is the same 12-lead, 500 Hz, first-2,500-sample normalized input used in the frozen training protocol.

Primary evaluation cohorts are PTB-XL fold 10 (1,798 records / 1,604 patients), Chapman-Shaoxing (8,795 records/patients), and Georgia (8,486 primary records; 58 zero-indicator records excluded from the 8,544-record full cache). The report also retains Georgia all-record results as a separate secondary analysis. Before statistics, every model/seed is aligned by unique exact record IDs and must have identical labels, group IDs and primary masks; matching sample counts alone is insufficient.

Primary outcomes are Macro-F1 and four-class one-versus-rest macro-ROC-AUC, both with 95% CI, plus separate CD, STTC and HYP recall with 95% CI. Supplementary metrics include accuracy, micro-F1, balanced accuracy, macro precision/recall, every class's precision/recall/F1/ROC-AUC/AP, macro AP, 15-bin top-label ECE, class supports and confusion matrices. Predictions use argmax; ROC-AUC/AP use continuous probabilities. Undefined ROC-AUC/AP replicates are excluded and their valid counts reported, never zero-filled. Precision/recall/F1 use zero_division=0.

Bootstrap draws are shared across **every model and training seed**. PTB-XL resamples patients with all of their records; Chapman resamples one-record patients. **Georgia CIs are record-level**, because patient identities are unavailable. Per-seed results get their own test-sampling CIs. The three-seed mean CI is obtained by calculating all three metrics within each same bootstrap draw and averaging those metrics; it conditions on the fixed three fitted models. Across-seed sample SD is a separate column. No probability ensemble is constructed and CI endpoints are not averaged. Pairwise differences of three-seed mean metrics use the same draws.

## Outputs and validation

Each comparison contains `run_refs.json`, `protocol.resolved.yaml`, `cohort_alignment.json`, `manifest.json`, `environment.json`, `command.sh`, `source_snapshot/`, `logs/`, and `reports/`:

- `primary_metrics.csv`: three-seed means, 95% CIs and seed SD for requested primary outcomes.
- `metrics.csv`: per-seed and three-seed results for all metrics and analysis cohorts.
- `paired_differences.csv`: paired differences when at least two complete three-seed models are present.
- `confusion_matrices.json`: unnormalized counts by model, seed and cohort.
- `README.md`: human-readable report, status and uncertainty interpretation.

The metric engine is preserved exactly from the earlier audited `3_benchmarking/finalize_benchmark.py`; source identity is recorded in `benchmark.py`. `logs/validate_metrics_20261207.sh` is a reproducible validation command (requires NumPy/scikit-learn) covering weighted/tied-score metrics, all nine real main-model AUCs, metadata and alignment, and refusal of changed training conditions or labels. The initial scikit-learn cross-check could not run in the bundled local environment because scikit-learn was unavailable; that failure is retained. `logs/validate_metrics_numpy_20261207.sh` then passed independent NumPy-only checks: weighted precision/recall/F1; ROC-AUC against positive-negative pair comparisons; AP against its direct score-threshold definition; all nine real main-model macro-ROC-AUCs; deliberate mismatch rejection; and both new evaluation-directory formats. See `logs/validate_metrics_numpy_20261207.log`. Dependency/startup failures and retries remain in `logs/`.

The main-only interim report was generated from the three canonical selected-run caches with all 1,000 bootstrap replicates, without new training or inference. Its manifest explicitly lists the six awaited baseline runs.


## Latest authorization: validation-best configuration and seed — 2026-12-07

The user explicitly corrected the downstream design: **seed is part of the chosen parameter set; do not compare seeds**. After the entire current fresh train-loss search and all six workers/steps complete successfully, choose the single highest `validation_macro_f1` among all 42/44 audited configuration-seed results. Exact ties use ascending task_key. This uses fold9 only. The running HPO plan and its frozen three-seed-mean selection/report stay unchanged; the downstream user-selected best is a separate pointer, not a rewrite of search history.

The main model reuses that exact canonical run and validation-selected checkpoint. BiLSTM and ResNet each train once from scratch with the same selected seed and all common training/data fields. Their original architecture and architectural dropout0.25/0.5 are retained; V2 FFN/dropout are not transferred. All models stop only after12 consecutive epochs without a strictly lower global train loss, or100epochs; no delta threshold. Checkpoint selection is highest fold9 validation Macro-F1, earlier exact tie. Old Macro-F1-stopped runs/old seed44 configurations are excluded.

Authorized follow-up request: `baseline_bench/protocols/matched_main_v2_trainloss_best.request.json`. Gated Bash entry: `baseline_bench/run_main_v2_trainloss_best.sh prepare`; it must refuse an incomplete search. Once frozen files are prepared, run that entry with `bilstm 3646472`, `resnet 3648681`, and `main_v2 3649318` only after checking those allocations are idle. Each launch delegates to the unchanged `model/train.slurm`; baseline commands include --evaluate-after, while V2 uses evaluate only. Submission receipts and live Slurm/run state must prevent duplicate launches. No baseline is launched while the HPO workers are still active.

New best pointer/config: `model/configs/main_v2_trainloss_best.selection.json` and `model/configs/main_v2_trainloss_best.yaml` (created only after completion and validation). Baseline config names end `_main_v2_trainloss_best.yaml`; fresh run names are `model/runs/{bilstm,resnet}/matched_main_v2_trainloss_best_seedN`, with N chosen by validation. The protocol and three run references are `baseline_bench/protocols/matched_main_v2_trainloss_best.yaml` and `_runs.json`; final report target is `baseline_bench/comparisons/matched_main_v2_trainloss_best/`.

Evaluate each of the three selected model fits on PTB-XL fold10 (1798), Chapman-Shaoxing (8795), and primary Georgia (8486; full8544 excludes58). Report Macro-F1 and four-class one-vs-rest Macro-AUROC, each with95%CI using1000 paired bootstrap samples (bootstrap RNG42 is not a training-seed comparison). PTB/Chapman resample patients, Georgia resamples records because patient IDs are unavailable. CIs condition on one fitted model per architecture and describe test-sampling uncertainty. There is no seed average, seed SD, seed CI, or ensemble. Paired differences use shared draws; probabilities are used for ROC-AUC. Test results never select parameters, seed, or checkpoint.

Reproduce statistics from synchronized frozen predictions using the existing sole statistics program (no inference):

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/benchmark.slurm \
  --protocol baseline_bench/protocols/matched_main_v2_trainloss_best.yaml \
  --runs baseline_bench/protocols/matched_main_v2_trainloss_best_runs.json \
  --output baseline_bench/comparisons/matched_main_v2_trainloss_best \
  --bootstrap-repetitions 1000 --skip-secondary-georgia
```

The existing v2 heartbeat now continues through this single-seed comparison rather than stopping after HPO. The previously authorized completion email is deferred until the full comparison report is verified and synchronized; one final email, no intermediate search-only email. All commands, hashes, gates, errors and retries are appended to `baseline_bench/logs/main_v2_trainloss_best_followup_2026-12-07.log`. Request registered before HPO completion; no final parameters, baseline training, or new test results are claimed yet.


Follow-up entry verification — 2026-12-07 03:08 America/Chicago: `baseline_bench/run_main_v2_trainloss_best.sh` SHA256 `cd8e270d8c153943e7ca50ae14f9df8275929d34c7df106138fd30b85e218deb` is deployed locally and remotely. Bash/Python syntax and36 temporary-fixture checks passed (fresh42/44 identities, single-score/seed/tie selection, original mean-selection preservation, native baseline architecture, exact common training fields, immutable reuse, failed completion/provenance checks, and duplicate submission refusal). Remote Bash syntax passed. While the search remained in weight_grid, prepare refused with exit1 and 'HPO is not successfully complete'; this was the expected guard, not a training failure, and no best artifacts or training submissions were created. The original trainer, train.slurm and benchmark.py hashes stayed unchanged. Current automation and notification policy were independently reviewed for single-seed scope and deferred final email. Exact commands, versions and test/retry outputs are in the existing follow-up log.

<!-- MAIN_V2_TRAINLOSS_COMPLETED_DOWNSTREAM_STARTED_20261207_033309_CST -->
## Corrected HPO complete; single-seed comparison running — 2026-12-07 03:33:09 America/Chicago

This dated record supersedes earlier pending/running status above. The corrected HPO completed at **03:29:20 CST** with **44 fresh configuration-seed fits, 36 distinct HP/weight configurations, nine fresh R1 fits and zero imported results**. State is `complete`, failure is null; all six latest worker attempts and exact Slurm steps completed with exit 0. The five final artifact hashes, plan/selection hashes, result count and run-index identities passed the completion gate and an independent local metadata audit. Parent allocations remained available. No model, trainer, frozen HPO plan or original three-seed-mean selection was rewritten.

At **03:31:04 CST**, the real `prepare` command exited 0 and froze the user's separate **single-run validation-best** choice across all 44 results, with seed treated as a parameter. Winner: `trial_640073218b9217635774`, **seed 44**, fold-9 validation Macro-F1 **0.4954673944381526**; lr **0.0003**, weight decay **0.001**, dropout **0.3**, FFN **2048**, class weights **[1, 2, 5, 2]** in Normal/CD/STTC/HYP order. This fit ran **100 epochs**, selecting the earliest highest validation Macro-F1 checkpoint at **epoch 11**. Independent history reconstruction found no premature patience stop (final non-improving train-loss count 1). Training stops only after 12 consecutive epochs without a strictly lower global train loss or at 100 epochs; no delta threshold. Validation selects checkpoints and the downstream parameter/seed choice, not training termination.

BiLSTM and ResNet each use one fresh seed-44 fit. Their original architecture and architecture-specific dropout remain unchanged; every common training/data field is identical to the selected V2 configuration. Training uses PTB-XL folds 1–8 and validation uses fold 9. V2 reuses its existing corrected-HPO checkpoint. All three launchers exited 0 at **03:32:24–03:32:25 CST**. The following actual steps were confirmed **RUNNING / 0:0** at **03:33:09 CST**; this is launch/progress evidence, not completion:

| Task | Allocation step / node | Actual run attempt | Progress at the check |
| --- | --- | --- | --- |
| BiLSTM train + evaluate-after | `3646472.23` / `v330-001` | `attempt_20261207T093259Z_688125` | First training epoch in progress |
| ResNet train + evaluate-after | `3648681.19` / `v330-004` | `attempt_20261207T093259Z_2607771` | Epoch 2 reached |
| V2 evaluate existing checkpoint | `3649318.4` / `v330-008` | `attempt_20261207T093239Z_2647633` | Chapman-Shaoxing 40/138 batches |

**Do not start these tasks again.** Preserve submission receipts, run attempts and errors; use live step/run status to reconcile any uncertain outcome. Both baselines already include `--evaluate-after`. Complete three-model/three-test comparison results are still pending, and the single completion email remains deferred until that comparison is verified and synchronized.

All paths below are relative to the repository root:

- Frozen HPO evidence: `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/{state.json,selection.json,leaderboard.csv,finalist_seed_summary.csv,run_index.json,RESULTS.md}`. The preserved HPO mean-selection SHA256 is `9f0e7eb246b864a1aece1354b8ab86b0405cc56e37eea3540822172844a88c6b`.
- New downstream config/pointer: `model/configs/main_v2_trainloss_best.yaml` and `model/configs/main_v2_trainloss_best.selection.json`; registration: `baseline_bench/protocols/matched_main_v2_trainloss_best.selection.json` (SHA256 `9f5c0e24a91de18070e81669ddccc4ce95f6538e8b33cfa584bff8a63a98f2ef`). This registration binds the selected result, all generated configs, original HPO selection, six completed steps and source identities.
- Exact source candidate: `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/configs/trial_640073218b9217635774.yaml`; candidate/promoted-config SHA256 `5be40fbe9bac7065ee1ce61a48f4df9dca4a878f6152b1fc6d31b8f563d138e0`.
- Canonical V2 run: `model/runs/main_v2/main_v2_trainloss_v1_388e5b48_trial_640073218b9217635774_seed44/`; checkpoint `checkpoints/best.pt` SHA256 `9787f1036e7634081ebd9a57f182a84a462cfffbf13fc77e9bdbd324fefa99c6`; selection SHA256 `62e4c0c5a9222d930d19e2a67939d1b28159c201b460a00113a85f9f6f6ee8a1`. Remote preparation verified checkpoint bytes; the independent local audit used synchronized metadata/history and matching references, without downloading the checkpoint or reading test data.
- Baseline configs: `model/configs/baselines/{bilstm,resnet}_main_v2_trainloss_best.yaml`; canonical runs: `model/runs/{bilstm,resnet}/matched_main_v2_trainloss_best_seed44/`. Each run owns its logs/checkpoint and `evaluations/frozen_test/` predictions once available.
- Follow-up source: `baseline_bench/run_main_v2_trainloss_best.sh` SHA256 `cd8e270d8c153943e7ca50ae14f9df8275929d34c7df106138fd30b85e218deb`; it delegates to the unchanged `model/train.slurm` and `model/train.py`. The existing follow-up log records real commands, environments, gates, submissions and the independent audit: `baseline_bench/logs/main_v2_trainloss_best_followup_2026-12-07.log`.

Already-executed launch commands, retained for reproduction/audit only; **do not rerun these active submissions**:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
bash baseline_bench/run_main_v2_trainloss_best.sh prepare
bash baseline_bench/run_main_v2_trainloss_best.sh bilstm 3646472
bash baseline_bench/run_main_v2_trainloss_best.sh resnet 3648681
bash baseline_bench/run_main_v2_trainloss_best.sh main_v2 3649318
```

The frozen comparison protocol and three run references are `baseline_bench/protocols/matched_main_v2_trainloss_best.yaml` and `matched_main_v2_trainloss_best_runs.json`. Expected seed is only 44. The pending report targets `baseline_bench/comparisons/matched_main_v2_trainloss_best/` and compares Macro-F1/Macro-AUROC on PTB-XL fold 10, Chapman-Shaoxing and primary Georgia. Its 95% intervals use 1,000 paired bootstrap draws: patient-level for PTB/Chapman and record-level for Georgia. These are test-sampling intervals conditional on fitted checkpoints; no seed averaging, seed SD or ensemble. Test results do not select HP, weights, seed or checkpoint. After all three model evaluations and provenance are verified, reproduce statistics from their frozen prediction caches using the existing program:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/benchmark.slurm \
  --protocol baseline_bench/protocols/matched_main_v2_trainloss_best.yaml \
  --runs baseline_bench/protocols/matched_main_v2_trainloss_best_runs.json \
  --output baseline_bench/comparisons/matched_main_v2_trainloss_best \
  --bootstrap-repetitions 1000 --skip-secondary-georgia
```
<!-- END_MAIN_V2_TRAINLOSS_COMPLETED_DOWNSTREAM_STARTED_20261207_033309_CST -->

Follow-up checked 2026-12-07 03:37:36 America/Chicago: V2 evaluation finished at03:34:32CST; metrics.complete=true, evaluation manifest completed, current evaluation attempt exit0 and step3649318.4 COMPLETED0:0. BiLSTM step3646472.23 was training epoch5/bad_epochs0; ResNet step3648681.19 was training epoch76/bad_epochs0, both RUNNING0:0 and fresh logs. No resubmission. V2 checkpoint SHA9787f1036e7634081ebd9a57f182a84a462cfffbf13fc77e9bdbd324fefa99c6; the new corrected run is used even where its test predictions match historical results. Baseline comparison and bootstrap CI remain pending. Automation v2 stays ACTIVE every5minutes, with actual new step/attempt identities and final-comparison-only email policy.

<!-- V2_RESNET_COMPLETE_CACHE_AUDIT_20261207_0341_CST -->
### V2 and ResNet complete; BiLSTM continues — 2026-12-07 03:41 America/Chicago

ResNet completed training at03:39:04CST and all three test evaluations at03:40:31CST. At03:41:04, run/evaluation manifests were completed, metrics.complete=true, the current attempt exited0 and Slurm step3648681.19 was COMPLETED0:0. Independent history reconstruction confirmed100epochs, no earlier train-loss patience stop, final bad_epochs2, minimum train loss0.31947015183505517, and the earliest best validation Macro-F1 checkpoint at epoch28 (0.4870267794731745). The selected checkpoint SHA256 is `4a3416c30e5b29df26df7a20f163da261245447c3b63ed82a2ab1220d79b73e2`; full selected run, prediction caches, source/metadata and final compute log were synchronized locally, excluding last.pt.

V2 and ResNet local independent cache audits passed: selected checkpoint bytes, config/registry/selection, run and evaluation fingerprints, source snapshots, prediction hashes and completed attempts match the new corrected runs. Confusion-matrix Macro-F1/accuracy and exact tie-aware rank-sum four-class OvR Macro-AUROC were recomputed. All record IDs, labels, patient/group IDs and primary masks align exactly across V2 and ResNet. Cohorts are1798/8795/8486; Georgia's full8544 cache correctly excludes58 zero-indicator records. The audit commands and complete outputs are retained in `baseline_bench/logs/main_v2_trainloss_best_followup_2026-12-07.log`.

| Cohort | V2 Macro-F1 | V2 Macro-AUROC | ResNet Macro-F1 | ResNet Macro-AUROC |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL fold10 | 0.4532037303552705 | 0.793031467745021 | 0.45878175036858393 | 0.8081505716612739 |
| Chapman-Shaoxing | 0.41220697976027865 | 0.731254651433415 | 0.4028374775194833 | 0.7517176436730615 |
| Georgia primary | 0.462912241350902 | 0.7375984050607113 | 0.45426786835307986 | 0.7435932921324578 |

These are verified point estimates, not the final three-model report; no bootstrap was run yet. BiLSTM step3646472.23 remained healthy at03:39:55CST (epoch7, bad_epochs0, best validation epoch6). Its train-loss stopping and automatic evaluation remain unchanged. Automation v2 stays active; no task was resubmitted, no parameter or seed was reselected, and no email was sent. On BiLSTM completion, synchronize only its new selected run, align with the existing two caches, and generate the authorized1000 paired-bootstrap95%CI report using the previously recorded benchmark command.
<!-- END_V2_RESNET_COMPLETE_CACHE_AUDIT_20261207_0341_CST -->

<!-- PTBXL_OFFICIAL_SOURCE_VERIFIED_20261207_0420_CST -->
### 指定官方来源与数值验证 — 2026-12-07 04:20 America/Chicago

用户重申 helme/ecg_ptbxl_benchmarking 与 BenchMD 来源，未要求将既有双向模型换成单向。本次沿用此前的 **fastai_lstm_bidir + resnet1d_wang** 比较；这是已在聊天说明的实施判断，并非用户另行明确选择变体。此前“等待单/双向答复才继续”的暂停条件由本记录取代，不重复询问；若之后明确指定单向，应按新要求处理。

上游固定 commit `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa`，原模型/配置/包装器及 GPL-3.0 LICENSE 保存于 `model/architectures/vendor/ptbxl_benchmarking/`；fastai 1.0.61 helper 原来源及 Apache-2.0 LICENSE 位于相邻 fastai_v1。所有 URL/字节数/SHA 在 `model/architectures/vendor/source_manifest.json`。新增 `model/architectures/ptbxl_official.py` 直接执行未改写的上游模型类，仅提供4个 fastai1 兼容 helper，不替换全局 import/sys.modules。保留官方包装器 [128] head 和 dropout0.25/0.5，输出适配为4类。入口支持单向 lstm，但本次比较未切换。

**实际执行来源：** 当前 BiLSTM/ResNet 训练及自动评估仍使用冻结原生 PyTorch 移植 baselines.py（SHA `29ae7ff4ee80388c41ba0d6f28f10cb245b673082bcc66ade31c6e1af1abc7bd`），不能将已有run改称“直接由官方fastai文件训练”。新增官方入口用于源码/计算一致性验证；未改变当前训练入口、架构、配置、fingerprint、source_snapshot、checkpoint、预测，也未中断或重提训练。

复用 `tests/validate.slurm` 在空闲v330-004上用1CPU、GPU不可见、合成输入完成6项实际测试（无跳过），step **3648681.20 COMPLETED0:0**，04:20:32CST结束。同seed44初始化与完整state映射逐tensor一致；输入长度25/101/2500的前向，以及长度25的同RNG/dropout训练输出、加权CE、输入/全部参数梯度、BN buffers、一次AdamW更新均逐位相同，最大绝对误差0。错误映射被拒绝。独立代码审阅无阻塞问题。范围仅为CPU FP32有限样例，不证明所有A100 BF16路径、长期训练轨迹或恢复训练。

复现（需空闲现有allocation；不在登录节点计算）：
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG && srun --jobid=3648681 --partition=gpu-a100-small --account=MCB25081 --nodelist=v330-004 --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --time=00:09:00 env ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python bash /work/11260/jiafeng24/ML.course/transformer.EEG/tests/validate.slurm test_ptbxl_official.py
```

证据：`model/reports/validation/ptbxl_official_equivalence_2026-12-07.json`；原日志 `model/reports/validation/synthetic_20261207T101916Z_3648681_20_2608359.log` SHA `16340dc9e56792a80c3d4ce822f413fca2a3a16c39ba4bc54413f8876396bb59`。adapter SHA `50e633f13be703dfc7bf0524414d33805d0bbad34cc2fc45c8f651c821a5b382`；test SHA `616079d52bcce9e8759a06b3f07f1b0f42bf06be34f4cda5b9045c10fff9f7d5`；vendor manifest SHA `f3a0841e870b2b3f69c04be9ad011386051bb765b50d523c3858be7b94f26b4c`。补充证据独立于冻结run身份；未来实际用官方入口创建新run时必须显式记录vendor依赖SHA，现有trainer平面AST收集不会自动遍历vendor。

BenchMD官方CSV标签及PTB官方folds沿用既有来源。四类重编码、500Hz前2500点、train-only逐导联z-score、外部全部匹配记录、Georgia排58条全零指示记录等适配/验证见上一节、`3_benchmarking/README.md` 和 `data/manifests/original/data_normalized_500hz/README.md`。不能称照搬原始loader或默认训练recipe；本次未重建标签或预处理。

04:19:44CST只读检查：BiLSTM3646472.23完成52epochs、bad_epochs0、bestepoch40，日志32秒内更新；V2/ResNet已完成。按约53秒/epoch，全部评估/1000次paired bootstrap/报告预计05:10–05:20CST交付，早停可能提前。最终比较完成后再发一封邮件，尚未发送。首次CPU验证提交缺少site-required partition参数而被拒绝，补充partition/account后成功；失败与重试完整保存followup日志。
<!-- END_PTBXL_OFFICIAL_SOURCE_VERIFIED_20261207_0420_CST -->

<!-- V2_RESNET_INTERIM_CI_20261207_0423 -->
### 先行交付 V2 与 ResNet 三测试集指标 — 2026-12-07 04:23 America/Chicago

用户要求先计算已完成的V2/ResNet，不等LSTM。已复用冻结三模型协议与唯一统计程序，只提供两条available_runs引用并启用--allow-incomplete，在最终比较目录下interim_v2_resnet子目录生成报告。原三模型协议/完整run refs/训练任务保留，最终报告继续等待BiLSTM。两模型统计已完成并核对全部输入/输出hash与cohort对齐；1000次配对bootstrap，各主要指标有效重采样均1000，无训练seedSD。报告标注interim仅指三模型尚缺BiLSTM，六组两模型指标完整。

| 测试集 | 模型 | Macro-F1 (95% CI) | Macro-AUROC (95% CI) |
| --- | --- | --- | --- |
| PTB-XL fold10 | 主模型 V2 | 0.4532 (0.4265–0.4764) | 0.7930 (0.7768–0.8083) |
| PTB-XL fold10 | ResNet | 0.4588 (0.4326–0.4853) | 0.8082 (0.7932–0.8231) |
| Chapman-Shaoxing | 主模型 V2 | 0.4122 (0.4012–0.4231) | 0.7313 (0.7228–0.7399) |
| Chapman-Shaoxing | ResNet | 0.4028 (0.3913–0.4144) | 0.7517 (0.7435–0.7594) |
| Georgia | 主模型 V2 | 0.4629 (0.4524–0.4733) | 0.7376 (0.7303–0.7446) |
| Georgia | ResNet | 0.4543 (0.4435–0.4653) | 0.7436 (0.7360–0.7509) |

Macro-F1配对差值区间三个集合均含0；Macro-AUROC配对差值区间三个集合均支持ResNet较高（未作多重比较校正）。本次单seed44，CI为固定checkpoint测试抽样不确定性：PTB/Chapman患者级，Georgia记录级。checkpoint/trainloss/官方模型来源及数据适配沿用上述冻结记录。

[简明报告与复现命令](comparisons/matched_main_v2_trainloss_best/interim_v2_resnet/SUMMARY.md)；[完整指标](comparisons/matched_main_v2_trainloss_best/interim_v2_resnet/reports/README.md)。报告fingerprint `0a67cee8ce8266e05bb2de7d1ecc57d3ae16eb87adfe689fa8077b058bf413e1`，exit0，execution_status=completed/comparison_status=interim/missing_runs=[[bilstm,44]]。详细命令、环境、错误和验证保存在现有followup log及报告logs。未重训/推理，未发送中间邮件；最终三模型完成邮件承诺保持。
<!-- END_V2_RESNET_INTERIM_CI_20261207_0423 -->

<!-- V2_RESNET_RECALL_SUPPLEMENT_20261207 -->
### V2 / ResNet 补充 Recall 与其他指标 — 2026-12-07

按用户要求复用已完成的1000次paired bootstrap指标，补充Macro-Recall、Macro-Precision、Accuracy、Macro-AUPRC/AP、四类别Recall与ECE。独立混淆矩阵复算及原报告全部输出hash核验通过，另一次独立审阅一致；没有重复训练、推理或bootstrap，没有以test结果改选参数。

V2在Georgia宏Recall为48.55%，ResNet46.89%，差值+1.66个百分点，未校正配对95%CI[+0.53,+2.73]。PTB/Chapman差值−0.80/+0.27个百分点，区间均含0。CD/HYP点估计三集更高，而STTC/Normal更低；Precision、Accuracy及校准并非全面优于ResNet。完整正反结果与CI见[补充报告](comparisons/matched_main_v2_trainloss_best/interim_v2_resnet/RECALL_AND_OTHER_METRICS.md)。

原报告fingerprint保持0a67cee8ce8266e05bb2de7d1ecc57d3ae16eb87adfe689fa8077b058bf413e1，所有冻结输出不变。数据1798/8795/8486，固定训练seed44；患者/记录级CI仅反映测试抽样。方法/命令沿用原SUMMARY.md及command.sh，日志为main_v2_trainloss_best_followup_2026-12-07.log。BiLSTM及最终三模型任务继续，未发送中间邮件。
<!-- END_V2_RESNET_RECALL_SUPPLEMENT_20261207 -->


<!-- V2_RESNET_EXPLANATION_20261207 -->
### Interpretation of ResNet versus V2 (2026-12-07)

Read-only inspection of the current matched_main_v2_trainloss_best seed44 configs confirms EXACT common training/data equality (lr0.0003, WD0.001, weights[1,2,5,2]); claims about different settings in old matched_main_v1 runs do not apply. This is a comparison of these fitted architectures, not all CNNs versus all Transformers. ResNet has higher Macro-AUROC on all three cohorts; Macro-F1 differences do not exclude zero in the existing nominal paired intervals, and V2 has some CD/HYP Recall advantages.

Architecture facts: V2 first maps2500 raw time positions to100 independent256-D patch tokens (kernel=stride25), whereas resnet1d_wang first uses kernel7/stride1 and retains625 positions before pooling. V2 uses two layers with the SAME fixed nonoverlapping2-patch attention windows; patch queries cannot read CLS. Its Conv2 nevertheless mixes7patches, SE aggregates globally, CLS reads all tokens and the classifier also uses global max. Thus the entire V2 is NOT restricted to two raw patches, but its patch-to-patch attention is not global or shifted-window. Earlier temporal aggregation and fixed patch-boundary sensitivity are hypotheses for the performance difference, not demonstrated causal explanations. A256-D embedding can retain within-patch morphology; fewer temporal positions alone do not prove clinically useful information was lost.

Current selected-run initialization.json files record3,250,853 V2 parameters versus473,220 ResNet parameters (6.87x). Both train from scratch on14,204 records/12,685 patients, without augmentation/pretraining. At V2's selected epoch11, train/validation Macro-F1=.519882/.495467; epoch100=.967533/.388884, validation CE=.957755 to3.443067. ResNet selected epoch28=.510838/.487027; epoch100=.803966/.420126, validation CE=.933308 to1.398832. These are evidence of worse late-training overfitting for V2, NOT proof that late epoch100 weights caused test performance: tests use best-val epoch11/28 respectively. Stop rule remains train-loss12/max100/no-delta; checkpoint choice remains validation Macro-F1. No models, parameters, seeds, checkpoints or test decisions changed.

Primary literature context: PTB-XL benchmarking reports strong CNN/ResNet/Inception baselines within its evaluated models (https://arxiv.org/abs/2004.13701). ViT discusses CNN locality/translation inductive bias and data scale (https://arxiv.org/html/2010.11929v2); this is supporting context from image research, not proof about this ECG hybrid. Establishing which V2 component causes a gap would require a controlled validation-only ablation; no ablation was launched for this explanation.

Evidence: current run initialization.json/history.csv, model/architectures/main_model_v2_search.py and main_model_v2.py, patch25_transformer_v10.py attention_mask, baselines.py, and the existing interim_v2_resnet report. History SHA256: V2=83e553f380c2561df081c6359a7cab85f771708f22b4021f391ea898effdc1cb; ResNet=104c80400b735771f300a152c0cc51b752875f0febcea3ca1ee06d516214ad61.
<!-- END_V2_RESNET_EXPLANATION_20261207 -->


<!-- PATCH_SIZE_BENCHMARK_20261207 -->
### Patch5 versus frozen Patch25 — registered 2026-12-07 04:49 America/Chicago

The user authorized one additional V2 fit with nonoverlapping patches shortened from **25 to 5 time points**. The input remains12leads ×2500points at500Hz; the independent256-D patch sequence therefore grows from100 to500tokens. The new model ID is `main_v2_patch5`. The existing `main_v2` patch25 checkpoint and its three completed prediction caches are reused without retraining or relabelling their identity. This experiment does not replace the current best pointer or alter the separate V2/BiLSTM/ResNet comparison.

All common training/data fields are copied exactly from `model/configs/main_v2_trainloss_best.yaml`: seed44, AdamW, learning rate0.0003, weight decay0.001, batch64, BF16,8Torchthreads, no scheduler/augmentation/gradient clipping, and Normal/CD/STTC/HYP weighted-CE weights[1,2,5,2]. PTB-XL folds1–8 train; fold9 selects the checkpoint. Training stops after12consecutive epochs without a strictly lower epoch training loss, or100epochs; there is no delta threshold. The checkpoint is the highest fold9 validation Macro-F1, keeping the earlier epoch on ties. Tests do not select checkpoints, hyperparameters or seed.

The separate `model/architectures/main_model_v2_patch_size.py` retains256-D width, two Transformer layers, four attention heads, dropout0.3, FFN2048, positional addition before CNN fusion, SE, CLS/max readout and predictor head. First-convolution kernel/stride become5, with derived500-token positions and501×501 attention mask. Conv2 remains kernel7 in token space and fixed attention remainsW2 tokens in both layers. Thus their nominal raw-time spans shrink from350 to70ms and100 to20ms respectively; the whole model still has global SE/CLS/max operations. This compares patch sizes with fixed token-space settings, not matched physical durations. First-layer parameter count also changes. Using the same seed does not make shared initial tensors identical between patch5 and patch25: the changed first-convolution shape changes RNG consumption. The25-point variant's exact parity test concerns that variant and the frozen25-point reference, not identical5/25 initialization.

This is exploratory: the request followed examination of the existing test results. It is not an untouched confirmatory test or a new hyperparameter search. Report all three cohorts and requested metrics rather than selecting a favorable outcome. Metrics include Macro-F1, four-class OvR Macro-AUROC, macro/per-class Recall, Precision, Accuracy and AUPRC/AP. The existing benchmark uses1000paired cluster bootstrap draws with bootstrap seed42 and95%percentile intervals, shared across both fixed seed44 checkpoints. PTB-XL fold10 uses1798records/1604patients, Chapman-Shaoxing8795records/patients, and primary Georgia8486records (58nonprimary records excluded from8544). Georgia intervals resample records because patient mapping is unavailable. Intervals describe test-sample uncertainty conditional on these fits, not training-seed uncertainty; paired intervals are not multiplicity-adjusted.

Structural validation completed onv330-004 in Slurm step **3648681.21, COMPLETED0:0**: six actual CPU FP32 synthetic tests passed, with zero skips. These cover25-point reference initialization/train-eval parity,500independent5-point projections, patch/sample independence, dynamic positions/masks and layer window locality, one positional addition and finite full-model gradients, and invalid-size/input rejection. Evidence is `model/reports/validation/main_v2_patch_size_2026-12-07.json` and its pinned raw log. This does not establish A100 BF16 behavior or a complete training trajectory. At method registration, actual-device BS64/BF16 trainer preflight and training/evaluation completion are still pending verification; subsequent step records will report their actual status. No patch5 performance result is claimed here.

All following paths are relative to the repository root:

- New config: `model/configs/main_v2_patch5.yaml`; canonical output: `model/runs/main_v2_patch5/main_v2_trainloss_best_patch5_seed44/`, including selected checkpoint, per-attempt logs and `evaluations/frozen_test/` caches.
- Reused patch25 run: `model/runs/main_v2/main_v2_trainloss_v1_388e5b48_trial_640073218b9217635774_seed44/` (selected epoch11; checkpoint SHA256 `9787f1036e7634081ebd9a57f182a84a462cfffbf13fc77e9bdbd324fefa99c6`).
- Frozen comparison protocol/run references: `baseline_bench/protocols/main_v2_patch_size_benchmark.yaml` and `main_v2_patch_size_benchmark_runs.json`. Models are ordered patch5 then patch25, so paired differences are `main_v2_patch5_minus_main_v2`.
- Request/identity gate: `baseline_bench/protocols/main_v2_patch_size_benchmark.request.json`, SHA256 `1e178df2559167287410810d8c0b8014788cbb6f317d0c04dad02ed5c3cc1884`. It pins wrapper, model/trainer/statistics sources, configs, protocol, validation and original reference artifacts. Submission receipt/outcome use the same prefix plus `.submission.json` / `.submission.outcome.json`.
- Pending statistical report: `baseline_bench/comparisons/main_v2_patch_size_benchmark/`; complete metrics and paired differences will be under `reports/`. Commands, source identities, progress/errors and exits are retained in `baseline_bench/logs/main_v2_patch_size_benchmark_2026-12-07.log`, canonical run attempt logs and `model/logs/`.

The single Bash entry delegates training/evaluation to unchanged `model/train.slurm` / `model/train.py`, using one existing idle A100 allocation,8CPUs and12h limit. It rejects an existing run/receipt, active compute steps or an existing launcher; an uncertain submission must be reconciled rather than repeated. The following records the authorized submission for reproduction; **the current launch is already being handled, so do not rerun it**:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
cd "$ECG_PROJECT_ROOT"
bash baseline_bench/run_main_v2_patch_size_benchmark.sh train 3648681
```

After the new fit and all three evaluations pass their provenance checks, synchronize the new selected checkpoint and lightweight metadata/predictions, retain the existing patch25 caches, and reproduce statistics locally from the project root. This reads frozen caches only, on one CPU with no GPU/model inference:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3   bash baseline_bench/run_main_v2_patch_size_benchmark.sh report
```

The report command verifies the frozen request and delegates to `baseline_bench/benchmark.slurm` with1000draws, seed42 and primary Georgia only. It verifies exact record IDs, labels, group IDs and primary masks across the two models. Original architecture/trainer/statistics sources, three-model protocol/registry, running baseline task and existing results remain unchanged.
<!-- END_PATCH_SIZE_BENCHMARK_20261207 -->


<!-- PATCH_SIZE_BENCHMARK_STARTED_20261207 -->
### Patch5 actual launch verification — 2026-12-07 04:50:55 America/Chicago

The authorized launcher exited0 at04:49:32CST. Actual **Slurm3648681.22 / v330-004** is RUNNING0:0; attempt attempt_20261207T105031Z_2608755, compute log model/logs/compute_3648681_22_20261207T104933Z_2608738.log. The A100 **batch64 BF16 preflight passed** at04:50:17CST. Training started04:50:32CST and completed the first3epochs by04:50:50CST (roughly6seconds/epoch); bad_epochs0 and current failure absent. This verifies real training progress, not final success. The existing attention backend reports a nondeterministic backward kernel; the frozen trainer/precision policy remains unchanged, and same-seed bitwise GPU replay is not claimed.

Run fingerprint 5e5e0684fd67c01c76cd2542f0ff44c6fd359fbd2b402b3347dcb010493d7b55; config SHA ec8d70e34d0594141d8895c9cd76d27c7b342fe6599e396cd0f6ac49959a2366; parameter count3,189,413. Deployment evidence and initial progress are frozen separately in baseline_bench/protocols/main_v2_patch_size_benchmark.deployment.json; current progress lives in the canonical run. No resubmission is needed. BiLSTM3646472.23 remains healthy and running independently; V2patch25 and ResNet remain completed.

The existing completion-email policy/heartbeat now waits for BOTH the original three-model report and this added patch5-versus-patch25 report, with all actual attempts/steps exit0 and report hashes/alignment checked and synchronized. One combined email will use both report manifest hashes in its idempotency key; none has been sent. Earlier three-model-only completion gates are superseded for notification, not for experiment provenance. Both reports remain separate and original results are preserved.

One initial read-only monitor used unsupported squeue step format%T, which emitted a formatting warning but exited0; actual state was verified with sacct. Later monitors use valid step fields and sacct. This was a monitoring-format issue, not a training failure.
<!-- END_PATCH_SIZE_BENCHMARK_STARTED_20261207 -->


<!-- ECG_BASELINE_AND_PATCH_FINAL_20261207 -->
### Both comparisons completed — 2026-12-07T05:13:18.840598-06:00

All4 seed44 runs completed their tests and actual steps3646472.23/3648681.19/3649318.4/3648681.22 are COMPLETED0:0 with current attempts exit0. Both report manifests are completed/complete with missing_runs=[]; 9 original model×cohort groups and6 patch-size groups, source/config/checkpoint/prediction/report hashes and record/label/group/primary alignment passed independent audits. Statistics ended05:06:22CST (three models) and05:04:47CST (patch sizes). Earlier pending progress notes remain historical.

每模型仅一个固定训练seed44，不比较seed、不作ensemble。最佳V2参数+seed从本次44个fresh已审计HPO结果中按单run最高fold9 validation Macro-F1选择（同分按task_key字典序）；原HPO三seed均值selection保留历史。赢家trial_640073218b9217635774，validation Macro-F1=0.4954673944381526。测试未用于改选此参数、seed或checkpoint。

共同训练：AdamW/lr0.0003/weight_decay0.001，Normal/CD/STTC/HYP weighted-CE=[1,2,5,2]，batch64/BF16/8threads；无scheduler、augmentation、gradient clipping。V2为256维、2层、4heads、FFN2048、dropout0.3。两个baseline保留原结构及head dropout0.25/0.5，只复制全部共同training/data字段。停止规则为epoch train loss严格低于此前全局最低值才清零bad_epochs，连续12epoch不降低或100epoch停止，无min_delta/delta_loss；checkpoint按最高fold9 validation Macro-F1，同分留更早epoch。Validation不重置早停。

数据：12导联500Hz前2500时间点，PTB官方fold1–8训练、fold9验证、fold10测试，train-only逐导联z-score。PTB测试1798records/1604patients，Chapman8795records/patients，Georgia primary8486records（完整8544排58）。沿用BenchMD官方CSV标签与已记录四类适配，未重建映射；读取/窗口/归一化/筛选是经记录验证的适配，不能称原样BenchMD loader/config。

95%CI：1000次paired percentile bootstrap，PTB/Chapman按patient，Georgia因无patient ID按record；模型和差值共享draws。base RNG42仅是统计随机数seed，不是训练seed比较。四类OvR Macro-AUROC使用连续概率；F1/Recall使用固定argmax。CI仅反映固定checkpoint的测试抽样不确定性，不含训练随机性；未作多重比较校正。区间含0不代表等效。共同超参数在V2上搜索，未对baseline独立调参；这些测试集此前已检查，不是新的盲测集。

Macro-F1点估计最高者：PTB为ResNet、Chapman为BiLSTM、Georgia为V2。V2对任一baseline在各集的F1差值CI均含0，不能断言其F1更高或更低。ResNet相对V2的AUROC三个集合均更高，名义配对CI均不含0。V2在Georgia的Macro-Recall高于两baseline；对ResNet差值+1.66个百分点[+0.53,+2.73]。Chapman的BiLSTM F1高于ResNet，配对CI不含0。

patch大小25点/50ms改5点/10ms，使每2500点序列从100变500个独立256维token。attention仍固定W2、fusion仍k7（均以token计），其名义原始时间跨度同时由100→20ms、350→70ms缩小。首层参数量也变更；相同seed不保证形状变化后共享层初始化相同。本次为看过原测试结果后的探索性比较，不是保持物理感受野的纯patch因果对照，不以此测试更新原best指针。

patch5未提高本次宏指标：AUROC三个集合均低于patch25，差值95%CI均低于0；F1和Macro-Recall在Chapman与Georgia差值CI低于0，PTB区间含0。不能说所有类别下降：patch5的HYP Recall三集分别增加14.79、11.70、11.73个百分点，95%CI分别[9.28,20.30]、[8.95,14.95]、[9.36,14.11]。完整类别取舍、Precision、Accuracy、AUPRC/AP均保留，没有只挑有利指标。

All4 trained100epochs. Selectedepochs V2=11/BiLSTM=40/ResNet=28/patch5=18, by earliest highest validationF1. Actual baselines are frozen PyTorch ports with official-source finite CPU equivalence validation, not relabelled direct fastai training. Selected checkpoints/metadata/source/logs/predictions are synchronized locally (last.pt excluded). Full numbers, sources, validation and executable reproduction commands: [Three-model report](comparisons/matched_main_v2_trainloss_best/SUMMARY.md); [Patch-size report](comparisons/main_v2_patch_size_benchmark/SUMMARY.md).

Report fingerprints: original=7746d046c6bfbff20edf7414eaa4aefe24aa80c7d66141daa1fa85e96bf154d7; patch=aae873da63c81bd28fa47ca885116009fa517cde9ced63cfd19a39dc91af64c5. Frozen statistics sourceSHA453c68edad214fb30b2915b739973eec4db23ab83129fe03af60129a049e0bd2 unchanged. Logs: baseline_bench/logs/main_v2_trainloss_best_followup_2026-12-07.log and main_v2_patch_size_benchmark_2026-12-07.log. Combined completion email awaits final remote synchronization; no intermediate email sent.
<!-- END_ECG_BASELINE_AND_PATCH_FINAL_20261207 -->


<!-- ECG_COMBINED_EMAIL_ACCEPTED_20261207 -->
### Final reports synchronized; single completion email accepted

Both reports were verified on TACC at2026-12-07 05:14:44 America/Chicago (all report/input/output/summary/audit hashes and four completed Slurm steps). The one combined completion mail was accepted by /usr/bin/mail at2026-12-07T05:17:39.258807-06:00 with exit0; inbox delivery is not confirmed. Body and receipt: baseline_bench/comparisons/matched_main_v2_trainloss_best/notifications/completion_email.txt and completion_email_delivery.json. Idempotency SHA256 1a3703acaa8b6cc83d83dba8a2dde66c3610c927430ec990c1062b302b9af38f. Never resend this succeeded key.

A first SSH dispatch failed Python parsing before any remote code or mail execution. Read-only inspection proved no remote notification directory/body/receipt existed. That evidence and original failure were preserved, then an ASCII-JSON transport correction made the sole actual mail submission. This was not a second email. All model training/inference and statistical outputs remain unchanged. The automation is being paused after final record synchronization; retain this chat and all parent allocations.
<!-- END_ECG_COMBINED_EMAIL_ACCEPTED_20261207 -->


<!-- ECG_MONITOR_PAUSED_AFTER_DELIVERY_20261207 -->
Final delivery 2026-12-07T05:19:27.639085-06:00: automation v2 verified PAUSED after both complete reports and the one accepted email submission were synchronized. Chat is retained, not archived; parent allocations not cancelled. Completion receipt: baseline_bench/comparisons/matched_main_v2_trainloss_best/completion_delivery.json. No further automatic training/inference/statistics/email is needed.
<!-- END_ECG_MONITOR_PAUSED_AFTER_DELIVERY_20261207 -->


<!-- MATCHED_BEST_HYPERPARA_VALF1_20261207 -->
## Current best hyperparameters: strict validation-F1 baseline comparison

Authorized 2026-12-07: fit fresh BiLSTM and ResNet using the user-designated `model/configs/best_hyperpara.yaml` (seed44, validation Macro-F1 0.4954673944381526), then compare their selected checkpoints with that V2 on PTB-XL fold10, Chapman-Shaoxing and Georgia. Reuse the designated V2 run's verified completed prediction caches; no V2 retraining or repeated inference is needed. This is a new comparison, distinct from the completed historical train-loss-stopped benchmark.

Shared conditions: AdamW, lr0.0003, weight_decay0.001, batch64, BF16, 8CPU threads, weights Normal/CD/STTC/HYP=[1,2,5,2], no scheduler/augmentation, seed44, identical data and all common training fields. Strict global fold9 validation Macro-F1 starts at -1; a strictly higher value saves the complete best checkpoint and resets the counter. Equal/lower values increment it; stop at 12 consecutive non-improvements or 100epochs, then restore the recorded best. No delta. Record online weighted train_loss and comparable epoch-end unweighted train_eval_loss/validation_loss/PTB test_loss at every epoch. Test observations never affect stopping, parameters, seed or checkpoint selection.

New baseline runs execute pinned official `fastai_lstm_bidir` / `resnet1d_wang` model definitions through the existing `ptbxl_official.py` adapter and its four fastai compatibility helpers. They retain the previously validated original architectures and head dropout0.25/0.5; V2's Transformer dropout/FFN are not copied into baseline architectures. This is not the full original fastai training pipeline. Existing finite CPU equivalence tests remain valid; actual A100/BF16 batch64 preflight and run completion must be verified. Recursive upstream source hashes are explicitly bound into the new configurations and retained in a separate protocol source snapshot; trainer automatic snapshots alone cover only flat imports.

Data: unchanged BenchMD-derived label mappings and documented four-class adaptations, 12leads/500Hz/first2500samples, train-only per-lead normalization, official PTB folds1–8 train/fold9 validation/fold10 test. Primary test cohorts are1798/8795/8486 records; Georgia excludes58 nonprimary records from8544. Prior test inspection means these are not new blind holdouts. Shared hyperparameters were selected for V2, not independently optimized for the baselines.

The single entry is `baseline_bench/run_matched_best_hyperpara.sh`; protocol and run references use `baseline_bench/protocols/matched_best_hyperpara_valf1`; outputs use `baseline_bench/comparisons/matched_best_hyperpara_valf1`. Each baseline fits once from scratch and automatically evaluates the three cohorts. Commands, source identities, allocation/step/attempt, Chicago times, progress, failures and exits are saved to `baseline_bench/logs/matched_best_hyperpara_valf1_2026-12-07.log` and per-run logs. Exclusive submission receipts prohibit blind resubmission.

Statistics reuse `benchmark.py` unchanged: all29 existing global/per-class metrics with1000 paired cluster-bootstrap draws and95%percentile intervals, continuous probabilities for AUROC/AP, argmax for confusion/F1. PTB and Chapman resample patients; Georgia resamples records because patient IDs are unavailable. The same draws are shared across models and paired differences; bootstrap RNG42 is not a training-seed comparison. Supplementary confusion plots show both raw counts and normalization by true class, with normalized-cell intervals and other applicable scalar metrics in separate audited files. Counts/support are descriptive; confidence intervals condition on these fixed fitted checkpoints and exclude training variability. No ensemble or seed averaging; intervals are not multiplicity-adjusted.

No new completion email is requested. Existing completed runs, old reports, current best exports and the frozen43-training archive remain intact. Actual submission and completion evidence will be appended after verification.
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_20261207 -->


<!-- MATCHED_BEST_HYPERPARA_VALF1_STARTED_20261207 -->
### Verified actual training startup — 2026-12-07 13:15 America/Chicago

Both fresh official baseline tasks actually started and passed their A100/BF16/batch64 preflight. BiLSTM: Slurm3648681.29/v330-004, attempt_20261207T191317Z_2615390, run `model/runs/bilstm/matched_best_hyperpara_valf1_seed44`, fingerprint c551f76120ae4383606647326dc7a48138ac1b397398bc2a537bfca53b3dba1f, configSHA b4d657e7ca8af2fe899e90ded3c5b5e56254b7732d1cb68b9563ca86445c142d. ResNet: Slurm3649318.7/v330-008, attempt_20261207T191415Z_2654866, run `model/runs/resnet/matched_best_hyperpara_valf1_seed44`, fingerprint a54746657a95e144321c07919983f6715c0c8355bd8100a0a5ea02d050d330f4, configSHA 56f74fa1359acd14f2c03231c3176861e4edfa0a442a53652a4a78ca24901d0d. At startup verification they were RUNNING0:0, with completed epochs1 and11 respectively; this is not final training success. Per-epoch diagnostics are present, strict validation-F1 early stopping is active, and split hashes match the selected V2. Existing CUDA adaptive-max-pooling nondeterminism warnings are preserved; same-seed bitwise GPU replay is not claimed.

Compute logs: `model/logs/compute_3648681_29_20261207T191208Z_2615373.log` and `model/logs/compute_3649318_7_20261207T191209Z_2654849.log`. Reproducibility/deployment record: `protocols/matched_best_hyperpara_valf1.deployment.json` (SHA85e1c0a9d6d1a439c276e743d9ed114edc91c926b54ccfba47265ffdd62de0b6). The four exclusive submission/outcome records are synchronized locally. Do not rerun prepare or submit either baseline again.

Already executed once on TACC after prepare/verification:
```bash
bash baseline_bench/run_matched_best_hyperpara.sh bilstm 3648681
bash baseline_bench/run_matched_best_hyperpara.sh resnet 3649318
```

After both new fits and their automatic three-cohort evaluations complete and the selected run artifacts are synchronized, generate the new report locally from cached predictions (1CPU, no inference):
```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash baseline_bench/run_matched_best_hyperpara.sh report
```

The report has41 scalar global/per-class metrics:29 original metrics plus specificity/NPV by class, multiclass MCC, Cohen kappa, multiclass Brier score and unweighted log loss. It also reports all16 row-normalized confusion cells with95%CI and paired differences. Raw confusion counts/support are descriptive. The supplement uses the same cluster draws as the original report and verifies the36 diagonal cell/Recall confidence intervals agree. `confusion_report.py` SHA7f8131de04b32d8472c0e8e05d55335914d27db0be25d00eee8c72c3713bb7d2; validation in `protocols/matched_best_hyperpara_valf1.statistics_validation.json` used historical fixtures only and is not evidence of new task results. Nine panels per figure will show three models by three cohorts, for both raw counts and row normalization.

The existing v2 heartbeat is ACTIVE at5-minute intervals for this comparison, silent on ordinary progress. It must not re-submit or send email; completion requires both actual steps/current attempts exit0, all3-model×3-cohort metrics/manifests complete, identity/stopping/alignment/output-hash audits, finished base+supplemental reports, and local/remote delivery. Pause it after that delivery, keeping this chat. Parent allocations are retained.
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_STARTED_20261207 -->


<!-- MATCHED_BEST_HYPERPARA_VALF1_RESNET_COMPLETE_20261207 -->
### ResNet completed; BiLSTM still training — 2026-12-07 13:19 America/Chicago

New ResNet run `model/runs/resnet/matched_best_hyperpara_valf1_seed44` completed training at13:17:34CST and all three automatic test evaluations at13:19:30CST. Actual Slurm3649318.7 is COMPLETED0:0; current attempt_20261207T191415Z_2654866 is completed/exit0. Independent history replay verifies strict global validation-F1 stopping: bestepoch28 (validation Macro-F1 0.4870267794731745), stop40, exactly12 consecutive non-improvements, earliest tied best retained, full best restored, all40rows contain finite train_loss/train_eval_loss/validation_loss/test_loss.

Checkpoint SHA1f2677017929f90e1674236f8e098ad75adbaff796cc4e45d3af812f3f529107 and config/source/fingerprint/data-split identities passed byte/hash checks. Evaluation fingerprint b16ad0b20fa817463205f223b54dc42705f36a561bb53e2a6e47f1db62871962, metrics.complete=true and evalmanifest.status=completed; cohort counts1798/8795/8486. Selected best.pt, metadata, source snapshot, history, final node log and all prediction caches have been synchronized locally; last.pt was excluded. No repeated training or inference is needed for this ResNet. Completion evidence: `protocols/matched_best_hyperpara_valf1.resnet.completion.json`; independent cache metric/alignment audit is recorded separately when finished.

At13:19CST the current BiLSTM3648681.29 remains RUNNING0:0 at epoch4/bad2/best2, with history/logs updated40seconds before the check and no current failure. Its actual observed full epoch costs about76seconds including the required train-eval/test diagnostics. This ongoing training is not a stall; the complete report awaits its selected model and automatic evaluations. Current V2 predictions and new ResNet predictions are ready, but no incomplete three-model report is presented as final.
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_RESNET_COMPLETE_20261207 -->


<!-- MATCHED_BEST_HYPERPARA_VALF1_RESNET_METRIC_AUDIT_20261207 -->
At2026-12-07 13:23 America/Chicago, the separate independent audit of the new ResNet cached predictions passed. Evidence: `protocols/matched_best_hyperpara_valf1.resnet.metric_audit.json`, SHA75bebd6fb635e3903f1aa271dc95f8a92b29b5ee18532caaecab47aaeb94b9e0. Actual configuration/checkpoint bytes, source/vendor snapshots, run/evaluation fingerprints and40-epoch strict validation-F1 stopping were verified. Independent integer confusion counts and tie-aware average-rank Macro-AUROC agree with recorded/benchmark point estimates within1e-12. Exact record_id/y/groups/primary alignment with designated V2 passed after lexical ID sorting; primary cohorts1798/8795/8486, groups1604/8795/8486, Georgia8544 minus58. The point-estimate audit performs no model inference or bootstrap; final confidence intervals await the complete three-model report. Reuse this completed audit and cache; no repeated ResNet inference/download is required.

At13:23:53CST BiLSTM3648681.29 was healthy RUNNING0:0 at epoch8/bad0/best8, with logs/history updated24.5seconds earlier and no current failure. Monitoring continues for its completion.
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_RESNET_METRIC_AUDIT_20261207 -->


<!-- MATCHED_BEST_HYPERPARA_VALF1_FINAL_20261207 -->
### Current best-hyperparameter comparison completed

Completed statistics and plots 2026-12-07 14:25:47 America/Chicago; independent final audit passed. All nine model/cohort evaluations are complete. V2 best11/stop23 (validation F1=0.4954673944381526); official BiLSTM best40/stop52 (0.4911180638690305); official ResNet best28/stop40 (0.4870267794731745). Both new actual Slurm steps3648681.29 and3649318.7/current attempts completed with exit0. Early stopping uses strictly increasing global fold9 validation Macro-F1, patience12, no delta, max100, restoration of actual best; loss/test observations never select or stop. All four per-epoch loss fields are preserved.

Single training seed44; common AdamW/lr0.0003/weight_decay0.001/batch64/BF16/8threads and Normal/CD/STTC/HYP weights[1,2,5,2], unchanged PTBfolds1–8train/fold9validation/fold10test and external cohorts1798/8795/8486. V2 patch25/dropout0.3/FFN2048 retained. The new official fastai_lstm_bidir/resnet1d_wang definitions execute through ptbxl_official.py with four compatibility helpers, pinnedcommit cdbf4e66d7e57d9b6a2657b6024716212b8d0afa; original baseline head dropout0.25/0.5 retained. This is not the full original fastai pipeline or unmodified data loader. Full upstream source hashes are bound to the new configurations; finite CPU equivalence and A100/BF16 preflight passed, with no bitwise CUDA replay claim.

Macro-F1 point leaders are ResNet onPTB, BiLSTM onChapman, V2 onGeorgia. All six V2-minus-baseline F1 paired95%CI include0, so no demonstrated F1 superiority/inferiority or equivalence. Chapman BiLSTM-minus-ResNet +0.018591 [0.007170,0.029004]; ResNet-minus-V2 AUROC is positive with95%CI excluding0 onall3cohorts. Intervals are nominal, not multiplicity-adjusted. These previously inspected tests are not new blindholdouts; common hyperparameters were optimized forV2, not each baseline.

1000 shared paired cluster-bootstrap draws, baseRNG42 (cohort10042/10043/10044), PTB/Chapman patients and Georgia records. CI quantifies test-sampling uncertainty conditional on fixed checkpoints, excludes training randomness; no seed averaging/SD/ensemble. All41 scalar metrics and16row-normalized confusion rates have95%CI; rawcounts/support are descriptive. Exact identity/alignment and source/config/checkpoint bytes passed, nineCMs agree with independent calculations, and36diagonal recall point/CI checks match. All1026original CIrows have1000validdraws. Both9-panel count andnormalized plots were visually reviewed. Report and supplemental source programs/manifests are unchanged; merged41metric tables and this narrative are separately hashed delivery artifacts.

Reproduce/verify the complete cached report locally (1CPU,no training/inference):
```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash baseline_bench/run_matched_best_hyperpara.sh report
```

Mainfingerprint01274d81814c51983358515703e047cf9aaf2a4b2194c679883374e128ba7406; supplement1146e447ef4b22bb150db7d0ca1837331faaa3b5909b461e8f47dd884f114d0f. No new email is requested/sent. Retain all selected checkpoints, original source snapshots, prediction caches, and previous completed reports. Remote synchronization/final automation pause is recorded separately in completion_delivery.json.

[Final summary](comparisons/matched_best_hyperpara_valf1/SUMMARY.md) · [All41metrics/95%CI](comparisons/matched_best_hyperpara_valf1/all_41_metrics.csv) · [Independent final audit](protocols/matched_best_hyperpara_valf1.report_audit.json) · [Full tasklog](logs/matched_best_hyperpara_valf1_2026-12-07.log)
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_FINAL_20261207 -->


<!-- METRICS_BY_MODEL_LAYOUT_20261207 -->
### Model-row presentation of all 41 metrics

Formatted 2026-12-07 15:41 America/Chicago from the completed, delivery-hash-verified `all_41_metrics.csv`; no model computation or bootstrap rerun. Rows are V2 / BiLSTM / ResNet, columns are metrics, and every cell lists PTB-XL fold10 (P), Chapman-Shaoxing (C), and Georgia primary (G), each as estimate [95% CI], rounded to four decimals. Six tables retain all 13 overall metrics plus seven metrics for each of the four classes (369 values with intervals). Single training seed44; existing fixed-model test-sampling CI definitions remain unchanged.

[Readable HTML](comparisons/matched_best_hyperpara_valf1/metrics_by_model.html) · [Markdown tables](comparisons/matched_best_hyperpara_valf1/METRICS_BY_MODEL.md) · [Formatting provenance](comparisons/matched_best_hyperpara_valf1/metrics_by_model.provenance.json)

Reproduce formatting only (one CPU; Python >=3.9 stdlib):
```bash
bash baseline_bench/comparisons/matched_best_hyperpara_valf1/format_metrics_by_model.sh
```

The first formatting attempt rejected supplemental rows because their parent-only `comparison_status` CSV field is blank; the completed supplemental manifest and row source were then checked explicitly. The failed attempt and corrected successful run are preserved in the existing task log; the source statistics and frozen manifests were not modified.
<!-- END_METRICS_BY_MODEL_LAYOUT_20261207 -->

## 2026-12-07: current-best V2 module ablations

**Complete:** three fresh seed44 trainings and nine test evaluations, all Slurm steps `COMPLETED|0:0`. Exp1 removes explicit positional encoding and its learned scalar; Exp2 removes the entire CNN/BN/GELU/SE fusion block; Exp3 removes both complete Transformer encoder layers, retaining the original CLS+Max head. The full current-best V2 is reused from `main_v2_valf1_earlystop_seed44`. All common training settings and three test cohorts match `model/configs/best_hyperpara.yaml`. See [module boundaries, initialization controls, job IDs and reproduction commands](../model/README.md#current-best-v2-three-controlled-module-ablations-2026-12-07).

The single entry is [run_main_v2_ablation.sh](run_main_v2_ablation.sh); frozen request/protocol/run roster are `protocols/main_v2_ablation_v1.*`. [The completed summary](comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md) reports Macro-F1 and CD/STTC/HYP Recall with 1000 paired-bootstrap 95% CI and full-minus-ablation differences. The original 29-metric outputs, including Macro-ROC-AUC, are retained. Statistics step `3646472.28` completed at 16:53:51 America/Chicago on 2026-12-07; comparison fingerprint `db099405c8db4ee5a6c25d0cb7f47e6fb15a3af48f0feee71c459873afb0c71a`.

All nine paired Macro-F1 intervals include zero. Class recall has tradeoffs: the full model has higher external CD Recall than the variants without CNN or Transformer fusion, while removing CNN fusion raises external HYP Recall and removing Transformer fusion raises Chapman STTC Recall. These are exploratory, unadjusted single-seed comparisons; CI measures test-sampling variability. [The independent completion audit](protocols/main_v2_ablation_v1.completion_audit.json) passed source/checkpoint/config identity, stopping-history replay, cohort alignment and independently recomputed point metrics. Source snapshots, run histories, predictions, checkpoints and logs are retained locally and on TACC. No current-best pointer was changed using the ablation test results.

[The independent statistics audit](protocols/main_v2_ablation_v1.statistics_audit.json) separately reproduced all 48 primary estimate/CI rows and 36 full-minus-ablation rows (252 numeric checks, maximum absolute discrepancy 1.11e-16), and verified the 84 corresponding Markdown result cells. Full inline reproduction commands, source hashes, actual environments and exits are retained in `logs/main_v2_ablation_independent_audit_2026-12-07.log` and `logs/main_v2_ablation_statistics_audit_2026-12-07.log`.


<!-- V2_PATCH_SENSITIVITY_20261207 -->
### CNN / attention patch sensitivity: simplified requested test

On 2026-12-07 at17:45 America/Chicago, a single analysis-only step3649318.11 on v330-008 was started through `run_patch_sensitivity.sh`. This narrower test supersedes the preceding broad mechanistic proposal for the present request. It uses the frozen current-best V2 epoch11 checkpoint (SHA6b814eab…1d21d7), unchanged model sources, eval mode and FP32. No training, model selection or perturbation experiments are performed.

For every primary test record, take the same true-class pre-softmax logit's derivative with respect to (1) the actual CNN-fusion output and (2–3) each attention module's actual output after out_proj and before residual addition. Reduce256channels with L2 norm, then normalize over100patch positions. Compare the per-record positional distributions with average-rank Spearman (primary) and cosine (secondary); keep CLS separately, raw gradients' norms, zero/constant-map validity and class strata. Same-model forward and batch-versus-record gradients are checked before processing all1798/8795/8486primary records. These are internal-feature local sensitivities, not raw attention weights or proof of module redundancy.

One program: [patch_sensitivity.py](patch_sensitivity.py); one reproducible entry: [run_patch_sensitivity.sh](run_patch_sensitivity.sh). Existing idle allocation launch: `bash baseline_bench/run_patch_sensitivity.sh launch ALLOCATION NODE` (one A100,8CPUs,30minutes). Reports, record-level maps and input/output/source hashes go to `comparisons/main_v2_ablation_v1/sensitivity/`; transport, review, failures and progress are retained in [the task log](logs/main_v2_patch_sensitivity_2026-12-07.log) and compute/launcher logs. Conditional1000cluster-bootstrap CIs describe the mean per-record similarity; PTB/Chapman use patients and Georgia uses records. No equivalence threshold was chosen after observing results.
<!-- END_V2_PATCH_SENSITIVITY_20261207 -->


<!-- V2_PATCH_SENSITIVITY_COMPLETE_20261207 -->
### Sensitivity test completed and independently checked

Results completed 2026-12-07 at17:49:44 America/Chicago; delivery verification followed. [Sensitivity report](comparisons/main_v2_ablation_v1/sensitivity/SUMMARY.md) contains the six dataset/layer comparisons and all24class-specific rows, with record-level CSV/NPZ and PNG/PDF figures. On1798PTB,8795Chapman and8486Georgia primary records, mean per-record Spearman correlation for CNN versus attention1/attention2 is respectively0.7294/0.6579,0.7155/0.6402,0.7112/0.6365. All19079records have valid maps; independent average-rank/cosine recalculation, raw norm normalization and exact frozen-cohort alignment passed.95% intervals come from1000cluster-bootstrap resamples; model is fixed, intervals are unadjusted and exploratory. These results support overlapping positional sensitivity, not identical features or proof that attention is redundant. The CNN here is V2's own CNN-fusion block, not the ResNet baseline.

The original GPU step3649318.11 successfully committed all three gradient files, then its CSV loop repeatedly decompressed arrays. That step was explicitly stopped after gradient extraction (`CANCELLED`,0:9) to fix table generation; original code, logs, receipt and retry reason are preserved. Only cached-map summarization was rerun: step3649318.12 used1CPU/GPU invisible and finished `COMPLETED`,0:0, in9seconds. No gradient computation, model fitting or checkpoint selection was repeated. A local dependency probe found SciPy unavailable, so the existing TACC mosaic environment was reused for the CPU summary. The raw gradient code SHA is10ad31e…27619 (under source_snapshot); corrected summary code SHAf0f08b51…fc0e1. The frozen checkpoint remains6b814eab…1d21d7 before/after.

Reproduce the CPU report from retained maps on an idle allocation: `bash baseline_bench/run_patch_sensitivity.sh launch-summary ALLOCATION NODE`. [Final manifest](comparisons/main_v2_ablation_v1/sensitivity/manifest.json), [independent audit](comparisons/main_v2_ablation_v1/sensitivity/independent_audit.json), [summary manifest](comparisons/main_v2_ablation_v1/sensitivity/summary_manifest.json), and [execution log](logs/main_v2_patch_sensitivity_2026-12-07.log) bind the sources, original checkpoint, cache identities, real phases, environments and output hashes. Original frozen ablation/benchmark outputs and the earlier portable package were not changed.
<!-- END_V2_PATCH_SENSITIVITY_COMPLETE_20261207 -->

<!-- MATCHED_LEARNING_CURVES_PAPER_20261208 -->
## Main V2 and baseline learning curves for a paper — 2026-12-08

[600-dpi PNG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper.png), [vector PDF](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper.pdf), [editable SVG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper.svg), [English caption](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_caption.md), [exact values/provenance](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper.json), and [independent figure QA](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_qa.json).

This figure uses the current seed-44 comparison registered in `protocols/matched_best_hyperpara_valf1_runs.json`: `model/runs/main_v2/main_v2_valf1_earlystop_seed44`, `model/runs/resnet/matched_best_hyperpara_valf1_seed44`, and `model/runs/bilstm/matched_best_hyperpara_valf1_seed44`. The common training/data settings are verified against the registered comparison protocol; configurations and frozen source files are verified against each run manifest. Training uses PTB-XL folds 1–8 (14,204 records) and validation uses fold 9 (1,787).

The left panel contains six loss curves: `train_eval_loss` (blue) and `validation_loss` (orange) for all three models. Both fields are unweighted cross-entropy in evaluation mode using each epoch-end model; the online class-weighted `train_loss` is not plotted. The right panel contains exactly three `validation_macro_f1` curves (orange). No training F1 or test curve is included. Model encodings are consistent across panels: circles/solid lines for V2, squares/dashed lines for ResNet, and triangles/dash-dot lines for BiLSTM. Hollow markers appear every other epoch plus each best/stop epoch; lines connect every recorded observation without smoothing.

All 345 observations across 115 recorded model epochs are retained. Each curve ends at its own observed stop; no padding, interpolation between unrecorded epochs, or truncation to a common length occurs. Filled markers on the F1 panel indicate the selected checkpoint, and vertical dashed lines mark actual stopping. Selection and early stopping monitor strictly improving global validation macro-F1, patience 12, no delta threshold:

| Model | Best epoch | Stop epoch | Best validation macro-F1 |
|---|---:|---:|---:|
| Main V2 | 11 | 23 | 0.4954673944381526 |
| ResNet | 28 | 40 | 0.4870267794731745 |
| BiLSTM | 40 | 52 | 0.4911180638690305 |

The two-panel conference layout is 7.2 × 3.8 inches with embedded serif text; PNG is 4320 × 2280 at 600 dpi, rendered from the vector PDF. The single plotting entry is reused from the preceding main-model figures. One local CPU, Python 3.9+, ReportLab, Poppler, and a serif TrueType font are required; no training, inference, or scheduler job is submitted:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh --paper --compare-baselines
```

Change executable paths and optionally provide `--font /path/to/serif.ttf` on another machine. Metadata records all plotted arrays, panel geometry, marker epochs, source hashes, original training job IDs, output hashes and environment. The render execution log is named in that metadata (`hypersearch_bench/logs/best_ptbxl_loss_20261209T004133Z_*.log`). Task provenance and synchronization logs use `baseline_bench/logs/learning_curves_paper_20261208*`. Independent numerical/SVG coordinate, PDF embedding, image dimension, and visual checks are recorded in the QA file. Existing training records and previous figures remain unchanged.
<!-- END_MATCHED_LEARNING_CURVES_PAPER_20261208 -->

<!-- MATCHED_LEARNING_CURVES_STACKED_20261208 -->
### Wider, vertically stacked learning curves

The requested revised layout is [600-dpi PNG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked.png), [vector PDF](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked.pdf), and [editable SVG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked.svg), with [caption](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked_caption.md), [metadata](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked.json), and [focused layout QA](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_stacked_qa.json).

Loss is above validation macro-F1. Both epoch axes have the same limits and alignment, with the plot width increased from 201 to 461.4 points (2.30 times wider). The figure remains 7.2 inches wide for a two-column paper and is now 6.4 inches high; its PNG is 4320 × 3840 pixels at 600 dpi. All 345 values, run lengths, marker shapes, split colors, line styles, and best/early-stop annotations match the preceding side-by-side version. The previous figure is retained. This is a layout-only change; data definitions, folds, selection criterion, seed and models are unchanged.

Reproduce using the same one-CPU entry and dependencies documented above:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh --paper --compare-baselines --stacked
```

The metadata names the render execution log (`hypersearch_bench/logs/best_ptbxl_loss_20261209T004826Z_*.log`). Task provenance and synchronization use `baseline_bench/logs/learning_curves_stacked_20261208*`. Focused QA compares all plotted values and encodings to the preceding audited figure, checks panel alignment/width and output dimensions, and reviews the actual PDF-rendered PNG. Each machine's existing README content is preserved when adding this section.
<!-- END_MATCHED_LEARNING_CURVES_STACKED_20261208 -->

<!-- MATCHED_LEARNING_CURVES_SMOOTHED_20261208 -->
### Readability version with explicitly labeled smoothing

[600-dpi PNG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed.png), [vector PDF](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed.pdf), [editable SVG](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed.svg), [paper caption](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed_caption.md), [raw and smoothed values/provenance](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed.json), and [independent display audit](comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper_smoothed_qa.json).

To reduce overlap, the upper row separates V2, ResNet and BiLSTM loss into three panels with identical axis limits. Blue remains training and orange remains validation. The lower, full-width panel contains validation **macro-F1** (the recorded metric, not micro-F1), distinguished by V2 blue circles, ResNet orange squares and BiLSTM green triangles. Loss still uses the same epoch-end evaluation-mode unweighted cross-entropy fields as above; folds, models, seed, raw observations and actual run lengths are unchanged.

Faint thin lines retain all 345 raw observations. Bold lines show 345 derived values: a centered three-epoch arithmetic moving average, computed independently for each curve and model. For an interior epoch t, the displayed mean is `(value[t-1] + value[t] + value[t+1]) / 3`; at the first and last epoch, average the two available neighboring observations. There is no padding or extrapolation. These are retrospective visual summaries, not new training results or changes to the recorded metrics. Smoothed curves may have different apparent peaks; **selection remains based on the original unsmoothed validation macro-F1**. The three filled `Raw best` markers stay at raw epoch/value pairs (V2 11/0.4954673944381526, ResNet 28/0.4870267794731745, BiLSTM 40/0.4911180638690305). Actual early stops remain 23/40/52 and patience remains 12. Hollow markers sample the smoothed curves every four epochs plus the actual stopping epoch.

The figure is 7.2 × 6.4 inches, PNG 4320 × 3840 at 600 dpi; the PDF uses vector lines and embedded TrueType text. Previous unsmoothed figures are retained for exact inspection. Use the existing one-CPU plotting entry (Python 3.9+, ReportLab, Poppler and a serif TrueType font; no model computation):

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh --paper --compare-baselines --smooth
```

The render log is `hypersearch_bench/logs/best_ptbxl_loss_20261209T005354Z_*.log`; task provenance and delivery logs use `baseline_bench/logs/learning_curves_smoothed_20261208*`. The focused audit checks raw-value identity, all moving averages and boundary rules, SVG coordinates, raw selection markers, common loss scales, correct macro-F1 labels, PDF/PNG geometry and visual clarity. Local and remote README additions preserve each machine's earlier content.

Local verification: all 24 independent checks passed, including all 345 raw values, all 345 moving means, and rendered PDF/PNG layout. Existing raw figures are unchanged. The initial upload was blocked pending explicit authorization; the user subsequently requested synchronization to TACC. The delivery result and verified SHA-256 hashes are recorded in `logs/learning_curves_smoothed_20261208_sync_receipt.json`. See `logs/learning_curves_smoothed_20261208_sync.log` and `logs/learning_curves_smoothed_20261208_provenance.json`.

<!-- END_MATCHED_LEARNING_CURVES_SMOOTHED_20261208 -->
