# ECG models, training and historical runs

## Best-model metrics: concise reporting (2026-12-08)

The current best V2 (seed44, epoch11, registered by `configs/best_hyperpara.selection.json`) is now reported with only **Macro-F1, balanced accuracy, per-class precision, per-class recall, per-class AUROC, and expected calibration error (ECE)**. [Single English table](../baseline_bench/comparisons/matched_best_hyperpara_valf1/BEST_MODEL_METRICS.md) · [HTML](../baseline_bench/comparisons/matched_best_hyperpara_valf1/best_model_metrics.html) · [Full-precision selected values and 95% CI](../baseline_bench/comparisons/matched_best_hyperpara_valf1/best_model_metrics.csv).

The single table has six metric columns and five rows (Overall, Normal, CD, STTC, HYP). Each applicable cell stacks P/C/G results with 95% CI; em dashes indicate metrics not applicable to that row. Values and 1,000-resample confidence intervals are reused from the authenticated frozen comparison. AUROC is one-versus-rest; ECE uses top-label confidence and 15 equal-width bins. These are PTB-XL fold10, Chapman/Shaoxing, and primary Georgia; no training, inference, or bootstrap is rerun. The original full metrics remain the historical archive. Reproduce this focused view with `bash baseline_bench/comparisons/matched_best_hyperpara_valf1/format_metrics_by_model.sh`; `--metric-profile full` explicitly rebuilds the older complete comparison view. Source identity, exact selected keys, output checksums, and validation are recorded in `best_model_metrics.provenance.json`; execution records remain in `baseline_bench/logs/`. The Bash entry completed with exit 0; all 45 selected rows and all displayed estimates/intervals match the frozen source. Independent verification is recorded in `baseline_bench/logs/best_model_required_metrics_validation_20261208.json`.


The publication-style single table is available as [600 dpi PNG](reports/best_model_metrics_table.png) and [vector SVG](reports/best_model_metrics_table.svg), with a separate [English title and caption](reports/best_model_metrics_table.txt). It uses Times New Roman, horizontal rules, and no vertical grid. All 45 estimates and 90 confidence-interval endpoints are unchanged; text-bound checks and visual review passed. The rendering audit is `reports/best_model_metrics_table.json` and execution output is saved in `logs/model_comparison_table_*.log`.

Reproduce the image with the existing one-CPU/no-GPU renderer (Python + Pillow):

```bash
bash model/render_model_comparison_table.sh --layout best-metrics \
  --input baseline_bench/comparisons/matched_best_hyperpara_valf1/best_model_metrics.csv \
  --output model/reports/best_model_metrics_table.png --dpi 600
```


<!-- BEGIN_MAIN_V2_ABLATION_V1 -->
## Current best V2: three controlled module ablations (2026-12-07)

The user authorized three fresh seed44 trainings and evaluation on PTB-XL fold10,
Chapman–Shaoxing and Georgia. The reference is the user-designated
`model/configs/best_hyperpara.yaml`, sourced from
`model/runs/main_v2/main_v2_valf1_earlystop_seed44/` (validation Macro-F1
0.4954673944381526; best epoch11, stop23). Reuse that complete model's frozen
checkpoint and prediction caches; do not retrain or reselect the reference.

| Experiment | Removed component | Components retained |
| --- | --- | --- |
| Exp1, no positional encoding | Explicit sinusoidal position vectors and their learned scalar | Independent patch encoder, CNN/SE, Transformer, CLS+Max head |
| Exp2, no CNN fusion | The entire `cnn_fusion` block: kernel7 Conv1d, BatchNorm, GELU and SE | Independent patch encoder, positional encoding, Transformer, CLS+Max head |
| Exp3, no Transformer fusion | Both complete Transformer encoder layers, including attention, FFNs and their normalization/dropout | Independent patch encoder, positional encoding, CNN/SE, CLS parameter and original CLS+Max head |

Exp3 keeps the original 512-dimensional classifier interface. Its CLS vector is
a trainable, sample-independent constant; all ECG-dependent readout comes from
max pooling of the CNN/SE output. It is a whole-Transformer ablation, not an
attention-only or W1/W2 comparison. Exp1 removes explicit positional encoding;
CNN boundaries and fixed W2 grouping still encode positional structure. Exp2
tests the complete CNN/SE block, not just the kernel7 convolution.

Every variant starts from scratch. Construct the complete model in the original
initialization order, then remove the requested module, preserving exactly the
initial tensors and construction RNG state of all retained modules at seed44.
This does not imply identical subsequent stochastic trajectories after layers
or dropout are removed. Training uses the same folds1–8/9, batch64, AdamW
lr0.0003/weight_decay0.001, weights[1,2,5,2] in Normal/CD/STTC/HYP order,
dropout0.3, FFN2048 where retained, BF16, eight CPU threads and zero loader
workers. A strictly higher global fold9 Macro-F1 saves best and resets patience;
stop after12 consecutive non-improvements or100epochs, then restore best.
Per-epoch test-loss diagnostics are retained from the reference for observation
only; they never determine stopping or checkpoint selection.

The existing `model/train.py` and `model/train.slurm` remain the training and
evaluation entry points. A single new architecture adapter and the reproducible
`baseline_bench/run_main_v2_ablation.sh` select the three variants. Configurations
live in `model/configs/ablations/`, training outputs in each variant's
`model/runs/<model_id>/main_v2_ablation_v1_seed44/`, and comparison outputs in
`baseline_bench/comparisons/main_v2_ablation_v1/`. Protocols, frozen source hashes,
validation and submission receipts map every result to its actual log and job.

The primary report compares Macro-F1 and CD/STTC/HYP Recall, with 95% percentile
intervals from 1000 paired bootstrap draws and full-minus-ablation differences.
PTB-XL and Chapman use patient clusters; Georgia uses records because patient
mapping is unavailable. Other existing metrics are also retained. These are
test-sampling intervals conditional on one fitted seed44 model, not uncertainty
across training seeds. The same existing Georgia primary cohort excludes58
all-zero-indicator records from8544, retaining8486.

Structural verification passed all7tests with zero skips on CPU-only Slurm
step3646472.26; the log and source-bound record are
`model/reports/validation/main_v2_ablation_validation.json`. Frozen request SHA256:
`401d3ce58f095ca732ece89d6358679eb4489221644ee37df6389fcf32e7c716`.
**Completed:** all three fresh trainings and all nine test evaluations exited 0
on 2026-12-07. Slurm confirms `COMPLETED|0:0` for every step. The same selected
checkpoint from each variant was used for all three test cohorts.

| Experiment | Slurm step / node | Best / stopping epoch | Fold9 Macro-F1 | Training and evaluation ended (America/Chicago) |
| --- | --- | ---: | ---: | --- |
| Exp1, no positional encoding | 3646472.27 / v330-001 | 16 / 28 | 0.4916584582 | 16:51:37 |
| Exp2, no CNN fusion | 3648681.30 / v330-004 | 11 / 23 | 0.4924345890 | 16:52:50 |
| Exp3, no Transformer fusion | 3649318.8 / v330-008 | 6 / 18 | 0.4593918674 | 16:51:45 |

The one-CPU statistics step `3646472.28` completed at 16:53:51 with exit 0.
[The complete primary report](../baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md)
contains all 48 primary estimates with 95% CI and all 36 full-minus-ablation
contrasts. The original 29-metric outputs, including Macro-ROC-AUC, remain in
the same comparison's `reports/` directory.

| Model | PTB-XL fold10 Macro-F1 | Chapman Macro-F1 | Georgia Macro-F1 |
| --- | ---: | ---: | ---: |
| Full current-best V2 | 0.453204 | 0.412207 | 0.462912 |
| Exp1, no positional encoding | 0.451916 | 0.421331 | 0.458920 |
| Exp2, no CNN fusion | 0.457108 | 0.416274 | 0.470978 |
| Exp3, no Transformer fusion | 0.468107 | 0.403067 | 0.463688 |

All nine paired Macro-F1 difference intervals include zero. These experiments
therefore do not establish an overall Macro-F1 advantage for the full model,
or equivalence of the variants. Class-specific recall shows tradeoffs: removing
the Transformer lowers CD Recall from 0.288210 to 0.156332 on Chapman and from
0.576077 to 0.429200 on Georgia; the full-minus-ablation differences are
0.131878 [0.109586, 0.154112] and 0.146878 [0.121426, 0.172224]. Conversely,
removing it raises Chapman STTC Recall from 0.644875 to 0.719935. Removing CNN
fusion lowers external CD Recall but raises HYP Recall on both external cohorts.
Removing PE lowers Georgia CD and STTC Recall. These are exploratory,
unadjusted comparisons conditional on seed44, not evidence across training seeds.
No current-best pointer was changed based on these test results.

[The independent completion audit](../baseline_bench/protocols/main_v2_ablation_v1.completion_audit.json)
passed: 144 input hashes, reference and variant source snapshots, checkpoint
metadata, strict patience12 replay, aligned records/labels/groups/primary masks
across all four models, and independently recomputed point estimates. Audit
commands, environment and exit status are saved in
`baseline_bench/logs/main_v2_ablation_independent_audit_2026-12-07.log`.
[A separate independent statistics audit](../baseline_bench/protocols/main_v2_ablation_v1.statistics_audit.json)
also passed: a separately implemented cluster-confusion bootstrap reproduced
all 48 primary estimate/CI rows and 36 full-minus-ablation rows, with maximum
absolute numeric discrepancy 1.11e-16. It also verified all 84 displayed result
cells in the primary summary; no training or inference was repeated. Its
reproducible source, input hashes, environment and exit 0 are recorded in
`baseline_bench/logs/main_v2_ablation_statistics_audit_2026-12-07.log`.
Execution evidence is in `model/logs/main_v2_ablation_2026-12-07.log`, each run's
`logs/attempt_*/`, and the remote execution log (mirrored locally as
`baseline_bench/logs/main_v2_ablation_remote_execution_2026-12-07.log`).
Checkpoints, prediction caches, manifests, histories and complete logs are
available in both the local project and the recorded TACC project.

Reproducible entry (the three launches below already exist; inspect their
submission receipts and run manifests before attempting recovery):

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
bash baseline_bench/run_main_v2_ablation.sh verify
# Already submitted; do not submit these a second time:
# bash baseline_bench/run_main_v2_ablation.sh train 1 3646472
# bash baseline_bench/run_main_v2_ablation.sh train 2 3648681
# bash baseline_bench/run_main_v2_ablation.sh train 3 3649318
# Report already completed; verified replay uses frozen caches, on 1 CPU:
# srun --jobid=AVAILABLE_JOB --nodes=1 --ntasks=1 --cpus-per-task=1 --exact \
#   --time=00:30:00 --account=MCB25081 --partition=gpu-a100-small \
#   bash baseline_bench/run_main_v2_ablation.sh report
```

The report interpreter is explicit: `PYTHON_BIN` when provided, otherwise the
same `ECG_PYTHON` locked environment. The frozen complete-model training sources
and the three new configuration/source snapshots remain independently auditable.
<!-- END_MAIN_V2_ABLATION_V1 -->

> **Current V2 best (2026-12-07, user designated):** [best_hyperpara.yaml](configs/best_hyperpara.yaml), [hyper_best_checkpoint.pt](hyper_best_checkpoint.pt), [source record](configs/best_hyperpara.selection.json). Seed44; fold9 validation Macro-F1 **0.4954673944381526**; best11/stop23 under strict validation-F1 early stopping. Older protocols and completed comparisons below are historical; their email/launch instructions are not active.

The selected main model is **D256 / W2 / 100 patch tokens / 4 heads / 2 encoder layers / CLS+Max**. W2 is one attention scale: 50 fixed non-overlapping groups of two patch tokens. W1, W5, W10 and global are separate historical models, not parallel branches of this model. The implemented parallel 5/10/20-scale model is a separate **500-token D128** family with mean or CLS readout. A future D256 parallel multi-scale design is listed as `not_implemented` and has no invented scores.

The main selected configuration is `weights_5a508720514921fd`. All three fold9-selected checkpoints are retained: seeds42/43/44, best epochs19/9/3. No test-based seed selection or ensemble is substituted for these three runs.

## Main model V2: independent D256 patches and two fusion stages

**Active V2 protocol:** strictly higher global fold9 validation Macro-F1 saves best and resets patience; equal/lower scores increment it. Stop after12consecutive non-improvements or100epochs, then restore the recorded best checkpoint; no delta. All losses are recorded for observation. See [best hyperparameters](configs/best_hyperpara.yaml) and the current-best registration at the end of this README. Earlier train-loss-stopping protocols remain historical.

The requested **main model V2** is implemented in [main_model_v2.py](architectures/main_model_v2.py), with [main_v2.yaml](configs/main_v2.yaml). Its flow is independent Conv1 patch encoding → PE → CNN fusion → SE → Transformer fusion → CLS+Max → four-class head. Conv1 maps each disjoint25-point,12-lead patch directly to256dimensions; per-patch LayerNorm/GELU preserves training/evaluation independence. Conv2 uses256→256 channels and a7-token kernel. Embedding, PE and Transformer input therefore share width256. PE is added once beforeConv2; CLS is prepended afterSE.

Status: **implemented, verified, trained and evaluated on three test sets**. V2seed42 completed24epochs and stopped by patience12 at2026-12-07T06:05:58Z on allocation3648681,step5,nodev330-004. Fold9validation selected epoch12 (Macro-F1 0.4599796065); that validation metric is for model selection. The same frozen epoch12checkpoint was subsequently evaluated on all three test sets, with no retraining, parameter changes or test-based checkpoint selection. Training and evaluation exited0. Only the full V2 is included; ablation choices and runs are deferred at the user's request. The historical selected D256/W2 source, checkpoints and benchmark results remain unchanged. Registry `current_main_v2_model_id=main_v2` identifies the new version, while `current_main_model_id=d256_w2` retains the frozen selected experiment. See [selection](runs/main_v2/main_v2_user_v1_seed42/selection.json), [best checkpoint](runs/main_v2/main_v2_user_v1_seed42/checkpoints/best.pt), [implementation and verification details](reports/patch25_independent_early_pe_plan.md) and [execution log](logs/main_v2_implementation_2026-12-06.log).

Final test performance for the frozen seed42/epoch12checkpoint (metrics on a0–1scale):

| Test set | Primary records | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL test |1798|0.570078|0.498134|0.452606|
| Chapman–Shaoxing |8795|0.557135|0.438295|0.403462|
| Georgia |8486|0.490101|0.484494|0.456582|

Evidence: [exact metrics](runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/metrics.json) and [evaluation manifest](runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/manifest.json). Independent recomputation from the prediction caches matched all reported metrics exactly; prediction/checkpoint/selection hashes and the run fingerprint also matched. Georgia's cache contains8544records; the existing primary-cohort rule excludes58records whose seven class indicators are all zero. No label rule was changed. `selection.json` retains `test_access=false` because checkpoint selection used fold9only; the subsequent test evaluation is recorded separately.

Use the existing `tests/validate.slurm` for CPU synthetic checks (oneCPU, noGPU) and `model/train.slurm check --config model/configs/main_v2.yaml --seed 42 --device cuda` on allocatedGPU resources for the configured batch64BF16 preflight. All real training uses the existing common trainer, fresh initialization and a new run ID. V2 uses the user-defined main_v2_user_v1 training protocol below; data splits remain unchanged. The CNN stage includes globalSE gating, so its full output is not strictly limited to the7neighboring raw patches. Initial implementation verification passed:19tests (9V2 contracts plus10existing regressions), and an A100 batch64/BF16 forward/backward/AdamW update before the training-parameter revision. That initial GPU check used different learning-rate and loss-weight settings; the later current-configuration check is recorded below. V2 has3,250,853parameters. Initial evidence: [CPU log](reports/validation/synthetic_20261207T055209Z_3648681_2_2602925.log) and [initial GPU preflight](reports/preflight/main_v2_20261207T055334Z_2602972/main_v2_check.json).


Initial V2 training parameters (historical seed42 reference): **seed42,AdamW,lr0.001,batch64,max100epochs,patience12,min_delta0.0001**. Early stopping monitors fold9Macro-F1. Loss weights in Normal/CD/STTC/HYP order are **[1,9249/1383,9249/1630,9249/1942]** = [1,6.68763557483731,5.674233128834356,4.762615859938208], from14204training records only. No fold-count multiplier or cap is applied. Unspecified settings retain weight_decay0.01,betas0.9/0.999,eps1e-8,BF16 and the existing data protocol. The user changed the requested batch size from128to64; the earlier batch128GPU preflight never executed because its launcher refused to overlap an active baseline job. That blocked attempt remains in the logs. The authorized training entry passed the exact current-configuration batch64/BF16 GPU check before opening training data: [current preflight](reports/preflight/main_v2_20261207T060427Z_2603211/main_v2_check.json),0.85seconds,417758720bytes peak GPU memory. Runtime progress is recorded in [the compute log](logs/compute_3648681_5_20261207T060404Z_2603194.log).

At2026-12-07T06:03:42Z, following the user's instruction, only BiLSTM steps3646472.12(seed43,last completed epoch3) and3648681.4(seed44,last completed epoch6) were cancelled. Scheduler records show `CANCELLED by 906882`,exit0:9,with launcher exit137; these are user-requested interruptions. Their allocations, checkpoints and logs were retained. The V2 launch used1GPU/8CPUs with a12-hour step limit and the existing mosaic environment. Its exact launch was:

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
env ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG \
  ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
  ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small \
  bash model/train.slurm --on-allocation 3648681 train \
  --config model/configs/main_v2.yaml --seed 42 --device cuda \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --run-prefix main_v2_user_v1
```

This records the completed run's command; the resulting run is frozen, and deliberate retraining requires a new run ID. Input is the frozen normalized PTB-XL data; output is `model/runs/main_v2/main_v2_user_v1_seed42/`, with wrapper logs in `model/logs/` and the automatic check in `model/reports/preflight/`. Submitted config SHA256 is `02105a110ed492dff8dae18d8a0c7ad7ca62db262bda42a2cf9bada21db0c721`. The fresh training run omitted `--resume` and `--evaluate-after`, so at training completion it had used folds1–8/9 only. Training took approximately89seconds; the wrapper completed at06:05:59UTC with exit0.

The separately authorized three-test evaluation used the same1GPU/8CPU wrapper and environment, launched at06:08:52UTC on step3648681.6:

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
env ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG \
  ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
  ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small \
  bash model/train.slurm --on-allocation 3648681 evaluate \
  --config model/configs/main_v2.yaml --seed 42 --device cuda \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --label-dir /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/benchmd_labels \
  --run-prefix main_v2_user_v1 --evaluation-id frozen_test
```

Evaluation completed at06:09:24UTC, with wrapper exit0 at06:09:25UTC. Its outputs are `model/runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/`, including exact metrics, cohort records and cached predictions. The [evaluation compute log](logs/compute_3648681_6_20261207T060852Z_2603349.log) records the completed attempt. This command loads the existing validation-selected checkpoint; it does not train or revise selection/configuration.

## Entry points and layout

- `train.py` is the common single-model `train`, `evaluate` and `check` entry; `train.slurm` supplies the reproducible Bash/Slurm launch.
- `registry.yaml` maps each design to its architecture factory, configuration and historical run IDs. `reports/model_inventory.csv` is the compact inventory.
- `configs/main_d256_w2.yaml` and `configs/baselines/{bilstm,resnet}.yaml` use the approved `matched_main_v1` training protocol.
- `configs/alternatives/` records the historical design protocols. These configurations preserve differences such as unweighted loss, FP32/gradient clipping for the 500-token model, and Gaussian augmentation for V7. They are not mislabeled as the new matched baseline protocol. Unsupported declared settings must fail explicitly in the trainer.
- `runs/index.csv` is the historical training/evaluation index; each row resolves to a manifest. Newly produced runs have their own manifests and must not replace imported historical runs.
- `reports/selected_test/` contains the original three-seed selected-model report, evaluation plan, completion audit, shared execution log and source snapshots. Its mean±SD is not a confidence interval. The expanded metrics/CI comparison belongs to `baseline_bench/`.

Use the project root as the working directory and set the verified normalized-data and label locations in the runtime configuration. For a deliberate new main-model run, an example is:

```bash
python model/train.py train \
  --config model/configs/main_d256_w2.yaml --seeds 42 43 44 \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" \
  --run-prefix main_reproduction_v1 --evaluate-after
```

This creates new runs; it is not the command to obtain the already-completed selected checkpoints. GPU submissions should use `train.slurm` as documented by the root README. The earlier baseline approval authorized six **new baseline** runs; it did not request rerunning these three existing main checkpoints or every historical design. On2026-12-07 the user subsequently requested stopping the active BiLSTM seed43/44 tasks and running main V2; that completed switch is recorded above.

## Historical common training protocol (superseded)

The settings below document earlier runs. New training uses the train-loss/no-delta rule stated above; these old configs are not accepted by the current trainer. BiLSTM and ResNet retain their original architecture definitions. Both were retrained with seeds42/43/44, batch64, AdamW lr0.0003, weight_decay0.01, betas0.9/0.999, eps1e-8, no scheduler, no gradient clipping, no augmentation, ordinary shuffle, `drop_last=False`, BF16, eight CPU threads and zero data workers. Training uses weighted cross-entropy with Normal/CD/STTC/HYP weights **[1,5,2,9249/1942]**, normalized within each batch by the sum of target-class weights. Validation loss is unweighted CE.

All models use PTB-XL folds1–8 for training and fold9 for selection. The maximum is100 epochs; patience is12 and min_delta is0.0001. The checkpoint is the strictly highest ordinary four-class validation Macro-F1, retaining the earlier epoch on ties. Patience resets only when the stopping reference improves by more than min_delta. **The stopping rules and budgets are equal; different models can naturally stop at different actual epochs.**

The shared protocol was selected using the main model. It supports a common-training-condition comparison, not a claim that each architecture received an equal hyperparameter-search budget. PTB fold10 and external cohorts were inspected during earlier model development; they must not be relabeled as entirely unseen holdouts.

## Historical artifact identity

Historical files are imported to `runs/<model_id>/<run_id>/legacy/` without editing their original bytes. On this filesystem, hardlinks retain a single physical payload while the original directories remain available. Do not edit frozen files through either path. Relative aliases expose `history.csv`, `selection.json` and `checkpoints/best.pt`; these refer to the same preserved artifacts.

The newly generated `manifest.json` records the original fingerprint, original/config/checkpoint hashes, seed, available job metadata, best epoch, local availability, prediction references and log index. `config.resolved.yaml` in an imported run is an inspection projection, **not a runnable replacement of the original training configuration**. `command.original.txt` preserves the historical command, including historical machine paths; portable new commands use the new entry point and produce a new identity. A missing exit status is `null`, not an invented zero.

Canonical selected artifacts:

```text
runs/d256_w2/weights_5a508720514921fd_seed42/
  legacy/{config.json,selection.json,history.csv,best.pt,...}
  manifest.json
  checkpoints/best.pt
  evaluations/selected_test/legacy/
    test_predictions.npz
    chapman_shaoxing_predictions.npz
    georgia_predictions.npz
  logs/legacy_log_refs.json
```

The analogous directories exist for seeds43 and44. Original baseline runs are `runs/bilstm/historical_bilstm_seed42/` and `runs/resnet/historical_resnet_seed42/`; their training conditions differ from `matched_main_v1` and they remain explicitly historical.

Search logs originally cover multiple trials. Each search run points into `hypersearch_bench/campaigns/log_index.json`, which records the preserved full log, SHA256, job/step and inclusive line range. Original failed starts and diagnostics are retained. Other recovered historical logs use exact filename/hash and recorded run mentions or job matches; those mentions are not claimed to be exact training boundaries.

## Availability and validation

`provenance/artifact_manifest.json` lists every imported file and known missing checkpoint with its recorded remote location and SHA256. Many historical model/search best/last checkpoints remain on the original remote project; a missing local file is not a failed experiment. V2–V5 have recovered internal held-out caches, while V1 also has a separate external evaluation. Inspect each run's `evaluation_predictions` rather than assuming every design has all three cohorts.

Original source files and documents are preserved in `provenance/legacy_sources/`, shared experiment snapshots in `provenance/legacy_experiments/`, and recovered execution/audit logs in `provenance/legacy_logs/`. If a historical audit log later grows, both byte versions are retained under a SHA256 version directory. Frozen training files are never silently overwritten.

The metadata migration can be rerun with `bash provenance/import_history.sh` while original/recovered inputs remain available. It verifies unchanged bytes and writes a timestamped success/failure log in `model/reports/import_logs/`; `reports/migration_validation.json` records the most recent successful import. The import performs no training, inference or metric recalculation. The canonical artifacts themselves are usable after migration without rerunning this administrative importer.

Model/optimizer equivalence checks, GPU preflights, new training completion and metric reconstruction have their own outputs. A successful metadata migration alone does not establish those stronger levels of reproduction. Consult the root README and corresponding benchmark report for their actual validation status.


2026-12-07 02:23 America/Chicago: user-authorized third A100 worker now runs on v330-008, step3649318.0, alongside unchanged3646472.19/3648681.14 for the corrected V2 train-loss HPO. See hypersearch_bench/campaigns/main_v2_loss_earlystop_search/README.md, runtime_extensions/worker2_v1/deployment.json and the existing restart log for the exact entry, source hashes and32 passing compatibility tests. Only pending-task execution capacity changed; model/training/search rules remain frozen. Monitor and completion-email gates include all three workers. No new test-set evaluation.


2026-12-07 02:46 America/Chicago: corrected Main V2 train-loss HPO now has two worker slots per A100 node (six total): 0/3 on3646472,1/4 on3648681,2/5 on3649318. Existing workers/trials remain intact; source-pinned helpers345_v1 preserve frozen protocol and task identities. All39scheduler regressions passed. See hypersearch_bench/campaigns/main_v2_loss_earlystop_search/README.md and runtime_extensions/workers345_v1/deployment.json for exact steps/commands/provenance. Completion monitoring/email now require all six workers to succeed; phase waiting is normal. No new test evaluation.


## Single-seed downstream comparison authorized — 2026-12-07

User's latest instruction treats seed as a hyperparameter. After this fresh search and all six workers finish, select one actual configuration+weights+seed by highest fold9 validation Macro-F1 across all fresh results; do not use a seed-average for the downstream choice. Preserve the frozen HPO three-seed-mean records and old best history. Write the new single-run pointer under `model/configs/main_v2_trainloss_best.selection.json`; keep original BiLSTM/ResNet architectures and train each once with the same selected common training settings and seed. Stop on strict train-loss no-decrease12/max100/no delta; choose checkpoints on validation Macro-F1. Then compare all three models on the three existing test cohorts using Macro-F1 and Macro-AUROC with paired95% test-bootstrap CIs, no seed SD/ensemble. See `baseline_bench/README.md` and `baseline_bench/protocols/matched_main_v2_trainloss_best.request.json` for the gated entry, output paths and full protocol. The v2 heartbeat continues through the comparison; the one completion email is deferred until the final comparison is complete. This is authorization/queued work, not a claim of completed results.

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
### 官方基线源码验证 — 2026-12-07 04:20 America/Chicago

保留既有双向LSTM（上游 fastai_lstm_bidir）和 resnet1d_wang。新增 [ptbxl_official.py](architectures/ptbxl_official.py) 直接加载固定上游的未改写模型定义，原文件/许可证及来源SHA在 [source_manifest.json](architectures/vendor/source_manifest.json)。1CPU合成验证6项实际通过，step3648681.20 COMPLETED0:0；所测初始化、前向、梯度、BN与单步AdamW状态逐位相同。见 [验证结果](reports/validation/ptbxl_official_equivalence_2026-12-07.json) 和 [详细来源/复现命令/限制](../baseline_bench/README.md)。

当前实际训练/预测仍使用冻结原生PyTorch移植，不能改称官方fastai文件直接训练；本次验证没有改现有run/模型结构或重训。BenchMD官方标签、四类500Hz5秒适配及PTB官方folds沿用已记录验证。沿用双向变体继续单seed比较，不重复等待选型问题；若用户随后明确换单向则按新要求处理。04:19CST BiLSTM正常epoch52，其余两模型已完成；最终报告仍待BiLSTM。
<!-- END_PTBXL_OFFICIAL_SOURCE_VERIFIED_20261207_0420_CST -->

<!-- V2_RESNET_INTERIM_CI_20261207_0423 -->
### V2/ResNet 三测试集先行结果（seed44）

2026-12-07 04:23CST完成1000次paired bootstrap的Macro-F1和Macro-AUROC 95%CI，两个已完成模型的六组结果见[简明报告](../baseline_bench/comparisons/matched_main_v2_trainloss_best/interim_v2_resnet/SUMMARY.md)。沿用冻结训练/测试预测；LSTM继续现有任务，完整三模型比较仍待其完成。三个集合F1差值CI均跨0；ResNet三个集合AUROC更高。完整复现和身份核验见baseline_bench/README.md对应记录。
<!-- END_V2_RESNET_INTERIM_CI_20261207_0423 -->


<!-- PATCH_SIZE_BENCHMARK_20261207 -->
### Patch-size comparison: Patch5 versus frozen Patch25 — 2026-12-07

The user authorized one new `main_v2_patch5` fit:25→5nonoverlapping time points per patch, hence100→500tokens, with the same selected seed44/common training and data. Config: [main_v2_patch5.yaml](configs/main_v2_patch5.yaml); separate architecture: [main_model_v2_patch_size.py](architectures/main_model_v2_patch_size.py). Existing source files and the ongoing V2/BiLSTM/ResNet comparison remain unchanged. The old patch25 fit/predictions are reused. New canonical output is `model/runs/main_v2_patch5/main_v2_trainloss_best_patch5_seed44/`.

Stopping remains strict train-loss decrease/patience12/max100/no delta; checkpoint selection remains highest fold9 Macro-F1/earlier ties. W2 attention and kernel7 CNN fusion stay fixed in token units, so physical temporal spans shrink; same seed does not imply identical shared initial weights after the first-convolution shape changes. This is an exploratory comparison requested after prior test examination, not a new search or a matched-duration experiment.

Six CPU FP32 structural tests passed with no skips, step3648681.21 COMPLETED0:0; [validation record](reports/validation/main_v2_patch_size_2026-12-07.json). Actual A100 BF16 preflight and training/evaluation completion were still pending verification at method registration; no new model performance is claimed. Full methods, resource limits, frozen request SHA, paths, and the `run_main_v2_patch_size_benchmark.sh train ALLOCATION` / `report` reproduction commands are in [the patch-size methods section](../baseline_bench/README.md#patch5-versus-frozen-patch25--registered-2026-12-07-0449-americachicago). The pending report directory is `baseline_bench/comparisons/main_v2_patch_size_benchmark/`, using1000paired bootstrap95%CIs for three tests and no seed SD. Do not duplicate the launch currently being handled.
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

All4 trained100epochs. Selectedepochs V2=11/BiLSTM=40/ResNet=28/patch5=18, by earliest highest validationF1. Actual baselines are frozen PyTorch ports with official-source finite CPU equivalence validation, not relabelled direct fastai training. Selected checkpoints/metadata/source/logs/predictions are synchronized locally (last.pt excluded). Full numbers, sources, validation and executable reproduction commands: [Three-model report](../baseline_bench/comparisons/matched_main_v2_trainloss_best/SUMMARY.md); [Patch-size report](../baseline_bench/comparisons/main_v2_patch_size_benchmark/SUMMARY.md).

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


<!-- MAIN_V2_VALIDATION_EARLYSTOP_20261207 -->
### New V2 validation-loss stopping run — registered 2026-12-07

The user's latest explicit request replaces the earlier, unsubmitted V0 retraining request. This is a fresh **original V2 patch25, seed44** fit. Its architecture, data and numeric training hyperparameters are copied from `model/configs/main_v2_trainloss_best.yaml`: AdamW lr0.0003/WD0.001, BF16/batch64/8threads, dropout0.3/FFN2048, weighted CE [1,2,5,2]. No HPO, warm start, architecture change or new seed search. Old completed experiments, selections, reports, checkpoints and source snapshots retain their identities.

**User-defined stopping:** initialize best_validation_loss=100.0 and continuous non-improvement count=0. At each epoch end, compute ordinary unweighted CE on official PTB-XL fold9. If current loss is strictly below best_validation_loss, replace the best and reset the count to0; otherwise (including equality), increment the count. Stop when the count reaches12 or at100epochs. No min_delta/delta_loss. Checkpoint selection remains highest fold9 validation Macro-F1, earlier epoch on ties; minimum-loss epoch and selected-F1 epoch can differ. Train loss and test loss do not control stopping or checkpoint selection.

Per epoch, history records the online weighted train_loss plus epoch-end **unweighted train_eval_loss, validation_loss and test_loss** using the same model in eval mode. Test here means PTB-XL fold10 (1798records), not a mixture of three cohorts. Extra diagnostic passes run without gradients, preserve RNG state and model modes, and do not update parameters/BN. Their losses are observational and never passed to the stop/selection function. Test access during training is explicitly disclosed; this run is not an untouched blind test. Final chosen-checkpoint evaluation still covers PTBfold10, Chapman and primary Georgia using the existing evaluation pipeline.

The optional trainer feature retains the prior train-loss policy for existing configurations, while adding the separately declared validation-loss policy. New code has new source hashes; use each historical run's immutable source_snapshot for exact old-source reproduction. The old V2 best pointer is not changed by this run. The previous combined completion email remains succeeded and will not be resent.

Config `model/configs/main_v2_validation_earlystop.yaml`; registered request/hashes `.request.json`; unique receipt `.submission.json` and outcome `.submission.outcome.json`; output `model/runs/main_v2/main_v2_validation_earlystop_seed44/`. One entry, with environment/resources and duplicate-submission checks:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
bash model/run_main_v2_validation_earlystop.sh train 3648681
```

Do not rerun an existing receipt; reconcile actual run/Slurm/tmux first. All commands, source versions, deployment/test/attempt IDs, failures and exits are retained in `model/logs/main_v2_validation_earlystop_2026-12-07.log` and run/compute logs. Synthetic CPU checks and actual A100 preflight/completion will be recorded below; this registration is not a claim of completed training.

After completion and local synchronization excluding last.pt, reproduce the loss plot and independent stop/checkpoint history replay without model inference:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash model/run_main_v2_validation_earlystop.sh plot
```

Figure output: `model/reports/main_v2_validation_earlystop.{png,svg,json}`. Solid curves use identical unweighted epoch-end evaluation semantics; the separate dashed online weighted objective is labelled explicitly. No invented or smoothed losses.
<!-- END_MAIN_V2_VALIDATION_EARLYSTOP_20261207 -->


<!-- MAIN_V2_VALIDATION_EARLYSTOP_LAUNCH_20261207 -->
Validation: 21 actual synthetic CPU tests passed, 0 skipped; step3648681.23 COMPLETED0:0, log/review in model/reports/validation/main_v2_validation_earlystop_2026-12-07.json. This covers both stopping policies, exact equality/tiny-decrease counters, independent F1 checkpoint selection, loss diagnostics preserving RNG/BN/gradients/next updates, and source factories. Finite CPU tests do not assert bitwise A100 BF16 determinism.

Formal submission at2026-12-07 10:54:02 America/Chicago: actual compute **3648681.24/v330-004**, A10040GB/8CPUs/BF16/BS64; model/logs/compute_3648681_24_20261207T165402Z_2612909.log. Launcher exited0 and compute step verified RUNNING; training/selected-checkpoint evaluation completion is still pending. New trainer SHA101bc6df961f1cf404337019965005a367f61374d2f4aa97e52516d9143f3d48, unchanged train.slurm SHA472045625fe454bbda9c4819a7bcc139f58ae1c0b66c76895b431a5c75db9f90. The original trainer SHA4145a392e2ecd813929b9856448009eabb9bd113eae8b44a594fa78d1fc9fa3c remains verified in old run snapshots.

A first launch attempt at10:53:42 failed its source-completeness gate because the local plotting helper had not yet been copied to TACC. Read-only checks proved no submission receipt/outcome/run existed. Copying that already-pinned file enabled the sole actual submission at10:54:02. No model training was duplicated; original failure and retry evidence remain in the task log. Do not submit again.
<!-- END_MAIN_V2_VALIDATION_EARLYSTOP_LAUNCH_20261207 -->


<!-- MAIN_V2_VALIDATION_EARLYSTOP_COMPLETE_20261207 -->
### Validation-loss stopping retrain completed — 2026-12-07T11:01:41.023761-06:00

Fresh V2 patch25/seed44 training and all three selected-checkpoint evaluations completed successfully. Actual Slurm step **3648681.24/v330-004 COMPLETED 0:0**, attempt `attempt_20261207T165518Z_2612926` completed/exit0. Training ran 10:55:18–10:56:39 America/Chicago; final evaluation ended 10:58:22. The run manifest and evaluation manifest are completed. The last progress.json retains the trainer's historical status string `training`; its epoch16/bad_epochs12 is final, and completion is established by the manifest, attempt and Slurm exit.

Independent replay starts best_validation_loss=100/count0 and yields counts `[0,0,1,0,1,2,3,4,5,6,7,8,9,10,11,12]`. Lowest fold9 validation loss is **0.9099017262925766 at epoch4**. Epochs5–16 all fail to beat this global minimum, so epoch16 is the first patience12 stopping point. No delta threshold, train-loss reset, test-driven stopping, or extra epoch occurred. Highest validation Macro-F1 remains **0.4954673944381526 at epoch11**, selected independently using the unchanged F1 criterion. Its validation loss is0.9577554755192198; minimum-loss epoch4 and F1-selected epoch11 are distinct.

Every epoch contains real online weighted training loss and real epoch-end unweighted train_eval, validation and PTBfold10 test losses. The latter three use eval mode with the same end-of-epoch weights. At epoch11: train_eval=0.7673256609413664, validation=0.9577554755192198, test=0.9546170006604561. At stopping epoch16: train_eval=0.7184863358912283, validation=1.072897870512601, test=1.0475235070216908. Test observation never selects a checkpoint or resets patience. This stopping change reduces training duration; it does not by itself establish improved held-out performance. Test access during training is explicitly recorded, so this is not a new blinded evaluation.

[Loss figure PNG](reports/main_v2_validation_earlystop.png), [vector SVG](reports/main_v2_validation_earlystop.svg), [figure provenance](reports/main_v2_validation_earlystop.json), [independent audit](reports/main_v2_validation_earlystop.audit.json), and [actual per-epoch CSV](runs/main_v2/main_v2_validation_earlystop_seed44/history.csv). Figure visually reviewed: axes/legend/epoch markers complete, no clipping, unsmoothed values. Solid lines are unweighted eval-mode losses; dashed line is the online weighted training objective. Reproduction uses the single existing entry's `plot` command documented above; no additional model inference.

Final metrics from the new run's own caches (not historical caches): PTBfold10 n1798 Macro-F1=0.4532037303552705 / Accuracy=0.5878754171301446; Chapman n8795 Macro-F1=0.41220697976027865 / Accuracy=0.5821489482660602; Georgia primary n8486 Macro-F1=0.462912241350902 / Accuracy=0.5086024039594627 (full8544, exclude58). Independent confusion-matrix F1/Accuracy/BalancedAccuracy, exact record/y/group/primary alignment, all cache identities and byte hashes passed. PTB cache logit loss equals the recorded epoch11 test loss exactly. Full-cohort Georgia cache loss is not labelled as the primary8486 loss. No new bootstrap or comparison report was requested for this retrain.

Source/config/selection/request/snapshot/checkpoint hashes and run/evaluation fingerprints passed. Run fingerprint62686e829e643ae6446afe2497f153e019316020860491611fd4ece800fa0fa8; checkpointSHA3b00c2b97f37ae93d887dfa373e4ee3c5165a4a619aea6591ab4a0d3efb7ff17; historySHAc34572691212b93ceb46d655a7f29881a1ebcefe54b9c02d5fa5def4933d2619; auditSHAb9026c481c14404c305aec0eb98e00f6f9914ff677ed402e45d971a5dcd52278. Selected best.pt, source/config/history/logs and all cached predictions are synchronized locally, excluding last.pt. Original best pointers, previous reports and succeeded email receipt remain unchanged; no new email or automation restart.

The first standalone audit assumed a bad_epochs CSV column, which this trainer does not store; the resulting KeyError and correction are retained. The corrected audit independently reconstructs all counters from validation losses and checks the final progress and figure replay. No training, prediction, or history was changed. Task command/error/retry/progress log: `model/logs/main_v2_validation_earlystop_2026-12-07.log`; original remote launch log is additionally preserved as `main_v2_validation_earlystop_remote_launch_2026-12-07.log`.
<!-- END_MAIN_V2_VALIDATION_EARLYSTOP_COMPLETE_20261207 -->


<!-- MAIN_V2_VALF1_EARLYSTOP_PLAN_20261207 -->
### Proposed V2 validation-Macro-F1 stopping plan — 2026-12-07T11:05:37.573047-06:00

Status: **plan only, not implemented or submitted**. The user's new request unifies early stopping and best-checkpoint selection on official PTB-XL fold9 validation Macro-F1. This supersedes the validation-loss stopping rule for the proposed new run; the previous completed run remains a historical result. That run stopped at epoch16, while its minimum validation loss occurred at epoch4 and its highest validation F1 at epoch11.

Proposed algorithm: initialize best_val_macro_f1=-1.0 (valid F1 lies in[0,1]), best_epoch=0 and continuous_epochs=0. At each epoch end, compute the full four-class fold9 Macro-F1 using fixed argmax and existing zero-division behavior. Compare the full-precision value with the **global** best, not the previous epoch and not a rounded displayed value. If current F1 > best F1, update best F1 and best_epoch, set continuous_epochs=0, and save the complete model state including buffers as best.pt. Otherwise (less than or equal), increment continuous_epochs. No min_delta. Stop at exactly12 consecutive non-improving epochs. A small rise from the preceding epoch that remains below the historical best does not reset patience.

At patience-triggered stopping, require stop_epoch-best_epoch=12. Restore the recorded best checkpoint and use it for final evaluation/export. Example: a strict new best at epoch11 followed by no new best in epochs12–23 means stop at23 and restore11. The existing maximum100epochs is retained: if the hard limit is reached before patience12, restore the recorded best_epoch; do not mechanically use100-12. Invalid/non-finite metrics are errors, not ordinary patience increments. Tied F1 preserves the earlier checkpoint.

Scope: fresh original V2 patch25/seed44, from scratch. Preserve architecture, preprocessing, splits, AdamW lr0.0003/WD0.001, dropout0.3/FFN2048, class weights[1,2,5,2], BS64/BF16/8threads and all other existing numeric parameters. Keep true per-epoch online weighted train loss plus epoch-end unweighted train_eval/validation/PTBfold10 test losses for observation. Neither train/test loss nor validation loss changes patience or checkpoint selection. The epoch-wise test access remains disclosed and is not used for tuning this run.

Implementation plan: extend the existing model/train.py explicit monitor policy with validation_macro_f1/max; drive both patience reset and checkpoint update from the same strict-improvement decision. Reuse model/train.slurm, existing loss-diagnostic code, plotting helper and tests/test_training.py. Provide one reproducible Bash entry/config for the new run under existing model directories, with separate identity and submission receipt; do not overwrite old checkpoints, configs, frozen snapshots or best pointers. A proposed output name is model/runs/main_v2/main_v2_valf1_earlystop_seed44; check for any existing receipt/run before implementing or submitting.

Verification plan: synthetic tests for initial F1=0, ties/decreases, tiny positive improvements, recovery below the global best, a new best resetting count11 to0, exact epoch23 stop after epoch11 best, end-of-run best weights/buffers matching saved checkpoint, max100 exception, resume state consistency and full history replay. Keep existing loss-monitor regression tests. After tests pass and user requests execution, perform A100 preflight and one new training submission. Record per-epoch F1/best_epoch/global best/counter/stop_reason, source/config hashes, logs and actual Slurm/attempt exits. Verify the first legitimate stopping point and loaded checkpoint identity, evaluate the restored best on the same three test cohorts, then deliver loss/F1 curves and an audit in model/reports. No training, remote job, inference, email or automation change is authorized by this plan-only turn.
Independent read-only plan review: preserve last.pt as the true final training parameters plus matching optimizer/RNG state; restoring best for export/evaluation must not overwrite that recovery state. Existing validation-loss plotting replay is policy-specific and must be adapted for the new F1 policy in the new reproducible entry/output, not applied unchanged to the new run. Reuse the existing best.pt evaluation identity gate. No implementation or compute was performed.
<!-- END_MAIN_V2_VALF1_EARLYSTOP_PLAN_20261207 -->


<!-- MAIN_V2_VALF1_EARLYSTOP_AUTHORIZED_20261207 -->
### V2 validation-Macro-F1 retraining authorized — 2026-12-07T11:08:10.467374-06:00

The user authorized executing the plan above, explicitly requiring actual PTB-XL train, test and validation loss at every epoch. New run: `model/runs/main_v2/main_v2_valf1_earlystop_seed44`; config `model/configs/main_v2_valf1_earlystop.yaml`; one Bash entry `model/run_main_v2_valf1_earlystop.sh`. Original V2 patch25/seed44 and other numerical hyperparameters/data are retained. Strict improvement in global fold9 validation Macro-F1 simultaneously resets the patience counter and saves best.pt; ties count as non-improvement; patience12 or max100 stops. On patience stopping, best_epoch=stop_epoch−12. Load the recorded best checkpoint for export/final evaluation; last.pt retains the final actual optimizer/parameter/RNG state. Loss observations never affect stopping or selection.

Per epoch: online weighted train_loss plus unweighted train_eval_loss, validation_loss, test_loss from complete respective PTB-XL trainfold1–8/fold9/fold10 evaluation-mode passes. The evaluation-mode train loss makes its definition comparable with validation and test loss. Diagnostic passes preserve training RNG, modes and BN state and compute no gradients. Test access each epoch is disclosed; no test-driven tuning. New training and final three-cohort evaluation will be tracked via actual Slurm step, attempt, progress/history and manifests, not launcher exit alone. Previous complete runs and selected pointers remain unchanged. No new email or automation restart.

Resources checked before deployment: parent allocation3648681 RUNNING onv330-004, no active numeric compute step, no ecg_matched tmux launcher and no new run/submission receipt. Requested resources8CPUs/A100/BF16/BS64. Regression tests use1CPU with GPUs hidden, synthetic inputs only. This is authorization and preparation, not yet training completion. Commands/hash/version/failures/progress are appended to `model/logs/main_v2_valf1_earlystop_2026-12-07.log`.
<!-- END_MAIN_V2_VALF1_EARLYSTOP_AUTHORIZED_20261207 -->


<!-- MAIN_V2_VALF1_EARLYSTOP_LAUNCH_20261207 -->
### Validation and actual training start — 2026-12-07T11:12:17.734328-06:00

26 actual synthetic tests passed, 0 skipped, step3648681.25 COMPLETED0:0, 1CPU/GPUhidden. Test log `model/reports/validation/synthetic_20261207T171023Z_3648681_25_2613182.log`; validation record `model/reports/validation/main_v2_valf1_earlystop_2026-12-07.json`. Includes all three explicit monitor policies, exact F1 boundary/reset, complete best weights/buffers restoration, diagnostic state isolation and resume consistency. Source/entry/config independently reviewed; architecture/data/numeric training values match the original selected V2.

One formal launcher ran at11:11:45 America/Chicago and exited0. Actual **3648681.26/v330-004 RUNNING0:0** verified, A10040GB/8CPUs/BF16/BS64. Compute log `model/logs/compute_3648681_26_20261207T171145Z_2613213.log`. At first check the Python environment was still initializing; that is not a failure or authorization to resubmit. Completion will use actual run/attempt, selected-checkpoint evaluations and step exit. TrainerSHA454db6a9afd2334e4307effda9c58c91094d920ea07ba7310a6eb23790807e03; configSHA4b9702113083db05da3ae0e3c46d6822063dd59c571863209479418373e4049c; Bash entrySHA968e2afc0bd315cd625d05db389837b7e0c803d3ac8970f3966a25a9945a986c. Request pins15 source/config/reference/validation files. Dedicated submission/outcome receipts must prevent duplicate launch.

Reproduce from the repository root with an available allocation, once only:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
bash model/run_main_v2_valf1_earlystop.sh train 3648681
```

After completed-run synchronization excluding last.pt, render/replay locally with1CPU and no model inference:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash model/run_main_v2_valf1_earlystop.sh plot
```

Outputs `model/reports/main_v2_valf1_earlystop.{png,svg,json}` contain loss and validation F1 panels, best/stop epochs and independently replayed counters. Source snapshots and the request preserve this run's identity when future code changes.
<!-- END_MAIN_V2_VALF1_EARLYSTOP_LAUNCH_20261207 -->


<!-- MAIN_V2_VALF1_EARLYSTOP_COMPLETE_20261207 -->
### Validation-Macro-F1 stopping retrain completed — 2026-12-07T11:18:10.941679-06:00

Fresh original V2 patch25/seed44 completed training and all three selected-checkpoint evaluations. Actual **3648681.26/v330-004 COMPLETED0:0**, current attempt `attempt_20261207T171211Z_2613230` completed/exit0. Training 11:12:11–11:14:10 America/Chicago; final evaluation ended11:14:28. Run/evaluation manifests and progress status are completed. A10040GB/8CPUs/BF16/batch64; 26 actual synthetic tests passed/0skipped before the sole formal submission.

The new shared stopping/selection criterion behaved exactly as requested: strict new global maximum fold9 validation Macro-F1 updates best.pt and resets the counter. **Best epoch11, validation Macro-F10.4954673944381526. Epochs12–23 each failed to exceed that maximum; epoch23 was the first patience12 stopping point. 23−11=12.** Final model state was restored from best.pt at epoch11, including buffers; selection/progress record the restored epoch and SHA. last.pt remains the true final training/optimizer/RNG state on TACC and was excluded from local sync. The epoch100 limit was not reached. Validation loss, train loss and test loss did not reset the F1 counter. Ties retain the earlier checkpoint; no min_delta.

Independent full-history replay obtained counters [0, 0, 1, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], verified every recorded bestF1/best_epoch/bad_epochs and all23 finite, actual loss records. Both a separate reviewer and the reproducible figure replay agree. Per-epoch PTB-XL train_eval/validation/test losses are ordinary unweighted CE on complete official trainfold1–8/fold9/fold10 splits with the same epoch-end model in eval mode; online weighted train_loss remains separately logged. Test is observed, never an early-stop/checkpoint input; this disclosed repeated test access is not a new blinded test.

| Epoch | Train eval CE | Validation CE | PTB test CE | Online weighted train CE |
|---|---:|---:|---:|---:|
| 11, restored best | 0.767325661 | 0.957755476 | 0.954617001 | 0.845515783 |
| 23, last training state | 0.578478833 | 1.293935972 | 1.299855883 | 0.590674908 |

The later falling train loss and rising validation/test losses indicate overfitting in the last training states. The deployed/evaluated checkpoint is epoch11, not epoch23. Early stopping saves unnecessary training and restores the declared validation optimum; it does not establish that held-out performance improved. The test metrics here coincide with the prior epoch11 result; they were computed from this new run's own saved predictions and identities.

Final test cohorts independently checked: PTBfold10 n1798 F1=0.4532037303552705, accuracy=0.5878754171301446; Chapman n8795 F1=0.41220697976027865, accuracy=0.5821489482660602; Georgia primary n8486 F1=0.462912241350902, accuracy=0.5086024039594627 (full8544/exclude58). Independent confusion-matrix F1/accuracy/balancedaccuracy agree within1e-12. Exact record_id/y/groups/primary alignment and all prediction identities/hashes passed. PTB final cache logit CE equals the actual epoch11 test_loss exactly. Georgia full-cohort cached loss is not relabelled as primary8486 loss.

Deliverables: [Loss + validation F1 figure](reports/main_v2_valf1_earlystop.png), [vector SVG](reports/main_v2_valf1_earlystop.svg), [figure provenance/replay](reports/main_v2_valf1_earlystop.json), [independent audit](reports/main_v2_valf1_earlystop.audit.json), [actual 23-epoch CSV](runs/main_v2/main_v2_valf1_earlystop_seed44/history.csv), [new config](configs/main_v2_valf1_earlystop.yaml). Figure visually inspected independently: clear axes/legends, best11/stop23 markers correct, no clipping or overlap; raw curves without smoothing. The three solid CE curves are comparable eval-mode losses, while the dashed online weighted objective has a separate definition. Single entry reproduction commands are documented in the launch block above.

Verified15 registered source/config/reference/test files,6 source snapshots, config/selection/checkpoint byte hashes and run/evaluation fingerprints. Runfingerprint 90243dd5e7be1edfb2ca2e797a2a774cb912535f5c8742d41d36f4092f7fbadc; evalfingerprint f743827b6c13380978319133c9fa3fa88be199ffa2248526344e6da622df76fa; checkpointSHA 6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7; historySHA 33390df2aecbb67506f3dd72abf8051e07b93edc3ad9bc6c5967f72b236adcb9; auditSHA e0d405b1db653e0b0668440e9a2d111187bcc7f720e92487d21ad3c4fee89d5d. Full selected run, predictions, source/config/history/best.pt and final logs are local; last.pt excluded. Original runs, frozen snapshots and original best pointers remain preserved.

Task log `model/logs/main_v2_valf1_earlystop_2026-12-07.log`; preserved remote launcher log `main_v2_valf1_earlystop_remote_launch_2026-12-07.log`; final compute log `compute_3648681_26_20261207T171145Z_2613213.log`. The first standalone read-only audit looked for config.yaml instead of the actual config.resolved.yaml and stopped before checks; path corrected and audit passed, with failure/retry preserved. No extra training or inference. No new email or automation restart.
<!-- END_MAIN_V2_VALF1_EARLYSTOP_COMPLETE_20261207 -->

<!-- V2_VALF1_SEARCH_LAUNCHED_20261207 -->
### Fresh validation-F1 hyperparameter search started — 2026-12-07T12:00:40.763484-06:00

New campaign `hypersearch_bench/campaigns/main_v2_valf1_earlystop_search`: plan SHA `dab0d617af4c85e3679ca24e1034d77d7a681c02196100f1209773fac691df3b`. Fresh original V2 patch25,36configurations and42/44fresh fits; strict single-run fold9 F1 ranking with task_key ties and seed as candidate. Early stopping/checkpoint use the same strict global validation-F1 improvement; patience12/max100/no delta and restore best. Every epoch records online weighted train_loss plus comparable unweighted eval-mode PTB train_eval_loss/validation_loss/test_loss. Test is observation only and never controls selection or stopping.

Prepare completed once at11:57:26CST; six launchers exited0 at11:58:18–21CST. Six actual steps verified RUNNING0:0, and all six workers subsequently registered with fresh heartbeats/no failure. This is actual launch evidence, not final search completion.

|Worker|Node|Actual step|Scheduler PID|
|---|---|---|---|
|0|v330-001|3646472.24|693951|
|1|v330-004|3648681.27|2613893|
|2|v330-008|3649318.5|2653527|
|3|v330-001|3646472.25|693950|
|4|v330-004|3648681.28|2613894|
|5|v330-008|3649318.6|2653526|

Three nodes each have two workers, each8threads/BS64/BF16. Final51 metadata/launcher tests passed0skips; independent review GO, all deployed request hashes matched. The trainer/model were unchanged for this scheduler update; historical snapshots were verified intact. `deployment.json` binds actual worker/receipt/plan identities; `validation.json` preserves final51-test evidence (earlier50-test pass is retained separately). Full frozen plan, resources, reproduction commands, monitoring and completion gates are in the new campaign README. Log: `hypersearch_bench/logs/main_v2_valf1_earlystop_search_2026-12-07.log`. No new baseline training, external-test inference or completion email is scheduled.
<!-- END_V2_VALF1_SEARCH_LAUNCHED_20261207 -->

<!-- V2_VALF1_SEARCH_COMPLETED_20261207 -->
## Completed strict validation-F1 V2 search — 2026-12-07T12:27:59.259177-06:00

Search training finished at 2026-12-07 12:24:33 America/Chicago. Final independent local delivery audit and figure generation passed at 2026-12-07T12:27:59.259177-06:00. This is the current fresh patch25 search; earlier train-loss searches and completed baseline/patch5 comparisons remain historical.

All42 fresh configuration/weight/seed fits completed, covering36distinct configurations,9fresh R1 and0imports. Every stage and final selection use the single-run maximum fold9 validation Macro-F1 (exact tie: ascending task_key); seed is a candidate parameter. No seed mean/SD or ensemble. Final winner across all42 is `trial_a484a8772fa72e26deb7`, seed42, validation Macro-F1 **0.4876561625628975**, best_epoch **3**, stop_epoch **15**. Hyperparameters: lr0.0003, weight_decay0.001, dropout0.2, FFN2048; loss weights Normal/CD/STTC/HYP **[1,5,5,9249/1942]**, last weight4.762615859938208. Original V2 patch25/W2,256dim,2layers,4heads; AdamW/BS64/BF16/8threads. Data mappings, normalization and official PTB folds1–8 train/fold9 validation/fold10 observational test unchanged.

Strict global validation-F1 best starts at−1; only a strictly higher value saves the full best checkpoint and resets bad_epochs. Equal/lower values increment it. Winner stopped at15after12consecutive non-improvements following best3, and restored checkpoint3. No min_delta/delta_loss. Independent replay checked every recorded counter/best field, all four real loss columns, selected epoch/F1 and restore hashes. Train/validation/test losses never reset patience. The three solid loss curves are comparable epoch-end eval-mode unweighted CE; dashed train_loss is the separate online weighted training objective. Fold10 is observed each epoch only and never used for hyperparameter/seed/checkpoint/stop/ranking decisions; it is not a new blinded holdout.

Six actual search steps **3646472.24/.25,3648681.27/.28,3649318.5/.6** and their current workers/attempts allcompleted/exit0. Frozen artifacts,42metadata identities,36configuration count and all-run ranking verified; selected checkpoint bytes SHA `e8f558389da915314afb791595e990dc2e29f71cfa3e4a95bd34e0c60bbfacc0`; selected run fingerprint `b116061e58eec043cd15f279a4992f240e5ec3626171c2762a7e87b3dfe96b15`. Full lightweight campaign and42run config/history/selection/manifest/source/log records synchronized; only the winner best.pt downloaded, no other search checkpoints. No additional training, model inference, external-cohort comparison or email was performed for delivery.

Canonical report/config: `hypersearch_bench/campaigns/main_v2_valf1_earlystop_search/RESULTS.md` and `best_config.yaml`. Frozen RESULTS bytes are preserved; terminal job verification and delivery evidence are in `remote_completion_verified.json` and `delivery_audit.json`. Curves and independent replay: `winner_training.png`, `.svg`, `.json` in the same campaign. Plot-only entry reuses the existing drawing/history audit approach; it is separate because historical training/plot entries are pinned by their original requests and are not changed. Bash/Python syntax plus independent read-only code review passed, then real winner plotting succeeded with no inference; rendered image visually checked.

Reproduce the metadata-only figure locally (one CPU):

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash hypersearch_bench/plot_search_winner.sh hypersearch_bench/campaigns/main_v2_valf1_earlystop_search
```

The original prepare/six-launch commands and sources are in the campaign README, request, plan and deployment records; do not rerun those commands against completed receipts. A separately authorized reproduction may use the frozen selected config with the existing `model/train.slurm` entry, seed42 and a distinct new run directory. All execution commands, hashes, environments, Chicago times and retained monitor/sync failures are in `hypersearch_bench/logs/main_v2_valf1_earlystop_search_2026-12-07.log`. Plan SHA `dab0d617af4c85e3679ca24e1034d77d7a681c02196100f1209773fac691df3b`; final selection SHA `1ebc3b1e9fb1d581cbe5315f5d6a291975a7c1c8ef3ea1df1c0d751bb7488825`.
<!-- END_V2_VALF1_SEARCH_COMPLETED_20261207 -->


<!-- MAIN_V2_HYPER_BEST_REGISTERED_20261207 -->
## User-designated V2 best hyperparameters and checkpoint - 2026-12-07T12:48:21.077361-06:00

Current best parameter file: model/configs/best_hyperpara.yaml. Current best checkpoint: model/hyper_best_checkpoint.pt. Selection/provenance: model/configs/best_hyperpara.selection.json. These are byte-identical exports from the completed strict validation-F1 run model/runs/main_v2/main_v2_valf1_earlystop_seed44.

Seed44; lr0.0003; weight_decay0.001; dropout0.3; FFN2048; Normal/CD/STTC/HYP loss weights[1,2,5,2]. Original V2 patch25/W2/256dim/2layers/4heads; AdamW/batch64/BF16/8threads. PTB folds1-8 train, fold9 validation, fold10 observed only. Validation Macro-F1=0.4954673944381526; best epoch11, stop epoch23, restoredbest11. Early stopping uses strict global validation-F1 improvement, patience12/max100/no delta; train/validation/test losses do not reset the counter.

The user explicitly designated this existing higher-validation result after reviewing the new42-run search. That campaign winner0.4876561625628975 remains its frozen within-campaign result; it does not supersede this current best registration. Original runs, sources, checkpoints and both campaign records are retained. No retraining, inference, changed predictions, email or automation restart occurred.

Config SHA256: 4b9702113083db05da3ae0e3c46d6822063dd59c571863209479418373e4049c. Checkpoint SHA256: 6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7. Original selection SHA256: 70987cca81790a8975203ebc1d52b7c07190263fb4148fb75478e1045c74c9e0. Run fingerprint: 90243dd5e7be1edfb2ca2e797a2a774cb912535f5c8742d41d36f4092f7fbadc.

Recreate the two exports by byte-copying model/configs/main_v2_valf1_earlystop.yaml to model/configs/best_hyperpara.yaml, and model/runs/main_v2/main_v2_valf1_earlystop_seed44/checkpoints/best.pt to model/hyper_best_checkpoint.pt, only after verifying these source hashes. Use the existing training/evaluation entry with the original run selection explicitly when needed; merely saving these files does not submit computation. Exact copy/registration source, command, timestamps and hashes are in model/logs/main_v2_valf1_earlystop_2026-12-07.log.
<!-- END_MAIN_V2_HYPER_BEST_REGISTERED_20261207 -->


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

[Final summary](../baseline_bench/comparisons/matched_best_hyperpara_valf1/SUMMARY.md) · [All41metrics/95%CI](../baseline_bench/comparisons/matched_best_hyperpara_valf1/all_41_metrics.csv) · [Independent final audit](../baseline_bench/protocols/matched_best_hyperpara_valf1.report_audit.json) · [Full tasklog](../baseline_bench/logs/matched_best_hyperpara_valf1_2026-12-07.log)
<!-- END_MATCHED_BEST_HYPERPARA_VALF1_FINAL_20261207 -->
