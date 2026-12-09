# Main model V2: independent D256 patch encoding and two fusion stages

Status: **IMPLEMENTED, VERIFIED, TRAINED AND EVALUATED ON THREE TEST SETS.** Updated 2026-12-07 (America/Chicago). V2seed42 completed24epochs at06:05:58UTC on allocation3648681,step5,nodev330-004 and stopped by patience12. Fold9validation selected epoch12 (Macro-F1 **0.45997960653656467**); the same frozen checkpoint subsequently completed PTB-XL test,Chapman–Shaoxing and Georgia evaluation on step3648681.6 at06:09:24UTC. All training/evaluation attempts and wrappers exited0. Validation is the model-selection set; the three test results below report final performance for this checkpoint. This document supersedes the earlier64-dimensional planning draft. The user required the first CNN to output256dimensions, matching the Transformer, and subsequently authorized stopping both active BiLSTM tasks to run the full V2. All ablation-design decisions and experiments remain deferred.

## Architecture and user requirements

| Step | Operation | Output |
| --- | --- | --- |
| Input | Existing normalized12-lead500Hz ECG,2500timepoints | `[B,12,2500]` |
| Independent patch encoding | Shared Conv1d12→256,kernel25,stride25,padding0,biasFalse; transpose; per-patch LayerNorm256 and GELU | `[B,100,256]` |
| Positional encoding | Add256-dimensional sinusoidal positions0..99, scaled by one learnable scalar | `[B,100,256]` |
| First fusion stage: CNN | Conv1d256→256,kernel7,stride1,padding3,biasFalse; BatchNorm256 and GELU | `[B,256,100]` |
| SE | Existing SE256,reduction8; transpose back | `[B,100,256]` |
| CLS | Prepend learned256-dimensional CLS token after CNN/SE | `[B,101,256]` |
| Second fusion stage: Transformer | Two serial pre-LN encoder layers,D256,4heads,FFN2048,dropout0.3,GELU; fixedW2 mask | `[B,101,256]` |
| Readout | EncodedCLS concatenated with max over100patches, excludingCLS | `[B,512]` |
| Predictor | LayerNorm512 → Linear512→128 → GELU → Dropout0.3 → Linear128→4 | `[B,4]` logits |

Class order remains **Normal, CD, STTC, HYP**. Classification uses the existing argmax decision and weighted cross-entropy training protocol. The architecture returns raw logits, as required by that loss.

For patch j (0..99), Conv1 reads exactly `X[:,:,25*j:25*(j+1)]`, covering all12leads at those25timepoints. Its output matches applying the same convolution independently to100explicit patches. There is no overlap, temporal padding, truncation, or dependence on neighboring patches at this stage. LayerNorm normalizes only the256feature dimensions of each patch, preserving independence across both patches and samples in training/evaluation. BatchNorm remains only after Conv2, where mixing is intended.

All three interfaces—initial embedding, CNN fusion output, Transformer input—are256-dimensional. A future ablation can bypass fusion without introducing a dimension-conversion layer. Whether it removes only Conv2 or also its normalization, activation and SE is deliberately deferred at the user's request; this task supplies no ablation configuration, registered ablation variant, or ablation run.

Position encoding is added exactly once, after independent encoding and before Conv2. CLS is added after CNN/SE and receives no additional positional addition. The old101×256 PE immediately before the Transformer is not also applied. Conv2 mixes seven neighboring token positions (up to175raw timepoints in the interior before normalization/SE effects). SE aggregates across all100positions; therefore the complete first fusion stage is not strictly local. The W2 Transformer mask permits each patch query to read its fixed pair, while CLS reads all tokens; patch queries cannot read CLS. This mask does not undo earlier CNN/SE mixing and is a dense masked implementation, not a sparse-compute speed claim.

## Comparison with the previously selected main model

The historical `d256_w2` model keeps its source, configurations, three selected checkpoints and scores. Its Conv1 uses51points at stride25 and produces64channels; this V2 changes Conv1 to25disjoint points and256channels, replaces the initial BatchNorm with per-patch LayerNorm, changes Conv2 input width to256, and moves PE before Conv2. The downstream Transformer/readout/classifier design is retained. Old checkpoints are not V2 checkpoints and must not be used to claim V2 validation or performance. The completed V2 run started from scratch.

Registry `current_main_model_id=d256_w2` continues to identify the frozen selected experiment; `current_main_v2_model_id=main_v2` identifies the requested new implementation. This is a version designation, not a performance-based promotion. No historical benchmark report is rewritten.

## Implementation and reproducibility

- Single architecture: `model/architectures/main_model_v2.py`, class `MainModelV2`, factory `build_model(window_patches=2)`.
- Complete runnable configuration: `model/configs/main_v2.yaml`, model ID `main_v2`.
- Existing common entry points: `model/train.py` and `model/train.slurm`; no parallel training program.
- Meaningful synthetic contracts: `tests/test_main_model_v2.py`, invoked through existing `tests/validate.slurm` (now discovers all tests by default and accepts an optional filename pattern).
- Implementation log: `model/logs/main_v2_implementation_2026-12-06.log`.
- CPU verification logs: `model/reports/validation/`; synthetic GPU reports/source snapshots: `model/reports/preflight/`.
- Authorized training output: `model/runs/main_v2/main_v2_user_v1_seed42/`. The initial implementation phase ran synthetic checks only; the subsequent user-authorized launch is recorded below.

The current V2 training configuration is **main_v2_user_v1**, explicitly updated by the user after implementation. It is no longer the matched_main_v1 training protocol.

| Parameter | Current value |
| --- | --- |
| Seed |42 only|
| Optimizer |AdamW|
| Learning rate |0.001,constant|
| Batch size |64|
| Maximum epochs |100|
| Early stopping |patience12,min_delta0.0001,monitor fold9Macro-F1|
| Loss |Weighted cross-entropy; per-batch sum(weight×NLL)/sum(target-class weights)|

Weights are calculated from **training records only**, using `N_train_Normal / N_train_class`. The frozen training manifest contains Normal9249,CD1383,STTC1630,HYP1942 (14204total). In class order Normal/CD/STTC/HYP the exact ratios are `[1,9249/1383,9249/1630,9249/1942]`, stored as `[1.0,6.68763557483731,5.674233128834356,4.762615859938208]`. Counts already cover folds1–8; there is no additional multiplication by8 and no weight cap. The configuration records the formula, count source and manifest hash.

Unspecified defaults are retained: weight_decay0.01,AdamWbetas0.9/0.999,eps1e-8,BF16,8CPUthreads,0workers,noLRscheduler,noaugmentation,nogradientclipping,shuffleTrue,drop_lastFalse. Validation loss remains ordinary unweightedCE. Each epoch with fold9Macro-F1 greater than the early-stopping reference plus0.0001 resets patience;12consecutive epochs without that improvement stops training. Checkpoint selection independently saves the strictly highest fold9Macro-F1 and keeps earlier ties. This is patience12, not a fixed12-epoch training limit.

PTB-XL folds1–8 remain training and fold9 selects checkpoints. No test data was used to choose this run's weights or checkpoint. The parameter-setting phase submitted no real-data training; the subsequent explicit user instruction authorized the full V2 training launch below. Training did not include automatic test evaluation; the separately authorized evaluation followed with the selected checkpoint frozen. No ablation is included. The unchanged Bash/Slurm wrapper reads these values from `model/configs/main_v2.yaml`.


Use the existing reference environment (Python3.11.18/PyTorch2.8.0+CUDA12.6) on verified available allocated resources. Reproducible CPU synthetic checks use oneCPU,one thread,noGPU,9min maximum and no real ECG data:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081
export ECG_PARTITION=gpu-a100-small
cd "$ECG_PROJECT_ROOT"
srun --jobid="${ECG_ALLOCATION:?Set an available allocation}" \
  --account="$ECG_ACCOUNT" --partition="$ECG_PARTITION" \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --time=00:09:00 \
  bash tests/validate.slurm
```

The existing Bash/Slurm training wrapper supplies GPU preflight with1GPU/8CPU and persists command, source, environment, job/step, progress, error and exit records:

```bash
export ECG_ACCOUNT=MCB25081
export ECG_PARTITION=gpu-a100-small
bash model/train.slurm --on-allocation "${ECG_ALLOCATION:?Set an idle GPU allocation}" \
  check --config model/configs/main_v2.yaml --seed 42 --device cuda
```

## Authorized training and result

At2026-12-07T06:03:42Z the user-requested switch cancelled only BiLSTM steps3646472.12(seed43,last completed epoch3) and3648681.4(seed44,last completed epoch6). Scheduler records confirm `CANCELLED by 906882`,exit0:9,with launcher exit137; these are user-requested interruptions, not completed baseline runs. Both allocations and all existing checkpoints/logs were retained. The target processes and their model/seed commands were checked before cancellation, and the absence of active compute steps was checked before reuse.

At2026-12-07T06:04:03Z the existing wrapper queued V2seed42 on allocation3648681,nodev330-004,tmux session `ecg_matched_3648681`. Resources are1GPU,8CPUs and a12-hour step limit, using the existing mosaic Python environment. The launch command was:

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

The command records the completed run; its output identity is frozen and deliberate retraining requires a new run ID. The input is frozen normalized PTB-XL data at the absolute path above. Outputs are under `model/runs/main_v2/main_v2_user_v1_seed42/`: resolved configuration, source/environment identity, training logs, progress/history, `checkpoints/last.pt`, `checkpoints/best.pt`, and `selection.json`. Wrapper/launch logs are under `model/logs/`; the automatic synthetic preflight report and source snapshot are under `model/reports/preflight/`.

The training run was fresh, without `--resume` or `--evaluate-after`. At training completion it had selected on fold9 without test/external evaluation; that separate evaluation was subsequently requested and is recorded below. `train` first passed a synthetic GPU check using the actual batch64/BF16/lr0.001/loss weights, then verified/loaded the data and initialized the training model afresh. The launch was followed through step3648681.5: `TRAIN_START` at06:04:29UTC, `TRAIN_COMPLETE` at06:05:58.230616UTC, `ATTEMPT_END` exit0,and wrapper exit0 at06:05:59UTC. Training took approximately89seconds. Its compute log is `model/logs/compute_3648681_5_20261207T060404Z_2603194.log`. Submitted configuration SHA256 is `02105a110ed492dff8dae18d8a0c7ad7ca62db262bda42a2cf9bada21db0c721`.

The verified [selection](../runs/main_v2/main_v2_user_v1_seed42/selection.json) records seed42,24completed epochs,stopping reason `patience`,best epoch12,and best validation Macro-F1 **0.45997960653656467**. Its selection data is PTB-XL fold9only and `test_access=false`; that flag records the selection stage and does not deny the later separate test evaluation. The manifest was `training_completed` with exit0 at training completion. The common trainer leaves `progress.json` at its last epoch-level `training` status; completion is established by `selection.json`, `manifest.json`, the completed attempt record, wrapper exit0 and Slurm `COMPLETED`/`0:0`. The [best checkpoint](../runs/main_v2/main_v2_user_v1_seed42/checkpoints/best.pt) was hashed after completion and matches `f75b63b4325a24dd5ac29d27c1a17b5f9b4e6563790a57d508c8d061163d6ba3`. Run fingerprint: `5b02f1563f0a1c50fa2d13970cd33dbfc65a93d3e7f7b18725c594f450e87405`. This validation metric is for checkpoint selection; final test performance is recorded next.

## Three-test final performance

The separately authorized evaluation used the exact same seed42/epoch12checkpoint on all three test sets. Configuration, selection and checkpoint were not changed, and no training or test-based checkpoint selection occurred. The existing primary-cohort and label rules were retained. Metrics below are on a0–1scale:

| Test set | Primary records | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL test |1798|0.570077864294|0.498133593604|0.452605960050|
| Chapman–Shaoxing |8795|0.557134735645|0.438294599228|0.403462454283|
| Georgia |8486|0.490101343389|0.484493567824|0.456581977713|

The [exact metrics](../runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/metrics.json) records `complete=true` and seed42. Independent recomputation from the prediction caches matched every reported metric exactly (difference0); prediction/checkpoint/selection hashes and the run fingerprint also matched. The evaluation attempt and final run manifest record completed status and exit0. Georgia's prediction cache contains8544records, of which58records with all seven class indicators equal to zero are excluded by the existing primary-cohort rule; its reported metrics use8486records. No label rule was changed for this evaluation.

The completed command reused the existing environment and1GPU/8CPU wrapper with a12-hour step limit:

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

Evaluation launched at2026-12-07T06:08:52Z on allocation3648681,step6,nodev330-004; `ATTEMPT_END` was06:09:24UTC with exit0 and the wrapper ended06:09:25UTC with exit0. Outputs are under `model/runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/`, including [metrics](../runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/metrics.json), [manifest](../runs/main_v2/main_v2_user_v1_seed42/evaluations/frozen_test/manifest.json), the immutable evaluation plan, cohort records and cached predictions. Runtime evidence is `model/logs/compute_3648681_6_20261207T060852Z_2603349.log`. These are the three final test-set results for one fixed checkpoint, not a multi-seed average or an ablation comparison.

## Verification status

### Initial implementation checks (before the user training-parameter update)

All checks passed on2026-12-07UTC. Verified source SHA256: `3acf8f59d82b07f7364d2e3943c03ad3b1fd2b602e05cd72aed58592345801c8`; config SHA256: `bbb7b846e5896a833c606c1a0886d783d189cabcb43f69fecb3b7cc0b47eabbf`. Parameter count: **3,250,853**.

| Verification | Result | Evidence |
| --- | --- | --- |
|9 V2 synthetic contracts|PASS: exact patch coverage/projection, train/eval independence, gradient support, PE order,256dimensions, input rejection,W2,CLS+Max,finite backward|`model/reports/validation/synthetic_20261207T055209Z_3648681_2_2602925.log`|
|4 repository +6 existing training regressions|PASS, including all architecture factories and original-main initialization/training contracts;19total tests|same CPU log,27.224s,job3648681.step2|
|A100 GPU synthetic preflight|PASS: batch64,BF16 logits,forward,backward,AdamW update and evaluation;finite values|`model/reports/preflight/main_v2_20261207T055334Z_2602972/main_v2_check.json`,job3648681.step3|
|Source/config identity|PASS: local source equals GPU-tested snapshot; all main-selected training/data/seeds/protocol settings preserved; historical main unchanged|implementation log plus preflight source_snapshot|

Runtime: Python3.11.18,PyTorch2.8.0+cu126,NumPy2.2.5,scikit-learn1.9.1;GPU NVIDIAA100-PCIE-40GB. CPU checks use1thread;GPU check uses8CPUthreads. The first CPU submission lacked the site-required partition and was rejected before computation; the explicit account/partition retry passed. Both attempt records are retained. Existing CPU backend fallback warnings and the CUDA attention nondeterminism warning are preserved in logs; finite-value success does not assert bitwise CUDA reproducibility. That initial metadata audit compared the then-current stored config plus runtime seed42 against its preflight-resolved config. Its batch64 configuration hash describes the preserved initial snapshot, not the current user-defined configuration.

The user-requested implementation is present both locally and at `/work/11260/jiafeng24/ML.course/transformer.EEG`. At completion of the initial implementation phase, only synthetic verification had run, with no real-data V2 training or performance claim. The subsequent authorized training and three-test evaluation have now completed as recorded above. Fold9validation selected the checkpoint; the separate test-set table reports its final classification performance. No ablation result is included.

### Current training-parameter verification

The user subsequently changed the requested batch size from128to64. The current protocol remains main_v2_user_v1, with seed42,lr0.001 and the same uncapped training-only inverse-frequency loss weights. Current configuration SHA256: `02105a110ed492dff8dae18d8a0c7ad7ca62db262bda42a2cf9bada21db0c721`. Its automatic GPU preflight passed on step3648681.5, and the report configuration exactly matches the submitted configuration: `model/reports/preflight/main_v2_20261207T060427Z_2603211/main_v2_check.json`. The check used batch64/BF16,3,250,853parameters,0.85seconds and417758720bytes peak GPU memory. The initial batch64GPU preflight used different learning-rate and loss-weight settings and remains historical implementation evidence; the new report establishes validation of the current configuration.

The previous batch128/BF16 preflight was requested through the existing wrapper but never executed: at that attempt, allocation3648681 was occupied by another authorized baseline-training step3648681.4, and the launcher refused to overlap it (exit2); allocation3646472 also had active baseline training. During that earlier blocked attempt no job was interrupted and no new training was submitted. That prior configuration passed static parameter/weight checks and had SHA256 `9f00d7bc9da75d599c34e942e95caffeb74ef2e2ec61eec6e688b2d96359f612`; its blocked attempt is preserved in the logs and does not establish batch128GPU validation. Architecture/trainer source remain unchanged, so the19passed implementation tests still describe those sources. The subsequently authorized training entry checks the current batch64 configuration before loading ECG data.

## Literature context

[Cheng et al. (2023), MSW-Transformer](https://arxiv.org/pdf/2306.12098), §3.2, describes non-overlapping5point patches over12leads, flattened60features and linear projection to512, then multi-scale local attention and fusion. This supports the general independent-embedding-before-attention pattern; it is not this model's architecture. MSW uses relative positional bias inside attention (§3.3.1), not the user-requested absolutePE-before-Conv2 order. The original Transformer §3.5 describes additive absolutePE. Earlier detailed audits remain in `tmp/paper2_review_2026-12-05.md` and its log.
