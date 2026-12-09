# Main model V2: full sequential hyperparameter search

## Corrected convergence protocol — 2026-12-07

The user's final explicit rule for **every model** is: monitor epoch **train loss**, reset patience on any strictly lower loss than the previous minimum, and stop after **12 consecutive epochs without a decrease, or 100 epochs**. There is **no delta threshold**. Training loss is the existing class-weighted cross entropy aggregated over the training epoch. Validation metrics cannot reset this patience counter.

Checkpoint selection retains the original rule: highest fold9 validation Macro-F1, keeping the earlier epoch on ties. Hyperparameters are ranked by validation Macro-F1, with three-seed means for finalists. This is separate from training termination. The assistant's intermediate validation-loss/min_delta interpretation was rejected before any replacement search was submitted.

Previous Macro-F1-stopped runs do not satisfy the requested stopping rule. Their snapshots, configurations, checkpoints, scores and logs remain preserved as historical evidence and are excluded from the replacement search. The active replacement is `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/`; every candidate starts from scratch using `model/configs/main_v2_loss_earlystop.yaml`. New training requires explicit train_loss/min early stopping and no delta. The former best pointer remains historical; no active best is claimed pending this fresh search.

The old BiLSTM step3646472.18 cancellation was requested at01:49 America/Chicago; its parent allocation and all artifacts are retained. The completed ResNet Macro-F1-stopped run is also historical. No parent GPU allocation was cancelled. The old comparison heartbeat stays paused during preparation. Exact commands, checksums, errors and exit states are logged in `hypersearch_bench/logs/main_v2_loss_earlystop_restart_2026-12-07.log`.

Authorized on 2026-12-07: apply the historical D256/W2 search settings to the new `main_v2`; select by **PTB-XL fold 9 four-class Macro-F1**. Training uses folds 1–8. No test or external-cohort prediction, score, or label enters this search. The V2 initial reference was previously evaluated on three test cohorts, so this project does not claim those cohorts were never viewed.

This campaign extends the concurrent `main_v2_optimizer_search` campaign. Its nine R1 candidates are reused with verified configuration, data, source, history, selection and checkpoint identities. One of these is the previously completed `main_v2_user_v1_seed42`; the other eight are newly trained in the optimizer campaign. **No duplicate R1 fits are submitted.** Historical R1 reran its reference; here equivalent completed training is reused, explicitly retaining its original run identity.

## Frozen search design

| Stage | Candidates and decision |
|---|---|
| R1 | lr 0.0001/0.0003/0.001 × weight decay 0.001/0.01/0.05, seed42; dropout0.3, FFN2048, frequency-ratio loss weights |
| R2 | R1 top2 × dropout 0.1/0.2/0.3/0.4; reuse the two unchanged parents, train six new configurations |
| R3 | R2 top2 × FFN 512/1024/2048; reuse the two unchanged parents, train four new configurations |
| HP confirmation | Top2 across all19 seed42 HP configurations also trained with seeds43/44; choose the highest mean of all three validation scores |
| Loss weights | Freeze the selected HP configuration; Normal=1, CD=2/5/(9249/1383), STTC=2/5/(9249/1630), HYP=2/(9249/1942); 18 vectors, reuse the frequency-ratio winner |
| Weight confirmation | Union of weight seed42 top2 and the frequency-ratio baseline; complete seeds42/43/44 and select the highest three-seed mean |

Checkpoint selection is the strict maximum fold9 Macro-F1, keeping the earlier epoch on a tie. Patience resets only after an improvement larger than 0.0001; this is distinct from checkpoint selection. Candidate ties follow the historical full SHA256 of the canonical four-key hyperparameter dictionary, and weight ties the canonical raw four-element weight list. No rounded displayed score enters decisions.

There are36 unique full configurations and42 or44 distinct config×seed training references, depending on whether the ratio baseline is in the weight top2. Relative to the initial completed V2 reference, this requires41 or43 fresh fits across both campaigns;33 or35 remain after R1. Counts are outcome-dependent. All configurations use seed42 for screening; only finalists have three seeds. Sample standard deviation across seeds is reported as SD, not a confidence interval. This is a sequential search, not a full joint grid.

Fixed settings: batch64, AdamW betas(0.9,0.999)/eps1e-8, max100epochs, patience12, min_delta0.0001, BF16, eight CPU threads, zero data-loader workers, ordinary shuffle/no dropped last batch, no augmentation/scheduler/gradient clipping. V2 patch encoding, early positional encoding, CNN/SE fusion, W2 grouping, D256, four heads, two encoder layers and CLS+Max head remain fixed. Dropout varies together across attention, residual/FFN and the classifier.

## Implementation and source preservation

The original V2 source remains immutable for the concurrent R1 campaign and existing checkpoint identities. `model/architectures/main_model_v2_search.py` inherits its forward methods and exposes only dropout/FFN through a constructor that preserves original construction order. Default settings are verified to have identical initialized tensors, RNG state and outputs. The adapter is included in each new trial's source snapshot; original R1 runs keep their original source identities.

`hypersearch_bench/sequential_search.py` is the single orchestration program. It calls the existing `model/train.py` through `model/train.slurm`, freezes stage plans, records reuse, checks provenance, coordinates two workers and resumes incomplete trials from committed checkpoints. Training artifacts stay under `model/runs/main_v2/`; this campaign contains configuration/selection/report metadata and links to those runs. Logs include wrapper commands/resources/environment, Slurm job/step, trial progress, failure/exit status and source checksums. Failed attempts are retained. The shared trainer may inspect held-out record/patient identifiers and provenance to verify split disjointness; it does not load held-out waveforms/labels or use test metrics during these training/selection operations.

## Reproduction and recovery

Use the project environment and frozen normalized data described in the root and data READMEs. Prepare the optimizer R1 campaign using its `search.py prepare` command and execute its two workers as documented in `hypersearch_bench/search.slurm`. This campaign does not submit or retrain imported R1 tasks.

From the repository root, with an explicit normalized-data path:

```bash
python3 hypersearch_bench/sequential_search.py prepare \
  --campaign hypersearch_bench/campaigns/main_v2_sequential_search \
  --r1-campaign hypersearch_bench/campaigns/main_v2_optimizer_search \
  --data-dir /absolute/path/to/data_normalized_500hz
```

After existing GPU work completes, launch worker0 and worker1 on different idle one-GPU allocations, setting `ECG_PROJECT_ROOT`, `ECG_PYTHON`, `ECG_ACCOUNT` and `ECG_PARTITION`:

```bash
bash hypersearch_bench/sequential_search.slurm --on-allocation JOB0 worker \
  --campaign hypersearch_bench/campaigns/main_v2_sequential_search --worker-index 0
bash hypersearch_bench/sequential_search.slurm --on-allocation JOB1 worker \
  --campaign hypersearch_bench/campaigns/main_v2_sequential_search --worker-index 1
python3 hypersearch_bench/sequential_search.py status \
  --campaign hypersearch_bench/campaigns/main_v2_sequential_search
```

After a failed attempt, inspect and preserve the failed logs, verify both old worker steps have stopped, and rerun both worker commands with `--resume`. Do not cancel the parent allocations. Checkpoints resume from their last committed epoch; incomplete file writes at initial/final commit boundaries may require the explicit recovery described by the error instead of an automatic restart. Source/config changes are rejected rather than silently mixed into a campaign. Do not overwrite frozen trial configurations or selections.

For a complete independent rerun, use a **fresh working copy with the same code/configs and data, without prior V2 run or campaign output directories**. Keep the existing result repository intact. The R1 utility uses fixed run IDs, so a different campaign name alone in an existing result repository does not create a fresh R1 run. First recreate its reference using the common trainer on an allocated GPU:

```bash
bash model/train.slurm train --config model/configs/main_v2.yaml \
  --seed 42 --run-prefix main_v2_user_v1 \
  --data-dir /absolute/path/to/data_normalized_500hz
```

Then prepare/run R1 and this adaptive campaign as above. No reference test evaluation is required. Alternatively, restore all referenced existing training artifacts and use the unchanged frozen campaign to verify or resume its existing runs. Local and remote result identities must never be relabeled as new independent experiments.

## Execution and verification

Preparation/validation is in progress. Actual stage outcomes, final selection and job statuses will be added after execution. No completed full-search result is claimed at this point. Baseline retraining is outside this campaign.

## Node-separated logs and interrupted-search recovery — 2026-12-07

The user's requested node-specific logging is implemented in the existing scheduler and Bash submission entry point. Each orchestration log is written under `logs/<short-hostname>/`; filenames and records include hostname, worker index, Slurm job/step, timestamp, and process identity. Worker attempts and per-trial training logs remain separate, retain all failed attempts, and include the same node/task metadata. Worker0 uses allocation3646472 on v330-001; worker1 uses allocation3648681 on v330-004.

The original failure concerned concurrent updates to `state.json`, not colliding text-log filenames. The old `flock` guard was only local to each node on the mounted Lustre `localflock` filesystem. Short shared-metadata transactions now use atomic directory creation at `campaign.metadata.lock/`, with owner metadata and a bounded timeout. Waiting processes never remove an existing lock. Following a hard interruption, inspect the recorded node/process/Slurm step and preserve the owner evidence before any explicit stale-lock cleanup.

The original frozen plan and `source_snapshot/` are retained byte-for-byte. `runtime_revision.json` and `runtime_source_snapshot/` record the two changed scheduling files and their original/replacement SHA256 values. Only those scheduling files may be revised; model/train/config/protocol identities remain checked. `runtime_repair_audit.json` records the stopped workers and all 21 frozen campaign artifacts preserved during deployment. No R1 fit, model definition, training hyperparameter, candidate order, or selection criterion was changed.

Validation: 16 local metadata/recovery/source-integrity tests passed; see `model/reports/validation/main_v2_node_logging_local_tests.log`. The reproducible CPU-only `verify_node_logging.sh` ran on both real Lustre-connected nodes (steps3646472.16 and3648681.9), preserving all40 concurrent updates (20 per node), exiting0, and leaving no lock behind. Its separate node logs and result counter are in `lock_validation/`. The first probe submission omitted the required partition flag; its failure log is retained, and the script now explicitly supplies partition/account.

Recovery uses the existing submission script and the frozen campaign:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
bash hypersearch_bench/sequential_search.slurm --on-allocation 3646472 worker --campaign hypersearch_bench/campaigns/main_v2_sequential_search --worker-index 0 --resume
bash hypersearch_bench/sequential_search.slurm --on-allocation 3648681 worker --campaign hypersearch_bench/campaigns/main_v2_sequential_search --worker-index 1 --resume
```

Run those commands only when the corresponding allocation has no active training step; the wrapper refuses a busy allocation. The original failed attempts remain present, and `--resume` archives the failure event and reuses the completed R1 results. This repair does not evaluate the test sets. Deployment, probe, submission and follow-up checks are retained locally in `hypersearch_bench/logs/main_v2_sequential_node_logging_2026-12-07.log`.

Recovery health check at 2026-12-07T06:41:10Z (00:41 America/Chicago): worker0 on v330-001, step3646472.17, and worker1 on v330-004, step3648681.10, both running R2 training with seven completed epochs each; shared failure=null and both worker entries/heartbeats retained. All previously frozen campaign artifacts still match their pre-repair hashes. This confirms resumed training; the full hyperparameter search remains in progress.

Status snapshot at 2026-12-07 00:58:54 America/Chicago: 29 of 42-44 distinct config-seed results audited; stage=weight_grid; failure=null. Both workers remain RUNNING on Slurm steps 3646472.17 and 3648681.10. The optimizer, dropout, feedforward and hyperparameter three-seed confirmation stages have finished; loss-weight screening, weight-finalist confirmation and final audit are not complete. This is a live progress snapshot, not final selection. Raw evidence is in hypersearch_bench/logs/main_v2_sequential_monitor_2026-12-07.log.

## Final completion and monitoring verification — 2026-12-07 01:16 America/Chicago

The search completed at 2026-12-07T07:13:46.690661Z. Worker0 step3646472.17 exited COMPLETED0:0 at01:13:48 CST; worker1 step3648681.10 exited COMPLETED0:0 at01:13:46 CST. All44 config×seed results (36 distinct complete configurations) are present:9 imported R1 results and35 additional fits. Across both V2 search campaigns,43 fresh fits were performed beyond the original V2 reference. Both workers are completed, failure=null, and the original parent allocations were retained.

Final selected hyperparameters: lr0.0003, weight_decay0.001, dropout0.3, FFN2048; batch64 and the frozen AdamW/early-stopping protocol remain unchanged. Selected loss weights in Normal/CD/STTC/HYP order are **[1,2,5,2]**. Fold9 validation Macro-F1: seed42=0.48220326545000786 (best epoch4), seed43=0.4833921602075242 (best epoch10), seed44=0.4954673944381526 (best epoch11). Arithmetic mean=**0.48702094003189494**, sample SD(ddof1)=**0.007338958489721488**. All three checkpoints are retained; no best seed was selected. The ratio-weight candidate at the same hyperparameters has mean0.48147693866809743; this is a descriptive validation difference, not a claim of statistical significance.

Final artifacts: `RESULTS.md`, `selection.json`, `leaderboard.csv`, `finalist_seed_summary.csv`, `run_index.json`, `selected_config.yaml`, and `selected_configs/seed{42,43,44}.yaml`. Exact remote run/checkpoint paths are recorded in `selection.json`. These lightweight artifacts, configuration/stage/source snapshots and campaign logs were synchronized to the matching local campaign directory; full trial checkpoints remain on TACC.

The completion monitor verified all five final artifact hashes against state.json, selection identity, result/configuration counts, worker/Slurm exits, the three selected run-selection/config hashes, and recomputed the final mean/sample SD. The scheduler had already re-audited all trial histories, configuration/source identities and checkpoint bytes before committing completion. No new model computation or test-set evaluation was performed by this verification. Raw evidence is appended to `hypersearch_bench/logs/main_v2_sequential_monitor_2026-12-07.log`. Monitoring heartbeat `v2` is being paused after this final delivery to prevent repeated notifications.

Independent local audit also passed: all five final hashes, 44 rows/36 configurations, selected config-copy hashes, and finalist mean/sample SD recomputed from trial_results and reconciled with leaderboard. Heartbeat v2 is now PAUSED after successful completion verification; no further monitor notifications or computations are scheduled by this heartbeat.
