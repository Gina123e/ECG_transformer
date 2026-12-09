# V2 first-round optimizer grid

## Corrected convergence protocol — 2026-12-07

The user's final explicit rule for **every model** is: monitor epoch **train loss**, reset patience on any strictly lower loss than the previous minimum, and stop after **12 consecutive epochs without a decrease, or 100 epochs**. There is **no delta threshold**. Training loss is the existing class-weighted cross entropy aggregated over the training epoch. Validation metrics cannot reset this patience counter.

Checkpoint selection retains the original rule: highest fold9 validation Macro-F1, keeping the earlier epoch on ties. Hyperparameters are ranked by validation Macro-F1, with three-seed means for finalists. This is separate from training termination. The assistant's intermediate validation-loss/min_delta interpretation was rejected before any replacement search was submitted.

Previous Macro-F1-stopped runs do not satisfy the requested stopping rule. Their snapshots, configurations, checkpoints, scores and logs remain preserved as historical evidence and are excluded from the replacement search. The active replacement is `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/`; every candidate starts from scratch using `model/configs/main_v2_loss_earlystop.yaml`. New training requires explicit train_loss/min early stopping and no delta. The former best pointer remains historical; no active best is claimed pending this fresh search.

The old BiLSTM step3646472.18 cancellation was requested at01:49 America/Chicago; its parent allocation and all artifacts are retained. The completed ResNet Macro-F1-stopped run is also historical. No parent GPU allocation was cancelled. The old comparison heartbeat stays paused during preparation. Exact commands, checksums, errors and exit states are logged in `hypersearch_bench/logs/main_v2_loss_earlystop_restart_2026-12-07.log`.

This is **R1 of the full sequential V2 hyperparameter search** authorized on 2026-12-07. It is not the final selection stage. Continue with `../main_v2_sequential_search/README.md` for the complete dropout, FFN, class-weight and seed-confirmation design.

The frozen nine candidates cover learning rates0.0001/0.0003/0.001 and weight decays0.001/0.01/0.05, seed42, dropout0.3, FFN2048 and the original training-frequency-ratio class weights. One identical existing V2 training is reused, with original provenance; eight fresh fits are assigned four per GPU worker. Actual training uses `model/train.py` through `model/train.slurm`. The two submitted steps are3646472.14 and3648681.7 on the existing A100 allocations. Do not cancel their parent allocations.

`search.py` was prepared as a standalone optimizer-grid utility, so its frozen plan notes describe optional later evaluation and its standalone selector breaks ties by lr/weight decay. **Those optional operations are not used by this full-search task.** The sequential orchestrator imports/audits all nine training results and reranks them with the historical full four-parameter SHA256 tie-break. No test score enters any stage, and no test inference is requested for the intermediate R1 winner.

Outputs include `plan.json`, configs, worker status, trial result references and source snapshots. Original training artifacts remain at each candidate's `run_dir`, under `model/runs/main_v2/`. Wrapper logs live in `hypersearch_bench/logs/search_*.log`; trial training/preflight and attempt logs are recorded under the run directories and `model/logs/`. Deployment/verification commands are retained in `hypersearch_bench/logs/main_v2_sequential_execution.log`.

Preparation command (Python standard library only):

```bash
python3 hypersearch_bench/search.py prepare \
  --campaign hypersearch_bench/campaigns/main_v2_optimizer_search \
  --data-dir /absolute/path/to/data_normalized_500hz
```

GPU worker commands, after setting `ECG_PROJECT_ROOT`, `ECG_PYTHON`, `ECG_ACCOUNT`, `ECG_PARTITION` and providing two idle one-GPU/eight-CPU allocations:

```bash
bash hypersearch_bench/search.slurm --on-allocation JOB0 worker \
  --campaign hypersearch_bench/campaigns/main_v2_optimizer_search --worker-index 0
bash hypersearch_bench/search.slurm --on-allocation JOB1 worker \
  --campaign hypersearch_bench/campaigns/main_v2_optimizer_search --worker-index 1
```

Completed training is audited and reused; an incomplete run with an existing manifest is resumed using its last committed checkpoint. Source/config changes are rejected. New calls preserve older log files. The first-round metadata tests passed5/5; configurable-V2 CPU contracts passed5/5 on step3646472.13, with environment/source logs under `model/reports/validation/`.
