# Main V2 full hyperparameter search with train-loss early stopping

> **Current instruction (2026-12-07):** the downstream comparison uses one validation-selected parameter set **including its seed**, then one new fit for each unchanged baseline. The frozen search still records its original three-seed-mean ranking, but the downstream best is the single highest-validation-F1 run across all fresh results. Earlier seed44/multi-seed comparison and search-only email/pause instructions below are historical and superseded by the final single-seed authorization section. Continue through the complete three-model test comparison before one completion email and pause.

This fresh search implements the user's final explicit instruction on2026-12-07. Every main-model, HPO and baseline training run stops after **12 consecutive epochs without a strict decrease in epoch train loss**, or after **100 epochs**. Any loss below the previous minimum resets patience. There is **no delta threshold**. Train loss is the existing epoch-aggregated, class-weighted cross entropy. AdamW, batch64, BF16,8CPUthreads, workers0, no augmentation/scheduler/gradient clipping, and the V2 network remain unchanged.

Checkpoint selection retains highest fold9 validation Macro-F1, with the earlier epoch retained on ties. HPO screening/ranking uses this validation Macro-F1, with three-seed means for finalists. Validation metrics do not reset training-loss patience. The assistant's earlier validation-loss/min_delta interpretation was rejected before any replacement search was submitted; the final policy is explicit in configuration, trainer state and history audits.

## Fresh search design

No result or checkpoint from the previous Macro-F1-stopped search is imported or warm-started. All36distinct full configurations and42or44configuration×seed fits are new under campaign-specific run IDs. Only identical configurations already completed within this new campaign may be reused between its adaptive stages.

| Stage | Candidates |
|---|---|
| R1 | lr0.0001/0.0003/0.001 × weight_decay0.001/0.01/0.05;9fresh seed42 fits |
| R2 | R1top2 × dropout0.1/0.2/0.3/0.4;6additional fits |
| R3 | R2top2 × FFN512/1024/2048;4additional fits |
| HP confirmation | Top2 of all19seed42 HP settings confirmed with seeds43/44; choose three-seed mean validation Macro-F1 |
| Class weights | Freeze selected HP; Normal1, CD2/5/9249÷1383, STTC2/5/9249÷1630, HYP2/9249÷1942;18vectors |
| Weight confirmation | Confirm weight top2 and frequency-ratio control with seeds42/43/44; final three-seed mean validation Macro-F1 |

PTB-XL folds1–8 train; fold9 validation. The frozen normalization statistics and split/label hashes remain unchanged. No test-set predictions, labels or scores influence this search, and no test evaluation is triggered. Existing tests were viewed previously and are not fresh blind holdouts. All three winning seed checkpoints are retained; this campaign does not automatically choose a best seed.

## Reproduce and monitor

Reuse the single scheduler `hypersearch_bench/sequential_search.py` and its Bash/Slurm entry `hypersearch_bench/sequential_search.slurm`. Metadata-only preparation imports no Torch and launches no model computation. Each worker uses one existing idle A100 allocation, one task,8CPUs,12h, and the mosaic environment. Node/worker/Slurm-step logs are separate; shared metadata uses the verified atomic-directory lock. From the remote project root:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
python3 hypersearch_bench/sequential_search.py prepare \
  --campaign hypersearch_bench/campaigns/main_v2_loss_earlystop_search \
  --fresh-r1 --base-config model/configs/main_v2_loss_earlystop.yaml \
  --data-dir "$ECG_PROJECT_ROOT/data_normalized_500hz"
bash hypersearch_bench/sequential_search.slurm --on-allocation 3646472 worker \
  --campaign hypersearch_bench/campaigns/main_v2_loss_earlystop_search --worker-index 0
bash hypersearch_bench/sequential_search.slurm --on-allocation 3648681 worker \
  --campaign hypersearch_bench/campaigns/main_v2_loss_earlystop_search --worker-index 1
```

Run prepare once. Workers refuse occupied allocations; do not overwrite a prepared plan or cancel parent allocations. On a diagnosed interrupted attempt, preserve all errors and use the existing explicit `--resume` recovery only after verifying old worker steps have stopped. Historical Macro-F1 campaigns and their snapshots remain intact, but cannot be resumed with the changed current trainer.

Canonical training outputs remain in `model/runs/main_v2/`; this campaign owns its plan/configs/stage selections/trial-results/run-index/reports and node logs. The restart/audit log is `hypersearch_bench/logs/main_v2_loss_earlystop_restart_2026-12-07.log`. `protocol_correction.json` records superseded runs and policy. Final completion requires all42or44results,36configurations, exact loss-history/patience/checkpoint audits, all final hashes and both worker/Slurm exits0. Results are pending until those conditions pass.

## Verification and launch — 2026-12-07 01:57 America/Chicago

The eight stopping-state tests passed locally. The complete14training tests then passed on compute step3648681.13 with one CPU, CUDA hidden, using the existing tests/validate.slurm entry. This included actual optimizer updates and interrupted/resumed tiny training with exact model, optimizer and RNG agreement. The25scheduler tests passed, including fresh prepare/load, all42/44results, no old imports, and independent stopping-history checks. The independent source review found no blocking issue.

Training rule tested: flat train loss stops after12failures even while validation improves; the smallest representable strict train-loss decrease resets patience; continuously falling loss reaches the100epoch cap. Checkpoint selection is separately tested as highest validation Macro-F1 with earliest tie.

Frozen preparation completed at01:57:16CST; bothGPUlaunchers exited0 at01:57:36CST. Worker0 runs on v330-001, step3646472.19; worker1 runs on v330-004, step3648681.14. The first status check found both Slurm stepsRUNNING and campaign stage r1_fresh/failure=null. The first9candidates contain explicit train_loss/min,patience12,max100, no delta fields, no external R1 references and no preexisting run directories.

Source hashes:
- Trainer: 4145a392e2ecd813929b9856448009eabb9bd113eae8b44a594fa78d1fc9fa3c
- Scheduler: ab58953cfe3633ad17f40c80d0c6611e5e0a93be0cadcbd5a3ba39c551b3ccf7
- Base config: 7394ab8ec16ad0980a5630c075070400a9bcf556c4121d93dfa7a04875e9b755
- Prepared plan: 087b9d6e811d4f0cd5c9661f3f87be79b2d1106ef685eb1c088ac6e9a0797bed

Allocated test evidence: model/reports/validation/synthetic_20261207T075610Z_3648681_13_2605837.log. The preceding old BiLSTM step3646472.18 is confirmed CANCELLED0:9 at01:49:02CST, as explicitly requested when replacing the wrong protocol; parent allocations remain intact. New campaign/source/node/worker logs distinguish this expected historical cancellation from new runtime failures.

Search is now running; no new best hyperparameters or test metrics are claimed. The existing heartbeat v2 will monitor only this corrected campaign, staying quiet during normal progress and reporting completion/failure/actionable stalls.

At01:59:38CST both workers were training normally (worker0 epoch12; worker1 epoch22), failure=null. Independent reading of each actual history recomputed the global train-loss minimum and consecutive-failure counter exactly equal to progress.json. The existing heartbeat v2 is ACTIVE every5minutes with only this corrected campaign and no old baseline-finalization instructions.

## Historical search-only completion email request — superseded by full comparison notification

The user authorized one completion email to Jiafeng.Liao@UTSouthwestern.edu using the existing TACC /usr/bin/mail12.5 notification channel. See notifications/completion_email_policy.json. The existing v2 heartbeat is ACTIVE and must verify full completion, final hashes/counts, successful workers/Slurm steps and synchronized results before submitting the email. Preserve UTF-8 body and atomic delivery record tied to the final selection hash; do not resend pending/unknown/successful attempts blindly. Mail exit0 means submission succeeded, not confirmed inbox delivery. Pause after final report and mail submission, or report a delivery blocker. No email was sent during setup and no frozen training/search artifacts were modified.

## Third A100 worker added — 2026-12-07 02:23 America/Chicago

The user authorized assigning remaining search work to the newly allocated A100 Small node. Allocation 3649318 started on v330-008 at 02:13:59 CST and is available for 48 hours. The existing Bash entry, as a versioned runtime snapshot, launched step **3649318.0** at **02:21:47 CST** (launcher exit 0). GPU verification found one NVIDIA A100-PCIE-40GB, with Python 3.11.18, Torch 2.8.0+cu126 and NumPy 2.2.5. Resource limits remain one GPU, eight CPU threads and a 12-hour worker step.

Worker2 registered at 02:23:15 CST and claimed **trial_c0247d23fac511fed6f5** at 02:23:17 CST: lr 0.001, weight_decay 0.05, dropout 0.3, FFN 2048, seed 42, frequency-ratio loss weights. This was the remaining unclaimed R1 configuration. The original worker0/1 processes (PIDs 686172/2605893, steps 3646472.19/3648681.14) retained their identities and continued their in-progress training; no training was restarted, cancelled or duplicated. The first join check had failure=null and six audited completed results.

Only execution capacity changed. All 36 configurations and 42/44 fresh fits, train-loss strict-decrease patience12/max100 with no delta, fold9 validation Macro-F1 checkpoint selection, finalist three-seed ranking and no-test-use rules remain unchanged.

### Runtime compatibility and provenance

The canonical remote scheduler/wrapper remain exactly the frozen versions: ab58953cfe3633ad17f40c80d0c6611e5e0a93be0cadcbd5a3ba39c551b3ccf7 / 74e64d84c32e018dfb04deffe53928d950829bade447ce064b679de3a308df17. They were not hot-replaced or suspended. The original plan SHA remains 087b9d6e811d4f0cd5c9661f3f87be79b2d1106ef685eb1c088ac6e9a0797bed; model/trainer/configs/source_snapshot/checkpoints were not changed.

The same scheduler and Bash wrapper with helper support run from runtime_extensions/worker2_v1/. Its runtime_extension.json binds the plan, original worker attempt IDs, original canonical sources and both extension snapshots. Manifest SHA: 7c003147c15e8ce83b62a06339de5e476ffc3fe08b829b09e49ea2e70a8e5de7. Snapshot scheduler SHA: 40929f9da8aacbf68b8cc6ccd5bf9189a230f5fc9c911c150583115084742a04. Snapshot wrapper SHA: 22074a3a3e9ad5e225ffaa8debfb64268aef6870aef7f428f52f9d16ad64d544.

The frozen plan still says two logical worker groups; frozen task.worker_index remains 0/1. Actual executor2 is recorded in state.claims, state.execution_assignments and attempt logs. Helper2 uses the same atomic metadata lock and may claim only unfinished tasks without a claim or current executor. Original workers skip these claims. Trial-result dictionaries remain identical to the original audit format. The local development scheduler/wrapper now contain helper support; **do not copy them over the running remote canonical files**. Reproduce the active campaign using its frozen canonical source_snapshot plus the pinned extension, not an uncontrolled source replacement.

All 32 scheduler regressions passed (including real three-process mixed old/new claim contention, no duplicate claims, unchanged frozen tasks, old audit/finalizer compatibility, identical stage transitions and source/manifest identity rejection). Bash syntax passed. Independent review found no blocking issue. Training/model sources were unchanged, so no new model training tests were needed. Full commands, output and source hashes are retained in hypersearch_bench/logs/main_v2_loss_earlystop_restart_2026-12-07.log.

### Reproduction and ongoing monitoring

The exact launch environment, command, original worker identities, stdout and exit code are in runtime_extensions/worker2_v1/deployment.json. The launch command below documents the already-running task; **do not submit it again**:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
export ECG_SCHEDULER_SOURCE=hypersearch_bench/campaigns/main_v2_loss_earlystop_search/runtime_extensions/worker2_v1/sequential_search.py
export ECG_RUNTIME_EXTENSION=hypersearch_bench/campaigns/main_v2_loss_earlystop_search/runtime_extensions/worker2_v1/runtime_extension.json
export ECG_RUNTIME_EXTENSION_SHA256=7c003147c15e8ce83b62a06339de5e476ffc3fe08b829b09e49ea2e70a8e5de7
bash hypersearch_bench/campaigns/main_v2_loss_earlystop_search/runtime_extensions/worker2_v1/sequential_search.slurm \
  --on-allocation 3649318 worker \
  --campaign hypersearch_bench/campaigns/main_v2_loss_earlystop_search --worker-index 2
```

Node log: hypersearch_bench/logs/sequential_compute_node_v330-008_worker_2_job_3649318_step_0_20261207T082147Z_2646173.log. Worker attempt: node_v330-008_worker_2_job_3649318_step_0_20261207T082315.841479Z_2646212. The existing v2 heartbeat and completion-email policy now require **all three latest workers/attempts and Slurm steps to exit successfully**, together with the original final selection/count/hash audits. Runtime-extension hashes are also checked. Parent allocations remain intact. Normal monitoring stays quiet and the previously authorized completion email remains enabled.

At this join point, allow roughly another 1.5–2 hours (approximately 03:45–04:30 CST); adaptive stage barriers, chosen FFN and actual early stopping can change this estimate. This is not a completion guarantee.


Join verification at 2026-12-07 02:25:10 CST: all three Slurm steps RUNNING/0:0 and worker heartbeats current, failure=null, eight audited results. Helper2 completed its first actual epoch at02:25:06CST on trial_c0247d23fac511fed6f5; history/progress record train_loss/min early stopping and validation_macro_f1/max checkpoint selection. Worker0/1 had finished their R1 tasks and were waiting at the normal R1 stage barrier, not stalled. No model/parameter/source change or restart occurred. Logs and deployment metadata have local copies; monitoring remains active.

## Two tasks per node enabled — 2026-12-07 02:46 America/Chicago

The user explicitly authorized two concurrent tasks on each of the three existing A100 nodes. Three additional workers launched at02:46:00–02:46:01CST (all launcher exit0), and all six worker Slurm steps were RUNNING0:0 at02:46:22CST. The original workers0/1/2 retained their steps, attempt IDs and PIDs; no existing trial was restarted or duplicated.

| Node / allocation | Original worker / step | Added worker / step |
| --- | --- | --- |
| v330-001 /3646472 | 0 /3646472.19 | 3 /3646472.22 |
| v330-004 /3648681 | 1 /3648681.14 | 4 /3648681.17 |
| v330-008 /3649318 | 2 /3649318.0 | 5 /3649318.3 |

The added workers run the same scheduler through a pinned version snapshot in `runtime_extensions/workers345_v1/`; remote canonical sources and the prior `worker2_v1` snapshots remain unchanged. Frozen plan/configuration/training/model/data/checkpoint identities remain unchanged. Helpers use the same atomic claims, preserve logical task.worker_index0/1 and record actual execution in execution_assignments and attempts. Each node permits at most two registered workers; each trial still uses8Torchthreads/BS64/BF16. Existing and new processes have CPUs0–31 available under site OS scheduling, so no existing affinity was changed. Shared GPU access uses Slurm --overlap; see https://slurm.schedmd.com/srun.html . One separate lock/tmux session/log per added worker avoids collisions with original launchers.

Runtime provenance:
- New manifest SHA256: bf600ab531deac0579568fd5fb2d447b2bac2429efa82f242d7a2411287a8ff9
- New scheduler SHA256: 9b0131a7fddc14e00550c472c4f095eacac8a20336a937de00925af642ade6f6
- New wrapper SHA256: 0f1ecd07645e6f382db488211a7029d8927b1fa2abfe127496a068f423cb85ac
- Tests SHA256: 8f670ea82e8a0c1ee9963d50a5dadb855118712b7efae0128935ea00124f87f0
- Deployment SHA256: 2ea2e70a06889a2776a8db66c30819166dd4a919c6e4dec08d15f3f98ce65b93

The manifest pins all original0/1/2 attempt IDs, the three allocation/node placements, frozen canonical sources, and worker2_v1 manifest/source hashes. `deployment.json` records exact environment, launch commands, timestamps and outputs; `join_verification.json` records actual worker identities. The same scheduler/wrapper remains the single entry; these snapshots are execution provenance, not new independent training implementations.

All39scheduler tests passed, including six-process mixed-version atomic claiming without duplicates, frozen result/finalizer compatibility, placement/duplicate/third-worker rejection, and shared-wrapper launch checks. Bash syntax passed. Initial local wrapper-test failure was a sandbox restriction on Bash /dev/fd logging; the same command passed with normal local execution permissions. Both logs were retained; this was not a remote training failure. Independent review found no blocking issue.

The exact already-executed submission uses the new snapshot wrapper, the unchanged project/Python/account/partition environment documented above, ECG_SCHEDULER_SOURCE and ECG_RUNTIME_EXTENSION pointing into workers345_v1, ECG_RUNTIME_EXTENSION_SHA256 set to the manifest hash above, and ECG_SHARED_ALLOCATION=1. Commands were --on-allocation3646472/worker-index3, --on-allocation3648681/worker-index4 and --on-allocation3649318/worker-index5 (normal separate CLI arguments; full argv in deployment.json). Do not resubmit them.

At02:46:22CST the campaign was r3_feedforward with15audited results and failure=null; worker4 claimed the remaining fourth R3 fit, while3/5 waited because that stage has only four fits. Six worker slots do not imply six independent fits at every stage. Healthy stage/barrier/final-audit waiting is normal. Epochs may slow when sharing one GPU; judge overall throughput using fresh histories rather than assuming2x speedup or reusing single-task epoch timing.

The stopping and selection rules remain strict train-loss decrease/patience12/max100/no delta, checkpoint by highest fold9 validation Macro-F1/earlier tie, HPO by validation-only three-seed means. Search stays36configurations and42or44fresh fits, zero old imports, no new test inference. Monitoring and the email completion gate now require **all six latest workers0–5 and their Slurm steps to exit0**, final counts/hashes, both pinned extensions and synchronized reports. Normal monitoring stays quiet; the previously authorized single completion email remains enabled.


Post-deployment paired check — 2026-12-07 02:49 America/Chicago: all six slots remain healthy; the active pair onv330-004 (workers1/4) both progressed, reaching72/38epochs at the sample. Their recent10epoch medians were3.798s and3.804s; worker1 previously had3.502s median alone. The sum of observed epoch rates was1.84x that previous single-worker rate. The pair has FFN512/1024, so this is a short operational observation, not a matched-model speed benchmark or a guarantee of whole-search acceleration. The same GPU held both training PIDs2606704/2606877, used1887MiB total and sampled86–90% utilization. No errors or duplicate training were observed. Evidence: runtime_extensions/workers345_v1/throughput_check.json and the existing restart log. The current R3 phase has only four independent fits, so workers3/5 wait normally; all six slots will claim work when subsequent stages offer enough tasks.


## Single-seed downstream comparison authorized — 2026-12-07

User's latest instruction treats seed as a hyperparameter. After this fresh search and all six workers finish, select one actual configuration+weights+seed by highest fold9 validation Macro-F1 across all fresh results; do not use a seed-average for the downstream choice. Preserve the frozen HPO three-seed-mean records and old best history. Write the new single-run pointer under `model/configs/main_v2_trainloss_best.selection.json`; keep original BiLSTM/ResNet architectures and train each once with the same selected common training settings and seed. Stop on strict train-loss no-decrease12/max100/no delta; choose checkpoints on validation Macro-F1. Then compare all three models on the three existing test cohorts using Macro-F1 and Macro-AUROC with paired95% test-bootstrap CIs, no seed SD/ensemble. See `baseline_bench/README.md` and `baseline_bench/protocols/matched_main_v2_trainloss_best.request.json` for the gated entry, output paths and full protocol. The v2 heartbeat continues through the comparison; the one completion email is deferred until the final comparison is complete. This is authorization/queued work, not a claim of completed results.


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


<!-- PATCH_SIZE_BENCHMARK_FOLLOWUP_20261207 -->
### Additional patch-size experiment — 2026-12-07

After the completed frozen HPO and single-run seed44 selection, the user authorized one additional fit changing V2 patch size25 to5 (100 to500tokens), with common training/data parameters fixed. This does not modify HPO/selection or replace the original best. Actual patch5 step3648681.22 started04:49CST onv330-004, actual BF16 preflight and first3epochs passed. Details, physical-span/init caveats, source/request hashes and reproducible entry are in baseline_bench/README.md, marker PATCH_SIZE_BENCHMARK_20261207, and baseline_bench/protocols/main_v2_patch_size_benchmark.request.json. Report target baseline_bench/comparisons/main_v2_patch_size_benchmark/; original three-model comparison continues separately. Combined completion email is deferred until both reports pass all gates.
<!-- END_PATCH_SIZE_BENCHMARK_FOLLOWUP_20261207 -->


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

All4 trained100epochs. Selectedepochs V2=11/BiLSTM=40/ResNet=28/patch5=18, by earliest highest validationF1. Actual baselines are frozen PyTorch ports with official-source finite CPU equivalence validation, not relabelled direct fastai training. Selected checkpoints/metadata/source/logs/predictions are synchronized locally (last.pt excluded). Full numbers, sources, validation and executable reproduction commands: [Three-model report](../../../baseline_bench/comparisons/matched_main_v2_trainloss_best/SUMMARY.md); [Patch-size report](../../../baseline_bench/comparisons/main_v2_patch_size_benchmark/SUMMARY.md).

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
