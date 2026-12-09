# Main V2 validation Macro-F1 early-stopping hyperparameter search

Registered 2026-12-07T11:50:12.014066-06:00 (America/Chicago). User authorized a fresh V2 hyperparameter search under the newly verified validation-F1 stopping rule, using three existing A100 nodes and two worker tasks per node. This is a new campaign; prior searches, baseline reports, checkpoints and selections remain historical. Preparation/implementation is in progress; no training submission has occurred yet.

Every fit starts from scratch. Architecture is the original V2 patch25 (2500 samples →100 independent256-dimensional tokens, original CNN fusion and W2 Transformer), with the original PTB-XL official trainfold1–8/validationfold9 and existing BenchMD-derived four-class mappings/data preprocessing. AdamW, BS64, BF16,8CPU threads per worker, at most100epochs. Each worker uses its allocated A100; two workers share each node/GPU with OS CPU scheduling. No model calculation on the login node.

## Stopping, checkpoint and candidate selection

Initialize global best validation Macro-F1=-1, best_epoch=0, bad_epochs=0. A strict increase in full-precision fold9 Macro-F1 simultaneously saves the complete best model state and resets bad_epochs. Equal/lower F1 increments bad_epochs. Stop at12 consecutive non-improvements or epoch100, then restore the recorded best checkpoint. At a patience stop, stop_epoch−best_epoch=12; at the epoch100 limit, restore the actual recorded best_epoch. No min_delta/delta_loss. This is the same policy verified in model/runs/main_v2/main_v2_valf1_earlystop_seed44 (best11, stop23).

Seed is part of the candidate tuple. Rank individual runs by descending best fold9 validation Macro-F1, with ascending task_key on exact ties. Use single-run ranking for stage parents and final selection. Do not average seeds, compare seed robustness, report seedSD, use ensembles, or choose by test. The final winner is selected across every freshly audited result in this campaign, not only the last-stage finalists.

Every epoch records actual PTB-XL online weighted train_loss plus epoch-end unweighted train_eval_loss, validation_loss and fold10 test_loss. The latter three share eval-mode/end-of-epoch CE semantics. Test loss is observation only: never supplied to stage ranking, patience reset or checkpoint selection. Repeated test access is disclosed, so this is not a new blind evaluation. No external test inference is part of the search.

## Frozen search scope to prepare

Same staged numerical search space as the previous search:

| Parameter | Values |
|---|---|
| Learning rate | 0.0001,0.0003,0.001 |
| Weight decay | 0.001,0.01,0.05 |
| V2 dropout | 0.1,0.2,0.3,0.4 |
| FFN width | 512,1024,2048 |
| CD loss weight | 2,5,9249/1383 |
| STTC loss weight | 2,5,9249/1630 |
| HYP loss weight | 2,9249/1942 |
| Normal loss weight | 1 |
| Seed candidates | 42 initially;43/44 on stage finalists, each ranked individually |

Sequential scope, not a full factorial search: nine fresh optimizer fits; dropout expansion of top two; FFN expansion of top two; seed candidate expansion of top two configurations; weight grid at the single-run winning HP; weight/seed expansion. Expected36distinct complete configurations and42or44fresh fits (depending on ratio baseline overlap). Previous results are not imported. Precise frozen semantics and task counts will be in plan.json/protocol.json after prepare and tests.

## Resources and provenance

Intended workers0/3 on allocation3646472/v330-001,1/4 on3648681/v330-004,2/5 on3649318/v330-008; one fixed six-slot roster bound by worker_placements.json. Each node at most2workers. On11:49CST all three allocations were RUNNING,32CPUs each, with only batch steps and no active numeric compute step or old search launcher. The shortest allocation had6h32remaining. Initial SSH authentication failed; user reconnected and the read-only retry succeeded. Both attempts are retained.

Reuse hypersearch_bench/sequential_search.py and sequential_search.slurm as the only scheduler/program+reproducible Bash entry. Native six-worker support and the new policy are being added with historical-default regression coverage. Do not re-use historical runtime-extension manifests or original attempts. Finalize report artifacts only after all fresh trials audit; successful delivery additionally requires six latest worker attempts and six actual Slurm steps completed/exit0. No completion claim from launcher exit0 alone.

All commands, source hashes, Chicago times, prepare/test/deployment/launch outcomes, actual node/step/attempt/progress, failures and retries: hypersearch_bench/logs/main_v2_valf1_earlystop_search_2026-12-07.log. Metadata locks cover short transactions only. Never duplicate a prepared campaign or a live worker; inspect pending/unknown receipts and actual state first. Preserve source snapshots and old experiment artifacts. No new email is part of this request.

## Completion and monitoring handoff

After one prepare and six actual worker launches, monitor only this campaign's state/trial_results/stage plans, current worker_attempts/attempt logs, current run progress/history/selection/manifest/failure and actual Slurm steps. Heartbeats older than180seconds require inspection of the current attempt/log/history, not automatic restart. Normal stage barriers and final_audit waiting are not failures; old completed attempts/steps are not current failures. Any resume must first reconcile receipts/claims/Slurm/processes and retain failures. Do not cancel a parent allocation or silently change frozen training/search parameters.

Completion requires state.stage=complete/failure=null; fresh_R1=9/imported_R1=0;36unique configurations;42or44fresh results according to the ratio-baseline overlap; strict single-run final selection over all results with task_key ties; selected seed a scalar; all selection/leaderboard/run_index/RESULTS/best-config artifact hashes match; six latest workers and worker_attempts completed/exit0; six actual steps COMPLETED0:0. Parent allocations may still be RUNNING. Final_audit alone is not completion.

Synchronize the lightweight complete new campaign, all new trial config/selection/history/manifest/source/log evidence, and only the newly selected best.pt (exclude last.pt; do not download every search checkpoint). Independently confirm selected checkpoint/config/source identity and stop/best history, plus the single-run maximum among all fresh results. Deliver the winning hyperparameters, four class weights, seed, best validation F1/epoch and stopping epoch, with local links to campaign best_config.yaml and RESULTS.md. Update existing READMEs with completed Chicago time, resource/attempt identities and reproducible commands. No test-driven reselection, new HPO, baseline retraining or new completion email is implied by this request. The old reports/email remain historical.

## Validated executable submission — registered before deployment

50 standard-library metadata/launcher regression tests passed with zero skips; Bash syntax passed. Tests include historical policies, strict F1/global-best restoration audits, observational loss fields, 42/44 result paths, all-run single-seed selection, duplicate slot/dispatch rejection, six concurrent claim processes and full completion identity. Frozen reviewed sources and test command are recorded in request.json and the task log. The earlier sandbox /dev/fd restriction was an environment failure; the same tests passed with local subprocess permissions. The model/trainer was not edited for this scheduler change; its prior26 actual CPU tests and completed23epoch retrain remain validation evidence.

Prepare once on the login node (metadata only; no Torch import), after verifying remote source hashes:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
cd "$ECG_PROJECT_ROOT"
python3 hypersearch_bench/sequential_search.py prepare --campaign hypersearch_bench/campaigns/main_v2_valf1_earlystop_search --fresh-r1 --base-config model/configs/main_v2_valf1_search.yaml --worker-placements hypersearch_bench/campaigns/main_v2_valf1_earlystop_search/worker_placements.json --data-dir "$ECG_PROJECT_ROOT/data_normalized_500hz"
```

Six one-time launches through the existing Bash entry. These commands are reproduction documentation, not instructions to resubmit an existing receipt:

```bash
export ECG_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_ACCOUNT=MCB25081 ECG_PARTITION=gpu-a100-small
export ECG_NATIVE_SIX_WORKERS=1 ECG_SHARED_ALLOCATION=0
unset ECG_RUNTIME_EXTENSION ECG_RUNTIME_EXTENSION_SHA256 ECG_LAUNCH_TOKEN
cd "$ECG_PROJECT_ROOT"
for worker in 0 1 2 3 4 5; do
  case "$worker" in 0|3) allocation=3646472;; 1|4) allocation=3648681;; 2|5) allocation=3649318;; esac
  bash hypersearch_bench/sequential_search.slurm --on-allocation "$allocation" worker --campaign hypersearch_bench/campaigns/main_v2_valf1_earlystop_search --worker-index "$worker" || break
done
```

Run the scheduler status command for metadata progress. Final Slurm exits must also be verified independently. A launch receipt is reserved and dispatched once; any pending/failed/unknown receipt requires reconciliation before recovery.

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

### First real completed-trial checks — 2026-12-07 12:01:46 America/Chicago

All six registered workers continue with fresh heartbeats and failure=null. Two fresh fits are already completed and audited. An independent replay confirmed trial_ab97a9780a8b66a00185 best_epoch5→stop_epoch17 and trial_68966358ef5b6d087e49 best_epoch7→stop_epoch19: both stop exactly12epochs after their strict global validation-F1 maximum. Their complete histories contain real train_loss/train_eval_loss/validation_loss/PTB test_loss every epoch; losses do not reset the F1 counter. All six workers have passed actual A100 batch64 BF16 preflight on their first fit; current-task preflight may temporarily be pending after a worker advances to its next fit. Full current identities and histories are summarized in launch_progress_verified.json and the task log.

The existing v2 heartbeat was updated and verified ACTIVE every5minutes for this new search only (monitor_activation.json). It will remain quiet on normal unchanged progress and deliver the final all-run single-seed selection after all six actual steps and artifact checks pass. No old baseline/patch task or old mail is restarted.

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
