# Hyperparameter search benchmark

## Current reproducible V2 collection: 43 training runs

The [43-run archive](campaigns/main_v2_valf1_43_runs/README.md) is the current entry for this task: **42 completed fresh HPO trials plus one earlier compatible validation-F1 retraining**, covering37 parameter/class-weight configurations and890 epochs. It preserves the original experiments and their separate selection records.

- [All43 parameter sets and validation Macro-F1](campaigns/main_v2_valf1_43_runs/reports/SUMMARY.md), [CSV](campaigns/main_v2_valf1_43_runs/reports/leaderboard.csv), [portable run index](campaigns/main_v2_valf1_43_runs/run_index.json).
- Current user-designated best: **0.4954673944381526, seed44**, best epoch11 / stop epoch23; [best_hyperpara](campaigns/main_v2_valf1_43_runs/best/best_hyperpara.yaml) and [hyper_best_checkpoint](campaigns/main_v2_valf1_43_runs/best/hyper_best_checkpoint.pt).
- Each run contains original config/history/selection/manifest/environment/initialization, source snapshot, attempt logs and best checkpoint. All43 weight payloads are stored in the remote archive and excluded from Git; metadata can be cloned separately.
- [One Bash entry](reproduce_v2_43.slurm), [archive/report manager](v2_training_archive.py). Verification/reporting uses one CPU and no model libraries. Explicit future replay uses3nodes x2tasks,8CPU/task, unchanged configurations and new output directories.

```bash
# From repository root; no training is launched:
bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
bash hypersearch_bench/reproduce_v2_43.slurm report --checkpoints none
# For a metadata-only local mirror:
bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints available
```

The archive README documents data licenses/hashes, environment, original provenance, fixed43-candidate replay and CUDA reproducibility limits. The original42-run search below remains its frozen within-campaign result; it is not the best across the43-run collection.

## Current main model V2 search

The fresh **validation Macro-F1 early-stopping search is completed**:42fresh runs/36configurations; winner seed42, fold9 Macro-F1 0.4876561625628975, best epoch3 and stop epoch15. See [completed campaign](campaigns/main_v2_valf1_earlystop_search/README.md) and [loss curves](campaigns/main_v2_valf1_earlystop_search/winner_training.png). The train-loss search described below is historical.

## Historical train-loss V2 search

The current full V2 search restarts from scratch under the user's corrected **train-loss stopping rule**: any strict new minimum resets patience,12consecutive epochs without a decrease stops training, maximum100epochs, and **no delta threshold**. Validation Macro-F1 selects checkpoints (earlier epoch on ties) and ranks candidates. See [current campaign](campaigns/main_v2_loss_earlystop_search/README.md) for the36configurations/42or44fresh fits, resources, commands and current status.

The preceding [V2 search](campaigns/main_v2_sequential_search/README.md) used Macro-F1 early stopping. Its completed results and source snapshots remain historical; none are imported into the current search. Historical configurations require their frozen trainer snapshots for actual replay and are intentionally rejected by the current training entry. The report below describes the historical D256/W2 search, not the current V2 restart.

## Historical D256/W2 search

This directory reconstructs the completed validation-only hyperparameter search and records how to replay its selected candidates. The selected model is the **single-scale D256/W2** model: 100 patch tokens, 50 fixed pairs, 4 attention heads, 2 encoder layers, CLS plus max pooling.

## Rebuild the existing report

From the repository root:

```bash
bash hypersearch_bench/benchmark.slurm
```

The report requires **Python 3.9 or newer, standard library only**. It does not need PyTorch, normalized ECG data, a GPU, or test predictions. Inputs are frozen campaign records and the canonical historical trial metadata in `model/runs/d256_w2/`; no old `models/` or `3_benchmarking/` directory is read. Run from another working directory by supplying the absolute script location; the repository root is inferred from that script.

To also verify the three selected checkpoint files:

```bash
bash hypersearch_bench/benchmark.slurm --verify-checkpoints
```

Outputs are `reports/current/d256_w2_hyperparameter_benchmark.{json,md}`, `_configs.csv`, `_trials.csv`, and `run_index.csv`. Every invocation has a separate `logs/report_<UTC>_<PID>.log` recording the exact command, environment, program/protocol hashes, job/step, start/end, checks, and exit status. A failed attempt does not overwrite an earlier log. Slurm defaults request one CPU, 2 GB and 15 minutes; provide your site account/CPU partition and export `PROJECT_DIR` when submitting, as shown in `benchmark.slurm`.

The original report, CSVs and Excel workbook are preserved byte-for-byte in `reports/historical/`. The original Excel builder and aggregation sources remain in `campaigns/report_original_source/`; the portable report command regenerates JSON/CSV/Markdown, not the historical Excel presentation. Excel is supplementary; all scientific report values can be rebuilt without its original proprietary rendering dependency.

## Counts and selection

- **36 unique complete configurations, 42 independent configuration × seed trainings, 1,195 epochs.**
- Model/optimizer search: 19 configurations, 23 fits. Loss-weight search: 18 configurations, 19 additional fits.
- These stages share one complete configuration. Three baseline rows in the loss-weight stage refer to already-completed seeds 42/43/44, so 45 source rows reduce to 42 trainings.
- `run_index.csv` deliberately retains all 45 references, with `is_reused_reference` and `reused_from_run_id`; the report's training table contains only 42 unique runs.
- All 36 configurations have seed 42. Only three have seeds 42/43/44. Initial screening is shown separately from the final three-seed mean ranking; missing seeds are never replaced with zeros.
- Training uses PTB-XL folds 1–8 and selection uses fold 9. No test/external score enters this benchmark.

The selected configuration is `weights_5a508720514921fd`: lr `0.0003`, weight decay `0.01`, dropout `0.3`, FFN `2048`, class weights Normal/CD/STTC/HYP `[1, 5, 2, 9249/1942]`. Its three-seed validation Macro-F1 is **0.482928460473336**, sample SD **0.024862869223064875**. SD is not a confidence interval. All three checkpoints are retained; no best-seed selection is performed. The search is sequential, not a full joint factorial grid or proof of a global optimum.

The full frozen search space, stages, initialization, weighted loss reduction, stopping/selection rules and reporting limits are in `protocol.yaml` (JSON-valid YAML). Actual stage decisions and tie-breaking evidence are in the original `*_plan.json` and `*_selection.json` files under each campaign's `frozen/` directory. The same protocol distinguishes early-stopping patience from checkpoint selection: patience resets only beyond `min_delta`, whereas the best checkpoint follows any strict increase in validation Macro-F1.

## Run, source and log provenance

Canonical trial artifacts live only in `model/runs/d256_w2/<original_trial_id>/legacy/`; their original bytes and run fingerprints are unchanged. `campaigns/trial_artifacts.json` maps each original metadata path to its canonical location and SHA256. `campaigns/migration_manifest.json` does the same for copied campaign records, source snapshots, original reports, and logs.

`campaigns/log_index.json` maps all 42 completed trainings to the original shared execution log, its SHA256, **1-based inclusive start/end line numbers**, stage, timestamps and Slurm job/step. Whole shared logs are preserved, rather than fabricated per-trial training logs. The model/optimizer campaign's `attempts/` also preserves startup failures, diagnostics and retry history; these are not counted as training runs. Successful search steps were **3646472.6** and **3646472.7**; failed startup/diagnostic steps were **3646472.4/.5**.

Reconstruction verifies frozen metadata hashes, each recorded history length, the true earliest maximum-scoring epoch, complete shared-log references and all repeated-reference identities. With `--verify-checkpoints`, it additionally verifies the three final checkpoint hashes. Default metadata-only reconstruction does not claim checkpoint bytes were verified. Original source paths remain in historical records; relocation is explained by mappings, never by editing old provenance.

## Replay the historical candidate fits

The export below creates configurations and a command list; **it does not start training**:

```bash
bash hypersearch_bench/benchmark.slurm \
  --export-replay hypersearch_bench/campaigns/fixed_candidate_replay
```

The exported 42 YAML files use the shared `model/train.py` schema and preserve each historical fit's hyperparameters, loss weights, seed, batch, epochs, patience, precision and data identity. A `replay_manifest.json` maps every config to the original run; `run_replay.sh` invokes the common training entry with distinct new run IDs. Historical results are never overwritten or renamed as new training.

This is a **retrospective fixed-candidate replay**. It trains exactly the original 42 candidate/seed pairs; it does not pick new R2/R3 parents from newly generated scores. Such a fresh adaptive search is a different campaign. No additional hyperparameter-search training has been launched during migration; the authorized six new BiLSTM/ResNet trainings belong to `baseline_bench/`.

To run the exported command list later, obtain a suitable one-GPU CUDA/BF16 allocation with eight CPU threads and the locked training environment, then set `PROJECT_DIR`, `DATA_DIR` and optionally `PYTHON_BIN` and run the exported Bash script. Data acquisition and environment setup are governed by the root and model READMEs. The old search source snapshots remain audit evidence; their historical hardcoded paths and fingerprints are not the portable execution interface.

## Verified scope

The migrated metadata reproduce the original counts, all 36 configuration rows, all 42 training scores, stage decisions, final means/SDs and selected configuration exactly. The log retains the independent comparison. Metadata-only reconstruction was also exercised from a temporary relocated repository containing **only the new directories**, without checkpoint files or old source directories. Checkpoint hash verification passed separately on the actual three selected files. New training and checkpoint inference are separate verification levels and are not implied by this report reconstruction.


2026-12-07 02:23 America/Chicago: user-authorized third A100 worker now runs on v330-008, step3649318.0, alongside unchanged3646472.19/3648681.14 for the corrected V2 train-loss HPO. See hypersearch_bench/campaigns/main_v2_loss_earlystop_search/README.md, runtime_extensions/worker2_v1/deployment.json and the existing restart log for the exact entry, source hashes and32 passing compatibility tests. Only pending-task execution capacity changed; model/training/search rules remain frozen. Monitor and completion-email gates include all three workers. No new test-set evaluation.


2026-12-07 02:46 America/Chicago: corrected Main V2 train-loss HPO now has two worker slots per A100 node (six total): 0/3 on3646472,1/4 on3648681,2/5 on3649318. Existing workers/trials remain intact; source-pinned helpers345_v1 preserve frozen protocol and task identities. All39scheduler regressions passed. See hypersearch_bench/campaigns/main_v2_loss_earlystop_search/README.md and runtime_extensions/workers345_v1/deployment.json for exact steps/commands/provenance. Completion monitoring/email now require all six workers to succeed; phase waiting is normal. No new test evaluation.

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


<!-- V2_43_ARCHIVE_DELIVERED_20261207 -->
## 43-run archive delivery — 2026-12-07T13:00:58.923409-06:00

Archive completed at `campaigns/main_v2_valf1_43_runs` locally and on TACC. Remote metadata audit passed for43runs/37configurations/890epochs; all43 original best checkpoints plus the designated-best alias were copied and SHA256-verified. Final10 portability/integrity tests passed with0skips. The README includes the fixed43-candidate replay command for3nodes x2tasks; it was not submitted. No retraining, inference, email or original-campaign rewrite occurred.

Evidence: [delivery record](campaigns/main_v2_valf1_43_runs/delivery/completion.json), [validation](campaigns/main_v2_valf1_43_runs/delivery/validation.json), [execution log](logs/main_v2_43_archive_2026-12-07.log). Archive manifest SHA256 `04bf3ee71e588672e2a52346842c4d1377030e283b3e1470bcf494bb7625df4b`. The local copy mirrors every metadata file and reuses the2already available unique checkpoints; remaining41weights are kept remotely. New GPU replay remains unexecuted; actual archived training sources/configurations/weights are verified and required input-data hashes are recorded, while future CUDA/BF16 retraining is not promised bit-identical.
<!-- END_V2_43_ARCHIVE_DELIVERED_20261207 -->


<!-- BEST_PTBXL_LOSS_FIGURE_20261207 -->
## Designated-best PTB-XL loss curves — 2026-12-07

[PNG figure](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss.png), [vector SVG](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss.svg), and [source/plot metadata](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss.json) use the designated best `run_043` / `main_v2_valf1_earlystop_seed44` (validation Macro-F1 0.4954673944381526). All 23 recorded epochs are shown. The sole dashed vertical line is the actual early stop at epoch 23; checkpoint selection was epoch 11, followed by 12 epochs without a strict global validation-F1 increase.

Blue = train_eval_loss, green = test_loss (PTB fold 10), orange = validation_loss (fold 9). All three are ordinary unweighted cross-entropy in eval mode at each epoch end; the separate online weighted training objective is not plotted. The test curve is observational only. No smoothing, retraining, or inference was performed. Title `PTB-XL`, clear axes/ticks, no legend or explanatory text inside the image; alternating hollow markers distinguish nearly overlapping test/validation observations.

Reproduce from the repository root with one CPU, Python + ReportLab and Poppler (`pdftoppm`):

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh
```

On another machine set these two environment variables to its Python and Poppler executables. The script accepts `--archive` for a relocated archive. Provenance checks and independent visual review passed. Completed at 2026-12-07 13:03:55 America/Chicago. Execution log: `logs/best_ptbxl_loss_20261207T190354Z_83968.log`. Source history SHA256 `33390df2aecbb67506f3dd72abf8051e07b93edc3ad9bc6c5967f72b236adcb9`; image SHA256 `2e35f6e03fa9a3c63982bef16122f5458767159553303838debb6ba8b5832faf`. These are supplemental derived figures; frozen archive manifests and training inputs remain unchanged.
<!-- END_BEST_PTBXL_LOSS_FIGURE_20261207 -->

<!-- BEST_PTBXL_LOSS_PAPER_20261208 -->
## Main V2 loss figure for a conference paper — 2026-12-08

[600-dpi PNG](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper.png), [vector PDF](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper.pdf), [editable SVG](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper.svg), [English paper caption](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper_caption.md), [numerical provenance](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper.json), and [independent QA](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_loss_paper_qa.json).

The figure uses the current designated main V2 model, `run_043` / `main_v2_valf1_earlystop_seed44`, identified by `model/configs/best_hyperpara.selection.json`. The archived and original histories are byte-identical (SHA256 `33390df2aecbb67506f3dd72abf8051e07b93edc3ad9bc6c5967f72b236adcb9`). All 23 epochs and 69 recorded loss values are plotted without smoothing. Training uses PTB-XL folds 1–8 (14,204 records), validation uses fold 9 (1,787), and test uses fold 10 (1,798).

The three curves use `train_eval_loss`, `validation_loss`, and `test_loss`: ordinary unweighted cross-entropy in evaluation mode, using the same end-of-epoch checkpoint for all splits. The separate saved `train_loss` is the online, class-weighted optimization objective and is not plotted. Test loss was observed each epoch for diagnostics, but was not used for selection or early stopping. The dotted line marks the selected checkpoint at epoch 11 (validation macro-F1 0.4954673944381526). The dashed line marks the actual stop at epoch 23, after 12 consecutive epochs without a strict global improvement in validation macro-F1; the epoch-11 checkpoint was restored. This criterion is not minimum loss: validation and test cross-entropy are lowest at epoch 4.

The paper layout is 7.2 × 3.4 inches for two-column placement, with 8.5–9 pt serif text, distinct line styles and markers, a legend, and explicit epoch annotations. PNG is 4320 × 2040 pixels at 600 dpi, rendered from the vector PDF, which embeds the TrueType font. Reuse the existing entry with `--paper`; the original unannotated figure remains a separate output. No training, inference, GPU allocation, or scheduler submission is required (one local CPU, Python 3.9+, ReportLab, and Poppler).

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh --paper
```

On another machine, set the executable paths accordingly and optionally pass `--font /path/to/serif.ttf` and `--archive /path/to/main_v2_valf1_43_runs`. The script checks frozen archive identities, replays strict F1 stopping, checks all 69 finite observations and plot limits, verifies PNG dimensions and required labels, and verifies that no input changed. Numerical and rendered-PDF review results are stored in the QA file. Execution commands, software versions, input/output hashes, timing, progress, and exit status are recorded in `logs/best_ptbxl_loss_20261209T002148Z_*.log`; preflight and delivery status are recorded in `logs/main_v2_loss_paper_20261208_provenance.json` and the corresponding sync log/receipt.
<!-- END_BEST_PTBXL_LOSS_PAPER_20261208 -->

<!-- BEST_PTBXL_TRAINING_METRICS_PAPER_20261208 -->
## Train/validation loss and macro-F1 paper figure — 2026-12-08

The revised two-panel figure is [600-dpi PNG](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper.png), [vector PDF](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper.pdf), and [editable SVG](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper.svg). [English caption](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper_caption.md), [exact plotted values and provenance](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper.json), and [independent QA](campaigns/main_v2_valf1_43_runs/reports/best_ptbxl_training_metrics_paper_qa.json) accompany the figure.

The source remains the designated seed-44 `run_043` history (23 epochs; SHA256 `33390df2aecbb67506f3dd72abf8051e07b93edc3ad9bc6c5967f72b236adcb9`). Panel (a) plots `train_eval_loss` and `validation_loss`, both unweighted cross-entropy evaluated using each epoch-end model. Panel (b) plots the saved `train_macro_f1` and `validation_macro_f1`. Training macro-F1 is pooled from online, training-mode predictions during parameter updates; validation macro-F1 uses the epoch-end model in evaluation mode. The figure explicitly labels training as `Train (eval)` for loss and `Train (online)` for F1. Evaluation-mode training F1 was not saved and is not inferred or reconstructed. Macro-F1 is the arithmetic mean across four fixed classes with zero-division set to zero. Frozen implementation: `source_snapshot/model/common/protocol.py` (training loop lines 593–624, evaluation lines 258–260, metrics lines 244–250) and `source_snapshot/model/train.py` (logging lines 468–473, loss-only diagnostics lines 263–266) within `model/runs/main_v2/main_v2_valf1_earlystop_seed44`.

Training uses folds 1–8 and validation uses fold 9. All 92 recorded observations are plotted without smoothing; the test set is not included in this revision. Both panels mark the best validation macro-F1 checkpoint at epoch 11 (0.4954673944381526) and early stopping at epoch 23 (strict global validation-F1 improvement, patience 12). These markers refer to macro-F1 selection, not minimum loss. The layout is 7.2 × 3.4 inches, with embedded serif text and a 4320 × 2040 PNG rendered from the vector PDF. Prior figures remain available.

Reproduce with the same one-CPU Bash entry; Python 3.9+, ReportLab, Poppler, and a serif TrueType font are required. No model computation or scheduler submission occurs:

```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash hypersearch_bench/plot_best_ptbxl_loss.sh --paper --metrics
```

Change executable paths and optionally use `--font` / `--archive` on another machine. Numerical/source, rendered PDF, font, SVG coordinate and visual checks are recorded in the QA JSON. Render logs are `logs/best_ptbxl_loss_20261209T002946Z_*.log` (initial) and `logs/best_ptbxl_loss_20261209T003047Z_*.log` (final caption clarification, unchanged plotted values and image). Task provenance and delivery logs use the prefix `logs/main_v2_training_metrics_paper_20261208`. They record commands, environment, hashes, timing, errors and exit status.
<!-- END_BEST_PTBXL_TRAINING_METRICS_PAPER_20261208 -->
