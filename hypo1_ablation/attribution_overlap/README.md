# Input IG of full main_v2 and reciprocal occlusion of two retrained ablations

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

## Complete main_v2 input IG computation authorized 2026-12-08

The user authorized computing input IG before choosing the final example, lead, time window or visualization. The new `full-ig` mode uses the complete frozen seed44/epoch11 main_v2 checkpoint, not either retrained ablation. It retains all 12 leads and all 2500 input samples. The earlier C/T results below remain separate.

Reuse the 24 hash-selected Grad-CAM examples (three cohorts × four true classes × correct/error) and compute **all four fixed class log-odds targets** for those examples. For the larger quantitative sample, select up to50 records per cohort × true class × cached-prediction correctness, seed20261208, then compute true-class and cached-predicted-class targets (deduplicated for correct examples). Showcase examples outside this sample remain explicitly marked as presentation-only additions. Neither lead nor time window is selected before calculation. No new training, diagnostic segmentation, clinical review, bootstrap comparison or final figure selection is part of this first computation.

Both the original per-lead temporal-mean baseline and zero-standardized-input sensitivity baseline are computed. Targets and baselines remain fixed along each path. FP32 deterministic gradients, adaptive Gauss–Legendre128–1024 under alpha=t³, completeness residuals and doubled-node map checks follow the established numerical method. Unrequested target cells are missing values with an explicit validity mask, not zero-importance maps. Failed numerical checks remain visible.

The existing `run.slurm` remains the compute entry. The reproducible submission script (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/submit_full_ig_20261208.sh`) records the remote environment, original data location, one existing A100 allocation,8CPU, all parameters and log paths. Run from `hypo1_ablation` with a new run tag for any deliberate repeat:

```bash
bash attribution_overlap/logs/submit_full_ig_20261208.sh test
bash attribution_overlap/logs/submit_full_ig_20261208.sh pilot v1
# Run main only after reviewing pilot identity and numerical checks.
bash attribution_overlap/logs/submit_full_ig_20261208.sh main v1
```

Environment overrides in that script support a different authenticated SSH session, allocation, remote root, data location and Python. The script refuses to overlap an active step or overwrite an output run. For a new run, replace `v1` with an unused tag. The earlier full analysis plan (external artifact, not included in the Git release: `model/reports/main_v2_input_ig_plan_20261208.md`) remains context; the present user instruction prioritizes reusable numeric outputs and defers final visualization choices.

**Completed:** Slurm steps3649318.22 (18 tests), .23 (24-record pilot), and .24 (main) all COMPLETED/0:0. Main finished2026-12-08 09:12:58UTC; all results are synchronized locally. [Chinese computation report and reading guide](FULL_INPUT_IG_RESULTS_ZH.md) documents1221 records (1200 quantitative plus21 showcase-only),3786 raw input IG maps and complete lead/time coverage. All3786 primary completeness checks pass. The separate192 doubled-node checks retain5 completeness failures despite small spatial differences; these are not hidden or described as all-pass. One non-showcase Georgia record changes predicted class in FP32 versus the cached BF16 prediction, with both predictions incorrect; targets remain fixed to the original sampling protocol and the record is flagged.

Independent audit (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_input_ig_main_v1_independent_audit.json`) verified242 manifest files twice, all sparse missing-target NaNs/masks, sample selection, original24 showcase IDs, raw-to-patch/lead aggregation and saved endpoints. Full numeric results (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/main_v2_input_ig_v1`), execution log (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_ig_main_20261208T090700Z_51891.log`), and Slurm receipt (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_ig_final_slurm_status_20261208.log`) are retained. Final visual selections, cross-institution attribution statistics and clinical interpretation remain separate subsequent work.

## Earlier retrained-ablation analysis

Task authorized 2026-12-08: compare the CNN model (no Transformer encoder) with the Transformer model (no CNN/BN/GELU/SE fusion). Both retain the convolutional independent patch encoder. Internal saved-data keys are `C` and `T`, respectively. Existing seed44 checkpoints remain frozen; this analysis does not retrain, run CKA, or implement double-module ablation.

**Completed:** main inference `3649318.20` and reviewed report `3649318.21`, both exit0; 1,536 selected ECGs across three cohorts. Read [the Chinese findings and limitations](RESULTS_ZH.md), the generated report (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/RESULTS.md`), and the independent audit (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/independent_main_audit.json`). Results support partial transferable input sensitivity, with class and intervention dependence; they do not establish CNN/Transformer redundancy. The primary interpolation probability analysis exceeds random but underperforms own rankings and has no demonstrated advantage over amplitude rankings at the class-balanced cohort level.

One analysis program `analyze.py` uses frozen bundle model/data utilities. `run.slurm` records commands, resources, environment, job/step and exit status; every run snapshots sources and verifies the original bundle and data byte hashes. Results use new run IDs; old failures and retries remain present.

## Explicit curve labels (2026-12-08)

Each panel keeps the prediction model fixed. The four lines select patches using CNN signed IG, Transformer signed IG, random order, or amplitude, respectively. A CNN prediction panel therefore asks whether Transformer-selected patches also affect the CNN model; a Transformer prediction panel asks the reverse. The figure labels now name the selecting model and the predicting model explicitly. Blue consistently denotes CNN-selected patches and orange denotes Transformer-selected patches, so the Transformer panel's colors differ from the old own/cross color convention.

Presentation-only replay uses the same `analyze.py`, reading the existing `curves.csv`; it does not recompute inference, attribution, statistics, or sample selection:

```bash
bash attribution_overlap/render_labels.sh
```

The local Bash wrapper uses one CPU and no GPU, an isolated temporary Python environment with Matplotlib 3.10.7, and logs the exact command, environment, source/input/output hashes, start/end times, PID and exit status in `logs/render_labels_*.log`. `REPLAY_BASE_PYTHON` and `REPLAY_VENV` may override the documented local defaults. The resulting figures are `runs/ig_overlap_v1/figures/reciprocal_occlusion_full_names.{png,pdf}` and the focused `reciprocal_occlusion_ptb_cnn_full_names.{png,pdf}`. Both PNGs were visually checked. All 62 files bound by the original manifest still match their hashes; the four added presentation files are hashed in the new log and do not replace the archived report or its delivery record.

At 10% masking in the PTB-XL CNN panel, the saved probability decreases are 0.07382779 for CNN-selected patches, 0.04139015 for Transformer-selected patches, 0.00418956 for random patches, and 0.05303410 for amplitude-selected patches. These are equal-class-weighted means, not accuracy changes. The transferred selection affects the CNN model more than random selection but less than CNN's own ranking or amplitude selection at this point; this is limited evidence for shared time-region sensitivity, not proof of module redundancy.

## Fixed analysis choices

- Align C/T caches against original data/labels/record IDs/groups/primary masks. All-cohort cache agreement covers PTB1798, Chapman8795, Georgia8486; Georgia excludes the original58 nonprimary records.
- IG/occlusion use up to128 records per true class per cohort selected by lowest SHA256(seed:cohort:record_id), seed20261208. Include errors/disagreements. Overall sampled estimates describe this class-balanced record sample, not original disease prevalence. PTB folds1–8 trained checkpoints, fold9 selected them; the three previously observed test cohorts are exploratory analysis data.
- Fix each record's true class in both models and all perturbations. Score is true-class logit minus logsumexp of other logits (log odds); probability is reported alongside margin. Do not divide by near-zero scores or clip negative drops.
- IG primary baseline is each original lead's temporal mean, detached and fixed along the entire path. Zero-standardized-input is a sensitivity baseline. Neither is a physiological reference ECG. Save full signed12×2500 IG, signed sums and sums of absolute IG on12×100 patches.
- FP32/eval, frozen parameters, deterministic algorithms, no TF32, MHA fastpath disabled, math SDPA only. Compare normal and gradient forward, repeated gradients, batch independence and directional finite differences. Compare FP32 predictions against frozen BF16 cache without changing attribution targets.
- Gauss–Legendre128 nodes under alpha=t³ reparameterization (weights include3t²); main-run individual failures refine to256/512/1024. Completeness criterion abs(sumIG - scoreDelta) <=0.01+0.01abs(scoreDelta). Save unresolved errors rather than silently dropping records. Fixed first4 hashed records/class/cohort have doubled-node map convergence checks. Pilot_v1 direct-alpha quadrature had9/64 completeness failures at512 nodes; alpha=t³ concentrates nodes near the baseline without changing the integral. Pilot_v2 passed64/64 completeness checks and12 numerical tests before main execution. Parameter changes were motivated by numerical convergence, not desired overlap; both pilots remain available.
- Spatial similarity uses per-record Spearman/top10%/top20% of sums of absolute IG over25 raw samples; signed cosine separately. Constants/zero norms are undefined. Stable feature-index tie handling is explicit. Same-class mismatched-record comparisons provide a descriptive control for shared class/position structure; no inferential CI is reported because source-only resampling does not model crossed source/target dependence. Single-seed data cannot supply same-architecture cross-seed controls. On the fixed4/class/cohort audit subset, additionally compare fresh random-parameter models and expected IG averaged over four fixed training ECG references (one per class selected by hash); all reference IDs and maps are saved. These are sensitivity diagnostics, not assumed pass conditions.
- Occlusion orders: descending signed-support C/T, descending absolute C/T, low-absolute C/T, raw amplitude,10 reproducible random permutations. Mask all12 leads at the same raw25-sample time patches at0/5/10/20/30/40%. Signed-support rankings can include negative evidence at large budgets; retain resulting negative drops.
- Primary replacement interpolates each contiguous selected run between unmasked endpoints; at boundaries extend the nearest unmasked endpoint. Sensitivity replacement uses the original fixed per-lead mean. Both recipients see exactly the same masks. Random controls match masked count, not number of contiguous runs; different intervention geometry remains a limitation.
- Report cross-minus-random and cross-minus-own deletion areas within recipient (probability and margin), not cross-model raw-gradient/score magnitude as equal contribution. Class-stratified patient-cluster bootstrap for PTB/Chapman and record bootstrap for Georgia; nominal95%CI,1000 draws, conditional on fitted seed44 and deterministic selected sample, not uncertainty across model training or the subsampling procedure.

## Timestamp correlations requested 2026-12-08

The supplementary `correlate` command reads the saved input IG for the same 1,536 records and two frozen retrained ablation models. It uses the original primary per-lead-mean reference and the same record's true-class log-odds attribution in both models. There is no new training, inference, masking, or sample selection.

- At each of the 2,500 timestamps, signed contribution is the sum of signed IG across all 12 leads. Absolute importance is the sum of the absolute IG across all 12 leads, **not** the absolute value after summing leads.
- Each record supplies two aligned 2,500-element vectors. Pearson measures their linear association; Spearman measures rank association, with average ranks for ties. Correlations are computed separately for every ECG before averaging within class and giving the four class means equal weight. Constant vectors have undefined correlation and valid counts are reported.
- The corresponding 100-patch correlations use the existing saved signed/absolute patch arrays and sum leads. These reproduce the selection granularity of the occlusion analysis. The absolute-patch Spearman summary is checked against the previously saved result, including its bootstrap interval.
- Uncertainty reuses the original patient class-signature stratified cluster bootstrap (1,000 draws; Georgia record clusters). It does not treat the 2,500 autocorrelated timestamps as independent observations and does not report the usual iid correlation p-values. Completeness failures remain identified; the main analysis retains them and a separate sensitivity result excludes affected records.
- Signed lead aggregation can cancel contributions of opposite sign. Absolute correlation describes the locations of large attribution, not supporting versus opposing evidence. Neither correlation establishes agreement in absolute score magnitude, shared physiological features, or redundancy of modules inside the original serial model.

```bash
bash attribution_overlap/run_correlations.sh
```

The Bash wrapper uses one local CPU and no GPU, records the Python/NumPy/Pandas environment and checksums, and verifies all original manifest-bound files after execution. Override `CORRELATION_PYTHON` for another environment with NumPy and Pandas. Inputs are the original `plan.json`, `summary.json`, and each cohort's `input_ig.npy` and `numerical.npz`. New outputs in the existing run are `timestamp_correlations_summary.json`, `timestamp_correlations_per_record.csv`, and `TIMESTAMP_CORRELATIONS_ZH.md`; they are not substitutions for the original report. Logs are retained in `logs/timestamp_correlations_*.log`.

Definitions: [Pearson correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html), [Spearman rank correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html). These references define the statistics; this supplementary implementation uses NumPy for Pearson and Pandas average-tie ranks for Spearman.

**Completed:** local PID38913, `logs/timestamp_correlations_20261208T073053Z_38913.log`, exit0. All 1,536 records are valid for every primary coefficient: 512 per cohort, four classes and1,000 valid bootstrap draws. Timestamp/patch correlation results and intervals (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/TIMESTAMP_CORRELATIONS_ZH.md`) show absolute timestamp Spearman0.4018–0.4638 versus signed timestamp Spearman0.0808–0.0904. Pearson checks against `np.corrcoef` passed48 fixed comparisons (maximum absolute error3.33e-16); the old patch Spearman summaries/intervals reproduce within4.44e-16. Excluding the one affected mean-baseline IG record changes the timestamp macro means by at most0.000368. The first Bash launch failed before computation because process-substitution logging was unavailable in the sandbox; its failure receipt is preserved, and the successful retry uses direct file logging. All62 original manifest files retain their hashes.

## Focused CNN benchmark requested 2026-12-08

Keep the CNN ablation model fixed as the prediction model and compare just two patch-selection strategies: the CNN's signed-support IG ranking and the Transformer's signed-support IG ranking. At every masking budget, both strategies remove the same number of original ECG time patches, use the same linear-interpolation replacement, and feed the resulting complete ECG to that same CNN model. IG only supplies the two rankings in this benchmark. The paired probability-drop comparison answers whether Transformer-selected regions affect the CNN model as much as CNN-selected regions; it does not by itself test identical physiological features or architectural equivalence.

```bash
REPLAY_VIEW=cnn-benchmark bash attribution_overlap/render_labels.sh
```

This renders the existing CSV with only the two relevant lines, one figure per cohort: `figures/cnn_region_benchmark_test.{png,pdf}`, `cnn_region_benchmark_chapman_shaoxing.{png,pdf}`, and `cnn_region_benchmark_georgia.{png,pdf}` in the existing run. The original four-strategy results remain available. No inference, statistics, ranking, or masking policy changed. The local replay completed with exit0 in `logs/render_labels_20261208T074423Z_40237.log`; source/input/output hashes are recorded and all62 original manifest files remain unchanged. The focused PTB figure was visually checked.

Across the0–40% masking range, saved CNN probability AOPC (CNN-selected versus Transformer-selected regions) is0.1073 versus0.0596 for PTB,0.0983 versus0.0604 for Chapman, and0.0919 versus0.0602 for Georgia. The paired Transformer-selected-minus-CNN-selected95% intervals are below zero in all three cohorts. Thus the transferred regions affect the CNN, but their overall effect is smaller in this experiment; this is not an equivalence finding.

## Visualizing the saved lead-by-patch overlap (2026-12-08)

The lightweight `plot-attribution` command visualizes the existing mean-baseline absolute input IG. It compares the two independently retrained ablations' input attributions to the same true-class log-odds target, not hidden features, attention weights, or classification outputs. It retains the four previously selected first-hash examples (one per true class, including incorrect predictions); examples are not selected for large similarity and are not estimates of cohort-average similarity.

```bash
REPLAY_VIEW=attribution-overlap ATTRIBUTION_COHORT=test bash attribution_overlap/render_labels.sh
```

The wrapper uses one local CPU and no GPU. `ATTRIBUTION_COHORT` also accepts `chapman_shaoxing` or `georgia`. No training, inference, sample reselection or cohort-statistic recalculation occurs. Inputs are the original manifest-bound `summary.json`, `per_record.csv`, and the selected cohort's `numerical.npz`. Outputs in the existing run are:

- `figures/attribution_overlap_rank_test.{png,pdf}`: four ECG rows, columns CNN ranks, Transformer ranks, and top10% membership. Axes are 0–5 seconds and the 12 leads; each cell is one lead and one 50 ms patch. Each entire 1,200-cell absolute attribution map is ranked jointly, with average ranks for ties, then scaled as `100*(rank-1)/1199`. The common color scale shows relative importance ordering, not equal attribution magnitudes.
- The third column selects exactly 120 cells per model by descending saved absolute IG, with stable flattened lead-major index tie breaking. Gray means neither, blue CNN only, orange Transformer only, and purple both. Reported overlap is intersection divided by120, not Jaccard or fraction of the entire ECG. Spearman and overlap are checked against the original per-record CSV.
- `figures/attribution_overlap_magnitude_test.{png,pdf}`: the same examples with each absolute IG map independently L1 normalized, expressed as each cell's percentage of total absolute IG. All eight maps share one color range. This reference preserves differences in attribution concentration that the rank plot does not show; it is not a plot of raw IG amplitudes.
- `attribution_overlap_visualization_test.json`: selection, targets/predictions, verified per-example metrics and common-cell indices, exact definitions, input/source/output hashes, environment, command and timestamps.

Completed with exit0 in `logs/render_labels_20261208T075415Z_41182.log` (PID41182). This final replay clarifies that the retained patch encoders have the same architecture, not shared trained weights; the earlier successful render log `render_labels_20261208T075307Z_41023.log` is retained. Both final PNGs were visually checked. The four PTB examples have Spearman0.5607,0.5337,0.6192,0.6826 and common top10 counts66,52,44,63 out of120. All62 original manifest-bound files remain unchanged. These figures illustrate overlap in absolute input importance, not agreement in signed evidence or proof of module redundancy.

## Reproduce

From the bundle, set `HYPO1_PROJECT_ROOT`, `HYPO1_PYTHON` and external data location. Reference Python3.11/Torch2.8 environment includes NumPy/SciPy/Matplotlib/scikit-learn; package versions and SHA256 are recorded per run.

```bash
export HYPO1_PROJECT_ROOT=/absolute/path/to/hypo1_ablation
export HYPO1_PYTHON=/absolute/path/to/python
bash attribution_overlap/run.slurm test --device cpu
# Run on an allocated A100,8CPU,4h (do not use a login node for computation):
bash attribution_overlap/run.slurm run --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$HYPO1_PROJECT_ROOT/attribution_overlap/runs/NEW_RUN_ID" --max-steps 1024
# Or sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION ... run.slurm ...
# Rebuild reports from saved numbers, no new model inference:
bash attribution_overlap/run.slurm report --device cpu \
  --output "$HYPO1_PROJECT_ROOT/attribution_overlap/runs/ig_overlap_v1"
```

Main outputs: plan/status/source snapshots, input/bundle hashes, audit.json, full_cache_agreement.json; percohort selected records/inputs, input_ig.npy and numerical.npz; generated summary/per-record/curve tables, RESULTS.md and figures. `manifest.json` binds result bytes. A completed computation is not automatically evidence for redundancy; inspect convergence, controls and each class/recipient direction before interpretation.

Report replay first verifies the existing manifest, archives the previous report and manifest, and snapshots replay code/environment/job identity in `report_revisions/`. Main numerical outputs and original inference source snapshots remain unchanged. The original report is preserved even when later review improves presentation or statistical caveats. Main integration retained2/6144 unresolved completeness checks; independent exclusion sensitivity is saved alongside the main audit and does not replace the all-record results. All12 numerical tests passed; pilot_v1's initial numerical failures and the corrected pilot_v2 are retained.

Completion delivery record (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/completion_delivery.json`) binds the final report, audit and program hashes to actual job IDs, statuses, environment and output locations. The full local execution history and exact main/report Bash command receipts are in `logs/`.

Methods: [IG](https://proceedings.mlr.press/v70/sundararajan17a.html), [saliency sanity checks](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html). Detailed initial reasoning: ../../model/reports/cnn_transformer_redundancy_plan_2026-12-07.md.
