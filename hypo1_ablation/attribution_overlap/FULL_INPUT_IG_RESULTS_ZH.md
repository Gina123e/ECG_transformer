# Full main_v2: input Integrated Gradients computation results

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

2026-12-08. The user authorized computation first, leaving the choice of leads, time intervals, classes, and final presentation open. This record concerns the complete main_v2 model, with results in main_v2_input_ig_v1 (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/main_v2_input_ig_v1`). This stage preserves reusable attributions and numerical checks; cross-institution stability statistics, clinical interpretation, and final figures have not yet been produced.

## Computation targets and interpretation

The frozen seed44, validation-Macro-F1-selected epoch11 checkpoint is used without retraining. Checkpoint SHA256: `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`. PTB folds1–8 train the model and fold9 selects it; this analysis samples existing PTB fold10, Chapman–Shaoxing, and Georgia primary test records, which had previously been inspected.

IG is computed at standardized ECG inputs before patch convolution, with gradients through the full network, including CNN/SE, Transformer, and classifier. Each record stores 12 leads × 2500 timepoints, sampled at 500 Hz over the first 5 seconds. Lead order is I, II, III, aVR, aVL, aVF, V1–V6.

Each target class uses a fixed class log-odds score: `s_c(x) = z_c(x) - logsumexp(z_other(x))`. Class order is Normal, CD, STTC, HYP. Positive/negative attribution denotes positive/negative contribution to that target score along the specified baseline-to-input path. Attribution sums approximate `s_c(x)-s_c(baseline)`. Attribution is not a probability percentage and does not directly measure the causal effect of deleting an ECG segment.

The two reference inputs are each input lead's temporal mean (primary analysis, fixed along the path) and all zeros in standardized space (sensitivity analysis). Standardized zeros are not zero raw voltage; neither reference substitutes for a physiologically normal ECG. Interpretation must specify both target class and baseline.

## Sampling and computational coverage

Each institution is split into 8 strata by true class × correctness of original cached predictions, with fixed SHA256 ordering selecting 50 records per stratum, seed20261208; 400 per institution and 1200 quantitative samples total. This stratified analysis sample cannot directly estimate institutional prevalence or overall accuracy. Record sampling can include the same patient more than once, so subsequent confidence intervals should use saved patient groups.

An additional 24 display candidates fixed before inspecting this IG are reused: 3 institutions × 4 true classes × 1 correct/incorrect example each. They overlap the quantitative sample by 3 records, giving 1221 unique records overall; the extra 21 are marked `showcase` and excluded from quantitative statistics.

| Institution | Quantitative samples | Display candidates | Additional display records | Total records | Computed attribution maps (both baselines) | Primary completeness failures |
|---|---:|---:|---:|---:|---:|---:|
| PTB-XL fold10 | 400 | 8 | 6 | 406 | 1260 | 0 |
| Chapman–Shaoxing | 400 | 8 | 7 | 407 | 1262 | 0 |
| Georgia primary | 400 | 8 | 8 | 408 | 1264 | 0 |
| Total | 1200 | 24 | 21 | 1221 | 3786 | 0 |

All quantitative samples use true and originally cached predicted classes, merging identical targets for correct predictions. The 24 display candidates additionally include all 4 classes. There are 1893 record×target combinations and, with two baselines, 3786 maps of size 12×2500. Unrequested classes retain NaN and explicit masks rather than zero contribution. The 24 candidates allow later switching among 4 classes, 12 leads, and arbitrary time windows without recomputing IG; explaining uncomputed targets for other records requires additional computation.

## Numerical checks and retained limitations

FP32, eval mode, frozen weights, and deterministic gradients are used; TF32 and MHA fastpath are disabled and math SDPA is used. Gauss–Legendre integration uses `alpha=t^3` with the Jacobian; starting at 128 nodes, completeness failures are refined successively to 256/512/1024 nodes. The criterion is:

`abs(sum(IG) - endpoint_score_delta) <= 0.01 + 0.01 * abs(endpoint_score_delta)`.

All 3786 primary attribution maps are finite and satisfy this criterion. For the 24 display candidates, all 192 maps undergo additional doubled-node checks with separately saved refined arrays; 5 refined results fail the completeness threshold (Chapman 2, Georgia 3), so not all numerical checks passed. Residuals need not decrease monotonically with more nodes. Spatial distributions change little with refinement: minimum signed cosine 0.999879, minimum absolute-patch Spearman 0.999908, minimum top10% patch overlap 0.983333, maximum signed relative L1 change 1.334%. These check integration resolution, not cross-institution stability. Failure lists and specific errors are in the independent audits and each institution's `audit.json`.

FP32 versus original BF16 caching reveals 1 prediction-class change: `georgia/g10/E09770`, true STTC, cached prediction HYP, FP32 prediction Normal; both are incorrect. It is a quantitative record, not one of the 24 display candidates. To preserve prespecified sampling and targets, the original predicted target remains HYP and `prediction_precision_changed=True` is retained; Normal was not computed. Subsequent predicted-class attribution displays should exclude it or explicitly state precision and fixed target. All 24 display candidates retain their predicted classes. Original caches lack logits, so corresponding arrays are explicitly missing rather than reconstructed artificially from probabilities.

These numerical checks do not demonstrate that the model learned clinical mechanisms or that attributions are stable across institutions. Subsequent work should compare institutions and correct/incorrect groups under the same target class and interpret results alongside ECG waveforms and clinical features; similar colors alone do not establish a conclusion.

## Files and reading conventions

All paths are relative to the main run directory (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/main_v2_input_ig_v1`):

| File | Contents |
|---|---|
| `summary.json`, `plan.json` | Completion status, counts, model, methods, parameters, environment, and source checksums |
| `per_target_qc.csv` | Target, prediction, sample role, completeness residual, node count, and precision-change flag for each computed map |
| `per_lead_summary.csv` | Positive, negative, signed, and absolute attribution summaries per lead for subsequent display selection |
| `normalization_stats.json` | Training-fold means/standard deviations for restoring waveforms to mV |
| `cohorts/{cohort}/selected_records.csv` | Array index, original index, ID, patient group, true/predicted classes, and quantitative/showcase flag |
| `cohorts/{cohort}/candidate_pool.csv` | Candidates by stratum and fixed-hash sampling basis |
| `cohorts/{cohort}/selected_inputs.npz` | Standardized ECGs, IDs, labels, leads, and sample rate |
| `cohorts/{cohort}/input_ig.npy` | FP32 signed IG at each timepoint, axes `[2 baselines,4 targets,N records,12 leads,2500 timepoints]`; read with `mmap_mode="r"` |
| `cohorts/{cohort}/numerical.npz` | target_requested, target_valid, finite, converged, completeness errors; summaries per 25-point/50 ms patch and per lead |
| `cohorts/{cohort}/predictions.npz` | Original cached probabilities, FP32 logits/probabilities, both baseline outputs, and precision differences |
| `cohorts/{cohort}/showcase_doubled_nodes/` | Refined integration results for 24 display candidates |
| `manifest.json`, `source_snapshot/` | Archived result checksums and run-source snapshots |

Institution directory names are `test`, `chapman_shaoxing`, and `georgia`. Baseline order is `mean, zero`; target order is `Normal, CD, STTC, HYP`. `target_requested` has shape `[4,N]`, and other validity/convergence masks have shape `[2,4,N]`. Check requested, finite, and converged status together before using attribution. Positive/negative/absolute operations occur pointwise before summation; negative values retain their signs so cancellation does not conceal total attribution magnitude.

For subsequent presentation, first retain an overview of all 12 leads over the full 5 seconds, then show leads/windows selected by explicit rules, avoiding cropping away regions that do not match expectations. Heatmap signs indicate positive or negative contributions to the target score; absolute-value maps show intensity but lose direction. This is only presentation guidance; final figures have not been selected at this stage.

## Execution and reproduction

The single program [analyze.py](analyze.py) is reused in `full-ig` mode with [run.slurm](run.slurm). The reproducible submission entry point submit_full_ig_20261208.sh (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/submit_full_ig_20261208.sh`) specifies 1 A100, 8 CPU, environment, inputs, outputs, integration, and sampling parameters. Recompute with a new tag; the script refuses to overwrite existing results:

```bash
# Run from hypo1_ablation; override SSH, allocation, environment, and data paths with the variables listed in the script if needed.
bash attribution_overlap/logs/submit_full_ig_20261208.sh test
bash attribution_overlap/logs/submit_full_ig_20261208.sh pilot NEW_TAG
# Run after checking the pilot:
bash attribution_overlap/logs/submit_full_ig_20261208.sh main NEW_TAG
```

Execution used node v330-008, NVIDIA A100-PCIE-40GB; Python3.11.18, PyTorch2.8.0+cu126, NumPy2.2.5, SciPy1.15.3. Slurm steps 3649318.22 (18 tests), 3649318.23 (24-case pilot), and 3649318.24 (main computation) all finished COMPLETED/0:0. The main step ran from 2026-12-08 09:07:01 to 09:12:58 UTC (Chicago 03:07:01 to 03:12:58), including input validation, for 5 minutes 57 seconds.

Main program SHA256: `f1a7c5e754a4fb6d2856814f1f7900656330b54c3b1b8345bf75cfdb58c63600`. The README archived during execution is the submission-time protocol; this completion report is outside the archived run directory. Original failures, retries, and network-connection records remain in `logs/`.

- Complete main-run log (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_ig_main_20261208T090700Z_51891.log`), final Slurm status (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_ig_final_slurm_status_20261208.log`), local synchronization log (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_ig_main_sync_20261208.log`).
- Independent pilot audit (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_input_ig_pilot_v1_independent_audit.json`), independent main-result audit (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/full_input_ig_main_v1_independent_audit.json`); execution text, environment, exceptions, and retries are retained in corresponding `.log` files.

Independent audit completed, exit0: all 242 manifest files passed verification twice; 1221 records, stratified hash sampling, 24 display candidates, and targets matched. All 3786 attributions are finite and pass primary completeness; all 5982 unrequested baseline×target×record cells were confirmed entirely NaN, with correct masks, node counts, and summaries. Raw attribution matches all 4 patch/lead aggregations bitwise; 3786 QC rows and 45432 lead-summary rows contain no duplicates. Maximum endpoint score-difference reconstruction error is 4.96e-6 and maximum residual-reconstruction error is 2.63e-6. Original attributions for the 24 display candidates differ from the pilot by at most 1.79e-7; all 192 refined maps are bitwise identical, with the 5 refined completeness failures above retained honestly.
