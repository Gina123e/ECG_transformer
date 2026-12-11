# CNN and Transformer Grad-CAM: channel matrices and completed one-dimensional attribution results

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

## Current requirement: 256×100 channel matrices

The requested output retains **256 feature channels × 100 patches** per layer. Earlier 100-position heatmaps sum over 256 channels and cannot replace channel matrices. New matrix outputs are complete, using the original 24 fixed examples (8 per test set) and directly reading saved activations, gradients, and alpha without new inference or reselection. Outputs are in `channel_features/`; CPU step 3649318.16 exited normally, producing 24 PNGs, 3 multipage PDFs, and 3 numeric files, with successful verification of the 38-file run manifest. One complete image per test set was inspected; axes, matrices, color bars, and footnotes are visible.

Each cell stores the Grad-CAM channel weight alpha multiplied by the activation at that position: a **signed weighted feature term before channel summation**. There is no elementwise ReLU; summing over channels and then applying ReLU recovers standard one-dimensional Grad-CAM. This is not elementwise gradient × activation, an unweighted raw activation, an exact causal contribution, or a contribution percentage.

For display, each complete matrix is divided by its own maximum absolute value and shown with a diverging color map; there is no row normalization, and raw values are saved separately. Channels in the two layers are not semantically aligned, so identical row indices need not denote the same feature, and colors cannot compare absolute contributions across layers. Final Transformer maps still include only the patch/max-pooling path; CNN gradients include both downstream CLS and max paths.

New artifact entry points:

- Channel-matrix description and figure index (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/README.md`), summary (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/summary.json`), and per-record index (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/index.csv`).
- Numeric matrices (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/results`): raw 256×100 weighted terms and necessary provenance fields for every example and layer.
- Figure directory (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/figures`): per-example PNGs and one PDF per test set.
- Independent matrix verification (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/channel_result_audit.json`): all 48 matrices of size 256×100 (1,228,800 values), 24 records/targets, and 38 file checksums passed; maximum difference from frozen alpha×activation reconstruction was 4.19e-9, and maximum difference after channel summation and ReLU from original CAM was 1.86e-8. All 3 PDFs have 8 pages with the correct record order.

**For 19,079 records, the correlations, confidence intervals, and top-10 position overlaps below concern only channel-summed 100-position vectors, not statistical evidence of similarity between 256×100 matrices.** Complete channel-matrix rendering currently covers only the 24 saved examples.

## Completed one-dimensional attribution across all test sets

Using the full best V2 (seed44, epoch11), class-specific attribution is complete for all **19,079** test records. Targets are fixed to the predicted classes in the original evaluation cache; model parameters were not updated. Successful job step **3649318.14**, 2026-12-08 05:24:10–05:25:35 UTC, exit status 0.

## Existing 100-position summary figures (supplementary)

- PTB-XL: ECG + CNN/Transformer heatmaps (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_test.png`) · Vector PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_test.pdf`)
- Chapman: ECG + CNN/Transformer heatmaps (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.png`) · Vector PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.pdf`)
- Georgia: ECG + CNN/Transformer heatmaps (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_georgia.png`) · Vector PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_georgia.pdf`)
- Positional distributions grouped by predicted class across three test sets (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/mean_location_by_target_class.png`) · Vector PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/mean_location_by_target_class.pdf`)

The links above point to presentation versions in `gradcam/figures/`: only the Lead II y-axis title was shortened, and all values still come from saved arrays in the same frozen run. CPU redraw step 3649318.15 completed (exit status 0), and all three example figures passed layout checks. The original run's 33 files, figures, and manifest remain unchanged; input checksums, plotting source, and output provenance are in render_manifest.json (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/render_manifest.json`).

The three heatmaps beneath each ECG show, in order: full CNN-fusion output, final Transformer-patch output, and final Transformer encoder-layer input (supplementary). Each record uses the same target class across maps. Each map is divided independently by its maximum positive value; colors indicate only relative intensity within that map. The 24 examples were stratified by true class × correct/incorrect prediction and fixed by record-ID hash, without selection based on heatmap similarity.

## Similarity of 100-position summary vectors

The table first computes Spearman correlation between two 100-position Grad-CAM vectors within each ECG, then averages over valid records; **it does not correlate heatmaps averaged across all ECGs**. Correlation is undefined for constant maps, which are explicitly excluded and counted. The 95% CIs use 1000 cluster-bootstrap resamples, by patient for PTB/Chapman and by record for Georgia, reflecting only sampling uncertainty for this fixed checkpoint.

| Test set | Total records | Valid Spearman records | CNN vs final Transformer output: mean [95% CI] | Top-10 position overlap (valid records) |
|---|---:|---:|---|---|
| PTB-XL fold10 | 1798 | 1769 | 0.439 [0.428, 0.450] | 31.7% (1575) |
| Chapman | 8795 | 8700 | 0.423 [0.417, 0.428] | 30.8% (7784) |
| Georgia | 8486 | 8318 | 0.392 [0.386, 0.397] | 30.0% (6942) |

Top-10 overlap is computed only for records where both maps contain at least 10 positive values and are nonconstant; ties follow a fixed index order. Its valid sample count therefore differs from Spearman's. Normalization does not change rankings of nonconstant maps.

The results show partial positional overlap, not identical positions throughout. Grouped by fixed predicted class, mean correlations are approximately 0.49–0.54 for Normal/HYP, 0.43–0.49 for CD, and 0.19–0.20 for STTC; complete stratified CIs are in summary.json. **This is not evidence of module equivalence or redundancy.**

Supplementary correlations of CNN versus final encoder-layer input:
- PTB-XL: 0.481 [0.469, 0.492]; valid records 1771.
- Chapman: 0.460 [0.455, 0.465]; valid records 8706.
- Georgia: 0.429 [0.423, 0.433]; valid records 8331.

## Required interpretation scope

Final Transformer-patch outputs reach the classification head only through max pooling, whereas CNN-output gradients include both subsequent CLS and max paths. The main figure therefore does not fairly compare the complete contributions of two independent modules. The 256-dimensional CLS activations, gradients, and signed activation×gradient inner product are saved separately; the inner product is not called spatial Grad-CAM or converted into module contribution percentages. The supplementary input layer includes the final-layer patch→CLS path but is not the final output.

Convolution k7 and SE already mix local and global information. Each 50ms display slot denotes an output position, not an independent causal contribution from 25 raw samples. Standard Grad-CAM ReLU hides negative evidence, so signed CAM is also saved. An all-zero CAM does not imply that a module is useless.

## Validation and execution records

- All 270 original reproducibility-bundle files and 20 frozen data/label files passed SHA256 checks.
- BF16 replay matched the original caches elementwise for all three test sets: maximum probability difference 0 and class changes 0 in each.
- FP32 predictions differed from original BF16 predictions for PTB 1, Chapman 11, and Georgia 21 records; attribution targets remained fixed to original cached classes across layers and precision.
- Checks passed for an analytically solvable CAM formula, batch/single-sample consistency, finite differences at six target activations, and ordinary-forward agreement; repeated logits and three CAM types were bitwise identical within the same batch.
- Maximum logit difference between ordinary and attribution forward passes was 0.0; maximum absolute finite-difference error was 3.51e-05.
- Every batch verified that final Transformer-patch gradients occur only at max-pool winning positions.
- Independent saved-result verification (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/independent_result_audit.json`) passed: all 33 files matched SHA256; IDs, labels, groups, primary-analysis indices, cached probabilities, and fixed targets matched elementwise for 19079 records; CAM reconstruction from saved activations/gradients passed for 24 examples × 3 nodes. Maximum differences: alpha 2.33e-9, signed/ReLU 9.31e-9, normalized CAM 3.87e-7. Mean Spearman values for all three test sets were independently recomputed and matched. The audit log (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/independent_result_audit.log`) retains actual commands, environment, source, and findings; this verification did not repeat bootstrap CIs or remote raw-waveform reads.
- The initial Slurm resource request was rejected before computation began; then 3649318.13 failed preflight because fast-inference and gradient paths differed numerically. After using deterministic computation with a common FP32 mathematical backend, 3649318.14 succeeded. Failed directories, source snapshots, and logs are retained.

## Files and reproduction entry points

- [Instructions, source, and commands](README.md); successful-run index (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/README.md`).
- Per-record result CSV (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/per_record.csv`); complete summary and CIs (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/summary.json`).
- Numeric arrays (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/results`): per-record 100-position CAM, signed CAM, normalized CAM, 256 alpha weights, CLS vectors, logits, fixed target class, and record ID.
- Raw activations/gradients and ECGs for 24 examples (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/examples`); these are normalized 12-lead waveforms needed for plotting.
- Gradient checks (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/gradient_validation.json`), run log (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/run.log`), SHA256 manifest (external artifact, not included in the Git release: `hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/manifest.json`).
- Final Slurm status (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/slurm_completion.txt`); complete submission commands and failure logs are in logs/.

After configuring the environment under `hypo1_ablation/`, redraw saved results without new inference:

```bash
# Current requirement: 256×100 channel matrices for 24 fixed examples.
bash gradcam/run.slurm channels \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/channel_features_new"

# Retained supplementary display: channel-summed 100-position maps.
bash gradcam/run.slurm figures \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/replot_new"
```

Both commands require a nonexistent `--figure-output` directory. `channels` creates matrices, figures, record indices, and provenance verification; `figures` creates the original one-dimensional display and rendering manifest. See [README](README.md) for environment setup and complete training/attribution reproduction entry points.

Original training and ablation results remain unchanged. This added analysis uses independent run manifests; delivery_manifest.json provides the delivery manifest for the entire gradcam directory.
