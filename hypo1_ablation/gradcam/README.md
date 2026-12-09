# Class-specific Grad-CAM for CNN and Transformer

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

This directory adds analysis to the original frozen `hypo1_ablation` reproducibility bundle. The original 270-file manifest, training code, checkpoints, and ablation statistics are not rewritten; this analysis uses its own run manifests and source snapshots. The single compute entry point is `gradcam.py`, with full commands and execution logs saved through `run.slurm`; `plotting.py` is only a plotting module.

## Current display requirement: retain 256 channels rather than only a 100-position vector

The requested output is a **256-channel × 100-patch** feature matrix for each of CNN and Transformer. Earlier one-dimensional figures sum across channels and retain only 100 positions, so they cannot replace this requirement. The new output directory is `channel_features/`, reusing saved activations, gradients, and alpha for 8 fixed examples per test set, 24 total, without new inference or reselection. Completion of matrix rendering is determined by the generated and verified output manifest; successful completion of the original attribution run does not imply that the new matrix figures are complete.

Each matrix element equals the channel's Grad-CAM weight alpha multiplied by its activation at that patch: a **Grad-CAM channel-weighted feature map before channel summation**. Alpha remains the gradient of the target logit with respect to that channel, averaged across 100 positions. This is neither a raw activation map nor elementwise gradient × activation; it preserves the previously agreed Grad-CAM method.

- Retain each cell's sign without elementwise ReLU. Summing across 256 channels and then applying ReLU recovers the original standard 100-position Grad-CAM. Elementwise ReLU would destroy positive/negative cancellation.
- Positive and negative terms are weighted feature terms in the Grad-CAM approximation, not exact causal contributions, probability changes, or contribution percentages.
- For display only, divide each complete matrix by its own maximum absolute value, retaining relative scales between channels without row normalization; save raw unnormalized values separately. Colors cannot compare absolute contribution magnitudes between layers.
- CNN and Transformer channels are not semantically aligned, so row k need not represent the same feature. Retain original channel order and do not interpret rowwise similarity between matrices as feature equivalence.
- The final Transformer matrix still describes only the patch/max-pooling path, with CLS saved separately; the CNN matrix includes both downstream CLS and max paths. The original interpretation scope remains applicable.

New outputs are specified as `channel_features/README.md`, `summary.json`, `index.csv`, `results/*.npz`, and per-example PNGs plus PDFs for the three test sets under `figures/`. **Correlations and CIs for the original 19,079 records refer only to channel-summed 100-position vectors, not similarity between 256×100 matrices.** Complete saved activations/gradients currently cover only 24 examples; matrix displays cannot be described as a channel analysis of all 19,079 records.

## Fixed methods

- Use the original seed44, epoch11 full best V2 checkpoint, SHA256 `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`. No training or parameter updates.
- Retain original records, labels, normalization, and first-2500-sample rule across three test sets: PTB fold10 1798, Chapman 8795, Georgia primary analysis 8486 (excluding the original 58 all-zero records), totaling 19079 records of 5 seconds, 12 leads, and 500Hz each.
- Fix the target class to the argmax of the original BF16 prediction cache, breaking ties by the first class; CNN and Transformer always use the same target logit. The model is in eval mode with FP32 and autograd enabled; additional BF16 replay records numerical differences. FP32 prediction changes do not silently change the attribution target.
- Attribution uses deterministic algorithms, a fixed CuBLAS workspace, the SDPA mathematical backend, and disabled MHA fast inference, so ordinary FP32 and gradient-enabled forward passes use the same path; BF16 replay temporarily restores the default attention backend. Georgia replay batches use the primary 8486 records, whereas historical cache batches included 8544, so batch boundaries may also cause numerical differences. The first actual compute step, 3649318.13, failed strict forward validation because fast-inference and gradient paths differed by approximately 0.0003; the failed directory and source snapshot are retained, and validation tolerances were not relaxed.
- The CNN target is the full `cnn_fusion` output, after Conv k7, BN, GELU, and SE.
- The primary Transformer target is the final `transformer_encoder` output at 100 patches, excluding CLS from spatial averaging.
- The supplementary target is the input to the last `TransformerEncoderLayer`, explicitly named `transformer_input`; it retains the final-layer patch→CLS gradient path and is not presented as the final output.
- Standard one-dimensional Grad-CAM: average each channel's gradient across 100 positions to obtain 256 alpha weights; weight activations by alpha, sum over channels, then apply ReLU. Save signed, ReLU, per-sample-maximum-normalized CAM, and alpha. Alpha consists of sample/class-specific coefficients, not trained CNN kernel parameters.
- Save CLS activations, gradients, and their inner product separately. The inner product is activation×gradient and is not labeled 100-position Grad-CAM or compared with CAM as module contribution percentages.

## Interpretation scope

The final Transformer patch CAM reflects how the classification head reads patches only through the max-pooling branch; CNN CAM includes both downstream CLS and max paths. Positional similarity between the maps is descriptive and cannot establish equal module contributions or redundancy. Supplementary maps at the final encoder-layer input can show the final attention patch→CLS path but are not comparisons of independent parallel modules.

The 100 horizontal positions are output-patch indices (each displayed slot is 50ms). Convolution and global SE have already mixed original positions; overlays do not imply independent causal attribution to the corresponding 25 raw samples. ReLU hides negative evidence, so signed CAM is saved separately. Normalization permits comparison of positions, not absolute importance.

Spearman is undefined if either map is constant; top10 overlap is computed only when both maps have at least 10 positive values and are nonconstant, with boundary ties stably sorted by position index. Invalid and all-zero CAM counts are reported, and all-zero maps cannot be interpreted as identical. The 95% intervals use 1000 cluster-bootstrap resamples for a fixed model: patients for PTB/Chapman and records for Georgia, excluding training-seed uncertainty.

Examples are stratified within each test set by true class × correct/incorrect prediction and selected by the minimum SHA256(seed:record_id), up to 8 examples, without inspecting heatmaps. Numeric results for all records are retained to avoid supporting the hypothesis through selectively similar images.

## Reproducible execution

The original training environment (see requirements.lock in the parent directory), SciPy, and Matplotlib are required; the reference environment is Python3.11, Torch2.8.0+cu126, NumPy2.2.5, SciPy1.15.3, Matplotlib3.11.2. Waveforms remain external frozen data; restoration instructions are in `../data/README.md`.

```bash
cd /absolute/path/to/hypo1_ablation
export HYPO1_PROJECT_ROOT="$PWD"
export HYPO1_PYTHON=/absolute/path/to/python

# Run inside an existing GPU node; the output directory must not exist.
bash gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class"

# Or submit a new job, setting account and partition for the actual cluster.
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --chdir="$PWD" gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_new"

bash gradcam/run.slurm verify --output "$PWD/gradcam/runs/main_v2_predicted_class"

# Redraw from saved arrays; figure-output must not exist, and the model is not rerun.
bash gradcam/run.slurm figures \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/replot_new"

# Retain the requested 256×100 channel matrices using 24 saved examples, without new inference.
bash gradcam/run.slurm channels \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/channel_features_new"
```

`figures` creates `gradcam/replot_new/figures/` and a rendering-provenance manifest, using saved CAMs and example waveforms without raw input files or new model inference. Use a new `--figure-output` directory for each redraw.

`channels` creates 256×100 weighted feature matrices, figures, record indices, numeric arrays, and checksum provenance; `--figure-output` must also point to a new, nonexistent directory. The default delivery directory is `gradcam/channel_features/`; the command above uses `channel_features_new/` for independent reproduction without overwriting delivered results. See channel_features/README.md (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/README.md`) for the new artifact index, summary.json (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/summary.json`) for numbers and methods, and index.csv (external artifact, not included in the Git release: `hypo1_ablation/gradcam/channel_features/index.csv`) for per-record files; generation and completion must be established from the actual output manifest and checks.

Each run verifies all 270 original bundle files, all frozen data/label SHA256 values, and record correspondence between checkpoint and prediction caches. Internal validation includes an analytically solvable CAM formula, single-sample/batch consistency, central finite differences at CNN/Transformer target activations, ordinary-forward agreement, and verification in every batch that final Transformer patch gradients are nonzero only at max-pool winning positions.

Outputs include `plan.json`, `status.json`, `run.log`, `source_snapshot/`, `gradient_validation.json`, input verification, `results/*.npz`, `examples/*.npz`, `per_record.csv`, `summary.json`, PNG/PDF, `README.md`, and a per-file SHA256 `manifest.json`. Failed runs are retained and retries use new directories.

## Completed one-dimensional attribution results and independent verification

[Results](RESULTS.md) correspond to the successful run `runs/main_v2_predicted_class_20261208_deterministic/`. Its original 33 files and manifest remain unchanged. The independent verification JSON (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/independent_result_audit.json`) and commands and complete audit-source log (external artifact, not included in the Git release: `hypo1_ablation/gradcam/logs/independent_result_audit.log`) record successful verification of all 33 files; elementwise agreement of IDs, labels, groups, fixed targets, and cached probabilities for 19079 records; and successful reconstruction of alpha, signed, ReLU, and normalized CAM from activations and gradients for 24 examples at 3 nodes. Maximum reconstruction differences are alpha 2.33e-9, signed/ReLU 9.31e-9, and normalized CAM 3.87e-7. Mean Spearman values for all three test sets were also independently recomputed and matched; this verification did not recompute bootstrap CIs or reread remote raw waveforms locally.

Existing one-dimensional presentation figures are in `gradcam/figures/`: only the Lead II y-axis title was shortened, using the same saved arrays without overwriting original figures in the frozen run. These summarize 256 channels into 100-position maps and are retained as supplementary material; they do not replace the 256×100 matrices in `channel_features/`. Rendering completion, input-array checksums, plotting source, and output provenance are documented in the rendering manifest (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/render_manifest.json`).

- PTB-XL examples (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_test.png`) · PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_test.pdf`)
- Chapman examples (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.png`) · PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.pdf`)
- Georgia examples (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_georgia.png`) · PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/examples_georgia.pdf`)
- Positional distributions grouped by predicted class (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/mean_location_by_target_class.png`) · PDF (external artifact, not included in the Git release: `hypo1_ablation/gradcam/figures/mean_location_by_target_class.pdf`)

Reference: Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391). This implementation uses 100 one-dimensional temporal positions as the spatial axis; Transformer targets and CLS handling follow the explicit rules above.
