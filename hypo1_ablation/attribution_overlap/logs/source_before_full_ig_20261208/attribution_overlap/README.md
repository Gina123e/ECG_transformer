# Input IG and reciprocal occlusion of two retrained ablations

Task authorized 2026-12-08: compare C = CNN-fusion-only (no Transformer encoder) with T = Transformer-fusion-only (no CNN/BN/GELU/SE fusion). Both retain the convolutional independent patch encoder. Existing seed44 checkpoints remain frozen; this analysis does not retrain, run CKA, or implement double-module ablation.

**Completed:** main inference `3649318.20` and reviewed report `3649318.21`, both exit0; 1,536 selected ECGs across three cohorts. Read [the Chinese findings and limitations](RESULTS_ZH.md), [the generated report](runs/ig_overlap_v1/RESULTS.md), and [the independent audit](logs/independent_main_audit.json). Results support partial transferable input sensitivity, with class and intervention dependence; they do not establish CNN/Transformer redundancy. The primary interpolation probability analysis exceeds random but underperforms own rankings and has no demonstrated advantage over amplitude rankings at the class-balanced cohort level.

One analysis program `analyze.py` uses frozen bundle model/data utilities. `run.slurm` records commands, resources, environment, job/step and exit status; every run snapshots sources and verifies the original bundle and data byte hashes. Results use new run IDs; old failures and retries remain present.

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

[Completion delivery record](completion_delivery.json) binds the final report, audit and program hashes to actual job IDs, statuses, environment and output locations. The full local execution history and exact main/report Bash command receipts are in `logs/`.

Methods: [IG](https://proceedings.mlr.press/v70/sundararajan17a.html), [saliency sanity checks](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html). Detailed initial reasoning: ../../model/reports/cnn_transformer_redundancy_plan_2026-12-07.md.
