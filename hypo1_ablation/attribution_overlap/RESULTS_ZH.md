# Task 1: input IG and reciprocal cross-occlusion

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

Completed: 2026-12-08. Main compute job `3649318.20` and report-verification job `3649318.21` both finished with exit 0.

**Conclusion: these two retrained models share partially transferable input sensitivity; the current results do not establish functional redundancy between CNN fusion and Transformer fusion.** Absolute-attribution positions are correlated. In the primary analysis using interpolation occlusion and true-class probability drop, cross-occlusion averaged across four classes exceeds random occlusion but falls below each model's own ranking and shows no advantage over simple signal-amplitude ranking; class-specific results and alternative perturbation/score definitions differ. High-amplitude regions and shared input morphology remain important explanations.

## Compared models and analysis scope

- C: `main_v2_no_transformer_fusion`, a seed44 checkpoint retrained from scratch after removing the entire Transformer encoder (best epoch 6).
- T: `main_v2_no_cnn_fusion`, a seed44 checkpoint retrained from scratch after removing Conv/BN/GELU/SE fusion (best epoch 11).
- Both retain the convolutional patch encoder. C/T in this report abbreviate the fusion modules; T cannot be described as entirely CNN-free. No model was retrained for this analysis.
- PTB-XL fold10, Chapman–Shaoxing, and Georgia each contribute 128 records per true class, 512 per cohort and 1,536 ECGs total, selected by fixed hash including incorrect predictions. Original primary analysis sets contain 1,798, 8,795, and 8,486 records; Georgia retains the original 58-record exclusion rule.
- IG always explains the same raw ECG and the same true-class log odds. The primary baseline is each original lead's temporal mean, with a zero baseline for sensitivity analysis; raw signed `12×2500` IG and aggregated `12×100` arrays are saved.
- Occlusion ranks signed supporting evidence and removes the same temporal patches across all 12 leads at fractions 0%, 5%, 10%, 20%, 30%, and 40%. The primary replacement is local interpolation; mean replacement is also saved. Each case has 10 random rankings plus own, cross-model, amplitude, and low-absolute-IG rankings.

All summaries equally average the four true-class means within selected records, **not prevalence-weighted cohort means or equally weighted patient means**. The 95% intervals come from 1,000 paired bootstrap resamples: 486 patient clusters for PTB, 512 patient clusters for Chapman, and 512 records for Georgia. They condition on these two trained checkpoints and fixed selected samples, exclude training-seed and sampling-selection uncertainty, and are not multiplicity-adjusted.

## Attribution similarity

Primary-baseline C/T comparisons within the same ECG; brackets show 95% intervals. Top10% overlap is intersection size divided by top-set size; signed cosine is computed over 100 temporal patches after summing leads and is not the same metric as absolute-map Spearman.

| Cohort | Absolute IG Spearman: 12×100 | Top10% lead–patch overlap | Signed temporal-patch cosine |
|---|---:|---:|---:|
| PTB-XL | 0.6174 [0.6099, 0.6241] | 0.4451 [0.4366, 0.4532] | 0.2231 [0.2062, 0.2403] |
| Chapman–Shaoxing | 0.5476 [0.5389, 0.5560] | 0.4046 [0.3959, 0.4134] | 0.2368 [0.2215, 0.2525] |
| Georgia | 0.6056 [0.5977, 0.6138] | 0.4433 [0.4345, 0.4519] | 0.2207 [0.2047, 0.2362] |

Important positions overlap, but signed evidence agrees only partially. Same-class mismatched ECGs provide a descriptive reference: same-minus-mismatched Spearman values are 0.5932, 0.5120, and 0.5909. Since mismatches connect both source and target patients, an inappropriate single-endpoint bootstrap interval is not assigned to this control.

## Reciprocal cross-occlusion

The table reports AOPC of true-class probability drop: integrate the drop curve over 0–40% occlusion and divide by 0.4. Values are in probability units; for example, 0.060 means an average drop of approximately 6 percentage points over this range. Recipient C transfers T's ranking to C; recipient T transfers C's ranking to T. Negative drops are retained without clipping or normalization by original scores.

| Cohort | Evaluated model | Own ranking | Other-model ranking | Random ranking | Amplitude ranking |
|---|---|---:|---:|---:|---:|
| PTB-XL | C | 0.1073 | 0.0596 | 0.0134 | 0.0775 |
| PTB-XL | T | 0.1094 | 0.0678 | 0.0171 | 0.0944 |
| Chapman–Shaoxing | C | 0.0983 | 0.0604 | 0.0156 | 0.0691 |
| Chapman–Shaoxing | T | 0.1128 | 0.0811 | 0.0196 | 0.0771 |
| Georgia | C | 0.0919 | 0.0602 | 0.0124 | 0.0630 |
| Georgia | T | 0.1080 | 0.0591 | 0.0136 | 0.0622 |

Cross AOPC is positive in all six cohort×direction comparisons; cross−random is positive with nominal 95% intervals excluding 0, ranging from 0.0448–0.0614. Meanwhile, cross−own is negative with intervals excluding 0, ranging from −0.0489 to −0.0317. **The other model's ranking identifies some sensitive regions but is not equivalent to the model's own ranking.**

None of the six directions shows cross significantly outperforming amplitude controls. Both PTB directions are weaker: cross−amplitude is −0.0179 [−0.0260, −0.0093] for C and −0.0265 [−0.0397, −0.0137] for T. This limits the interpretation that the same discriminative rules were learned; above-random curves should not be shown while omitting amplitude controls. Complete point estimates, paired intervals, class-specific results, log-odds scores, and alternative replacement results are in the generated full report (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/RESULTS.md`), summary.json (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/summary.json`), and curves.csv (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/curves.csv`).

Reciprocal cross-occlusion (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/reciprocal_occlusion.png`)

## Class-specific counterexamples and sensitivity analysis

Four-class averages cannot be generalized to every class. The table gives primary-analysis cross-probability AOPC by true class; negative values mean that class probability rises on average after occlusion.

| Cohort | Evaluated model | Normal | CD | STTC | HYP |
|---|---|---:|---:|---:|---:|
| PTB-XL | C | 0.1031 | −0.0124 | 0.1386 | 0.0090 |
| PTB-XL | T | 0.0838 | −0.0105 | 0.1815 | 0.0165 |
| Chapman–Shaoxing | C | 0.1217 | −0.0161 | 0.1475 | −0.0116 |
| Chapman–Shaoxing | T | 0.0999 | −0.0141 | 0.2272 | 0.0113 |
| Georgia | C | 0.1053 | 0.0009 | 0.1283 | 0.0064 |
| Georgia | T | 0.0709 | −0.0019 | 0.1523 | 0.0151 |

Normal/STTC show positive drops in all six directions, supporting the aggregate result. CD cross effects are negative in both directions for PTB and Chapman, with nominal 95% intervals excluding 0; for example, Chapman C is −0.0161 [−0.0240, −0.0089]. Georgia CD intervals cross 0. Chapman HYP also differs by direction: C is −0.0116 [−0.0184, −0.0047], and T is 0.0113 [0.0025, 0.0201]. Thus, the four classes cannot be said to share identical supporting evidence. Positive cross−random does not necessarily mean that cross itself causes a drop.

Failure to outperform amplitude controls applies to the primary analysis above: with log-odds drop, interpolation cross−amplitude is positive with intervals excluding 0 in both Chapman directions; with mean-replacement probability drop, Chapman C and Georgia C also show positive advantages. Amplitude-control conclusions differ across score scales and perturbations; report them together rather than selecting settings most favorable to the redundancy hypothesis.

## Attribution reliability and interpretation limits

- The main run contains 6,144 IG combinations, of which 6,142 satisfy `abs(sumIG−scoreDelta) ≤ 0.01+0.01abs(scoreDelta)`. The PTB failure is zero-baseline/C/STTC/`ptbxl/2293`; the Chapman failure is mean-baseline/T/CD/`ecg-arrhythmia/10/105/JS09935`. Both remain flagged. Excluding relevant failures individually changes checked primary similarity and cross-occlusion means only slightly, without reversing directions.
- The fixed audit subset uses 64 doubled-integration checks per cohort; raw signed-IG relative L1 error has median approximately 0.0075–0.0079 and 95th percentile approximately 0.0135–0.0160. Gradient repeatability, batch independence, ordinary/gradient-forward agreement, and directional finite-difference diagnostics are saved in `audit.json`. All 12 independent numerical unit tests passed.
- Parameter-randomization checks on 16 fixed records per cohort/model retain **absolute-map Spearman of 0.50–0.83** between randomized and trained models, while signed lead–patch cosine is near 0. Absolute heatmaps can therefore retain substantial input/architecture-induced positional structure that cannot all be assigned to learned class evidence. Only one random initialization was checked; this is diagnostic rather than universal evidence.
- Mean/zero-baseline absolute-map Spearman is 0.84–0.89; using 4 fixed training ECGs and averaging signed IG yields only approximately 0.41–0.52 correlation with the mean baseline in the audit subset. Signed cosine is approximately 0.39–0.54, indicating continued reference sensitivity. Four references do not represent the full physiological distribution.
- Occlusion controls match patch counts but not contiguous-region geometry or removed signal magnitude; replacements can create out-of-distribution waveforms. These measure model responses to specified perturbations, not clinical causal evidence.
- Comparing two independently retrained models cannot establish redundancy between modules inside the full CNN→Transformer model. Only one training seed is used, and all three test cohorts had already been observed during development; findings are exploratory.

## Results and reproduction

- [Methods and commands](README.md), [single analysis program](analyze.py), [Bash/Slurm entry point](run.slurm). The main run uses `--max-steps 1024`; choose a new run ID for recomputation.
- Complete run directory (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1`): sampled records, raw IG, inputs, occlusion arrays, complete metrics/intervals, checkpoint/data/source hashes, environment, status, and logs.
- The result manifest (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/manifest.json`) binds output bytes. The report-revision record (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/report_revisions/20261208T063136201003Z/provenance.json`) retains the old report/manifest and report-generator source; report recomputation does not alter inference arrays.
- Independent audit (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/independent_main_audit.json`) passed: 62 manifest files, 33 inference/source/diagnostic files unchanged by report recomputation, 1,140 metric point estimates, primary paired intervals, raw-IG aggregation, and endpoint completeness were independently reconstructed. All five PNGs were inspected for layout, labels, legends, and color scales.
- The independent scientific review (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/scientific_review.md`) lists class counterexamples, four score/replacement combinations, and amplitude-control sensitivity. The audit summary (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/logs/independent_main_audit_summary.json`) supports quick review; corrected class-count metadata and the original full-audit copy are retained in `logs/`, with all means and intervals unchanged.
- IG similarity distributions (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/attribution_similarity.png`); fixed-hash examples from four classes: PTB (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_test.png`), Chapman (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_chapman_shaoxing.png`), Georgia (external artifact, not included in the Git release: `hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_georgia.png`). Examples include incorrect predictions and were not selected for visual similarity; PDF versions accompany each figure.
- `logs/` retains development, two pilots, failures/retries, main job, report revisions, synchronization, and independent audits. The original frozen 270-file experiment bundle passed verification, and original checkpoints and training results remain unchanged.
