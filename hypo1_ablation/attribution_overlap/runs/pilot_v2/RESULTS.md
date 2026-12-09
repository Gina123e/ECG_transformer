# Input attribution and reciprocal occlusion

Scope: **pilot; partial cohorts; selected-record analysis**.

Equal-weight mean of available true-class means in the deterministically selected sample; not the original cohort prevalence-weighted mean.

Shared paired cluster draws within patient class-signature strata; mixed-class patients remain intact. Georgia groups are records. Percentile 95% intervals condition on these fitted seed44 checkpoints and selected records.

C = no_transformer_fusion; T = no_cnn_fusion. Both retain the convolutional patch encoder. The common fixed target is the recorded true class, including misclassified records. Scores are true-class log odds and probabilities.

Each attribution comparison uses the same original-input coordinates. Occlusion AOPC is the area-average signed score decrease over 0–40% masked patches; negative decreases are retained. Each random mask is inferred separately; its outcomes are averaged within each record before statistical bootstrap.

| Cohort | Selected / primary records | Same-ECG absolute IG Spearman | Same minus mismatched Spearman |
|---|---:|---:|---:|
| test | 16 / 1798 | 0.6399 [0.6012, 0.6707] | 0.5941 [0.5432, 0.6458] |

Within-model sensitivity to attribution baseline, on the common 12×100 input grid:

| Cohort | Model | Mean versus zero Spearman | Mean versus zero top-10% overlap |
|---|---|---:|---:|
| test | C | 0.8088 [0.7524, 0.8668] | 0.6547 [0.5963, 0.7162] |
| test | T | 0.8340 [0.8080, 0.8600] | 0.7026 [0.6734, 0.7377] |

Primary interpolation probability-drop AOPC; values are class-balanced mean [95% cluster CI].

| Cohort | Recipient | Own ranking | Cross ranking | Random | Cross − random | Cross − own |
|---|---|---:|---:|---:|---:|---:|
| test | C | 0.0792 [0.0464, 0.1066] | 0.0371 [0.0085, 0.0663] | 0.0105 [-0.0031, 0.0268] | 0.0265 [0.0061, 0.0461] | -0.0421 [-0.0640, -0.0235] |
| test | T | 0.0882 [0.0400, 0.1363] | 0.0335 [0.0010, 0.0667] | 0.0002 [-0.0167, 0.0195] | 0.0333 [0.0089, 0.0673] | -0.0546 [-0.0882, -0.0206] |

Numerical diagnostics (the completeness residual alone does not establish attribution-map convergence):

| Cohort | Completeness failures | Doubled-node checks | Relative L1 median / p95 |
|---|---:|---:|---:|
| test | 0/64 (0.0%) | 16 | 0.0095 / 0.0165 |

Small fixed audit subsets: mean Spearman values below are descriptive, without confidence intervals or a pass threshold. Missing audits are explicitly unavailable.

| Cohort | Model | Audited records | Random initialization versus trained | Real training references versus mean | Completeness failures: random / reference |
|---|---|---:|---:|---:|---:|
| test | C | 4 | 0.8144 (n=4) | 0.4636 (n=4) | 0/4 / 0/16 |
| test | T | 4 | 0.6007 (n=4) | 0.4527 (n=4) | 0/4 / 0/16 |

Example grids use the first record by the original selection hash in each true class, irrespective of prediction or attribution appearance. Each grid aligns lead II and C/T input attribution on 0–5 seconds. Every 12×100 absolute map is divided by its own L1 sum only for display; colors represent relative within-map mass, not cross-model absolute contribution. Raw arrays remain unchanged. Example IDs and availability are saved in summary.json; grids are figures/input_ig_examples_<cohort>.png and .pdf.


Positive cross-minus-random values indicate that transferred attribution masks produce a larger target-score decrease than random masks in that recipient. Cross-minus-own quantifies transfer relative to the recipient’s own ranking. An interval spanning zero does not establish equivalence. No universal similarity threshold or redundancy claim is imposed.

Per-class results and both replacement methods are in summary.json; class-specific curves are in curves.csv. Inspect class differences before interpreting the class-balanced mean. These analyses do not isolate attention from FFN or demonstrate redundancy inside the full trained model.

Integration diagnostics are reported per cohort. Numerical validation and randomization/convergence audits are separate saved files; this report does not silently certify them. Confidence intervals have no multiplicity correction. Georgia uses records because true patient IDs are unavailable.

Files: per_record.csv, curves.csv, summary.json, figures/reciprocal_occlusion.png, figures/attribution_similarity.png. Numeric source arrays remain in cohorts/<cohort>/numerical.npz.
