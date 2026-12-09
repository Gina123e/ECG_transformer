# Input attribution and reciprocal occlusion

Scope: **pilot; partial cohorts; selected-record analysis**.

Equal-weight mean of available true-class means in the deterministically selected sample; not the original cohort prevalence-weighted mean.

Shared paired cluster draws within patient class-signature strata; mixed-class patients remain intact. Georgia groups are records. Percentile 95% intervals condition on these fitted seed44 checkpoints and selected records.

C = no_transformer_fusion; T = no_cnn_fusion. Both retain the convolutional patch encoder. The common fixed target is the recorded true class, including misclassified records. Scores are true-class log odds and probabilities.

Each attribution comparison uses the same original-input coordinates. Occlusion AOPC is the area-average signed score decrease over 0–40% masked patches; negative decreases are retained. Random controls are averaged within each record before inference.

| Cohort | Selected / primary records | Same-ECG absolute IG Spearman | Same minus mismatched Spearman |
|---|---:|---:|---:|
| test | 16 / 1798 | 0.6404 [0.6016, 0.6711] | 0.6049 [0.5395, 0.6757] |

Primary interpolation probability-drop AOPC; values are class-balanced mean [95% cluster CI].

| Cohort | Recipient | Own ranking | Cross ranking | Random | Cross − random | Cross − own |
|---|---|---:|---:|---:|---:|---:|
| test | C | 0.0800 [0.0488, 0.1065] | 0.0353 [0.0065, 0.0633] | 0.0105 [-0.0031, 0.0268] | 0.0247 [0.0038, 0.0435] | -0.0448 [-0.0656, -0.0258] |
| test | T | 0.0870 [0.0391, 0.1341] | 0.0332 [0.0001, 0.0667] | 0.0002 [-0.0167, 0.0195] | 0.0330 [0.0080, 0.0678] | -0.0538 [-0.0876, -0.0196] |

Numerical diagnostics (the completeness residual alone does not establish attribution-map convergence):

| Cohort | Completeness failures | Doubled-node checks | Relative L1 median / p95 |
|---|---:|---:|---:|
| test | 9/64 (14.1%) | 16 | 0.0081 / 0.0175 |

Positive cross-minus-random values indicate that transferred attribution masks produce a larger target-score decrease than random masks in that recipient. Cross-minus-own quantifies transfer relative to the recipient’s own ranking. An interval spanning zero does not establish equivalence. No universal similarity threshold or redundancy claim is imposed.

Per-class results and both replacement methods are in summary.json; class-specific curves are in curves.csv. Inspect class differences before interpreting the class-balanced mean. These analyses do not isolate attention from FFN or demonstrate redundancy inside the full trained model.

Integration diagnostics are reported per cohort. Numerical validation and randomization/convergence audits are separate saved files; this report does not silently certify them. Confidence intervals have no multiplicity correction. Georgia uses records because true patient IDs are unavailable.

Files: per_record.csv, curves.csv, summary.json, figures/reciprocal_occlusion.png, figures/attribution_similarity.png. Numeric source arrays remain in cohorts/<cohort>/numerical.npz.
