# Input attribution and reciprocal occlusion

Scope: **selected-record analysis**.

Equal-weight mean of available true-class means in the deterministically selected sample; not the original cohort prevalence-weighted mean.

Shared paired cluster draws within patient class-signature strata; mixed-class patients remain intact. Georgia groups are records. Percentile 95% intervals condition on these fitted seed44 checkpoints and selected records.

C = no_transformer_fusion; T = no_cnn_fusion. Both retain the convolutional patch encoder. The common fixed target is the recorded true class, including misclassified records. Scores are true-class log odds and probabilities.

Each attribution comparison uses the same original-input coordinates. Occlusion AOPC is the area-average signed score decrease over 0–40% masked patches; negative decreases are retained. Each random mask is inferred separately; its outcomes are averaged within each record before statistical bootstrap.

| Cohort | Selected / primary records | Same-ECG absolute IG Spearman | Same minus mismatched Spearman |
|---|---:|---:|---:|
| chapman_shaoxing | 512 / 8795 | 0.5476 [0.5389, 0.5560] | 0.5120 (descriptive) |
| georgia | 512 / 8486 | 0.6056 [0.5977, 0.6138] | 0.5909 (descriptive) |
| test | 512 / 1798 | 0.6174 [0.6099, 0.6241] | 0.5932 (descriptive) |

The mismatched-record control and same-minus-mismatched difference are descriptive only. Each shuffled comparison connects a source and target patient, while another row can reuse either patient. The source-patient bootstrap does not account for this crossed dependence, so no confidence interval is reported for these controls.


Within-model sensitivity to attribution baseline, on the common 12×100 input grid:

| Cohort | Model | Mean versus zero Spearman | Mean versus zero top-10% overlap |
|---|---|---:|---:|
| chapman_shaoxing | C | 0.8893 [0.8805, 0.8975] | 0.7061 [0.6961, 0.7156] |
| chapman_shaoxing | T | 0.8805 [0.8751, 0.8861] | 0.7418 [0.7329, 0.7496] |
| georgia | C | 0.8380 [0.8294, 0.8463] | 0.6459 [0.6363, 0.6548] |
| georgia | T | 0.8663 [0.8608, 0.8718] | 0.7016 [0.6938, 0.7097] |
| test | C | 0.8587 [0.8518, 0.8652] | 0.6733 [0.6650, 0.6811] |
| test | T | 0.8677 [0.8627, 0.8725] | 0.7158 [0.7071, 0.7237] |

Primary interpolation probability-drop AOPC; values are class-balanced mean [95% cluster CI]. Amplitude ranks centered raw-waveform magnitude; low ranks the recipient's lowest absolute IG. These controls match the masked patch count, not contiguous-run geometry or removed signal amplitude.

| Cohort | Recipient | Own ranking | Cross ranking | Random | Amplitude | Low absolute IG |
|---|---|---:|---:|---:|---:|---:|
| chapman_shaoxing | C | 0.0983 [0.0905, 0.1060] | 0.0604 [0.0532, 0.0676] | 0.0156 [0.0130, 0.0182] | 0.0691 [0.0579, 0.0803] | 0.0031 [0.0010, 0.0052] |
| chapman_shaoxing | T | 0.1128 [0.1017, 0.1237] | 0.0811 [0.0705, 0.0919] | 0.0196 [0.0153, 0.0237] | 0.0771 [0.0635, 0.0900] | 0.0010 [-0.0018, 0.0046] |
| georgia | C | 0.0919 [0.0846, 0.0991] | 0.0602 [0.0526, 0.0679] | 0.0124 [0.0095, 0.0153] | 0.0630 [0.0523, 0.0737] | 0.0036 [0.0019, 0.0054] |
| georgia | T | 0.1080 [0.0976, 0.1189] | 0.0591 [0.0507, 0.0681] | 0.0136 [0.0092, 0.0183] | 0.0622 [0.0486, 0.0761] | 0.0009 [-0.0014, 0.0033] |
| test | C | 0.1073 [0.0997, 0.1150] | 0.0596 [0.0528, 0.0668] | 0.0134 [0.0109, 0.0161] | 0.0775 [0.0668, 0.0879] | 0.0021 [0.0005, 0.0037] |
| test | T | 0.1094 [0.0992, 0.1200] | 0.0678 [0.0586, 0.0768] | 0.0171 [0.0132, 0.0213] | 0.0944 [0.0803, 0.1087] | 0.0018 [-0.0001, 0.0043] |

Within-recipient paired contrasts, calculated per record before bootstrap:

| Cohort | Recipient | Cross − random | Cross − amplitude | Cross − low | Cross − own |
|---|---|---:|---:|---:|---:|
| chapman_shaoxing | C | 0.0448 [0.0390, 0.0508] | -0.0087 [-0.0173, 0.0000] | 0.0573 [0.0501, 0.0645] | -0.0379 [-0.0445, -0.0308] |
| chapman_shaoxing | T | 0.0614 [0.0531, 0.0697] | 0.0040 [-0.0078, 0.0158] | 0.0801 [0.0695, 0.0910] | -0.0317 [-0.0410, -0.0227] |
| georgia | C | 0.0478 [0.0419, 0.0538] | -0.0028 [-0.0110, 0.0054] | 0.0566 [0.0492, 0.0641] | -0.0317 [-0.0375, -0.0260] |
| georgia | T | 0.0455 [0.0386, 0.0523] | -0.0031 [-0.0156, 0.0089] | 0.0582 [0.0492, 0.0673] | -0.0489 [-0.0571, -0.0410] |
| test | C | 0.0462 [0.0404, 0.0520] | -0.0179 [-0.0260, -0.0093] | 0.0575 [0.0504, 0.0648] | -0.0477 [-0.0546, -0.0406] |
| test | T | 0.0507 [0.0434, 0.0585] | -0.0265 [-0.0397, -0.0137] | 0.0660 [0.0567, 0.0754] | -0.0416 [-0.0501, -0.0312] |

Numerical diagnostics (the completeness residual alone does not establish attribution-map convergence):

| Cohort | Completeness failures | Doubled-node checks | Relative L1 median / p95 |
|---|---:|---:|---:|
| chapman_shaoxing | 1/2048 (0.0%) | 64 | 0.0075 / 0.0135 |
| georgia | 0/2048 (0.0%) | 64 | 0.0079 / 0.0140 |
| test | 1/2048 (0.0%) | 64 | 0.0077 / 0.0160 |

Small fixed audit subsets: mean Spearman values below are descriptive, without confidence intervals or a pass threshold. Missing audits are explicitly unavailable.

| Cohort | Model | Audited records | Random initialization versus trained | Real training references versus mean | Completeness failures: random / reference |
|---|---|---:|---:|---:|---:|
| chapman_shaoxing | C | 16 | 0.7859 (n=16) | 0.5062 (n=16) | 0/16 / 0/64 |
| chapman_shaoxing | T | 16 | 0.5042 (n=16) | 0.5081 (n=16) | 0/16 / 0/64 |
| georgia | C | 16 | 0.8193 (n=16) | 0.4319 (n=16) | 0/16 / 0/64 |
| georgia | T | 16 | 0.5838 (n=16) | 0.4115 (n=16) | 0/16 / 0/64 |
| test | C | 16 | 0.8343 (n=16) | 0.5167 (n=16) | 0/16 / 0/64 |
| test | T | 16 | 0.6149 (n=16) | 0.4713 (n=16) | 0/16 / 0/64 |

The absolute-map correlations above compare locations of attribution mass. Signed lead×patch cosine below additionally retains positive versus negative class evidence; absolute and signed similarity need not agree.

| Cohort | Model | Random initialization versus trained: signed cosine | Real training references versus mean: signed cosine |
|---|---|---:|---:|
| chapman_shaoxing | C | -0.0023 (n=16) | 0.4958 (n=16) |
| chapman_shaoxing | T | -0.0053 (n=16) | 0.4976 (n=16) |
| georgia | C | -0.0022 (n=16) | 0.3940 (n=16) |
| georgia | T | -0.0121 (n=16) | 0.3996 (n=16) |
| test | C | -0.0079 (n=16) | 0.4810 (n=16) |
| test | T | -0.0008 (n=16) | 0.5360 (n=16) |

Example grids use the first record by the original selection hash in each true class, irrespective of prediction or attribution appearance. Each grid aligns lead II and C/T input attribution on 0–5 seconds. Every 12×100 absolute map is divided by its own L1 sum only for display; colors represent relative within-map mass, not cross-model absolute contribution. Raw arrays remain unchanged. Example IDs and availability are saved in summary.json; grids are figures/input_ig_examples_<cohort>.png and .pdf.


Positive cross AOPC means that transferred masks lower the true-class score on average. Positive cross-minus-random means a larger decrease relative to random masks; it can also occur when both interventions increase the score, so this contrast alone does not establish a score decrease. Interpret the absolute cross effect together with random, amplitude, low, and own controls. Cross-minus-own quantifies transfer relative to the recipient’s own ranking; an interval spanning zero does not establish equivalence, particularly if both effects are near zero. No universal similarity threshold or redundancy claim is imposed.

Per-class results and both replacement methods are in summary.json; class-specific curves are in curves.csv. Inspect class differences before interpreting the class-balanced mean. These analyses do not isolate attention from FFN or demonstrate redundancy inside the full trained model.

Integration diagnostics are reported per cohort. Numerical validation and randomization/convergence audits are separate saved files; this report does not silently certify them. Confidence intervals have no multiplicity correction. Georgia uses records because true patient IDs are unavailable.

Files: per_record.csv, curves.csv, summary.json, figures/reciprocal_occlusion.png, figures/attribution_similarity.png. Numeric source arrays remain in cohorts/<cohort>/numerical.npz.
