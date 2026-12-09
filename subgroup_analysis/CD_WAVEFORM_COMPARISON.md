# CD ECG waveform comparison and E07455 clarification

Fixed frozen CD targets; PTB-XL training folds1–8 versus the exact Chapman primary cohort. No model inference or label changes.

## Figures

**ECG examples labeled CD in PTB-XL training and Chapman–Shaoxing.**

![ECG examples labeled CD in PTB-XL training and Chapman–Shaoxing.](figures/11_cd_ecg_traces_paper.png)

Ten-second recordings are shown in leads II, V1 and V5 at identical time and amplitude scales. Columns denote datasets; rows separate records with and without the SVT diagnosis code. One record per stratum was selected by minimum robust distance to its 12-lead log amplitude-SD median, without using predictions or visual inspection. Stored normalization was inverted to mV; leads were median-centered and vertically offset for display, with no filtering. Stratum sizes are 1,375/8 for PTB-XL and 637/508 for Chapman. The four examples illustrate waveforms and do not estimate population distributions or establish the cause of misclassification. SVT denotes code presence; its absence does not imply a clinically excluded diagnosis. CD refers to the frozen benchmark target; the SVT-code groups are not clinical CD subtypes.

**Distribution shift in per-record ECG amplitude mean and standard deviation.**

![Distribution shift in per-record ECG amplitude mean and standard deviation.](figures/12_cd_waveform_distributions_paper.png)

Empirical cumulative distributions compare all 1,383 PTB-XL training CD records (folds 1–8) with 1,145 Chapman CD records. Each 10-s record contributes one temporal amplitude mean (a–c) and one temporal amplitude SD (d–f) per lead. The shared normalization is inverted to mV without per-record centering or outlier removal. Mean axes use a symmetric logarithmic scale, linear within ±0.001 mV; SD axes are logarithmic. All records receive equal weight. These are distributions of record-level features, not average ECG traces. Differences demonstrate shift in these features but do not establish that shift caused errors. All 12 leads and first-5-s pooled mean/SD are tabulated separately.

**Recording-start-aligned mean ECG waveforms and between-record standard deviation.**

![Recording-start-aligned mean ECG waveforms and between-record standard deviation.](figures/14_cd_mean_waveform_paper.png)

Solid lines show the pointwise mean across 1,383 PTB-XL training CD records and 1,145 Chapman CD records; shaded bands show ±1 population SD across records at each time point. All 10-s recordings are aligned at recording start, without R-peak alignment, filtering, centering or outlier exclusion, after inversion of the shared normalization to mV. Heartbeats occur at different times and can cancel in the average; these curves are not typical-heartbeat templates. Shading describes between-record variation and is not a confidence interval. The curves describe waveform moments, not label differences or causal effects.

## Mean and SD: definitions and all-lead results

Two different operations are reported. Figure 12 first computes a temporal mean and temporal SD within each ECG, then compares their distributions across records. Figure 14 computes the mean and SD across ECGs separately at every time sample. Its records are aligned only at recording start, so it is not a mean heartbeat morphology. Both use population SD (ddof=0), all records, and physical mV units; no baseline centering or outlier exclusion is applied to these statistics.

In the table below, each cell is the across-record mean ± across-record SD of the named per-record feature. Thus the SD-feature column summarizes each ECG’s temporal SD, not a confidence interval.

| Lead | Temporal mean: PTB-XL (mV) | Temporal mean: Chapman (mV) | Temporal SD: PTB-XL (mV) | Temporal SD: Chapman (mV) |
|---|---:|---:|---:|---:|
| I | -0.00159 ± 0.01337 | 0.00131 ± 0.07785 | 0.15613 ± 0.07600 | 0.15085 ± 0.09079 |
| II | -0.00050 ± 0.00587 | 0.01045 ± 0.07229 | 0.14861 ± 0.06771 | 0.19813 ± 0.11591 |
| III | 0.00109 ± 0.01299 | 0.00914 ± 0.07624 | 0.16830 ± 0.11040 | 0.17798 ± 0.13096 |
| aVR | 0.00100 ± 0.00802 | -0.00468 ± 0.06473 | 0.12626 ± 0.04840 | 0.15243 ± 0.08002 |
| aVL | -0.00131 ± 0.01285 | -0.00511 ± 0.06805 | 0.14418 ± 0.08878 | 0.13216 ± 0.09630 |
| aVF | 0.00028 ± 0.00752 | 0.00860 ± 0.06328 | 0.13847 ± 0.08269 | 0.17221 ± 0.11554 |
| V1 | 0.00427 ± 0.15933 | -0.00086 ± 0.09982 | 0.23673 ± 0.19940 | 0.24385 ± 0.18503 |
| V2 | -0.00086 ± 0.01636 | 0.00423 ± 0.09656 | 0.33968 ± 0.25343 | 0.43166 ± 0.26499 |
| V3 | -0.00124 ± 0.01659 | 0.00948 ± 0.10441 | 0.34903 ± 0.23868 | 0.44554 ± 0.26754 |
| V4 | -0.00119 ± 0.01995 | 0.00164 ± 0.11459 | 0.28791 ± 0.15603 | 0.41629 ± 0.23934 |
| V5 | -0.00097 ± 0.01051 | -0.00294 ± 0.12193 | 0.24683 ± 0.15115 | 0.35198 ± 0.18309 |
| V6 | -0.00135 ± 0.00911 | -0.01042 ± 0.12519 | 0.21539 ± 0.14114 | 0.30381 ± 0.19803 |

Mean voltage mainly reflects signed amplitude/baseline offset; it is not an ECG diagnosis. For lead V1, a retained PTB training CD record has a temporal mean of 5.88861 mV and strongly affects the across-record SD of means. No record was removed after viewing the results; medians/IQRs and ranges are retained in results/cd_mean_sd_statistics.json. A near-zero average does not imply identical waveforms or absence of distribution shift.

### Pooled amplitude moments in the model input window

The following mean ± SD pools the first 5 s of amplitude samples with equal record weights, matching model input duration. It is different from the feature summaries above. Full-10-s equivalents are retained in the JSON.

| Lead | PTB-XL first 5 s (mV) | Chapman first 5 s (mV) |
|---|---:|---:|
| I | -0.00149 ± 0.17332 | 0.00054 ± 0.17859 |
| II | -0.00154 ± 0.16379 | 0.00595 ± 0.23502 |
| III | -0.00006 ± 0.20073 | 0.00541 ± 0.22146 |
| aVR | 0.00147 ± 0.13550 | -0.00205 ± 0.17693 |
| aVL | -0.00069 ± 0.16871 | -0.00363 ± 0.16328 |
| aVF | -0.00081 ± 0.16126 | 0.00449 ± 0.21015 |
| V1 | 0.00320 ± 0.31860 | -0.00241 ± 0.29965 |
| V2 | 0.00086 ± 0.42618 | -0.00078 ± 0.50636 |
| V3 | 0.00028 ± 0.43139 | 0.00382 ± 0.52470 |
| V4 | -0.00165 ± 0.33271 | 0.00004 ± 0.48654 |
| V5 | -0.00033 ± 0.30223 | -0.00210 ± 0.40743 |
| V6 | -0.00064 ± 0.26740 | -0.00908 ± 0.37819 |

## Whole-cohort SD distribution and diagnosis-code evidence

SVT-code prevalence is 8/1,383 (0.58%) in PTB-XL training CD versus 508/1,145 (44.37%) in Chapman CD. Table entries are median [25th, 75th percentile] of each record’s 10-s amplitude SD, in mV. The ECDF distance is descriptive, with no independence-based p value. Repeated PTB patients are not treated as independent subjects for inference.

| Lead | PTB-XL train | Chapman | ECDF distance | First-5-s pooled SD: PTB / Chapman (mV) |
|---|---:|---:|---:|---:|
| I | 0.142 [0.105, 0.184] | 0.130 [0.092, 0.181] | 0.104 | 0.173 / 0.179 |
| II | 0.134 [0.105, 0.175] | 0.174 [0.116, 0.251] | 0.248 | 0.164 / 0.235 |
| III | 0.137 [0.093, 0.209] | 0.143 [0.098, 0.212] | 0.046 | 0.201 / 0.221 |
| aVR | 0.120 [0.094, 0.146] | 0.137 [0.097, 0.187] | 0.216 | 0.136 / 0.177 |
| aVL | 0.122 [0.085, 0.179] | 0.107 [0.075, 0.156] | 0.110 | 0.169 / 0.163 |
| aVF | 0.115 [0.084, 0.169] | 0.145 [0.094, 0.213] | 0.172 | 0.161 / 0.210 |
| V1 | 0.172 [0.117, 0.286] | 0.187 [0.128, 0.299] | 0.062 | 0.319 / 0.300 |
| V2 | 0.256 [0.179, 0.400] | 0.380 [0.261, 0.531] | 0.272 | 0.426 / 0.506 |
| V3 | 0.272 [0.208, 0.385] | 0.399 [0.278, 0.541] | 0.298 | 0.431 / 0.525 |
| V4 | 0.250 [0.194, 0.333] | 0.372 [0.274, 0.509] | 0.358 | 0.333 / 0.487 |
| V5 | 0.218 [0.167, 0.286] | 0.318 [0.231, 0.430] | 0.347 | 0.302 / 0.407 |
| V6 | 0.185 [0.138, 0.251] | 0.264 [0.187, 0.367] | 0.320 | 0.267 / 0.378 |

The first-5-s column is the pooled amplitude SD from the archived record-weighted distribution, not the median of per-record SDs. It describes the exact input duration used by the model. The 10-s table quantifies amplitude variability; it cannot establish conduction morphology, isolate device effects, or demonstrate that shift caused CD-to-STTC errors. Differences in diagnosis-code prevalence may also reflect annotation practices.

## What E07455 means

E07455 identifies one observed Georgia ECG recording (12 leads, 10 s), not a verified person shared with PTB-XL. The original header contains two diagnoses: IVCD (698252002) and sinus tachycardia (427084000). Georgia benchmark rules yield Normal + Other; only Normal remains among the four target classes, and the frozen target is Normal. The model predicts CD. Applying PTB rules counterfactually to the same two Georgia diagnosis codes yields Normal + CD. This is a comparison of mapping rules, not two ECGs from the same person. No cross-dataset patient link is available, so the number or labels of this person’s PTB ECGs, or other Georgia recordings, are unknown. Normal is a benchmark category, not a declaration of clinical normality.

## Reproduction and validation

Use `bash subgroup_analysis/run_cd_waveforms.sh prepare`, then `bash subgroup_analysis/run_cd_waveforms.sh extract --data-root /path/to/data_normalized_500hz` for four examples, then `bash subgroup_analysis/run_cd_waveforms.sh cohort-moments --data-root /path/to/data_normalized_500hz` for all CD waveforms, then `bash subgroup_analysis/run_cd_waveforms.sh render`. Set PYTHON_BIN to Python with NumPy and Matplotlib. Re-rendering existing results requires only the render stage. One CPU, no GPU, 4 GB RAM, 10 minutes per stage. Streaming cohort-moments uses float64 Welford updates, reading about 607 MB through NPY byte ranges without mapping the entire waveform files. All 2,528 record means and SDs match the historical features; time-wise pooled moments match the independently archived distributions for all 12 leads. Metadata/offset hashes and ordered waveform-slice hashes are recorded. Full waveform files are not rehashed. Record selections and source provenance remain in results/cd_waveform_comparison.json and results/cd_trace_extraction.json; new moments are in results/cd_cohort_time_moments.{npz,json} and results/cd_mean_sd_statistics.json. Historical artifact hashes match original run_3646354. Timestamped logs preserve commands, environment, source hashes, progress and exit status.

Label differences are analyzed separately in LABEL_DIFFERENCES.md and Figure 13. Same diagnosis codes are processed differently by the benchmark’s dataset-specific mappings; no physical ECG or patient has been identified as shared between these datasets. These waveform figures support feature-distribution comparisons only.

The fixed-model predictions and all 30 original subgroup outputs remain unchanged. The earlier failure-cause analysis remains exploratory; these figures add waveform amplitude evidence without converting association into causation.
