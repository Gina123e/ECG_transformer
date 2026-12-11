# ECG error and subgroup analysis

> Publication note: This document preserves the original experiment's methods, values, and conclusions. Files marked as external artifacts were not published in Git; historical "completed" statuses do not mean that a fresh checkout includes those outputs. Restore the required inputs before running the analysis or redrawing figures; see [Reproducibility and restoration scope](../provenance/REPRODUCIBILITY.md).

Analysis target: the user-selected fixed V2 checkpoint, seed44, epoch11; single-label Normal / CD / STTC / HYP classification. All metrics use frozen prediction caches; no training, inference, or label changes were performed.

## Methods and denominators

PTB-XL fold10 internal test N=1,798; Chapman/Shaoxing external test N=8,795; Georgia primary external test N=8,486. All 8,544 Georgia records are reported separately as a sensitivity analysis. We use 1,000 bootstrap replicates and 95% percentile intervals, resampling PTB by actual patient clusters and external cohorts by record. Subgroup masks are applied after sampling the full analysis cohort; the same weights are used for between-group differences. The base random seed is 42; cohort-specific offsets are recorded in results/manifest.json.

Intervals describe test-sampling uncertainty for a fixed model; exploratory multiple-group comparisons are not adjusted for multiplicity. Differences are interpreted as associations. Age and small-group rules are specified in PLAN.md: N<50 and class support<20 are flagged as sparse; absent-class recall is NA, and fixed-four-class Macro-F1 is not used to rank groups with absent classes. CIs with fewer than 95% valid bootstrap replicates are omitted.

## Overall and class-specific errors

| Cohort | N | Error rate [95% CI] | Macro-F1 [95% CI] | Balanced accuracy [95% CI] |
|---|---:|---|---|---|
| PTB-XL | 1,798 | 41.21% [38.74, 43.69] | 45.32% [42.49, 47.86] | 49.06% [46.22, 51.93] |
| Chapman/Shaoxing | 8,795 | 41.79% [40.80, 42.81] | 41.22% [40.09, 42.31] | 44.31% [43.15, 45.38] |
| Georgia | 8,486 | 49.14% [48.09, 50.18] | 46.29% [45.27, 47.41] | 48.55% [47.50, 49.78] |

| Cohort | Normal recall | CD recall | STTC recall | HYP recall |
|---|---|---|---|---|
| PTB-XL | 68.31% [65.32, 71.24] | 36.93% [29.47, 44.75] | 64.16% [57.81, 70.39] | 26.85% [21.51, 32.31] |
| Chapman/Shaoxing | 68.95% [67.79, 70.15] | 28.82% [26.28, 31.57] | 64.49% [61.61, 67.06] | 14.97% [12.39, 17.39] |
| Georgia | 55.81% [54.23, 57.41] | 57.61% [54.63, 60.76] | 58.07% [55.97, 60.11] | 22.72% [20.52, 24.84] |

Figure: overall confusion matrices (external artifact, not published in Git: `subgroup_analysis/figures/01_cohort_confusion.png`). Complete raw counts, row proportions, and CIs are in `results/confusion_matrices.json` and `results/confusion_rates.csv`.

## Plan 1: Age and sex

| Cohort | Age group | N | Error rate [95% CI] | Macro-F1 [95% CI] |
|---|---|---:|---|---|
| PTB-XL | <40 | 268 | 20.90% [15.85, 26.42] | 37.77% [28.00, 47.13] |
| PTB-XL | 40-59 | 553 | 33.82% [29.78, 38.20] | 45.06% [38.88, 50.45] |
| PTB-XL | 60-79 | 744 | 47.98% [44.22, 51.89] | 43.84% [39.96, 47.72] |
| PTB-XL | >=80 | 233 | 60.52% [54.20, 66.51] | 37.41% [31.44, 43.60] |
| Chapman/Shaoxing | <40 | 1,246 | 30.50% [27.84, 33.01] | 38.34% [34.87, 42.10] |
| Chapman/Shaoxing | 40-59 | 3,035 | 36.38% [34.50, 38.02] | 38.79% [36.80, 40.79] |
| Chapman/Shaoxing | 60-79 | 3,604 | 46.53% [44.94, 48.10] | 40.84% [39.22, 42.43] |
| Chapman/Shaoxing | >=80 | 910 | 56.48% [53.28, 59.64] | 37.74% [34.64, 40.65] |
| Georgia | <40 | 961 | 44.02% [40.79, 47.07] | 41.59% [38.14, 44.96] |
| Georgia | 40-59 | 2,763 | 47.16% [45.40, 48.97] | 44.45% [42.57, 46.30] |
| Georgia | 60-79 | 3,900 | 50.79% [49.14, 52.39] | 46.77% [45.27, 48.43] |
| Georgia | >=80 | 804 | 53.61% [50.19, 57.22] | 44.46% [40.98, 47.68] |
| Georgia | Unknown | 58 | 55.17% [41.82, 68.19] | 31.93% [CI unavailable] |

The 22 privacy-coded PTB test ages represent >89 years and enter the ≥80 group; 58 missing ages in the Georgia primary cohort remain Unknown. Class composition differs by age, so interpret results with class-specific recall; overall error differences cannot be attributed directly to age.

| Cohort | Male error rate [95% CI] | Female error rate [95% CI] | Female − Male error-rate difference (percentage points) [95% CI] |
|---|---|---|---|
| PTB-XL | 39.54% [36.31, 42.83] | 42.95% [39.51, 46.27] | 3.41 pp [-1.34, 8.23] |
| Chapman/Shaoxing | 43.16% [41.73, 44.62] | 40.10% [38.67, 41.62] | -3.06 pp [-4.99, -0.89] |
| Georgia | 51.14% [49.59, 52.54] | 46.86% [45.25, 48.34] | -4.28 pp [-6.47, -2.11] |

Age and sex are analyzed separately; sparse age×sex intersections were not calculated. Figures: age error rate (external artifact, not published in Git: `subgroup_analysis/figures/02_age_error.png`), age-specific class recall (external artifact, not published in Git: `subgroup_analysis/figures/03_age_recall.png`), sex error rate (external artifact, not published in Git: `subgroup_analysis/figures/04_sex_error.png`), and sex-specific class recall (external artifact, not published in Git: `subgroup_analysis/figures/05_sex_recall.png`).

## Plan 2: Record-level signal-quality annotations

| PTB quality group | N | Error rate [95% CI] | Macro-F1 [95% CI] |
|---|---:|---|---|
| no_artifact_annotation | 1,393 | 41.92% [39.14, 44.61] | 45.09% [42.03, 47.90] |
| artifact_annotated | 405 | 38.77% [34.14, 44.31] | 46.21% [40.10, 51.86] |

Annotated minus unannotated error-rate difference: -3.16 pp [-8.36, 2.56]. This is a record-level annotation association; absence of an annotation does not establish a clean signal, and the original artifact may lie outside the first 5 seconds used by the model.

The four quality annotations may overlap: baseline drift 191 records, static noise 239, burst noise 27, and electrode problems 2. Small groups remain in supplementary tables and are flagged sparse; the 2 electrode-problem records do not support reliable between-group inference. Corresponding record-level quality fields are unavailable for the two external cohorts; no unvalidated SQI was constructed. Figure: quality comparison and confusion matrices (external artifact, not published in Git: `subgroup_analysis/figures/06_quality_annotations.png`).

## Plan 3: Sites and devices

The main table displays PTB sites/devices meeting the prespecified N≥100 threshold. Other original groups, unknown sites, and small-group metrics remain in CSV files and are not collapsed into “other.” The overall reference includes each group, so group-minus-overall intervals use shared resampling weights.

| Dimension | Original code | Test N | Training N | Error rate [95% CI] | Macro-F1 [95% CI] |
|---|---|---:|---:|---|---|
| site | 2.0 | 687 | 2804 | 44.83% [40.57, 48.90] | 47.35% [43.12, 51.67] |
| site | 1.0 | 500 | 4265 | 43.80% [39.43, 48.26] | 41.68% [36.86, 46.25] |
| site | 0.0 | 434 | 6250 | 29.49% [24.89, 34.36] | 40.81% [34.84, 46.85] |
| device | CS-12 | 545 | 2272 | 45.87% [41.14, 50.46] | 45.42% [40.53, 49.90] |
| device | CS-12   E | 397 | 1923 | 25.44% [20.83, 30.22] | 41.10% [33.96, 47.46] |
| device | AT-6 C 5.5 | 312 | 2680 | 41.03% [35.74, 46.52] | 44.74% [38.15, 50.84] |
| device | AT-6     6 | 205 | 1516 | 43.41% [36.14, 50.48] | 41.94% [34.95, 48.27] |
| device | AT-60    3 | 134 | 506 | 40.30% [32.41, 50.00] | 54.87% [45.59, 62.61] |

Nonmissing site/device codes present in testing but unseen in training: None. Complete training coverage is in `results/training_metadata_coverage.csv`.

Site/device may be associated with class, demographic, and quality composition; these results do not establish that devices cause errors. Site codes are pseudonymous. External comparisons concern datasets/sources; folders cannot identify hospitals. Figures: site (external artifact, not published in Git: `subgroup_analysis/figures/07_site.png`), device (external artifact, not published in Git: `subgroup_analysis/figures/08_device.png`).

## Two recurring failure modes and label interpretation

Both error directions below recur in the three independent-source cohorts. They were selected by exploratory inspection of the complete confusion matrices; models, groups, and labels were not adjusted. Denominators are record counts in the corresponding frozen true class.

### Pattern 1: frozen Normal labels predicted as STTC

| Cohort | Errors / true-class N | Directional error rate [95% CI] | Errors whose predicted class is also an original positive target |
|---|---:|---|---:|
| PTB-XL | 158/1139 | 13.87% [11.80, 15.92] | 90/158 (57.0%) |
| Chapman/Shaoxing | 885/5616 | 15.76% [14.80, 16.70] | 404/885 (45.6%) |
| Georgia | 823/3641 | 22.60% [21.33, 23.96] | 314/823 (38.2%) |

This is Normal→STTC confusion under frozen single-label evaluation; it does not mean clinically normal ECGs were classified as abnormal. External rate differences are compatible with source/case-mix and label-distribution differences, but this analysis cannot isolate their causes. Their presence also rules out describing all errors as collapse toward the majority Normal class.

### Pattern 2: frozen HYP labels predicted as STTC

| Cohort | Errors / true-class N | Directional error rate [95% CI] | Errors whose predicted class is also an original positive target |
|---|---:|---|---:|
| PTB-XL | 69/257 | 26.85% [21.37, 32.28] | 50/69 (72.5%) |
| Chapman/Shaoxing | 288/795 | 36.23% [33.05, 39.68] | 175/288 (60.8%) |
| Georgia | 451/1483 | 30.41% [28.10, 32.77] | 250/451 (55.4%) |

Persistent HYP–STTC confusion should be interpreted with the original multiple-positive diagnosis indicators. Single-label classification requires one output and counts another positive diagnosis as an error. Limited HYP training support is relevant to class imbalance, but without controlled retraining experiments, imbalance cannot be established as the cause.

### Quantitative context for single-label compression

| Cohort | Single-positive-target N / error rate [95% CI] | Multiple-positive-target N / error rate [95% CI] | Fraction of all errors predicting another positive target class [95% CI] |
|---|---|---|---|
| PTB-XL | 827 / 15.84% [13.34, 18.53] | 971 / 62.82% [59.82, 66.01] | 507/741; 68.42% [64.87, 71.69] |
| Chapman/Shaoxing | 5454 / 28.66% [27.44, 29.92] | 3341 / 63.21% [61.56, 64.75] | 1513/3675; 41.17% [39.61, 42.82] |
| Georgia | 4985 / 38.50% [37.23, 39.78] | 3501 / 64.30% [62.64, 65.83] | 1585/4170; 38.01% [36.59, 39.52] |

“Multiple targets” means at least two positive targets among Normal/CD/STTC/HYP, not any two of the original seven classes. This supports label definition/single-label compression as one explanation for some apparent errors. Multiple-target groups also differ in disease composition and difficulty, so error-rate differences are not a pure causal label effect. Original y and all primary metrics remain unchanged; these cases are not automatically reclassified as correct or mislabeled. Figure: label multiplicity (external artifact, not published in Git: `subgroup_analysis/figures/09_label_multiplicity.png`).

Training class counts: Normal 9,249, CD 1,383, STTC 1,630, HYP 1,942 (N=14,204; 12,685 patients). The Normal proportion is 65.12% in training and 42.91% in Georgia primary. Class priors therefore differ, but this alone does not establish conditional distribution shift. Complete proportions are in `results/class_distribution.csv`.

## Sensitivity analysis, deliverables, and limitations

All 8,544 Georgia records (including the 58 records excluded by the original protocol because all seven class indicators are zero): error rate 49.29% [48.35, 50.42]; Macro-F1 46.18% [45.03, 47.16]. This analysis is reported separately and does not replace primary results. The 58 records with missing ages remain in primary and are distinct from these 58 label-excluded records.

- Complete statistical tables: `results/subgroup_metrics.csv`, `subgroup_support.csv`, `subgroup_differences.csv`, `confusion_rates.csv`, `label_difference_summary.csv`.
- Joined records: `results/joined_records.csv`; the first three records per error direction sorted by record_id are in `results/representative_errors.csv`. Waveforms were not read and morphological review was not claimed.
- All figures have PNG and PDF versions. Analysis input/code/output hashes, model identity, seeds, and validation results: `results/manifest.json`; complete commands, environment, start/end times, and exit status: `logs/analysis_*.log`.
- This is a post hoc review of errors from an existing fixed model, not a new blinded evaluation, and is not used for model selection or tuning. Actual cross-record patient mappings are unavailable externally, so record-level CIs may not capture within-patient dependence.
- Reproduction: from the project root, run `PYTHON_BIN=/path/to/python bash subgroup_analysis/run_analysis.slurm`. See README for complete input paths and overwrite protection.
