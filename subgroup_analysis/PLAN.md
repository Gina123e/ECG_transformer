# Required error and subgroup analysis: implementation plan

Date: 2026-12-08. Status: **The grouping plan is confirmed and centralized in `subgroup_analysis/` at the user's request; subgroup performance has not yet been calculated.**

Four dimensions are organized into three work packages: demographics (age group + sex), signal quality, and acquisition source (site + device). This plan reuses the completed metadata review, fixed model, and prediction caches to identify groups and classes prone to errors and then explain recurring errors. Overall test results already exist. This is a methodological agreement made before subgroup analysis, not a prospective preregistration.

## Fixed analysis target and preparation

- Main model: V2 seed44 specified by `model/configs/best_hyperpara.selection.json`, from `model/runs/main_v2/main_v2_valf1_earlystop_seed44`; checkpoint SHA256 `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`. This plan adds no baseline-model comparison.
- Prediction inputs: `evaluations/frozen_test/predictions/{test,chapman_shaoxing,georgia}_predictions.npz` within that run. Preserve y, probabilities, record_id, groups, primary, and model identity.
- Fixed data: PTB-XL folds 1–8 for training, fold9 for validation, fold10 for internal testing; Chapman/Shaoxing and Georgia externally. Analyze fold10 and the two external tests separately by dataset. Training data describe class distributions and metadata coverage only and do not enter test metrics.
- Primary cohorts: PTB 1,798, Chapman 8,795, Georgia 8,486. All 8,544 Georgia records form a separate sensitivity analysis; preserve the primary mask excluding 58 records by label.
- Fixed class order: Normal / CD / STTC / HYP. Predictions use argmax of original probabilities; no new thresholds, model selection, or changes to frozen single labels.
- Join metadata by unique record_id; require zero unmatched records, no one-to-many expansion, and unchanged IDs, labels, and primary masks. The joined table has one row per record and at least dataset, record_id, patient/group ID, y_true, y_pred, probabilities, error, age_raw, age_group, sex, quality annotations, site, device, and primary.
- Report subgroup×class sample sizes and missingness before errors. Boundaries and sparsity rules depend only on this plan and metadata support, not on which group performs worst.
- Review basis: the 2026-12-08 metadata review in `data/README.md` and `subgroup_analysis/results/subgroup_metadata_audit_20261208.json`. Do not reread waveforms or train models.

## Shared metrics and uncertainty

For every dataset×subgroup, report records, independent resampling units, true support for the four classes, missing/unknown counts, errors and error rate (errors/N), class precision/recall/F1, fixed-four-class Macro-F1, and a 4×4 confusion matrix with counts and true-class row normalization. Prioritize **error rate and class-specific recall**; Macro-F1 is supplementary. Do not describe minority-class performance using accuracy alone.

Class proportions affect overall error and F1. Compare class-specific recall within each dataset first, report balanced accuracy (mean recall across the four classes) when all four are supported, and then interpret aggregate differences. Do not merge datasets into one demographic error table or treat age/sex differences as sufficient evidence of causality or discrimination. Age×sex intersections are not primary analyses; consider them only as explicitly exploratory analyses with adequate support.

Use 95% CIs from 1,000 bootstrap replicates with random seed 42, reusing benchmark metric definitions and resampling principles. Resample the complete PTB test cohort by actual patient_id, retain all records per sampled patient, then apply subgroup masks; this preserves dependence when a patient's records enter different subgroups. The externally verifiable unit is the record. Chapman cache groups are unique per record; do not present the BenchMD `patient` column as a verified cross-record patient ID. Georgia also uses record-level sampling, with unknown patient repetition acknowledged.

Within each dataset, use identical resampling weights for all subgroups and prespecified differences. Obtain intervals directly from the difference distribution rather than comparing two independent CIs for overlap. CIs describe test-sampling uncertainty for a fixed model, not training-seed uncertainty. Report estimates and intervals by default, without large numbers of significance tests or significance-based ranking.

Sparse-support rules are descriptive thresholds, not power guarantees:

- Retain all groups in the full table. Flag N<50 as `sparse`; do not treat these as reliable rankings or primary conclusions. State “insufficient evidence” when precise comparisons are unsupported.
- Flag interpretation of class recall/F1 when true support<20. With support=0, recall is NA and the corresponding confusion row is not filled by dividing by zero. Preserve predicted-class counts to retain false-positive information.
- Keep the benchmark's fixed-four-class F1 convention (zero_division=0) and record `all_four_classes_present`. Macro-F1 for groups missing classes is a qualified descriptive value, not a ranking metric. Do not silently average only observed classes.
- Mark a bootstrap replicate invalid when its metric denominator is zero, the group is empty, or required four-class coverage fails; record valid replicate counts separately. Flag CIs with fewer than 95% valid replicates as unstable rather than inventing values.
- Keep missing age, unknown sex, and missing site separate. Do not impute or assign them to the reference group. Overall cohort metrics retain these records.

## Plan 1: Demographics (age group + sex)

**Question:** Within each dataset, do error rate and class-specific recognition differ by age or sex? Are differences concentrated in particular class-support patterns or external distribution changes?

| Variable | Prespecified groups | Scope | Special handling |
|---|---|---|---|
| Age | <40, 40–59, 60–79, ≥80; separate Unknown | Each test cohort separately | The <40 group includes children and is not called a young-adult group; privacy-coded ages in the 300 range enter ≥80 with a censored flag |
| Sex | Male, Female; separate Unknown | Each test cohort separately | PTB 0=Male, 1=Female; external values use header mappings without inferring other identity information |

PTB and Chapman test ages/sex are complete; Georgia primary has 58 missing ages and complete sex. The 22 privacy-coded PTB test ages mean >89 years; do not estimate exact ages. Fix boundaries before calculating performance. Retain sparse groups with flags rather than merging them based on error rates.

Implementation order:

1. Report age/sex×class counts and proportions separately for the three cohorts.
2. Calculate group error rate, class recall, Macro-F1, and CIs, focusing on within-class variation by age/sex.
3. Prespecify descriptive differences: each age group versus 40–59, and Female minus Male. The reference is a display convention, not a clinically optimal group. Do not force a difference conclusion when the reference is missing or too sparse.
4. Compare internal and external class-specific performance within the same age/sex groups to inform distribution-shift discussion. Show class composition alongside it; do not attribute all cross-cohort differences to demographics.

Deliverables: demographic support and metric tables, age error/recall point-interval plots faceted by cohort, and sex-comparison figures. Put complete confusion matrices in supplementary tables and describe patterns supported by repeated errors.

## Plan 2: Signal quality

**Question:** Are records with quality annotations more likely to be misclassified? Which classes and confusion directions differ most?

The primary analysis uses PTB fold10 only, with `baseline_drift`, `static_noise`, `burst_noise`, and `electrodes_problems`.

- Primary groups: any nonempty field → `artifact_annotated` (405 records); all four fields empty → `no_artifact_annotation` (1,393 records). The latter is not verified clean or high-quality.
- Secondary analysis: show annotated/unannotated groups for each of the four types. Annotations overlap, so their counts cannot be summed as independent samples. Electrode problems have only 2 records: report cases/counts, without reliable performance inference. Burst noise has only 27 records and follows sparse-group rules.
- Do not automatically treat `extra_beats` or `pacemaker` as low quality; normalization `quality_report.json` is not a record-level quality grade.
- Annotations concern the original recording, but the model uses its first 5 seconds. The artifact may fall outside those 5 seconds. Describe records with quality annotations without claiming the model input necessarily contains the artifact.

Compare annotated-minus-unannotated error rates, class recall differences, and confusion directions, alongside class composition. If waveform examples are needed later, select correct/incorrect cases by a fixed rule within the established groups, mark the actual 5-second input, and avoid selecting only visually severe error cases.

For both external cohorts, state that record-level manual quality metadata are unavailable. If cross-dataset quality analysis is later required, treat it as an extension: define interpretable waveform proxies (e.g., flatness, unusual amplitude, baseline drift), set thresholds on training data only, validate measurement and normalization effects, then apply uniformly. This extension is not required for the current three plans and is not a clinically validated SQI.

Deliverables: two-group quality metrics and CI plots, quality-group confusion matrices, secondary counts and sparsity notes, and a few reviewable waveform examples if needed.

## Plan 3: Acquisition source (site + device)

**Question:** Does performance vary across PTB site/device codes, and does this coincide with training coverage, class composition, or quality-annotation distributions?

Analyze site and device separately, avoiding a large sparse site×device primary grouping. PTB test has 35 nonmissing site codes (1 missing-site record) and 11 original device codes (none missing).

1. Preserve raw site/device values and separately derive display labels with surrounding whitespace removed. Do not infer hospitals from pseudonymous sites or merge device models/software versions without evidence.
2. First report N, four-class support, age/sex composition, and quality-annotation proportions for every site/device.
3. Main figures show N≥100; complete tables retain all original groups, with N<100 entries treated as small-group supplements. This display/stability threshold does not guarantee narrow CIs; shared class-support rules still apply.
4. Do not merge small sites/devices into an interpretable “other device” performance group or remove them from overall test metrics.
5. Use the within-dataset overall result as reference and calculate group-minus-overall differences within the same bootstrap samples. The reference includes the group and is not an independent control. Sort by code or N rather than choosing the worst devices by error rate.
6. To interpret shift, exactly join official metadata to frozen four-class training records and check site/device training support. Distinguish unseen from rare in training; do not infer source from test outcomes.

The external sources support dataset-level PTB/Chapman/Georgia comparisons, described as source/domain shift. Existing metadata do not support external hospital/device conclusions; paths g1 and 01/010 are not hospital IDs.

Deliverables: one support/metric table and CI plot each for site and device, plus training-coverage supplements. Discuss confounding by class, age, and quality rather than assigning observed differences directly to devices.

## At least two recurring failure modes from subgroup results

First report class recall, counts, and row-normalized confusion matrices for all three cohorts. Identify true→predicted directions that recur across multiple samples. Each pattern must report errors, its true-class denominator, affected cohorts/subgroups, and uncertainty. One error example is not a recurring pattern.

Prioritize the following explanations and retain only those supported by evidence:

1. **Class imbalance/distribution changes:** a minority class repeatedly predicted as Normal or another abnormal class; interpret using frozen training counts, test proportions, and cross-cohort class recall. Prior shifts alone do not establish conditional shifts or causal mechanisms.
2. **Label-definition differences:** within the same fixed error set, check whether the prediction is another positive class in the original seven BenchMD indicators, and compare single-positive versus multiple-positive records. Use the official Normal/CD/STTC/HYP column mapping. Do not regenerate labels or call all such cases annotation errors. Zero-positive cases remain only in the established Georgia sensitivity analysis.
3. **Quality-related errors:** a confusion direction repeatedly increases among artifact_annotated records; describe the association using within-class comparisons, support, and waveform examples if needed. State annotation-window and sample-selection limits.

Do not force unsupported candidates into conclusions. Identify other reviewable patterns from counts/confusion matrices or explicitly state insufficient evidence. Describe each final pattern in this order: observed error → repeated evidence → possible explanation → alternatives/limitations.

## Implementation, outputs, and acceptance

At the user's request, all task code, results, figures, and logs belong in `subgroup_analysis/` under the project root. Formal analysis uses one main program, `subgroup_analysis/analyze.py`, reuses metrics from `baseline_bench/benchmark.py`, and runs through one Bash entry, `subgroup_analysis/run_analysis.slurm`. Existing `audit_subgroup_metadata.sh` handles the completed metadata-availability review; the formal analysis script had not yet been created when this plan was written. Reuse the existing NumPy environment. Metadata/cache statistics need CPU only. Suggested resources: one task, 1 CPU, 4 GB RAM, 30-minute limit. If bootstrap exceeds this, preserve failure logs before adjusting resources and retrying.

Write statistics to `subgroup_analysis/results/`, including `subgroup_support.csv`, `subgroup_metrics.csv`, `subgroup_differences.csv`, `confusion_matrices.json`, and `manifest.json`; figures to `subgroup_analysis/figures/`; and the report to `subgroup_analysis/REPORT.md`. The one-row-per-record join table may remain in results for review without duplicating waveforms. `subgroup_analysis/logs/` records commands, parameters, source/input/model hashes, environment versions, job ID, progress, start/end times, errors, and exit status.

Suggested order: fix inputs and joins → support-only checks → Plan 1 → Plan 2 → Plan 3 → failure modes → report. Acceptance criteria: mutually exclusive group counts plus unknowns equal cohort totals; confusion counts equal group N; overall results match recalculation from frozen predictions; errors complement accuracy; labels/primary remain unchanged; CIs record resampling units and valid replicate counts; missing fields, sparse groups, and privacy-coded ages are disclosed.

This historical step saved the plan only: no computation was submitted, subgroup metrics were not calculated, and models/data were not changed.
