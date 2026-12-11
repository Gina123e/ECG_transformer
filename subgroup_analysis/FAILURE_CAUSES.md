# Failure modes under distribution shift, class imbalance, and label differences

> Publication note: This document preserves the original experiment's methods, values, and conclusions. Files marked as external artifacts were not published in Git; historical "completed" statuses do not mean that a fresh checkout includes those outputs. Restore the required inputs before running the analysis or redrawing figures; see [Reproducibility and restoration scope](../provenance/REPRODUCIBILITY.md).

Fixed V2, seed 44, epoch 11. This reassessment follows the user's definitions: label differences mean cross-dataset diagnosis-to-class mapping differences, rather than within-record label overlap. Results are exploratory associations, not controlled causal estimates.

## 1. Distribution shift: SVT-code prevalence differs within the benchmark CD class

The diagnosis code 426761007 is named SVTAC in the PTB mapping and SVT in Chapman. The frozen BenchMD rules map it to CD in all three sources. In the official PTB-XL taxonomy, SVTAC is a rhythm statement, not a CD diagnostic subclass. These groups therefore describe diagnosis-code composition within the benchmark CD label, not clinical CD subtypes. This example has no cross-source disagreement in the SVT-to-CD mapping.

| Evidence | PTB training | PTB test | Chapman | Georgia |
|---|---:|---:|---:|---:|
| SVT-coded records within frozen CD | 8/1,383 (0.58%) | 1/176 (0.57%) | 508/1,145 (44.37%) | 16/1,137 (1.41%) |
| SVT-coded CD predicted STTC | Not evaluated | 0/1 | 284/508 (55.91%) | 8/16 (50.00%) |
| All CD predicted STTC | Not evaluated | 39/176 (22.16%) | 500/1,145 (43.67%) | 212/1,137 (18.65%) |

In Chapman, CD-labeled records carrying this code account for 284/500 (56.8%) CD-to-STTC errors. The error rate is 55.91% with the code versus 33.91% without it. Among records with only one positive target class, the difference persists: 237/437 (54.23%) versus 49/172 (28.49%). Only 33 of the 284 errors in this code-defined group originally include STTC, so label overlap does not account for most of them.

Interpretation: training coverage of CD-labeled records carrying this code is limited while it comprises nearly half of Chapman CD records. Across all four training classes, 18 records contain SVTAC; 8 have frozen target CD. This is direct evidence of diagnosis-code composition shift within the benchmark CD class associated with a recurring error. PTB test n=1 and Georgia n=16 are too small to characterize code-defined group performance reliably; no controlled retraining establishes a causal effect. PTB counts use SCP code presence, including SVTAC values recorded as 0.0, without interpreting those values as clinical probabilities. This analysis measures diagnosis-code composition, not waveform-feature shift; source-specific annotation practices may also affect code prevalence.

## 2. Label differences: the same diagnosis maps to different benchmark classes

A focused report and separate figure are available in LABEL_DIFFERENCES.md (external artifact, not published in Git: `subgroup_analysis/LABEL_DIFFERENCES.md`). Numeric figure data and source hashes are saved in results/label_differences_figure_data.json.

| Diagnosis code | PTB mapping | External mapping | Corresponding error |
|---|---|---|---|
| 698252002, IVCD | CD | Georgia: Other | Non-CD records predicted CD |
| 111975006, prolonged QT | STTC | Chapman/Georgia: Other | Non-STTC records predicted STTC |

These rules are present in the fixed benchmark implementation, not inferred from its confusion matrix. All seven indicators reconstructed from the original headers match the saved external labels for all 17,281 primary records. In PTB training, 470 IVCD-coded records have CD indicators (196 frozen CD targets); 82 LNGQT-coded records have STTC indicators (40 frozen STTC targets).

For Georgia, the following comparison restricts both groups to records whose original external CD indicator is zero:

| Frozen true class | IVCD mapping disagreement: predicted CD | Comparator without PTB-positive/CD-negative mapping disagreement: predicted CD |
|---|---:|---:|
| Normal | 8/19 (42.11%) | 238/3,339 (7.13%) |
| STTC | 13/41 (31.71%) | 222/1,875 (11.84%) |
| HYP | 3/8 (37.50%) | 167/1,137 (14.69%) |
| All three classes | 24/68 (35.29%) | 627/6,351 (9.87%) |

Example: E07455 is one observed Georgia ECG recording, with two original diagnosis codes: sinus tachycardia and IVCD. Applying PTB rules counterfactually to these same Georgia codes yields Normal+CD; its actual Georgia mapping is Normal+Other. Only Normal remains among the four target classes; its frozen target is Normal and the model predicts CD. This compares mapping rules, not ECGs from a person shared across datasets. No cross-dataset patient link is available; the number and labels of this person's PTB ECGs, or other Georgia ECGs, are unknown. Normal is a benchmark category rather than a clinical declaration. This is a concrete cross-source label-definition conflict, not simply another positive label in the external record.

Across all verified mapping differences (including additional ischemia codes beyond the two examples above), strictly requiring an erroneous predicted class to be positive under PTB rules but negative under external rules identifies 5/3,675 Chapman errors and 68/4,170 Georgia errors (73 distinct records). These are 0.14% and 1.63% of the corresponding total errors, not estimated causal fractions. The mapping mechanism is real, but waveform feature reliance and clinical correctness are not established. Comparisons are exploratory, unadjusted for co-diagnoses or demographics, and have no newly estimated intervals.

## 3. Class imbalance: recurring misses exist, but the causal explanation is not established

| Cohort | HYP predicted Normal | Predicted Normal prevalence | True Normal prevalence |
|---|---:|---:|---:|
| PTB-XL | 65/257 (25.29%) | 50.78% | 63.35% |
| Chapman | 257/795 (32.33%) | 51.13% | 63.85% |
| Georgia | 299/1,483 (20.16%) | 33.37% | 42.91% |

Training Normal prevalence is 65.12%, but the model does not overpredict Normal globally. Original Normal indicators are also present in 62/65 PTB, 222/257 Chapman, and 76/299 Georgia HYP-to-Normal errors. Among single-target HYP records, the rates are 2/11, 22/112, and 177/584 respectively; PTB support is sparse. The model already uses class weights [1,2,5,2]. The archived search lacks an unweighted comparison, and the comparable stronger-weight run lacks stored class-specific predictions. Thus HYP-to-Normal is a real failure mode, but attributing it to class imbalance is not supported by the available controls.

## Methods, limits and reproducibility

No prediction, label, normalization, model selection, or frozen result changed. No training, inference, waveform review, or bootstrap was repeated. Cohorts remain PTB fold10=1,798, Chapman=8,795, Georgia primary=8,486. Existing overall directed-error intervals are available in results/confusion_rates.csv; newly inspected diagnosis subsets are descriptive counts without uncertainty intervals. The full audits retain all inspected contrasts, including single-factor age/sex/label-multiplicity standardization and small-cell limitations. They do not form a preregistered or independently held-out causal study.

Run `PYTHON_BIN=python3 bash subgroup_analysis/run_failure_causes.sh` from the project root. The standard-library entry verifies the archived source audits and original input hashes, independently recounts the core findings from records/headers, and builds this report plus results/failure_cause_reassessment.json. PTB metadata resolves to the local data/manifests copy or the existing server data/1.data/physionet.org/files/ptb-xl/1.0.3 original; both must match the archived input hash. Original audit logs include their full reproduction commands; logs/audit_imbalance_failure_modes_20261208.sh is the archived imbalance audit entry. Resources: one CPU, no GPU, suggested 4 GB / 10 minutes.

Add `--figures` to generate the separate label-differences figure with Matplotlib; NumPy and Matplotlib versions are logged by the Bash wrapper. English title/caption are separate from the PNG/PDF/SVG. The focused report, numeric plot data, and output provenance are generated by this same main program.

Archived audits: results/failure_label_mapping_audit.json; logs/cross_dataset_label_mapping_audit_20261208.log; logs/distribution_failure_audit_20261208.{json,log}; logs/imbalance_failure_audit_20261209T020112Z_41493.{json,log}.

Source: [BenchMD label-generation rules at the exact frozen commit](https://github.com/rajpurkarlab/BenchMD/blob/2d1fe92290c65b685ad524b2f3c42306c704e212/src/datasets/ecg/generate_labels.py). The source was inspected via AST; its label-generation code was not executed. Official taxonomy: [PTB-XL 1.0.3 SCP statements](https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv). Historical audit keys containing subtype are retained for compatibility; they do not establish clinical subtype membership.
