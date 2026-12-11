# Conference-paper figure titles and captions

> Release note: This document preserves the methods, values, and conclusions of the original experiment. Files marked as external artifacts are not included in the Git release; historical "completed" statuses do not mean that a new checkout contains those artifacts. Restore the required inputs before running the analysis or regenerating figures; see [Reproducibility and restoration scope](../provenance/REPRODUCIBILITY.md).

Prepared 2026-12-08 from the frozen analysis tables, `REPORT.md`, and `PLAN.md`. These captions accompany the `_paper` PNG/PDF files. Figure titles and explanatory notes belong outside the image; panel headings, axis labels, legends, and sample counts remain inside it. The captions can be pasted directly into a manuscript; explanatory notes follow each caption.

All figures describe the fixed V2 seed44, epoch11 ECG classifier with four frozen evaluation labels (Normal, CD, STTC, and HYP). No predictions, labels, subgroup estimates, or confidence intervals were changed for this presentation revision. Figures use the primary cohorts: PTB-XL fold10 (1,798 records), Chapman/Shaoxing (8,795 records), and Georgia (8,486 records). The separate Georgia sensitivity cohort is not shown. The captions are written to stand alone, so repeated methodological details are intentional. Numbering can be changed to match the manuscript.

## 01 Cohort confusion

**Title:** Class-wise prediction errors across internal and external ECG cohorts

**Caption:** Confusion matrices for the fixed four-class ECG classifier on the (1) PTB-XL internal test cohort (1,798 records), (2) Chapman/Shaoxing external cohort (8,795 records), and (3) Georgia primary external cohort (8,486 records). Rows indicate frozen reference labels and columns indicate predicted labels. Each cell reports the record count and the percentage within its reference-label row; color represents the same row percentage on a common 0–100% scale. Rows with no reference-label support, if present, are marked NA. The Normal→STTC and HYP→STTC error directions recur across all three cohorts. “Normal” denotes the frozen evaluation label and does not establish clinical normality when the original record has additional positive diagnosis indicators. Cross-cohort differences are descriptive and may reflect case mix and label distributions.

**Explanatory title:** Class-wise prediction errors across internal and external ECG cohorts

**Explanatory note:** From left to right, the confusion matrices show the fixed four-class model on the PTB-XL internal test set (1,798 records), the Chapman/Shaoxing external test set (8,795 records), and the Georgia primary external test set (8,486 records). Rows indicate frozen reference labels and columns indicate predictions. Each cell shows the record count and the row percentage within that reference class; colors share a 0–100% scale. Rows without reference-class support are marked NA. Normal→STTC and HYP→STTC recur in all three cohorts. Normal is the frozen evaluation label; records may have other positive original diagnoses and therefore cannot be assumed to be clinically normal. Differences between cohorts may involve case mix and label distributions and are descriptive comparisons.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/01_cohort_confusion_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/01_cohort_confusion_paper.pdf`)

## 02 Age error rate

**Title:** Classification error rates across age groups

**Caption:** Age-stratified error rates of the fixed four-class ECG classifier in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Subgroup labels give the number of records. Points show the fraction of incorrect frozen-label predictions; horizontal bars show 95% percentile confidence intervals from 1,000 bootstrap resamples of the complete eligible cohort, with subgroup membership applied after resampling. PTB-XL resampling uses patient clusters; external-cohort resampling uses records. Hollow points indicate fewer than 50 records. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are omitted; a displayed group with n=0 has no point estimate. The PTB-XL privacy-coded ages representing >89 years are included in the ≥80 group. Georgia's 58 records with missing age remain in a separate group. Overall error increases across the observed age groups, but differences in class composition preclude a causal interpretation of age.

**Explanatory title:** Classification error rates across age groups

**Explanatory note:** From left to right, the panels show age-group error rates for the fixed four-class model in PTB-XL, Chapman/Shaoxing, and the Georgia primary cohort, with record counts beside the group labels. Points indicate error proportions against the frozen labels; horizontal bars indicate 95% percentile confidence intervals from 1,000 bootstrap resamples. Each resample draws from the complete eligible cohort before applying subgroup membership; PTB uses patient clusters and external cohorts use records. Hollow points indicate N<50. Undefined estimates and intervals with fewer than 95% valid replicates are omitted; groups with N=0 have no estimate. Privacy-coded PTB ages representing >89 years enter the ≥80 group, and the 58 Georgia records with missing age are reported separately. Overall error increases across age groups, but differences in class composition prevent attributing these differences directly to age.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/02_age_error_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/02_age_error_paper.pdf`)

## 03 Age-specific recall

**Title:** Class-specific recall across age groups

**Caption:** Recall for the Normal, CD, STTC, and HYP frozen reference classes across age groups in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Each point is the correctly classified fraction among records of the corresponding reference class within an age group; subgroup labels report total records, not class-specific support. Horizontal bars are 95% percentile confidence intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB-XL and records for the external cohorts. Hollow points indicate fewer than 50 subgroup records or fewer than 20 records of the corresponding reference class. Recall with zero class support is undefined and omitted, as are intervals with fewer than 95% valid bootstrap replicates. Empty groups have no estimates. PTB-XL privacy-coded ages representing >89 years enter the ≥80 group; missing ages are reported separately. These unadjusted comparisons describe class-specific associations with age group.

**Explanatory title:** Class-specific recall across age groups

**Explanatory note:** From left to right, the panels show age-group recall for Normal, CD, STTC, and HYP in PTB-XL, Chapman/Shaoxing, and the Georgia primary cohort. Each point uses the corresponding reference-class count within the age group as its denominator; N beside a group label is the total group size. Horizontal bars show 95% percentile intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB and records for external cohorts. Hollow points indicate total group N<50 or corresponding class support<20. Recall with zero class support is undefined and omitted; intervals with fewer than 95% valid replicates are omitted, and empty groups have no estimates. Privacy-coded PTB ages representing >89 years enter the ≥80 group; missing ages are reported separately. These subgroup associations are unadjusted for confounding factors.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/03_age_recall_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/03_age_recall_paper.pdf`)

## 04 Recorded-sex error rate

**Title:** Classification error rates by recorded sex

**Caption:** Error rates of the fixed four-class ECG classifier by recorded sex in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Subgroup labels report record counts; points show the fraction of predictions that disagree with the frozen reference label. Horizontal bars represent 95% percentile confidence intervals from 1,000 bootstrap resamples of each complete cohort, using patient clusters for PTB-XL and records for the external cohorts. Hollow points denote groups with fewer than 50 records. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are omitted. Recorded sex is complete in these cohorts; categories labeled Unknown have n=0 and no estimate. These are unadjusted comparisons across recorded metadata categories, and differences in case mix may contribute to the observed error rates. The direction of the female–male difference is not consistent across all three cohorts.

**Explanatory title:** Classification error rates by recorded sex

**Explanatory note:** From left to right, the panels show sex-group error rates for the fixed four-class model in PTB-XL, Chapman/Shaoxing, and the Georgia primary cohort. Group labels give record counts; points indicate the proportion of predictions that disagree with frozen reference labels. Horizontal bars show 95% percentile confidence intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB and records for external cohorts. Hollow points indicate N<50; undefined estimates and intervals with fewer than 95% valid replicates are omitted. Recorded sex is complete in all three cohorts, so Unknown (unknown/missing) categories have N=0 and no estimates. These comparisons are unadjusted for case mix or other factors. The direction of the female–male error-rate difference is not consistent across the three cohorts.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/04_sex_error_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/04_sex_error_paper.pdf`)

## 05 Recorded-sex recall

**Title:** Class-specific recall by recorded sex

**Caption:** Recall of the fixed four-class ECG classifier by recorded sex in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Colors identify the frozen reference classes Normal, CD, STTC, and HYP. Each point uses the corresponding true-class count as its denominator, whereas subgroup labels show the total number of records. Bars show 95% percentile confidence intervals from 1,000 complete-cohort bootstrap resamples with patient clusters for PTB-XL and records for the external cohorts. Hollow points indicate fewer than 50 subgroup records or fewer than 20 records of the corresponding reference class. Zero-support recall and intervals with fewer than 95% valid bootstrap replicates are omitted. Recorded sex is complete; categories labeled Unknown have n=0 and no estimates. The comparisons describe class-specific performance within recorded sex categories without adjustment for other patient or acquisition characteristics.

**Explanatory title:** Class-specific recall by recorded sex

**Explanatory note:** From left to right, the panels show sex-group recall for the fixed four-class model in PTB-XL, Chapman/Shaoxing, and the Georgia primary cohort, with colors indicating Normal, CD, STTC, and HYP. Each point uses the corresponding reference-class count within the group as its denominator; N beside the label is the total group size. Horizontal bars show 95% percentile intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB and records for external cohorts. Hollow points indicate total group N<50 or class support<20. Recall with zero class support and intervals with fewer than 95% valid replicates are omitted. Recorded sex is complete, so Unknown (unknown/missing) categories have N=0 and no estimates. These comparisons are unadjusted for other demographic or acquisition factors.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/05_sex_recall_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/05_sex_recall_paper.pdf`)

## 06 Artifact annotations

**Title:** Classification performance by record-level artifact annotation in PTB-XL

**Caption:** Performance of the fixed four-class ECG classifier in the PTB-XL internal test cohort, comparing records without artifact annotations (n=1,393) with artifact-annotated records (n=405). The four panels, arranged from left to right, show (1) overall error rate, (2) class-specific recall, (3) the confusion matrix without artifact annotation, and (4) the confusion matrix with artifact annotation. A record is artifact-annotated when at least one of the baseline-drift, static-noise, burst-noise, or electrode-problem fields is nonempty. Points show estimates and bars show 95% percentile intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow points indicate fewer than 50 subgroup records or fewer than 20 corresponding true-class records. Undefined estimates and intervals with fewer than 95% valid replicates are omitted. Confusion-matrix cells show counts and percentages within each frozen reference-label row. Absence of an annotation does not establish a clean signal, and record-level artifacts may lie outside the model's first-five-second input. These descriptive comparisons do not isolate an effect of signal quality.

**Explanatory title:** Classification performance by record-level artifact annotation in PTB-XL

**Explanatory note:** The fixed four-class model is compared between 1,393 PTB-XL internal test records without artifact annotations and 405 with annotations. From left to right, the four panels show (1) overall error rate, (2) class-specific recall, (3) the confusion matrix without artifact annotations, and (4) the confusion matrix with artifact annotations. A record is annotated if any baseline-drift, static-noise, burst-noise, or electrode-problem field is nonempty. Points show estimates; horizontal bars show 95% percentile intervals from 1,000 patient-cluster bootstrap resamples of the complete cohort. Hollow points indicate total group N<50 or corresponding reference-class support<20; undefined estimates and intervals with fewer than 95% valid replicates are omitted. Confusion-matrix cells show counts and row percentages within each frozen reference class. Absence of annotation does not establish a clean signal, and record-level artifacts may occur outside the first 5 seconds used by the model. These comparisons therefore cannot isolate a causal effect of signal quality.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/06_quality_annotations_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/06_quality_annotations_paper.pdf`)

## 07 Site codes

**Title:** Classification performance across PTB-XL acquisition-site codes

**Caption:** Overall error rate (1) and class-specific recall (2) of the fixed four-class ECG classifier for PTB-XL test-set site codes with at least 100 records. Raw site codes are retained and ordered by descending sample size, with code as a tie-breaker; labels report record counts. Points show estimates and bars show 95% percentile confidence intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow recall markers denote fewer than 20 records of the corresponding reference class; zero-support recall and intervals with fewer than 95% valid replicates are omitted. The dashed line is the overall PTB-XL test error rate (41.21%), which includes each displayed subgroup as well as smaller and missing-site groups. Smaller groups remain in the result tables. Site codes are pseudonymous identifiers, and observed differences may reflect class composition and other patient or acquisition characteristics rather than an isolated site effect.

**Explanatory title:** Classification performance across PTB-XL acquisition-site codes

**Explanatory note:** Panel (1) shows overall error rate and panel (2) shows class-specific recall, displaying only PTB-XL test-set site groups with N≥100. Original site codes are retained and ordered by descending record count, with code as the tie-breaker; group labels show N. Points show estimates; horizontal bars show 95% percentile intervals from 1,000 patient-cluster bootstrap resamples of the complete test cohort. Hollow recall points indicate corresponding reference-class support<20; recall with zero support and intervals with fewer than 95% valid replicates are omitted. The dashed line is the overall PTB error rate of 41.21%, including displayed groups, smaller groups, and records with missing site. Smaller-group results remain in the statistical tables. Site codes are pseudonymous identifiers. Observed differences may involve class composition, demographics, or other acquisition factors and cannot be attributed solely to site.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/07_site_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/07_site_paper.pdf`)

## 08 Device codes

**Title:** Classification performance across PTB-XL acquisition-device codes

**Caption:** Overall error rate (1) and class-specific recall (2) of the fixed four-class ECG classifier for PTB-XL test-set device codes with at least 100 records. Device categories retain their original metadata codes and are ordered by descending record count, with code as a tie-breaker. Points denote estimates; bars are 95% percentile confidence intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow recall markers indicate fewer than 20 corresponding true-class records. Recall with zero class support and intervals with fewer than 95% valid replicates are omitted. The dashed line indicates the overall PTB-XL test error rate (41.21%), including each displayed subgroup and the smaller device groups retained in the tables. The categories are metadata codes and are not consolidated into inferred hardware families. Error differences are unadjusted associations that may reflect class composition and other patient or acquisition characteristics; they do not establish that a device causes poorer performance.

**Explanatory title:** Classification performance across PTB-XL acquisition-device codes

**Explanatory note:** Panel (1) shows overall error rate and panel (2) shows class-specific recall, displaying only PTB-XL test-set device groups with N≥100. Original metadata device codes are retained and ordered by descending record count, with code as the tie-breaker. Points show estimates; horizontal bars show 95% percentile intervals from 1,000 patient-cluster bootstrap resamples of the complete cohort. Hollow recall points indicate corresponding reference-class support<20; recall with zero support and intervals with fewer than 95% valid replicates are omitted. The dashed line is the overall PTB error rate of 41.21%, including every displayed group and smaller device groups retained in the tables. Device codes are not merged into inferred hardware categories. Observed differences are unadjusted for confounding and may involve class composition, demographics, or other acquisition factors; they do not establish that a device causes poorer performance.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/08_device_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/08_device_paper.pdf`)

## 09 Target-label multiplicity

**Title:** Classification error rates by original target-label multiplicity

**Caption:** Error rates of the fixed four-class ECG classifier stratified by the number of positive original target indicators in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. “One target” denotes exactly one positive indicator among Normal, CD, STTC, and HYP; “≥2 targets” denotes at least two among these four, not among all seven original diagnosis indicators. Frozen single-label evaluation and predictions remain unchanged. Points show error rates; bars are 95% percentile confidence intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB-XL and records for the external cohorts. Hollow points denote fewer than 50 subgroup records. Undefined estimates and intervals with fewer than 95% valid replicates are omitted; zero-record groups have no estimate. Higher errors in multi-target records are compatible with ambiguity introduced by single-label compression and differences in case mix. They do not prove annotation error or justify counting alternative-positive predictions as correct.

**Explanatory title:** Classification error rates by original target-label multiplicity

**Explanatory note:** From left to right, the panels show error rates stratified by the number of positive original targets in PTB-XL, Chapman/Shaoxing, and the Georgia primary cohort. "One target" means exactly one positive among Normal, CD, STTC, and HYP; "multiple targets" means at least two positives among these four, rather than any two of the seven original classes. Frozen single-label evaluation and predictions are unchanged. Points show error rates; horizontal bars show 95% percentile intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB and records for external cohorts. Hollow points indicate N<50; undefined estimates and intervals with fewer than 95% valid replicates are omitted, and empty groups have no estimates. Higher error in multi-target records may involve single-label compression and case-mix differences. It does not establish annotation errors or justify recategorizing predictions of another positive target as correct. This figure shows error rates only, not Macro-F1.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/09_label_multiplicity_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/09_label_multiplicity_paper.pdf`)

## 10 Failure-mode evidence

**Title:** Recurring classification errors, label overlap, and class-distribution differences

**Caption:** Results for the fixed V2 model (seed 44, epoch 11). (1) Normal→STTC and HYP→STTC errors as percentages of their respective frozen true classes in PTB-XL (n=1,798), Chapman–Shaoxing (n=8,795), and Georgia (primary cohort, n=8,486). Error bars show existing 95% percentile intervals from 1,000 bootstrap resamples, using patients for PTB-XL and records for the external cohorts. (2) Within each directed error group, the percentage of records whose original target indicators also include STTC; in-bar annotations give the positive count divided by the number of errors in that direction. These are descriptive proportions without newly estimated intervals. (3) Frozen single-label class proportions in the PTB-XL training set (n=14,204) and three test cohorts. Normal denotes the benchmark label and does not necessarily establish clinical normality. Label overlap and class-distribution differences provide context for the errors; their causal contributions are not established.

**Explanatory title:** Recurring classification errors, label overlap, and class-distribution differences

**Explanatory note:** Three panels are arranged horizontally: (1) Normal→STTC and HYP→STTC directional error rates in the three test sets, each using its frozen reference-class count as the denominator; error bars reuse existing 95% bootstrap intervals; (2) the proportion of these errors for which STTC was also an original positive target, with in-bar labels giving "errors originally positive for STTC/errors in this direction", as descriptive counts without new confidence intervals; and (3) the four-class proportions in the PTB training set and the three test sets. The two colors in the first two panels indicate error directions; the third panel uses four separate class colors. The figure supports discussion of single-label compression and class-distribution shifts without establishing causal explanations. Normal is the benchmark label and does not establish clinical normality.

**Image files:** PNG (external artifact, not included in the Git release: `subgroup_analysis/figures/10_failure_modes_evidence_paper.png`) · PDF (external artifact, not included in the Git release: `subgroup_analysis/figures/10_failure_modes_evidence_paper.pdf`) · SVG (external artifact, not included in the Git release: `subgroup_analysis/figures/10_failure_modes_evidence_paper.svg`)

## Removed in-image notes: reusable wording

**English:** Points indicate subgroup estimates, and bars indicate 95% percentile confidence intervals from 1,000 bootstrap resamples. PTB-XL resampling is performed at the patient-cluster level; external-cohort resampling is performed at the record level. Hollow markers indicate subgroup N<50 or, for class-specific recall, true-class support<20. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are not displayed. Empty groups have no estimates. PTB-XL privacy-coded ages representing >89 years are included in the ≥80 group. Intervals describe sampling uncertainty for the fixed model; these exploratory comparisons are not adjusted for multiple comparisons.

**Alternative wording:** Points indicate subgroup estimates; horizontal bars show 95% percentile confidence intervals from 1,000 bootstrap resamples, using patient clusters for PTB-XL and records for external cohorts. Hollow points indicate total group N<50 or, for class-specific recall, reference-class support<20. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are omitted; empty groups have no estimates. Privacy-coded PTB-XL ages representing >89 years enter the ≥80 group. Intervals describe sampling uncertainty for the fixed model; these exploratory comparisons are not adjusted for multiple comparisons.

The figure-specific captions above include the relevant qualifications. This final paragraph is a reusable note, not an additional image footer.
