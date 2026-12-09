# Confusion matrices and supplementary metrics

Completed single-seed comparison; cached predictions only.

![Raw counts](confusion_counts.png)

![Row-normalized percentages](confusion_row_normalized.png)

Counts/support are descriptive and have no confidence interval. Each row-normalized cell is P(predicted class | true class); its 95% interval is in `row_normalized_confusion_ci.csv`.

`supplemental_metrics.csv`: class-specific specificity (TN/(TN+FP)), NPV (TN/(TN+FN)); multiclass MCC, unweighted Cohen kappa, multiclass Brier score (sum over four classes, range 0-2, no division by class count), and unweighted natural-log loss. Lower Brier/log loss is better; higher specificity/NPV/MCC/kappa is better.

Log loss uses stored continuous true-class probabilities clipped to [float64 epsilon, 1]. Undefined ratios/kappa are omitted from percentiles and the valid replicate count is reported; degenerate MCC is 0 (scikit-learn convention).

95% percentile intervals use 1000 shared draws, exactly the parent benchmark's lexical alignment and RNG seeds 10042/10043/10044. PTB-XL and Chapman use patients; Georgia uses records because no patient mapping is available. Paired differences use the same draws. Intervals condition on these fixed fitted checkpoints and exclude training variability; exploratory multiple comparisons are not multiplicity-adjusted.

The parent benchmark's 29 metrics, report and manifest are unchanged. This supplement adds 12 metrics and 16 confusion rates per model/cohort; `paired_differences.csv` includes the corresponding pairwise differences. There is no seed averaging or ensemble.
