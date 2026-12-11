# Publication captions for the hyperparameter tables

Use the titles and captions outside the table images. The PNGs are 600 dpi; the
PDFs embed TrueType fonts and retain vector text. Both layouts are 7.2 inches
wide with 8.5 pt body text. Do not reduce the figures below their intended width.

## Table 1

**Title:** Validation macro-F1 across 43 V2 training runs

**Caption:** Each entry reports the highest PTB-XL fold 9 validation macro-F1
for one training run, using four fixed classes (Normal, CD, STTC, and HYP), argmax
classification, and zero division set to zero. Read down each block, then from
left to right. Run identifiers are stable archive identifiers, not ranks.
Runs run_001 through run_042 are the 42 fresh hyperparameter-search runs;
run_043 is an earlier compatible seed-44 retraining. Bold entries identify
run_033, the best fresh-search run, and run_043, the highest-scoring run in the
43-run collection and the model used for subgroup analysis. Scores are
single-run validation results, not test performance or averages across seeds.
Six decimal places are displayed; the source CSV retains full precision.

**Explanatory note:** All 43 training runs are retained; read down each block,
then from left to right. Identifiers are not ranks. Bold run_033 is the best
of the 42 fresh-search runs; run_043 is the earlier compatible retraining and
the model used for the current subgroup analysis. All scores are fold 9
validation macro-F1.

## Table 2

**Title:** Model variations and hyperparameter configurations

**Caption:** Complete configurations for the same 43 V2 training runs. Stage
labels denote the first search stage introducing a run: R1, learning rate and
weight decay; R2, dropout; R3, feedforward width; H-seed, hyperparameter-candidate
seed expansion; W, class-weight search; W-seed, class-weight-candidate seed
expansion; Prior, the earlier compatible retraining. Thin horizontal rules mark
stage boundaries. Changed lists the fields differing from run_004, and those
numeric values are bold: lr, learning rate (LR); wd, weight decay (WD); p,
dropout; f, feedforward width (FFN); w, the class-weight vector; s, seed.
The reference row is marked ref. This common reference is a presentation
convention and does not represent search ancestry. Class weights are ordered
Normal, CD, STTC, HYP; Normal is 1 in every run. Noninteger weights are displayed
to six decimal places. The ratio candidates are exactly 9249/1383, 9249/1630,
and 9249/1942 for CD, STTC, and HYP, respectively; use the source CSV or frozen
configurations for reproduction. All runs share the V2 patch25/W2 family,
256-dimensional interface, two Transformer layers and four attention heads.
Training uses PTB-XL folds 1-8, AdamW, batch size 64, BF16, maximum 100 epochs,
and patience 12 based on strict global improvement of fold 9 validation
macro-F1. Fold 10 loss was observed but did not control selection or stopping.

**Explanatory note:** The figure retains all 43 rows of complete hyperparameter
configurations. Changed abbreviates the fields differing from run_004, and bold
values identify the specific changes. This common presentation reference does
not represent actual parent–child search relations. Stage denotes the original
search stage. The four weight columns are ordered Normal/CD/STTC/HYP; the CSV
retains full precision.
