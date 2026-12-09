# Matched ECG benchmark

Status: COMPLETE

This comparison uses one fitted checkpoint per model, seed 44; no training-seed standard deviation is estimable.

The 95% intervals resample test clusters using shared draws across all fixed checkpoints, then average metrics across the declared seeds. They do not describe training-seed uncertainty. PTB-XL and Chapman-Shaoxing use patient resampling; Georgia uses record resampling because a patient mapping is unavailable.

Test sets have been inspected in earlier model development; they are not fresh blinded holdouts.

All metrics use argmax predictions, four fixed classes, and the stored continuous class probabilities for one-versus-rest ROC-AUC/AP. No thresholds are tuned on tests.

| Dataset | Model | Class | Metric | Estimate | 95% CI | Seed SD |
|---|---|---|---|---:|---|---:|
| test | main_v2 | all | macro_f1 | 0.453204 | [0.426464, 0.476398] | — |
| test | main_v2 | all | macro_auroc | 0.793031 | [0.776842, 0.808293] | — |
| test | main_v2 | CD | recall | 0.369318 | [0.301562, 0.443853] | — |
| test | main_v2 | STTC | recall | 0.641593 | [0.572619, 0.701683] | — |
| test | main_v2 | HYP | recall | 0.268482 | [0.216527, 0.321900] | — |
| test | main_v2_patch5 | all | macro_f1 | 0.443922 | [0.417567, 0.467280] | — |
| test | main_v2_patch5 | all | macro_auroc | 0.768523 | [0.751983, 0.785579] | — |
| test | main_v2_patch5 | CD | recall | 0.250000 | [0.190166, 0.316098] | — |
| test | main_v2_patch5 | STTC | recall | 0.504425 | [0.440879, 0.577122] | — |
| test | main_v2_patch5 | HYP | recall | 0.416342 | [0.360000, 0.474718] | — |
| chapman_shaoxing | main_v2 | all | macro_f1 | 0.412207 | [0.401188, 0.423124] | — |
| chapman_shaoxing | main_v2 | all | macro_auroc | 0.731255 | [0.722807, 0.739864] | — |
| chapman_shaoxing | main_v2 | CD | recall | 0.288210 | [0.260744, 0.313988] | — |
| chapman_shaoxing | main_v2 | STTC | recall | 0.644875 | [0.618737, 0.672249] | — |
| chapman_shaoxing | main_v2 | HYP | recall | 0.149686 | [0.126728, 0.175002] | — |
| chapman_shaoxing | main_v2_patch5 | all | macro_f1 | 0.383876 | [0.373360, 0.394451] | — |
| chapman_shaoxing | main_v2_patch5 | all | macro_auroc | 0.702778 | [0.694177, 0.711405] | — |
| chapman_shaoxing | main_v2_patch5 | CD | recall | 0.151092 | [0.129584, 0.171333] | — |
| chapman_shaoxing | main_v2_patch5 | STTC | recall | 0.560936 | [0.532688, 0.590185] | — |
| chapman_shaoxing | main_v2_patch5 | HYP | recall | 0.266667 | [0.237098, 0.296749] | — |
| georgia | main_v2 | all | macro_f1 | 0.462912 | [0.452438, 0.473315] | — |
| georgia | main_v2 | all | macro_auroc | 0.737598 | [0.730270, 0.744624] | — |
| georgia | main_v2 | CD | recall | 0.576077 | [0.547462, 0.605318] | — |
| georgia | main_v2 | STTC | recall | 0.580674 | [0.559688, 0.601081] | — |
| georgia | main_v2 | HYP | recall | 0.227242 | [0.205899, 0.248360] | — |
| georgia | main_v2_patch5 | all | macro_f1 | 0.439441 | [0.428432, 0.450975] | — |
| georgia | main_v2_patch5 | all | macro_auroc | 0.713553 | [0.705751, 0.721387] | — |
| georgia | main_v2_patch5 | CD | recall | 0.351803 | [0.325457, 0.380416] | — |
| georgia | main_v2_patch5 | STTC | recall | 0.429663 | [0.408727, 0.451163] | — |
| georgia | main_v2_patch5 | HYP | recall | 0.344572 | [0.320270, 0.368735] | — |

Complete per-seed and supplemental metrics: `metrics.csv`; paired model differences: `paired_differences.csv`; confusion matrices: `confusion_matrices.json`.

Missing runs: none.

This comparison aligns the main model’s selected training hyperparameters across architectures. It does not give the three architectures equal hyperparameter-search budgets. Architecture-specific layers and dropout remain part of their model definitions.
