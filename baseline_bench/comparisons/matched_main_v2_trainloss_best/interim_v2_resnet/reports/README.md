# Matched ECG benchmark

Status: INTERIM — baseline comparison incomplete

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
| test | resnet | all | macro_f1 | 0.458782 | [0.432602, 0.485290] | — |
| test | resnet | all | macro_auroc | 0.808151 | [0.793245, 0.823096] | — |
| test | resnet | CD | recall | 0.346591 | [0.276023, 0.431965] | — |
| test | resnet | STTC | recall | 0.730088 | [0.669763, 0.784316] | — |
| test | resnet | HYP | recall | 0.190661 | [0.139616, 0.238807] | — |
| chapman_shaoxing | main_v2 | all | macro_f1 | 0.412207 | [0.401188, 0.423124] | — |
| chapman_shaoxing | main_v2 | all | macro_auroc | 0.731255 | [0.722807, 0.739864] | — |
| chapman_shaoxing | main_v2 | CD | recall | 0.288210 | [0.260744, 0.313988] | — |
| chapman_shaoxing | main_v2 | STTC | recall | 0.644875 | [0.618737, 0.672249] | — |
| chapman_shaoxing | main_v2 | HYP | recall | 0.149686 | [0.126728, 0.175002] | — |
| chapman_shaoxing | resnet | all | macro_f1 | 0.402837 | [0.391273, 0.414446] | — |
| chapman_shaoxing | resnet | all | macro_auroc | 0.751718 | [0.743460, 0.759354] | — |
| chapman_shaoxing | resnet | CD | recall | 0.192140 | [0.169312, 0.214046] | — |
| chapman_shaoxing | resnet | STTC | recall | 0.732042 | [0.705787, 0.756030] | — |
| chapman_shaoxing | resnet | HYP | recall | 0.130818 | [0.108911, 0.153472] | — |
| georgia | main_v2 | all | macro_f1 | 0.462912 | [0.452438, 0.473315] | — |
| georgia | main_v2 | all | macro_auroc | 0.737598 | [0.730270, 0.744624] | — |
| georgia | main_v2 | CD | recall | 0.576077 | [0.547462, 0.605318] | — |
| georgia | main_v2 | STTC | recall | 0.580674 | [0.559688, 0.601081] | — |
| georgia | main_v2 | HYP | recall | 0.227242 | [0.205899, 0.248360] | — |
| georgia | resnet | all | macro_f1 | 0.454268 | [0.443549, 0.465323] | — |
| georgia | resnet | all | macro_auroc | 0.743593 | [0.736029, 0.750902] | — |
| georgia | resnet | CD | recall | 0.462621 | [0.434340, 0.490520] | — |
| georgia | resnet | STTC | recall | 0.651685 | [0.630311, 0.672170] | — |
| georgia | resnet | HYP | recall | 0.200944 | [0.181051, 0.221866] | — |

Complete per-seed and supplemental metrics: `metrics.csv`; paired model differences: `paired_differences.csv`; confusion matrices: `confusion_matrices.json`.

Missing runs: bilstm seed44.

This comparison aligns the main model’s selected training hyperparameters across architectures. It does not give the three architectures equal hyperparameter-search budgets. Architecture-specific layers and dropout remain part of their model definitions.
