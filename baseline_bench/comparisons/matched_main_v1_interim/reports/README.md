# Matched ECG benchmark

Status: INTERIM — baseline comparison incomplete

Three-seed means use seeds 42, 43, 44. The 95% intervals resample test clusters using shared draws across all fixed checkpoints, then average the three metrics. They do not describe training-seed uncertainty; seed SD is reported separately. These are not ensembled predictions.

PTB-XL and Chapman-Shaoxing use patient resampling. Georgia uses record resampling because a patient mapping is unavailable. Test sets have been inspected in earlier model development; they are not fresh blinded holdouts.

All metrics use argmax predictions, four fixed classes, and the stored continuous class probabilities for one-versus-rest ROC-AUC/AP. No thresholds are tuned on tests.

| Dataset | Model | Class | Metric | Mean | 95% CI | Seed SD |
|---|---|---|---|---:|---|---:|
| test | d256_w2 | all | macro_f1 | 0.463372 | [0.440578, 0.484424] | 0.014143 |
| test | d256_w2 | all | macro_auroc | 0.800802 | [0.786976, 0.814198] | 0.002959 |
| test | d256_w2 | CD | recall | 0.494318 | [0.435074, 0.557513] | 0.132400 |
| test | d256_w2 | STTC | recall | 0.370206 | [0.318243, 0.425397] | 0.068739 |
| test | d256_w2 | HYP | recall | 0.444877 | [0.394826, 0.492730] | 0.021430 |
| chapman_shaoxing | d256_w2 | all | macro_f1 | 0.441939 | [0.433210, 0.451200] | 0.005027 |
| chapman_shaoxing | d256_w2 | all | macro_auroc | 0.777801 | [0.771164, 0.784468] | 0.003954 |
| chapman_shaoxing | d256_w2 | CD | recall | 0.377584 | [0.354313, 0.399660] | 0.115971 |
| chapman_shaoxing | d256_w2 | STTC | recall | 0.401668 | [0.378248, 0.426316] | 0.018657 |
| chapman_shaoxing | d256_w2 | HYP | recall | 0.415094 | [0.387894, 0.439475] | 0.096953 |
| georgia | d256_w2 | all | macro_f1 | 0.470224 | [0.461155, 0.479139] | 0.016129 |
| georgia | d256_w2 | all | macro_auroc | 0.761915 | [0.755476, 0.768163] | 0.009444 |
| georgia | d256_w2 | CD | recall | 0.648197 | [0.626886, 0.670479] | 0.103038 |
| georgia | d256_w2 | STTC | recall | 0.377378 | [0.360499, 0.393622] | 0.039246 |
| georgia | d256_w2 | HYP | recall | 0.382333 | [0.362536, 0.401692] | 0.030464 |

Complete per-seed and supplemental metrics: `metrics.csv`; paired model differences: `paired_differences.csv`; confusion matrices: `confusion_matrices.json`.

Missing runs: bilstm seed42, bilstm seed43, bilstm seed44, resnet seed42, resnet seed43, resnet seed44.

This comparison aligns the main model’s selected training hyperparameters across architectures. It does not give the three architectures equal hyperparameter-search budgets. Architecture-specific layers and dropout remain part of their model definitions.
