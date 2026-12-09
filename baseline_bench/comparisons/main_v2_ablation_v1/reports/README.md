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
| test | main_v2_no_cnn_fusion | all | macro_f1 | 0.457108 | [0.431753, 0.481598] | — |
| test | main_v2_no_cnn_fusion | all | macro_auroc | 0.785173 | [0.769648, 0.802289] | — |
| test | main_v2_no_cnn_fusion | CD | recall | 0.323864 | [0.257117, 0.392477] | — |
| test | main_v2_no_cnn_fusion | STTC | recall | 0.553097 | [0.490800, 0.614635] | — |
| test | main_v2_no_cnn_fusion | HYP | recall | 0.299611 | [0.246068, 0.354343] | — |
| test | main_v2_no_positional | all | macro_f1 | 0.451916 | [0.425582, 0.474411] | — |
| test | main_v2_no_positional | all | macro_auroc | 0.780856 | [0.762663, 0.796229] | — |
| test | main_v2_no_positional | CD | recall | 0.409091 | [0.337407, 0.482148] | — |
| test | main_v2_no_positional | STTC | recall | 0.597345 | [0.532466, 0.660636] | — |
| test | main_v2_no_positional | HYP | recall | 0.229572 | [0.184509, 0.278641] | — |
| test | main_v2_no_transformer_fusion | all | macro_f1 | 0.468107 | [0.441198, 0.495871] | — |
| test | main_v2_no_transformer_fusion | all | macro_auroc | 0.793534 | [0.777783, 0.809135] | — |
| test | main_v2_no_transformer_fusion | CD | recall | 0.352273 | [0.283836, 0.425291] | — |
| test | main_v2_no_transformer_fusion | STTC | recall | 0.588496 | [0.525816, 0.651791] | — |
| test | main_v2_no_transformer_fusion | HYP | recall | 0.225681 | [0.180990, 0.274903] | — |
| chapman_shaoxing | main_v2 | all | macro_f1 | 0.412207 | [0.401188, 0.423124] | — |
| chapman_shaoxing | main_v2 | all | macro_auroc | 0.731255 | [0.722807, 0.739864] | — |
| chapman_shaoxing | main_v2 | CD | recall | 0.288210 | [0.260744, 0.313988] | — |
| chapman_shaoxing | main_v2 | STTC | recall | 0.644875 | [0.618737, 0.672249] | — |
| chapman_shaoxing | main_v2 | HYP | recall | 0.149686 | [0.126728, 0.175002] | — |
| chapman_shaoxing | main_v2_no_cnn_fusion | all | macro_f1 | 0.416274 | [0.405056, 0.428128] | — |
| chapman_shaoxing | main_v2_no_cnn_fusion | all | macro_auroc | 0.735824 | [0.727494, 0.744377] | — |
| chapman_shaoxing | main_v2_no_cnn_fusion | CD | recall | 0.187773 | [0.165627, 0.209808] | — |
| chapman_shaoxing | main_v2_no_cnn_fusion | STTC | recall | 0.635997 | [0.608694, 0.663658] | — |
| chapman_shaoxing | main_v2_no_cnn_fusion | HYP | recall | 0.184906 | [0.159640, 0.210469] | — |
| chapman_shaoxing | main_v2_no_positional | all | macro_f1 | 0.421331 | [0.410374, 0.431715] | — |
| chapman_shaoxing | main_v2_no_positional | all | macro_auroc | 0.738403 | [0.730887, 0.746798] | — |
| chapman_shaoxing | main_v2_no_positional | CD | recall | 0.266376 | [0.240973, 0.290944] | — |
| chapman_shaoxing | main_v2_no_positional | STTC | recall | 0.610977 | [0.583861, 0.638383] | — |
| chapman_shaoxing | main_v2_no_positional | HYP | recall | 0.168553 | [0.143020, 0.195520] | — |
| chapman_shaoxing | main_v2_no_transformer_fusion | all | macro_f1 | 0.403067 | [0.391534, 0.413942] | — |
| chapman_shaoxing | main_v2_no_transformer_fusion | all | macro_auroc | 0.729277 | [0.720550, 0.738082] | — |
| chapman_shaoxing | main_v2_no_transformer_fusion | CD | recall | 0.156332 | [0.134719, 0.176067] | — |
| chapman_shaoxing | main_v2_no_transformer_fusion | STTC | recall | 0.719935 | [0.693634, 0.745849] | — |
| chapman_shaoxing | main_v2_no_transformer_fusion | HYP | recall | 0.128302 | [0.103585, 0.149883] | — |
| georgia | main_v2 | all | macro_f1 | 0.462912 | [0.452438, 0.473315] | — |
| georgia | main_v2 | all | macro_auroc | 0.737598 | [0.730270, 0.744624] | — |
| georgia | main_v2 | CD | recall | 0.576077 | [0.547462, 0.605318] | — |
| georgia | main_v2 | STTC | recall | 0.580674 | [0.559688, 0.601081] | — |
| georgia | main_v2 | HYP | recall | 0.227242 | [0.205899, 0.248360] | — |
| georgia | main_v2_no_cnn_fusion | all | macro_f1 | 0.470978 | [0.460453, 0.482316] | — |
| georgia | main_v2_no_cnn_fusion | all | macro_auroc | 0.736745 | [0.729122, 0.744623] | — |
| georgia | main_v2_no_cnn_fusion | CD | recall | 0.473175 | [0.447111, 0.500923] | — |
| georgia | main_v2_no_cnn_fusion | STTC | recall | 0.481348 | [0.460824, 0.501161] | — |
| georgia | main_v2_no_cnn_fusion | HYP | recall | 0.302765 | [0.279372, 0.323861] | — |
| georgia | main_v2_no_positional | all | macro_f1 | 0.458920 | [0.448012, 0.469755] | — |
| georgia | main_v2_no_positional | all | macro_auroc | 0.736935 | [0.729357, 0.744567] | — |
| georgia | main_v2_no_positional | CD | recall | 0.512753 | [0.486038, 0.543504] | — |
| georgia | main_v2_no_positional | STTC | recall | 0.515506 | [0.495309, 0.534127] | — |
| georgia | main_v2_no_positional | HYP | recall | 0.221848 | [0.200672, 0.241857] | — |
| georgia | main_v2_no_transformer_fusion | all | macro_f1 | 0.463688 | [0.450858, 0.475038] | — |
| georgia | main_v2_no_transformer_fusion | all | macro_auroc | 0.748128 | [0.741158, 0.755212] | — |
| georgia | main_v2_no_transformer_fusion | CD | recall | 0.429200 | [0.401056, 0.460201] | — |
| georgia | main_v2_no_transformer_fusion | STTC | recall | 0.539775 | [0.517396, 0.559424] | — |
| georgia | main_v2_no_transformer_fusion | HYP | recall | 0.211733 | [0.190824, 0.232929] | — |

Complete per-seed and supplemental metrics: `metrics.csv`; paired model differences: `paired_differences.csv`; confusion matrices: `confusion_matrices.json`.

Missing runs: none.

This comparison aligns the main model’s selected training hyperparameters across architectures. It does not give the three architectures equal hyperparameter-search budgets. Architecture-specific layers and dropout remain part of their model definitions.
