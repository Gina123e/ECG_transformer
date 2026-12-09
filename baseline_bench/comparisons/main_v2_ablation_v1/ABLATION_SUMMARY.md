# Current-best V2 module ablation

Fixed seed44; all shared training conditions match best_hyperpara. Best checkpoint and early stopping use strict fold9 macro-F1, patience12, max100. Full V2 reuses its verified completed run.

Values are estimate [95% CI], from 1000 paired cluster-bootstrap draws. PTB/Chapman resample patients; Georgia resamples records. Intervals describe test sampling conditional on these fitted checkpoints, not training-seed variability.

| Dataset | Model | Macro-F1 | CD Recall | STTC Recall | HYP Recall |
|---|---|---:|---:|---:|---:|
| test | main_v2 | 0.453204 [0.426464, 0.476398] | 0.369318 [0.301562, 0.443853] | 0.641593 [0.572619, 0.701683] | 0.268482 [0.216527, 0.321900] |
| test | main_v2_no_positional | 0.451916 [0.425582, 0.474411] | 0.409091 [0.337407, 0.482148] | 0.597345 [0.532466, 0.660636] | 0.229572 [0.184509, 0.278641] |
| test | main_v2_no_cnn_fusion | 0.457108 [0.431753, 0.481598] | 0.323864 [0.257117, 0.392477] | 0.553097 [0.490800, 0.614635] | 0.299611 [0.246068, 0.354343] |
| test | main_v2_no_transformer_fusion | 0.468107 [0.441198, 0.495871] | 0.352273 [0.283836, 0.425291] | 0.588496 [0.525816, 0.651791] | 0.225681 [0.180990, 0.274903] |
| chapman_shaoxing | main_v2 | 0.412207 [0.401188, 0.423124] | 0.288210 [0.260744, 0.313988] | 0.644875 [0.618737, 0.672249] | 0.149686 [0.126728, 0.175002] |
| chapman_shaoxing | main_v2_no_positional | 0.421331 [0.410374, 0.431715] | 0.266376 [0.240973, 0.290944] | 0.610977 [0.583861, 0.638383] | 0.168553 [0.143020, 0.195520] |
| chapman_shaoxing | main_v2_no_cnn_fusion | 0.416274 [0.405056, 0.428128] | 0.187773 [0.165627, 0.209808] | 0.635997 [0.608694, 0.663658] | 0.184906 [0.159640, 0.210469] |
| chapman_shaoxing | main_v2_no_transformer_fusion | 0.403067 [0.391534, 0.413942] | 0.156332 [0.134719, 0.176067] | 0.719935 [0.693634, 0.745849] | 0.128302 [0.103585, 0.149883] |
| georgia | main_v2 | 0.462912 [0.452438, 0.473315] | 0.576077 [0.547462, 0.605318] | 0.580674 [0.559688, 0.601081] | 0.227242 [0.205899, 0.248360] |
| georgia | main_v2_no_positional | 0.458920 [0.448012, 0.469755] | 0.512753 [0.486038, 0.543504] | 0.515506 [0.495309, 0.534127] | 0.221848 [0.200672, 0.241857] |
| georgia | main_v2_no_cnn_fusion | 0.470978 [0.460453, 0.482316] | 0.473175 [0.447111, 0.500923] | 0.481348 [0.460824, 0.501161] | 0.302765 [0.279372, 0.323861] |
| georgia | main_v2_no_transformer_fusion | 0.463688 [0.450858, 0.475038] | 0.429200 [0.401056, 0.460201] | 0.539775 [0.517396, 0.559424] | 0.211733 [0.190824, 0.232929] |

## Paired differences: full V2 minus ablation

Positive differences favor the full model. Intervals are exploratory and unadjusted for multiple comparisons.

| Dataset | Removed module | Macro-F1 difference | CD Recall difference | STTC Recall difference | HYP Recall difference |
|---|---|---:|---:|---:|---:|
| test | no_positional | 0.001288 [-0.024555, 0.026550] | -0.039773 [-0.113227, 0.025356] | 0.044248 [-0.029589, 0.118495] | 0.038911 [-0.009086, 0.087914] |
| test | no_cnn_fusion | -0.003904 [-0.029827, 0.020950] | 0.045455 [-0.027062, 0.117655] | 0.088496 [0.021513, 0.152278] | -0.031128 [-0.088465, 0.024005] |
| test | no_transformer_fusion | -0.014903 [-0.036403, 0.006703] | 0.017045 [-0.038681, 0.073869] | 0.053097 [0.000000, 0.107007] | 0.042802 [-0.004683, 0.089432] |
| chapman_shaoxing | no_positional | -0.009124 [-0.019748, 0.001732] | 0.021834 [-0.005324, 0.047587] | 0.033898 [0.011271, 0.056440] | -0.018868 [-0.045238, 0.006518] |
| chapman_shaoxing | no_cnn_fusion | -0.004067 [-0.014305, 0.006612] | 0.100437 [0.077134, 0.124340] | 0.008878 [-0.016268, 0.032996] | -0.035220 [-0.059758, -0.008826] |
| chapman_shaoxing | no_transformer_fusion | 0.009140 [-0.001213, 0.019261] | 0.131878 [0.109586, 0.154112] | -0.075061 [-0.095516, -0.053761] | 0.021384 [-0.000031, 0.045793] |
| georgia | no_positional | 0.003992 [-0.006583, 0.014162] | 0.063325 [0.033890, 0.090427] | 0.065169 [0.046182, 0.084128] | 0.005394 [-0.015716, 0.027028] |
| georgia | no_cnn_fusion | -0.008066 [-0.018261, 0.001429] | 0.102902 [0.075578, 0.130366] | 0.099326 [0.080118, 0.118589] | -0.075523 [-0.096702, -0.055143] |
| georgia | no_transformer_fusion | -0.000776 [-0.011449, 0.009791] | 0.146878 [0.121426, 0.172224] | 0.040899 [0.022542, 0.058670] | 0.015509 [-0.006492, 0.036610] |

Complete original 29 metrics and descriptive support/confusion counts: reports/metrics.csv and reports/confusion_matrices.json. The unchanged statistics engine retains every model-pair contrast in reports/paired_differences.csv; the ablation interpretation above uses only full-minus-ablation contrasts.

Module boundaries and limitations: baseline_bench/protocols/main_v2_ablation_v1.yaml. Removing CNN fusion removes its Conv/BN/GELU/SE block but preserves independent patch encoding. Removing Transformer fusion retains CLS+Max and the same classifier; CLS then has no sample-dependent context. Previously inspected tests are not new blind holdouts.
