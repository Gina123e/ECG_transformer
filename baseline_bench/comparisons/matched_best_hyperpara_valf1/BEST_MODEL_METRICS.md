# Best-model performance

V2, seed 44, selected epoch 11. Values are estimates [95% CI] on a 0–1 scale; lower ECE is better.

P = PTB-XL fold10 (n=1,798); C = Chapman-Shaoxing (n=8,795); G = Georgia primary (n=8,486; 58 records excluded by the frozen primary-cohort rule). Each populated cell lists P, C, and G; — indicates a metric not applicable to that row.

## Required metrics

| Model | Class | Macro-F1 | Balanced accuracy | Precision | Recall | AUROC | ECE |
|---|---|---|---|---|---|---|---|
| V2 | Overall | P: 0.4532 [0.4265, 0.4764]<br>C: 0.4122 [0.4012, 0.4231]<br>G: 0.4629 [0.4524, 0.4733] | P: 0.4906 [0.4615, 0.5181]<br>C: 0.4431 [0.4322, 0.4546]<br>G: 0.4855 [0.4746, 0.4960] | — | — | — | P: 0.1300 [0.1107, 0.1515]<br>C: 0.1442 [0.1346, 0.1543]<br>G: 0.1556 [0.1462, 0.1657] |
| V2 | Normal | — | — | P: 0.8521 [0.8304, 0.8752]<br>C: 0.8610 [0.8496, 0.8707]<br>G: 0.7175 [0.7014, 0.7344] | P: 0.6831 [0.6540, 0.7112]<br>C: 0.6895 [0.6780, 0.7017]<br>G: 0.5581 [0.5425, 0.5744] | P: 0.8080 [0.7875, 0.8276]<br>C: 0.8236 [0.8143, 0.8328]<br>G: 0.7619 [0.7521, 0.7721] | — |
| V2 | CD | — | — | P: 0.2995 [0.2387, 0.3571]<br>C: 0.3164 [0.2884, 0.3449]<br>G: 0.3546 [0.3318, 0.3758] | P: 0.3693 [0.3016, 0.4439]<br>C: 0.2882 [0.2607, 0.3140]<br>G: 0.5761 [0.5475, 0.6053] | P: 0.8065 [0.7736, 0.8374]<br>C: 0.7164 [0.7015, 0.7314]<br>G: 0.8060 [0.7929, 0.8185] | — |
| V2 | STTC | — | — | P: 0.3528 [0.3056, 0.3995]<br>C: 0.3232 [0.3064, 0.3420]<br>G: 0.4651 [0.4455, 0.4828] | P: 0.6416 [0.5726, 0.7017]<br>C: 0.6449 [0.6187, 0.6722]<br>G: 0.5807 [0.5597, 0.6011] | P: 0.8453 [0.8208, 0.8678]<br>C: 0.7635 [0.7485, 0.7786]<br>G: 0.7300 [0.7184, 0.7416] | — |
| V2 | HYP | — | — | P: 0.2685 [0.2146, 0.3259]<br>C: 0.1520 [0.1269, 0.1772]<br>G: 0.3275 [0.3004, 0.3553] | P: 0.2685 [0.2165, 0.3219]<br>C: 0.1497 [0.1267, 0.1750]<br>G: 0.2272 [0.2059, 0.2484] | P: 0.7124 [0.6817, 0.7413]<br>C: 0.6216 [0.6027, 0.6415]<br>G: 0.6525 [0.6374, 0.6662] | — |

Macro-F1 is the unweighted mean of class F1 scores; balanced accuracy is the mean class recall. AUROC is one-vs-rest using continuous class probabilities. Top-label ECE uses 15 equal-width confidence bins. Intervals use 1,000 bootstrap resamples: patients for PTB-XL and Chapman-Shaoxing, records for Georgia; they measure test-sampling uncertainty conditional on the fixed checkpoint.

[Full-precision selected metrics](best_model_metrics.csv) · [Provenance](best_model_metrics.provenance.json)

Reproduce: `bash baseline_bench/comparisons/matched_best_hyperpara_valf1/format_metrics_by_model.sh --metric-profile required`.
