# Best V2 Grad-CAM results

Checkpoint: seed44 / epoch11. Target: frozen original predicted class. FP32 gradients; no training.

CNN: complete fusion output. Transformer: final 100 patch outputs (max-pool readout branch). Supplemental: final encoder layer INPUT.
CLS activations, gradients and signed activation×gradient dot are stored separately; CLS dot is not spatial Grad-CAM.

The CNN CAM includes both downstream CLS and max paths. The final Transformer patch CAM only includes the max branch. Similarity is descriptive and does not establish equal contribution or redundancy.

| Cohort | N | CNN↔final TF mean Spearman (95% CI) | Undefined pairs | FP32 target disagreements |
|---|---:|---|---:|---:|
| test | 1798 | 0.4388 [0.4282, 0.4495] | 29 | 1 |
| chapman_shaoxing | 8795 | 0.4225 [0.4173, 0.4279] | 95 | 11 |
| georgia | 8486 | 0.3919 [0.3863, 0.3968] | 168 | 21 |

Raw/signed/ReLU/peak-normalized maps and channel coefficients: results/*.npz. Per-record CSV and summary JSON include zero-map counts, undefined correlations, precision differences and spatial similarity.
Examples are selected by record-ID hash within true-class × correct/incorrect strata, without inspecting CAM values. Example waveforms and feature activations/gradients: examples/*.npz.
All 100 positions correspond to output feature indices. k7 convolution and global SE prevent interpreting each bin as a uniquely causal raw 25-sample patch.
ReLU suppresses negative evidence; signed maps are retained. Channel coefficients are gradient-derived, not trained convolution kernel parameters.
CI: percentile cluster bootstrap on this fixed trained model; PTB/Chapman patient units, Georgia record units; not training-seed uncertainty.

## Figures

- [figures/mean_location_by_target_class.png](figures/mean_location_by_target_class.png)
- [figures/examples_test.png](figures/examples_test.png)
- [figures/examples_chapman_shaoxing.png](figures/examples_chapman_shaoxing.png)
- [figures/examples_georgia.png](figures/examples_georgia.png)
