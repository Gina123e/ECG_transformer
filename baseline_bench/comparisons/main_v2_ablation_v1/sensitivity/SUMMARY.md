# CNN versus attention: patch sensitivity

One frozen V2 checkpoint (best epoch11, seed44), eval mode, FP32; no model fitting. Each record uses its true-class pre-softmax logit. At the CNN fusion output and each attention output (after out_proj, before residual), compute channel-L2 gradient norms for100patch positions and divide each map by its sum. CLS gradients and raw norms are saved separately. This measures local sensitivity to internal feature perturbations, not raw attention weights.

## Overall similarity

| Dataset | Attention layer | Mean Spearman (95% CI) | Median Spearman | Mean cosine (95% CI) | Valid / total |
|---|---:|---|---:|---|---:|
| PTB-XL | 1 | 0.7294 [0.7256, 0.7334] | 0.7373 | 0.7328 [0.7268, 0.7387] | 1798/1798 |
| PTB-XL | 2 | 0.6579 [0.6540, 0.6618] | 0.6653 | 0.6786 [0.6742, 0.6833] | 1798/1798 |
| Chapman | 1 | 0.7155 [0.7136, 0.7174] | 0.7265 | 0.7174 [0.7149, 0.7199] | 8795/8795 |
| Chapman | 2 | 0.6402 [0.6385, 0.6424] | 0.6490 | 0.6680 [0.6660, 0.6704] | 8795/8795 |
| Georgia | 1 | 0.7112 [0.7094, 0.7131] | 0.7203 | 0.7030 [0.7000, 0.7057] | 8486/8486 |
| Georgia | 2 | 0.6365 [0.6347, 0.6384] | 0.6438 | 0.6585 [0.6563, 0.6609] | 8486/8486 |

## By true class

| Dataset | Class | Attention layer | Mean Spearman (95% CI) | Mean cosine (95% CI) | Valid / total |
|---|---|---:|---|---|---:|
| PTB-XL | Normal | 1 | 0.7381 [0.7333, 0.7429] | 0.7482 [0.7417, 0.7547] | 1139/1139 |
| PTB-XL | Normal | 2 | 0.6692 [0.6647, 0.6738] | 0.6936 [0.6882, 0.6991] | 1139/1139 |
| PTB-XL | CD | 1 | 0.6752 [0.6593, 0.6907] | 0.6763 [0.6586, 0.6957] | 176/176 |
| PTB-XL | CD | 2 | 0.6053 [0.5905, 0.6187] | 0.6253 [0.6108, 0.6394] | 176/176 |
| PTB-XL | STTC | 1 | 0.7135 [0.7008, 0.7260] | 0.6864 [0.6692, 0.7034] | 226/226 |
| PTB-XL | STTC | 2 | 0.6426 [0.6308, 0.6540] | 0.6520 [0.6385, 0.6663] | 226/226 |
| PTB-XL | HYP | 1 | 0.7421 [0.7327, 0.7514] | 0.7438 [0.7305, 0.7575] | 257/257 |
| PTB-XL | HYP | 2 | 0.6578 [0.6495, 0.6664] | 0.6720 [0.6612, 0.6825] | 257/257 |
| Chapman | Normal | 1 | 0.7331 [0.7308, 0.7354] | 0.7350 [0.7317, 0.7383] | 5616/5616 |
| Chapman | Normal | 2 | 0.6605 [0.6584, 0.6628] | 0.6835 [0.6810, 0.6861] | 5616/5616 |
| Chapman | CD | 1 | 0.6419 [0.6357, 0.6475] | 0.6552 [0.6475, 0.6634] | 1145/1145 |
| Chapman | CD | 2 | 0.5683 [0.5626, 0.5743] | 0.6197 [0.6140, 0.6261] | 1145/1145 |
| Chapman | STTC | 1 | 0.6954 [0.6903, 0.7007] | 0.6776 [0.6698, 0.6847] | 1239/1239 |
| Chapman | STTC | 2 | 0.6158 [0.6107, 0.6210] | 0.6445 [0.6381, 0.6504] | 1239/1239 |
| Chapman | HYP | 1 | 0.7288 [0.7232, 0.7342] | 0.7447 [0.7375, 0.7526] | 795/795 |
| Chapman | HYP | 2 | 0.6389 [0.6334, 0.6444] | 0.6651 [0.6589, 0.6704] | 795/795 |
| Georgia | Normal | 1 | 0.7222 [0.7194, 0.7248] | 0.7218 [0.7178, 0.7257] | 3641/3641 |
| Georgia | Normal | 2 | 0.6521 [0.6496, 0.6545] | 0.6772 [0.6739, 0.6801] | 3641/3641 |
| Georgia | CD | 1 | 0.6799 [0.6743, 0.6853] | 0.6772 [0.6694, 0.6848] | 1137/1137 |
| Georgia | CD | 2 | 0.6080 [0.6021, 0.6135] | 0.6311 [0.6254, 0.6369] | 1137/1137 |
| Georgia | STTC | 1 | 0.6985 [0.6943, 0.7025] | 0.6662 [0.6603, 0.6720] | 2225/2225 |
| Georgia | STTC | 2 | 0.6230 [0.6192, 0.6266] | 0.6357 [0.6307, 0.6407] | 2225/2225 |
| Georgia | HYP | 1 | 0.7275 [0.7233, 0.7315] | 0.7316 [0.7256, 0.7372] | 1483/1483 |
| Georgia | HYP | 2 | 0.6404 [0.6362, 0.6444] | 0.6681 [0.6632, 0.6727] | 1483/1483 |

![Sensitivity comparison](sensitivity_comparison.png)

95% CIs use1000percentile cluster-bootstrap resamples of record-level mean similarity: patient clusters for PTB/Chapman; records for Georgia. Constant rank maps have undefined Spearman and are excluded with their valid denominator reported, never replaced by zero. Cosine on nonnegative norms can be high even without matching rankings. Mean maps are descriptive; the inference uses per-record similarities.

These two internal locations have different downstream paths. The CNN gradient includes residual, FFN, attention, CLS and head paths; the attention gradient measures a residual-branch output. Parameterization, shared readout and skip paths affect gradients. Similarity supports overlapping positional sensitivity, not proof of identical features, equivalence, or causal redundancy. FP32 analysis predictions may differ from earlier BF16 metrics and do not replace them.

Reproduce on an idle allocated A100,8CPUs, approximately20GBRAM: `bash baseline_bench/run_patch_sensitivity.sh compute` from repository root. Restore the saved maps and run `python baseline_bench/patch_sensitivity.py summarize` for CPU-only report reproduction. Source and input SHA256, environment, preflight, IDs and output SHA256 are in manifest.json; console.log retains every progress/exit. Results are exploratory on previously inspected test cohorts.
