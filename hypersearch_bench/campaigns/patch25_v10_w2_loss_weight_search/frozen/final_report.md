# D256 W2 loss-weight search — final validation report

Completed on 2026-12-06 (America/Chicago). All model choices were made using PTB-XL fold 9 validation Macro-F1. No new test evaluation was performed.

## Selected class weights

Class order: **Normal / CD / STTC / HYP**.

**[1, 5, 2, 9249/1942] = [1, 5, 2, 4.762615859938208]**

| Seed | Best epoch | Epochs trained | Validation Macro-F1 | Best checkpoint |
| --- | ---: | ---: | ---: | --- |
| 42 | 19 | 31 | 0.5116218679645401 | [seed42](trials/weights_5a508720514921fd_seed42/best.pt) |
| 43 | 9 | 21 | 0.46940549267511544 | [seed43](trials/weights_5a508720514921fd_seed43/best.pt) |
| 44 | 3 | 15 | 0.46775802078035233 | [seed44](trials/weights_5a508720514921fd_seed44/best.pt) |
| Mean ± sample SD | — | — | **0.482928460473336 ± 0.024862869223064875** | All three seeds retained |

The selected weight vector is `weights_5a508720514921fd`. No individual best seed was selected; all three checkpoints are frozen for future evaluation.

## Comparison with original frequency ratios

| Weights (Normal / CD / STTC / HYP) | Seed42 | Seed43 | Seed44 | Mean | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 5 / 2 / 4.762616 | 0.511622 | 0.469405 | 0.467758 | **0.482928** | 0.024863 |
| 1 / 6.687636 / 5.674233 / 4.762616 | 0.491318 | 0.475778 | 0.472890 | 0.479996 | 0.009912 |

The mean difference is **+0.0029328959772818575**, or **+0.2933 percentage points**. The new seed43 and seed44 scores are lower than their baseline counterparts, and the new sample SD is larger. The predeclared mean-based rule selects the new vector, but these results do not establish a stable or statistically significant improvement. Fold 9 was reused for hyperparameter and weight selection; these are validation estimates, not independent test results.

## Search and fixed protocol

18 exact candidate vectors: Normal={1}, CD={2,5,9249/1383}, STTC={2,5,9249/1630}, HYP={2,9249/1942}. All abnormal weights exceed 1; no all-one control was included.

The original-ratio baseline's three runs were verified and reused read-only. The other 17 vectors were trained with seed42. All 18 seed42 scores were ranked; the top two were the new vector above and the original baseline. Only the new vector needed seeds43/44, giving **19 new runs, 602 new epochs, 3 reused baseline runs, and 22 total records**. Both finalists were compared by three-seed mean Macro-F1; sample SD uses ddof=1.

Fixed architecture: D256, W2, 100 patch tokens plus CLS, 2 pre-LN encoders, 4 heads, FFN2048, dropout0.3, CNN+SE, positional encoding, one-way global CLS readout, CLS plus patch-max pooling. Fixed training: AdamW lr0.0003, weight decay0.01, batch64, BF16, max100epochs, patience12, min_delta0.0001, 8 CPUs, 0 workers, ordinary shuffle, no added scheduler, augmentation or clipping.

Existing normalized PTB-XL folds1–8: 14,204 training recordings; fold9: 1,787 validation recordings. Patient sets are disjoint. The training loss uses each candidate's four class weights; validation metrics are ordinary equal-class Macro-F1. Best checkpoint selection uses strictly highest validation Macro-F1; patience resets only after an improvement greater than min_delta. Neither fold10 nor external test data or metrics was accessed.

## Run and verification

- Slurm step: **3646472.7**, node **v330-001**, existing A100 Small allocation **3646472**.
- Step interval: **2026-12-07 01:28:00–02:07:22 UTC**, corresponding to **2026-12-06 19:28:00–20:07:22 America/Chicago**.
- Elapsed: **39 min 22 s**. State **COMPLETED**, exit **0:0**. Parent allocation retained.
- Python execution started at 01:29:31 UTC; first new trial began at 01:30:45 UTC; search completed at 02:07:10 UTC.
- Environment: Python3.11.18, PyTorch2.8.0+cu126, CUDA12.6, cuDNN91002, NumPy2.2.5, scikit-learn1.9.1, NVIDIA A100-PCIE-40GB.
- Frozen main SHA256: `4315be406f0c04d9a57bf6fc6bdaab1e942e5486465bd1e231950a50d20c13f7`.
- Launcher SHA256: `e0d53629885b83970a13236077995af5265b1f533ac3951ee29ff4146634072a`.
- Search fingerprint: `8179c26430e8d9d10a372714d87cdbf1f29903df24bb9ca2f413e49b2c9ea571`.

Root and independent review **PASS**: exact candidate grid, all 19 histories and 602 epochs, checkpoint/early-stop rules, per-epoch weighted sample totals, baseline reference identities, same-seed initialization, promotion ranking, final mean/SD, frozen source and report identities, all 19 remote best-checkpoint hashes, and all three selected local checkpoint hashes.

Artifacts: [selection](selection.json), [seed42 ranking](seed42_selection.json), [finalists](finalist_seed_summary.csv), [verification](completion_validation.json), and [independent review](../../logs/v10_w2_loss_weight_search_independent_final_review_20261206.log). All metadata, source snapshots and execution logs are retained locally. The three selected best checkpoints are local; every last checkpoint and unselected best checkpoint remains on TACC.

The historical reproduction entry point is `bash search_patch25_v10_w2_loss_weights.slurm --on-allocation 3646472` from the remote models directory. This search is complete: do not submit it again or resume it. The search output is frozen; subsequent test evaluation requires a separate task.

