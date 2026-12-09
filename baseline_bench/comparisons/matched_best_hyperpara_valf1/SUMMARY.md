# Best-hyperparameter V2 / BiLSTM / ResNet comparison

Statistics completed: 2026-12-07 14:25:47 America/Chicago. Documentation finalized: 2026-12-07T14:27:34.498679-06:00. All three selected models and nine primary test evaluations are complete. This is a single training-seed44 comparison.

## Main results

| Test cohort | Model | Macro-F1 (95% CI) | Macro-AUROC (95% CI) |
|---|---|---|---|
| PTB-XL fold10 | V2 | 0.4532 [0.4265, 0.4764] | 0.7930 [0.7768, 0.8083] |
| PTB-XL fold10 | BiLSTM | 0.4562 [0.4273, 0.4802] | 0.7821 [0.7650, 0.7992] |
| PTB-XL fold10 | ResNet | 0.4588 [0.4326, 0.4853] | 0.8082 [0.7932, 0.8231] |
| Chapman-Shaoxing | V2 | 0.4122 [0.4012, 0.4231] | 0.7313 [0.7228, 0.7399] |
| Chapman-Shaoxing | BiLSTM | 0.4214 [0.4097, 0.4332] | 0.7492 [0.7407, 0.7575] |
| Chapman-Shaoxing | ResNet | 0.4028 [0.3913, 0.4144] | 0.7517 [0.7435, 0.7594] |
| Georgia primary | V2 | 0.4629 [0.4524, 0.4733] | 0.7376 [0.7303, 0.7446] |
| Georgia primary | BiLSTM | 0.4570 [0.4464, 0.4684] | 0.7423 [0.7350, 0.7500] |
| Georgia primary | ResNet | 0.4543 [0.4435, 0.4653] | 0.7436 [0.7360, 0.7509] |

Point-estimate F1 leaders are ResNet on PTB-XL, BiLSTM on Chapman, and V2 on Georgia. All six V2-minus-baseline F1 intervals include zero; the results do not establish V2 superiority or inferiority, nor equivalence. BiLSTM minus ResNet on Chapman is +0.018591 [0.007170,0.029004]. ResNet has higher Macro-AUROC than V2 on all three cohorts, with nominal paired intervals excluding zero. These exploratory intervals are not adjusted for multiple comparisons.

## Confusion matrices

Rows are true classes; columns are predicted classes. Class order: Normal, CD, STTC, HYP. The diagonal percentages are class recall. The normalized plot uses a common 0–100% scale; raw-count shading is scaled per panel.

![Row-normalized confusion matrices](supplemental/confusion_row_normalized.png)

[Raw counts PNG](supplemental/confusion_counts.png) · [Normalized SVG](supplemental/confusion_row_normalized.svg) · [Normalized PDF](supplemental/confusion_row_normalized.pdf) · [All normalized cell rates and95%CI](supplemental/row_normalized_confusion_ci.csv)

## All metrics and uncertainty

[All41 scalar metrics and95%CI](all_41_metrics.csv) and [all41 paired differences](all_41_paired_differences.csv) each contain369 rows (41×3models/pairs×3datasets). These are lossless merges of the original29metric report and12metric supplement, retaining source-table columns; no statistics were recalculated. Raw class support/counts are descriptive and have noCI.

The29 original metrics are accuracy, micro-F1, balanced accuracy, macro precision/recall/F1/AUROC/AP and ECE, plus precision/recall/F1/AUROC/AP for each class. The12 extras are specificity/NPV for each class plus multiclass MCC, Cohen kappa, multiclass Brier score, and unweighted log loss. Lower ECE/Brier/log loss is better. Brier sums four squared class errors (range0–2); log loss uses natural logs. All16 row-normalized confusion rates and their paired differences are also provided. Continuous probabilities determine AUROC/AP; fixed argmax determines F1/confusion counts.

1000 shared paired cluster-bootstrap draws give percentile95% intervals. PTB resamples1604patients/1798records, Chapman8795patients/records, Georgia8486records because patient mapping is unavailable (8544full minus58nonprimary). Models and differences share the exact draws; base RNG42 produces cohort RNG10042/10043/10044. This RNG is not a training-seed comparison. CI conditions on the fixed selected checkpoints and reflects test-sampling uncertainty only, not training randomness. No ensemble or seed mean/SD. All scalar/rate rows have1000 valid draws. These test sets were inspected previously and are not fresh blinded holdouts.

## Training, sources and model selection

The user-designated V2 best is validation Macro-F1=0.4954673944381526, seed44, from `model/runs/main_v2/main_v2_valf1_earlystop_seed44`; it is not a relabeling of the separate42-run HPO winner. [Best hyperparameters](../../../model/configs/best_hyperpara.yaml), [promotion record](../../../model/configs/best_hyperpara.selection.json), [V2 selected checkpoint](../../../model/hyper_best_checkpoint.pt). Only existing verified V2 predictions were reused. Both official baselines were trained once from scratch.

Shared training/data: seed44, AdamW, lr0.0003, weight_decay0.001, batch64, BF16,8CPUthreads, loss weights Normal/CD/STTC/HYP=[1,2,5,2], no scheduler/augmentation/gradient clipping. V2 retains patch25/100tokens/256dim,2layers,4heads,FFN2048,dropout0.3. Baselines retain their original head dropout0.25/0.5; V2 architecture dropout/FFN are not copied. Identical common training/data fields and split hashes were checked.

Global fold9 validation Macro-F1 starts at−1. A strictly higher value saves the full checkpoint and resets bad_epochs; equal/lower values increment it. Stop after12 consecutive non-improvements or100epochs and restore the recorded best. No delta. Training/validation/test losses do not control stopping. Every epoch records online weighted train_loss and comparable evaluation-mode unweighted train_eval_loss,validation_loss,PTB fold10test_loss. Test observations never select parameters, seed, checkpoint or stopping.

| Model | Best epoch | Stop epoch | Best validation Macro-F1 | Training / evaluation evidence |
|---|---:|---:|---:|---|
| V2 |11|23|0.4954673944381526| Existing verified selected run and cached predictions |
| BiLSTM |40|52|0.4911180638690305| Slurm3648681.29 COMPLETED0:0; current attempt exit0 |
| ResNet |28|40|0.4870267794731745| Slurm3649318.7 COMPLETED0:0; current attempt exit0 |

All three patience stops satisfy stop−best=12, earliest equal-F1 best retained. Newly selected baseline checkpoints, source/metadata/history/logs and predictions were synchronized locally; last.pt was excluded. Baseline checkpoints are [BiLSTM](../../../model/runs/bilstm/matched_best_hyperpara_valf1_seed44/checkpoints/best.pt) and [ResNet](../../../model/runs/resnet/matched_best_hyperpara_valf1_seed44/checkpoints/best.pt).

New baselines execute official fastai_lstm_bidir and resnet1d_wang model definitions from PTB-XL benchmark commit cdbf4e66d7e57d9b6a2657b6024716212b8d0afa through ptbxl_official.py and four compatibility helpers. This is not the full original fastai training pipeline. Bidirectional LSTM is not the unidirectional variant. Recursive upstream hashes are bound into configurations and the [full source snapshot](../../protocols/matched_best_hyperpara_valf1.sources/snapshot_manifest.json). Existing finite CPU FP32 equivalence evidence and actual A100/BF16 batch64 preflight passed; same-seed bitwise CUDA replay is not guaranteed.

Data uses the unchanged BenchMD-derived four-class labels and documented task adaptations:12leads,500Hz,first2500samples,train-only per-lead z-score, official PTB folds1–8train/fold9validation/fold10test. It is not an unmodified original loader/config. Shared hyperparameters were selected for V2, not optimized separately for baselines; this is not an equal HPO-budget comparison.

## Verification and reproduction

Strict F1 histories, four finite loss columns, config/source/vendor/checkpoint bytes and run/evaluation identities passed independent audits. Integer confusion matrices and tie-aware rank Macro-AUROC agree with cached results within1e−12. Exact record_id/y/groups/primary alignment passed for all models;36 normalized diagonal estimates/CIs agree with per-class recall. Both9-panel figures were visually checked for readable class labels, values and no clipping.

[BiLSTM completion](../../protocols/matched_best_hyperpara_valf1.bilstm.completion.json) · [BiLSTM independent audit](../../protocols/matched_best_hyperpara_valf1.bilstm.metric_audit.json) · [ResNet audit](../../protocols/matched_best_hyperpara_valf1.resnet.metric_audit.json) · [Final report audit](../../protocols/matched_best_hyperpara_valf1.report_audit.json) · [Protocol](../../protocols/matched_best_hyperpara_valf1.yaml) · [Execution log](../../logs/matched_best_hyperpara_valf1_2026-12-07.log)

Already executed once on TACC (do not resubmit completed receipts):
```bash
bash baseline_bench/run_matched_best_hyperpara.sh bilstm 3648681
bash baseline_bench/run_matched_best_hyperpara.sh resnet 3649318
```

Reproduce/verify reports from frozen prediction caches,1CPU,no inference:
```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
ECG_PDFTOPPM=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm \
bash baseline_bench/run_matched_best_hyperpara.sh report
```

Base report fingerprint01274d81814c51983358515703e047cf9aaf2a4b2194c679883374e128ba7406; supplement1146e447ef4b22bb150db7d0ca1837331faaa3b5909b461e8f47dd884f114d0f. Original report/supplement manifests and outputs are unchanged; this summary and merged tables are separately hashed in delivery_manifest.json. No new completion email is authorized or sent.
