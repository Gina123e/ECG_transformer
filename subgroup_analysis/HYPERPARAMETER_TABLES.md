# V2 hyperparameter search: model results and configurations

Generated: 2026-12-08 (America/Chicago). Archive: `hypersearch_bench/campaigns/main_v2_valf1_43_runs`.

## Scope and definitions

- Original IDs run_001–run_043 are retained and sorted by ID. run_001–run_042 are fresh HPO runs; run_043 is an earlier compatible seed44 retraining, not a new 43rd HPO trial in this campaign.
- Table 1 Macro-F1 is four-class macro-averaged F1 on PTB-XL fold 9 at the best epoch of each run (argmax, zero_division=0, range 0–1). Seeds are separate records; no multi-seed mean or CI is calculated.
- Training uses folds 1–8 (14,204 records), and validation uses fold 9 (1,787 records). Per-epoch fold 10 loss was observed but not used for stopping, ranking, or checkpoint selection. Validation F1 is not reported as test F1.
- All runs use the same V2 model family and code: CNN fusion followed by Transformer fusion, a 256-dimensional interface, and window_patches=2. “Model variation” in Table 2 means changes to dropout, FFN width, optimizer hyperparameters, class-loss weights, or seed; it is not an architectural-family ablation.
- Fixed settings: AdamW, batch size=64, BF16, maximum 100 epochs, patience=12. A strictly higher validation Macro-F1 saves the checkpoint and resets patience; ties retain the earlier epoch, and the best checkpoint is restored after training.
- Table 2 uses run_004 as the common comparison reference; this reporting convention does not represent actual parent–child search relations. Numeric columns retain complete values, while change columns aid reading. Weight order is Normal, CD, STTC, HYP.
- Stages are taken from each stage plan using `new_task_keys`, avoiding multiple-stage assignments for tasks reused later. New-run counts: r1_fresh=9; r2_dropout=6; r3_feedforward=4; hp_confirmation=4; weight_grid=17; weight_confirmation=2.
- Macro-F1 is displayed to 6 decimal places in Excel and this report; CSV and underlying Excel values retain source precision. Weights are displayed to at most 6 decimal places here; use CSV or frozen configs for reproduction.

## Results

Highest among 43 training runs: **run_043, 0.495467** (earlier compatible retraining). Highest among the 42 fresh HPO runs: **run_033, 0.487656**.

### Table 1: Model IDs and Macro-F1

| Model ID | Validation Macro-F1 | Seed | Source | Best epoch | Stop epoch |
| --- | --- | --- | --- | --- | --- |
| run_001 | 0.471768 | 42 | Fresh HPO | 5 | 17 |
| run_002 | 0.479615 | 42 | Fresh HPO | 7 | 19 |
| run_003 | 0.478639 | 42 | Fresh HPO | 5 | 17 |
| run_004 | 0.481385 | 42 | Fresh HPO | 5 | 17 |
| run_005 | 0.476543 | 42 | Fresh HPO | 5 | 17 |
| run_006 | 0.474853 | 42 | Fresh HPO | 6 | 18 |
| run_007 | 0.472860 | 42 | Fresh HPO | 7 | 19 |
| run_008 | 0.459980 | 42 | Fresh HPO | 12 | 24 |
| run_009 | 0.454786 | 42 | Fresh HPO | 11 | 23 |
| run_010 | 0.469962 | 42 | Fresh HPO | 6 | 18 |
| run_011 | 0.482855 | 42 | Fresh HPO | 5 | 17 |
| run_012 | 0.479059 | 42 | Fresh HPO | 6 | 18 |
| run_013 | 0.475264 | 42 | Fresh HPO | 5 | 17 |
| run_014 | 0.477603 | 42 | Fresh HPO | 5 | 17 |
| run_015 | 0.472869 | 42 | Fresh HPO | 11 | 23 |
| run_016 | 0.475329 | 42 | Fresh HPO | 5 | 17 |
| run_017 | 0.470660 | 42 | Fresh HPO | 5 | 17 |
| run_018 | 0.476845 | 42 | Fresh HPO | 5 | 17 |
| run_019 | 0.463297 | 42 | Fresh HPO | 3 | 15 |
| run_020 | 0.474128 | 43 | Fresh HPO | 13 | 25 |
| run_021 | 0.480383 | 44 | Fresh HPO | 11 | 23 |
| run_022 | 0.481609 | 43 | Fresh HPO | 14 | 26 |
| run_023 | 0.481438 | 44 | Fresh HPO | 2 | 14 |
| run_024 | 0.473445 | 42 | Fresh HPO | 6 | 18 |
| run_025 | 0.455723 | 42 | Fresh HPO | 18 | 30 |
| run_026 | 0.471356 | 42 | Fresh HPO | 4 | 16 |
| run_027 | 0.429166 | 42 | Fresh HPO | 19 | 31 |
| run_028 | 0.466112 | 42 | Fresh HPO | 7 | 19 |
| run_029 | 0.438835 | 42 | Fresh HPO | 15 | 27 |
| run_030 | 0.465401 | 42 | Fresh HPO | 11 | 23 |
| run_031 | 0.462150 | 42 | Fresh HPO | 6 | 18 |
| run_032 | 0.448467 | 42 | Fresh HPO | 16 | 28 |
| run_033 | 0.487656 | 42 | Fresh HPO | 3 | 15 |
| run_034 | 0.450654 | 42 | Fresh HPO | 15 | 27 |
| run_035 | 0.477605 | 42 | Fresh HPO | 5 | 17 |
| run_036 | 0.456131 | 42 | Fresh HPO | 16 | 28 |
| run_037 | 0.456964 | 42 | Fresh HPO | 11 | 23 |
| run_038 | 0.460764 | 42 | Fresh HPO | 24 | 36 |
| run_039 | 0.479440 | 42 | Fresh HPO | 3 | 15 |
| run_040 | 0.453397 | 42 | Fresh HPO | 16 | 28 |
| run_041 | 0.478961 | 43 | Fresh HPO | 5 | 17 |
| run_042 | 0.486174 | 44 | Fresh HPO | 4 | 16 |
| run_043 | 0.495467 | 44 | Prior retraining | 11 | 23 |

### Table 2: Model variations and hyperparameter configurations

| Model ID | Search stage | Reference | Changes from reference | Seed | Learning rate | Weight decay | Dropout | FFN dim | w Normal | w CD | w STTC | w HYP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| run_001 | R1 LR/WD | run_004 | LR: 0.0003 to 0.0001 | 42 | 0.0001 | 0.001 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_002 | R1 LR/WD | run_004 | LR: 0.0003 to 0.0001; WD: 0.001 to 0.01 | 42 | 0.0001 | 0.01 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_003 | R1 LR/WD | run_004 | LR: 0.0003 to 0.0001; WD: 0.001 to 0.05 | 42 | 0.0001 | 0.05 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_004 | R1 LR/WD | run_004 | Reference configuration | 42 | 0.0003 | 0.001 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_005 | R1 LR/WD | run_004 | WD: 0.001 to 0.01 | 42 | 0.0003 | 0.01 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_006 | R1 LR/WD | run_004 | WD: 0.001 to 0.05 | 42 | 0.0003 | 0.05 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_007 | R1 LR/WD | run_004 | LR: 0.0003 to 0.001 | 42 | 0.001 | 0.001 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_008 | R1 LR/WD | run_004 | LR: 0.0003 to 0.001; WD: 0.001 to 0.01 | 42 | 0.001 | 0.01 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_009 | R1 LR/WD | run_004 | LR: 0.0003 to 0.001; WD: 0.001 to 0.05 | 42 | 0.001 | 0.05 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_010 | R2 dropout | run_004 | Dropout: 0.3 to 0.1 | 42 | 0.0003 | 0.001 | 0.1 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_011 | R2 dropout | run_004 | Dropout: 0.3 to 0.2 | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_012 | R2 dropout | run_004 | Dropout: 0.3 to 0.4 | 42 | 0.0003 | 0.001 | 0.4 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_013 | R2 dropout | run_004 | LR: 0.0003 to 0.0001; WD: 0.001 to 0.01; Dropout: 0.3 to 0.1 | 42 | 0.0001 | 0.01 | 0.1 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_014 | R2 dropout | run_004 | LR: 0.0003 to 0.0001; WD: 0.001 to 0.01; Dropout: 0.3 to 0.2 | 42 | 0.0001 | 0.01 | 0.2 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_015 | R2 dropout | run_004 | LR: 0.0003 to 0.0001; WD: 0.001 to 0.01; Dropout: 0.3 to 0.4 | 42 | 0.0001 | 0.01 | 0.4 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_016 | R3 FFN | run_004 | Dropout: 0.3 to 0.2; FFN: 2048 to 512 | 42 | 0.0003 | 0.001 | 0.2 | 512 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_017 | R3 FFN | run_004 | Dropout: 0.3 to 0.2; FFN: 2048 to 1024 | 42 | 0.0003 | 0.001 | 0.2 | 1024 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_018 | R3 FFN | run_004 | FFN: 2048 to 512 | 42 | 0.0003 | 0.001 | 0.3 | 512 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_019 | R3 FFN | run_004 | FFN: 2048 to 1024 | 42 | 0.0003 | 0.001 | 0.3 | 1024 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_020 | HP seed confirmation | run_004 | Dropout: 0.3 to 0.2; Seed: 42 to 43 | 43 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_021 | HP seed confirmation | run_004 | Dropout: 0.3 to 0.2; Seed: 42 to 44 | 44 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_022 | HP seed confirmation | run_004 | Seed: 42 to 43 | 43 | 0.0003 | 0.001 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_023 | HP seed confirmation | run_004 | Seed: 42 to 44 | 44 | 0.0003 | 0.001 | 0.3 | 2048 | 1 | 6.687636 | 5.674233 | 4.762616 |
| run_024 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 2, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 2 | 2 |
| run_025 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 2, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 2 | 4.762616 |
| run_026 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 5, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 5 | 2 |
| run_027 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 5, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 5 | 4.762616 |
| run_028 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 5.674233, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 5.674233 | 2 |
| run_029 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 5.674233, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 2 | 5.674233 | 4.762616 |
| run_030 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 2, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 2 | 2 |
| run_031 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 2, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 2 | 4.762616 |
| run_032 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5 | 2 |
| run_033 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5 | 4.762616 |
| run_034 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5.674233, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5.674233 | 2 |
| run_035 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5.674233, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5.674233 | 4.762616 |
| run_036 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 6.687636, 2, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 2 | 2 |
| run_037 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 6.687636, 2, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 2 | 4.762616 |
| run_038 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 6.687636, 5, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5 | 2 |
| run_039 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 6.687636, 5, 4.762616) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5 | 4.762616 |
| run_040 | Class-weight grid | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 6.687636, 5.674233, 2) | 42 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 6.687636 | 5.674233 | 2 |
| run_041 | Weight seed confirmation | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5, 4.762616); Seed: 42 to 43 | 43 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5 | 4.762616 |
| run_042 | Weight seed confirmation | run_004 | Dropout: 0.3 to 0.2; Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 5, 5, 4.762616); Seed: 42 to 44 | 44 | 0.0003 | 0.001 | 0.2 | 2048 | 1 | 5 | 5 | 4.762616 |
| run_043 | Prior retraining | run_004 | Weights: (1, 6.687636, 5.674233, 4.762616) to (1, 2, 5, 2); Seed: 42 to 44 | 44 | 0.0003 | 0.001 | 0.3 | 2048 | 1 | 2 | 5 | 2 |

## Sources and checks

Primary sources in the archive are `run_index.json`, each `runs/run_NNN/config.resolved.yaml`, `selection.json`, `history.csv`, `manifest.json`, and `provenance/hpo42/stages/*_plan.json`. Complete input SHA256 hashes, original training job IDs, row-level provenance, and output SHA256 hashes are in `results/hyperparameter_tables_manifest.json`. Logs for this export are in `logs/hyperparameter_tables_*.log`.

Checks cover 43 records and 890 epochs: config, index, selection, and history agree on F1 and best/stopping epochs; the maximum validation F1 score and earliest-tie rule agree; strict patience trajectories pass; stages have no duplicate assignments. Reimported outputs contain 817 data cells matching inputs (559 numeric cells). The existing Python archive verifier additionally checks frozen archive metadata hashes. This export does not load or recalculate model weights.

## Reproduction

Run from the project root:

```bash
bash subgroup_analysis/run_hyperparameter_tables.sh
```

Uses the installed Codex bundled Node and artifact-tool by default; use `NODE_BIN`, `PYTHON_BIN`, `ARTIFACT_MODULE_PATH`, `HPO_ARCHIVE` to specify the existing environment and archive. 1 CPU process; suggested 4 GB RAM and 10 minutes; no GPU, training, splitting, bootstrap, or model selection. Outputs reuse `subgroup_analysis/results/`; original training and subgroup-analysis artifacts remain unchanged.
