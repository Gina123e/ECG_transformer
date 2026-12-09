# V2 超参数搜索：模型结果与参数组合

生成日期：2026-12-08（America/Chicago）。档案：`hypersearch_bench/campaigns/main_v2_valf1_43_runs`。

## 范围与定义

- 保留原始编号 run_001–run_043，按编号排序。run_001–run_042 为本轮 fresh HPO；run_043 是此前兼容的 seed44 重训，不能称为本轮新增第 43 个 HPO trial。
- 表 1 的 Macro-F1 是 PTB-XL fold 9 验证集、该次训练最佳 epoch 的四类宏平均 F1（argmax，zero_division=0，范围 0–1）。每个 seed 是独立记录，未计算多 seed 均值或 CI。
- 训练使用 folds 1–8（14,204 条记录），验证使用 fold 9（1,787 条）。fold 10 的每 epoch loss 仅被观测，未用于早停、排序或 checkpoint 选择。这里未将验证 F1 当作测试 F1。
- 全部使用同一 V2 模型家族和相同代码：CNN fusion 后接 Transformer fusion，256 维接口，window_patches=2。表 2 的“模型变化”表示 dropout、FFN 宽度、优化器超参数、类别损失权重或 seed 的变化，未做架构家族消融。
- 固定设置：AdamW，batch size=64，BF16，最多 100 epochs，patience=12。严格创新高的验证 Macro-F1 同时保存 checkpoint 并重置 patience；相同 F1 保留较早 epoch，结束后恢复最佳 checkpoint。
- 表 2 统一使用 run_004 作为差异比较基准，这是报告约定，不代表真实的搜索父子关系。完整数值保留在数字列，变化列用于阅读。权重顺序为 Normal、CD、STTC、HYP。
- 阶段取自各 stage plan 的 `new_task_keys`，避免把后续阶段复用的任务错误归到多个阶段。新增数：r1_fresh=9；r2_dropout=6；r3_feedforward=4；hp_confirmation=4；weight_grid=17；weight_confirmation=2。
- Excel 与本报告中 Macro-F1 显示 6 位小数；CSV 与 Excel 底层数值保留来源精度。权重在本报告中最多显示 6 位小数，复现以 CSV 或冻结 config 为准。

## 结果

43 次训练中最高：**run_043，0.495467**（此前兼容重训）。仅本轮 42 次 HPO 中最高：**run_033，0.487656**。

### 表 1：模型编号与 Macro-F1

| 模型编号 | 验证集 Macro-F1 | Seed | 来源 | Best epoch | Stop epoch |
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

### 表 2：模型变化与超参数组合

| 模型编号 | 搜索阶段 | 比较基准 | 相对基准的变化 | Seed | Learning rate | Weight decay | Dropout | FFN dim | w Normal | w CD | w STTC | w HYP |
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

## 来源与核对

主来源为档案中的 `run_index.json`、每个 `runs/run_NNN/config.resolved.yaml`、`selection.json`、`history.csv`、`manifest.json`，以及 `provenance/hpo42/stages/*_plan.json`。完整输入 SHA256、原训练作业号、每行 provenance 和输出 SHA256 见 `results/hyperparameter_tables_manifest.json`。本次运行日志保存在 `logs/hyperparameter_tables_*.log`。

复核覆盖 43 条记录与 890 个 epoch：配置、索引、selection、history 的 F1 和最佳/停止 epoch 一致，验证分数最大值与最早平分规则一致，严格 patience 轨迹通过，阶段无重复归属，输出重新导入后 817 个数据单元格与输入一致（559 个数字单元格）。现有 Python archive verifier 另外校验冻结档案元数据哈希。此表导出不加载或重算模型权重。

## 复现

从项目根目录执行：

```bash
bash subgroup_analysis/run_hyperparameter_tables.sh
```

默认使用已安装的 Codex bundled Node 和 artifact-tool；可用 `NODE_BIN`、`PYTHON_BIN`、`ARTIFACT_MODULE_PATH`、`HPO_ARCHIVE` 指定已有环境与档案。1 个 CPU 进程，建议 4 GB RAM、10 分钟，无 GPU，无新训练、数据划分、bootstrap 或模型选择。输出复用 `subgroup_analysis/results/`，原始训练与子组分析产物保持不变。
