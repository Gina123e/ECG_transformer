# 主模型 V2 与 ResNet：三个测试集阶段结果

2026-12-07 04:23:39 America/Chicago 完成。两个模型均采用已由 validation Macro-F1 选定的 seed44 与共同训练条件。BiLSTM 尚未纳入，完整三模型比较继续等待其训练和自动评估。

| 测试集 | 模型 | Macro-F1 (95% CI) | Macro-AUROC (95% CI) |
| --- | --- | --- | --- |
| PTB-XL fold10 | 主模型 V2 | 0.4532 (0.4265–0.4764) | 0.7930 (0.7768–0.8083) |
| PTB-XL fold10 | ResNet | 0.4588 (0.4326–0.4853) | 0.8082 (0.7932–0.8231) |
| Chapman-Shaoxing | 主模型 V2 | 0.4122 (0.4012–0.4231) | 0.7313 (0.7228–0.7399) |
| Chapman-Shaoxing | ResNet | 0.4028 (0.3913–0.4144) | 0.7517 (0.7435–0.7594) |
| Georgia | 主模型 V2 | 0.4629 (0.4524–0.4733) | 0.7376 (0.7303–0.7446) |
| Georgia | ResNet | 0.4543 (0.4435–0.4653) | 0.7436 (0.7360–0.7509) |

主模型在 Chapman/Georgia 的 Macro-F1 点估计略高，PTB-XL 略低；三个集合的配对 Macro-F1 差值95%区间均包含0。ResNet 的 Macro-AUROC 在三个集合均较高，配对差值区间均不包含0；这些区间未作多重比较校正。

95%CI来自1,000次配对bootstrap；PTB-XL/Chapman按patient抽样，Georgia因无patient映射按record抽样。区间仅反映所选单次训练模型的测试样本不确定性，不是多个训练seed的区间。四类OvR Macro-AUROC使用连续预测概率。主cohort1798/8795/8486，Georgia完整8544中排除既定58条记录。

参数：AdamW，seed44，lr0.0003，weight_decay0.001，batch64，Normal/CD/STTC/HYP损失权重[1,2,5,2]。train loss严格新低重置计数，连续12epoch不降或100epoch停止，无delta；checkpoint以fold9最高validation Macro-F1选择。ResNet原结构/dropout保留。

使用已冻结预测和选中checkpoint计算，未重新训练/推理。benchmark.py SHA453c68edad214fb30b2915b739973eec4db23ab83129fe03af60129a049e0bd2。输入/输出SHA、共同训练条件、模型身份、record_id/y/groups/primary精确对齐全部通过。已有独立点指标复算证据沿用。

结果身份：0a67cee8ce8266e05bb2de7d1ecc57d3ae16eb87adfe689fa8077b058bf413e1；execution_status=completed，comparison_status=interim，仅missing_runs=[[bilstm,44]]。两模型完整六组指标已完成。

完整指标/每类指标/混淆矩阵见 [统计报告](reports/README.md)，配对差值及区间见 [paired_differences.csv](reports/paired_differences.csv)。官方模型来源和CPU等价验证、BenchMD数据适配说明见 [项目记录](../../../README.md)。

复现（本地1CPU，缓存统计）：
```bash
PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/benchmark.slurm --protocol baseline_bench/protocols/matched_main_v2_trainloss_best.yaml --runs baseline_bench/protocols/matched_main_v2_trainloss_best.available_runs.json --output baseline_bench/comparisons/matched_main_v2_trainloss_best/interim_v2_resnet --bootstrap-repetitions 1000 --skip-secondary-georgia --allow-incomplete
```
