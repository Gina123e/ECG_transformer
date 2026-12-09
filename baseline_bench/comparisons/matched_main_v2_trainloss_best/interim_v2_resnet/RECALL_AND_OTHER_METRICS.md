# V2 与 ResNet：Recall 及补充指标

本报告补充同一组已冻结 seed44 模型在三个测试集上的 Recall、Precision、Accuracy、Macro-AUPRC/AP 与校准误差。没有根据这些测试结果重新选参数、seed、checkpoint 或阈值。

V2 有局部优势，但不能概括为整体优于 ResNet。Georgia 的 Macro-Recall 提高1.66个百分点，配对95%CI为[0.53,2.73]；PTB和Chapman的宏Recall差值区间均包含0。CD/HYP召回率点估计在三个集合更高，STTC与Normal则更低。下面完整呈现有利和不利指标。

所有百分数为指标值乘100；差值单位为百分点。Macro-Recall在本四类单标签任务中等于balanced accuracy，不视为两个独立证据。

## 整体指标

| 测试集 | 指标/类别 | V2 % (95% CI) | ResNet % (95% CI) | V2 − ResNet，百分点 [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | Macro-Recall / balanced accuracy | 49.06 (46.15–51.81) | 49.86 (47.25–52.59) | -0.80 [-3.81, +2.14] |
| PTB-XL fold10 | Macro-Precision | 44.32 (41.80–46.51) | 46.37 (43.53–49.29) | -2.05 [-4.95, +0.68] |
| PTB-XL fold10 | Accuracy | 58.79 (56.41–61.10) | 61.35 (59.06–63.52) | -2.56 [-4.75, -0.45] |
| PTB-XL fold10 | Macro-AUPRC (AP) | 44.66 (42.80–47.30) | 47.16 (45.13–50.09) | -2.50 [-4.47, -0.41] |
| Chapman-Shaoxing | Macro-Recall / balanced accuracy | 44.31 (43.22–45.46) | 44.03 (43.03–45.02) | +0.27 [-0.77, +1.37] |
| Chapman-Shaoxing | Macro-Precision | 41.32 (40.28–42.33) | 43.43 (42.07–44.91) | -2.11 [-3.45, -0.80] |
| Chapman-Shaoxing | Accuracy | 58.21 (57.23–59.25) | 59.10 (58.15–60.08) | -0.89 [-1.75, +0.01] |
| Chapman-Shaoxing | Macro-AUPRC (AP) | 39.78 (39.03–40.82) | 41.32 (40.45–42.33) | -1.54 [-2.33, -0.79] |
| Georgia | Macro-Recall / balanced accuracy | 48.55 (47.46–49.60) | 46.89 (45.87–47.99) | +1.66 [+0.53, +2.73] |
| Georgia | Macro-Precision | 46.62 (45.56–47.66) | 46.20 (45.10–47.33) | +0.42 [-0.71, +1.48] |
| Georgia | Accuracy | 50.86 (49.86–51.83) | 50.84 (49.85–51.96) | +0.02 [-1.01, +0.96] |
| Georgia | Macro-AUPRC (AP) | 46.00 (44.99–47.15) | 45.33 (44.43–46.49) | +0.68 [-0.31, +1.57] |

## 各类别 Recall

| 测试集 | 指标/类别 | V2 % (95% CI) | ResNet % (95% CI) | V2 − ResNet，百分点 [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | Normal | 68.31 (65.40–71.12) | 72.70 (70.13–75.05) | -4.39 [-6.92, -1.91] |
| PTB-XL fold10 | CD | 36.93 (30.16–44.39) | 34.66 (27.60–43.20) | +2.27 [-6.25, +10.53] |
| PTB-XL fold10 | STTC | 64.16 (57.26–70.17) | 73.01 (66.98–78.43) | -8.85 [-14.58, -3.03] |
| PTB-XL fold10 | HYP | 26.85 (21.65–32.19) | 19.07 (13.96–23.88) | +7.78 [+2.39, +13.80] |
| Chapman-Shaoxing | Normal | 68.95 (67.80–70.17) | 70.64 (69.49–71.82) | -1.69 [-2.77, -0.67] |
| Chapman-Shaoxing | CD | 28.82 (26.07–31.40) | 19.21 (16.93–21.40) | +9.61 [+7.27, +11.96] |
| Chapman-Shaoxing | STTC | 64.49 (61.87–67.22) | 73.20 (70.58–75.60) | -8.72 [-11.08, -6.44] |
| Chapman-Shaoxing | HYP | 14.97 (12.67–17.50) | 13.08 (10.89–15.35) | +1.89 [-0.62, +4.45] |
| Georgia | Normal | 55.81 (54.25–57.44) | 56.03 (54.50–57.69) | -0.22 [-1.73, +1.22] |
| Georgia | CD | 57.61 (54.75–60.53) | 46.26 (43.43–49.05) | +11.35 [+8.65, +14.39] |
| Georgia | STTC | 58.07 (55.97–60.11) | 65.17 (63.03–67.22) | -7.10 [-9.29, -4.95] |
| Georgia | HYP | 22.72 (20.59–24.84) | 20.09 (18.11–22.19) | +2.63 [+0.42, +5.02] |

Georgia中，V2/ResNet正确识别CD为655/526例、HYP为337/298例，但STTC为1292/1450例。按类别看检出率存在取舍，不能仅挑选提高的类别来宣称整体更好。

## 概率校准

ECE越低越好，当前V2在三个测试集的ECE均高于ResNet；此处仅报告既有结果，不据测试集重新校准。

| 测试集 | 指标/类别 | V2 % (95% CI) | ResNet % (95% CI) | V2 − ResNet，百分点 [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | ECE（越低越好） | 13.00 (11.07–15.15) | 4.98 (3.88–7.46) | +8.02 [+5.29, +9.57] |
| Chapman-Shaoxing | ECE（越低越好） | 14.42 (13.46–15.43) | 10.64 (9.77–11.62) | +3.78 [+2.91, +4.67] |
| Georgia | ECE（越低越好） | 15.56 (14.62–16.57) | 9.93 (8.93–11.02) | +5.63 [+4.58, +6.67] |

## 方法、来源与验证

- 模型均为固定seed44；训练停止按全局train loss严格下降，连续12轮未下降或满100轮，无delta；checkpoint按fold9 validation Macro-F1最高选择。
- 使用已完成的1000次paired bootstrap：PTB-XL与Chapman按patient重采样，Georgia无patient ID，按record重采样。三模型协议中的当前两个可用模型共享抽样。各列均1000个有效样本。
- 区间反映固定这次训练的测试抽样不确定性，不是训练seed比较。补充指标为探索性分析，95%CI未作多重比较校正。
- 主cohort分别1798、8795、8486条记录；Georgia full8544中58条不在主分析。原报告已验证record_id、y、groups与primary对齐。
- 复用现有统计结果，没有重复模型推理或bootstrap。现有输出哈希核验通过；补充独立从混淆矩阵重算每类Recall、Macro-Recall、Macro-Precision与Accuracy，均与CSV一致。独立审阅者再次核验一致。
- 独立核对时间：2026-12-07T04:27:35.983916-06:00（America/Chicago）。原报告fingerprint：0a67cee8ce8266e05bb2de7d1ecc57d3ae16eb87adfe689fa8077b058bf413e1。
- 现有唯一统计程序 baseline_bench/benchmark.py SHA256：453c68edad214fb30b2915b739973eec4db23ab83129fe03af60129a049e0bd2。
- 原始指标：[metrics.csv](reports/metrics.csv)；配对差值：[paired_differences.csv](reports/paired_differences.csv)；混淆矩阵：[confusion_matrices.json](reports/confusion_matrices.json)。
- 可复现Bash入口、实际命令、环境与此前Macro-F1/AUROC结果见[原报告](SUMMARY.md)和[保存的实际命令](command.sh)。本补充文件不改写冻结reports或manifest。
- 实际ResNet使用官方resnet1d_wang的冻结原生PyTorch移植；官方源码核对及CPU数值等价验证、BenchMD/PTB-XL四类数据适配见[项目记录](../../../README.md)。

BiLSTM仍属于原三模型任务；本报告先交付两个已完成模型的完整指标，不代表三模型任务已完成，也不发送中间完成邮件。
