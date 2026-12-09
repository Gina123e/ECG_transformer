# 匹配训练对照与消融统计

Git checkout 包含统计程序、提交入口、冻结协议、运行索引和两组精选聚合报告；预测缓存、checkpoint、完整 evaluation 目录、历史日志和所有图表未随 Git 完整发布。可直接阅读汇总；重算需要先恢复协议引用的 artifacts。

- [V2 / BiLSTM / ResNet 匹配对照](comparisons/matched_best_hyperpara_valf1/reports/README.md)：采用当前指定 V2 的训练条件，每模型 seed44。
- [完整 V2 与三个模块消融](comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md)：完整模型、去位置编码、去 CNN fusion、去 Transformer fusion，每模型 seed44。

对应目录的 `reports/` 保留 `metrics.csv`、`primary_metrics.csv`、`paired_differences.csv` 和混淆矩阵。其他历史 protocol/启动器保留原命名；旧 train-loss-stopping、早期 matched protocol 和 patch-size 实验不能混入上述当前比较。

## 指标与解释

固定输入为 12 导联、500 Hz、前五秒，Normal/CD/STTC/HYP 四类；PTB-XL fold10、Chapman 和 Georgia 使用原主分析定义。模型通过 argmax 预测，不在 test 上调阈值；AUC/AP 使用连续概率。

95% CI 来自 1,000 次共享抽样的配对 cluster bootstrap，seed42；PTB-XL/Chapman 按患者，Georgia 按记录抽样。当前比较每模型只有 seed44，CI 表达固定已训练模型的测试样本不确定性，不包括训练 seed 不确定性。测试集此前已被查看；未做多重比较校正。保留报告中的原始数值与科学限制。

## 恢复输入后重算

`benchmark.py` 是统计主程序；`benchmark.slurm` 是 CPU/Bash 入口。从仓库根目录执行，输出目录必须是新目录：

```bash
export ECG_PROJECT_ROOT="$PWD"
PYTHON_BIN=python3 bash baseline_bench/benchmark.slurm \
  --runs baseline_bench/protocols/matched_best_hyperpara_valf1_runs.json \
  --protocol baseline_bench/protocols/matched_best_hyperpara_valf1.yaml \
  --output baseline_bench/comparisons/reproduced_matched_seed44 \
  --bootstrap-repetitions 1000 --bootstrap-seed 42
```

需要按 `*_runs.json` 中的相对路径恢复每个模型的 checkpoint、selection、resolved config、evaluation manifest/metrics 与三个 prediction NPZ；程序检查模型、数据和运行身份，不只是读取已发布汇总 CSV。消融重算使用 `main_v2_ablation_v1_runs.json` 与 `main_v2_ablation_v1.yaml`，并保持其原统计协议。资源为 1 CPU、NumPy、无 GPU，日志保存到 `baseline_bench/logs/` 及新比较目录。

这些对照/消融预测 artifacts 目前保留在原 TACC 项目归档，未作为本次 43 次 HPO Release 的内容发布。恢复 HPO checkpoint 不能替代 baseline 的预测缓存。缺少输入时，已有汇总可供审阅，但不能宣称新 checkout 已重算通过。

训练请使用 [model 的统一入口](../model/README.md) 和对应配置、全新 run ID。`run_*.sh` 是原实验编排记录，部分引用历史 allocation、主机路径和完成标记，迁移前需检查参数，不应把它们当成自动补齐缺失 artifacts 的命令。`confusion_report.py`、`patch_sensitivity.py` 等附加报告程序同样依赖各自完整输入。
