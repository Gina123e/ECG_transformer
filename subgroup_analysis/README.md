# 固定 V2 的子组与错误分析

Git checkout 包含主分析和补充分析源码、Bash 入口、方法/结论说明及精选**聚合统计**。逐记录连接表、预测缓存、原始元数据、波形、图、XLSX/ZIP、完整生产 manifest 和历史 audit 日志未随 Git 发布。已有 CSV 可直接阅读；重算、验证和绘图需要先恢复对应外部 artifacts。

固定模型为 V2 seed44、epoch11。原主分析包括 PTB-XL fold10 1,798 条、Chapman 8,795 条、Georgia primary 8,486 条；年龄/性别、PTB 质量/site/device、标签多重性和 Georgia 敏感性分析共94组、1,880行指标。1,000次 bootstrap 对 PTB 按患者、外部按记录抽样。分组比较是探索性关联，不能直接作因果解释。

- [主报告](REPORT.md) 与 [冻结分析计划](PLAN.md)。
- [聚合指标](results/subgroup_metrics.csv)、[组间差值](results/subgroup_differences.csv)、[混淆率](results/confusion_rates.csv)、[类别分布](results/class_distribution.csv)。
- [失败原因复核](FAILURE_CAUSES.md)、[CD 波形比较](CD_WAVEFORM_COMPARISON.md)、[HPO 表格说明](HYPERPARAMETER_TABLES.md)。这些报告中的未发布图片/运行路径需恢复 artifacts 后查看。

## 主分析的依赖与入口

`analyze.py` 复用顶层 `baseline_bench/benchmark.py`，不是可单独复制运行的独立包。运行前须按原路径恢复：

1. 顶层 `model/configs/best_hyperpara.selection.json` 引用运行的三个 prediction NPZ、evaluation metrics；仅有 checkpoint 不够。
2. `data/manifests/ptbxl_database.csv`、冻结 BenchMD split CSV 和 provenance，以及两个外部队列的 `records.jsonl`、manifest 和训练 NPZ manifest。
3. `subgroup_analysis/results/subgroup_metadata_audit_20261208.json`，用于固定预测哈希；复核原生产结果时还需原 `results/manifest.json` 及其绑定的完整输出。

上述记录级 artifacts 保留在 TACC 原项目归档，未包含于43次 HPO Release。恢复后从仓库根目录运行：

```bash
export ECG_PROJECT_ROOT="$PWD"
PYTHON_BIN=/absolute/path/to/python \
  bash subgroup_analysis/run_analysis.slurm --validate-only
PYTHON_BIN=/absolute/path/to/python \
  bash subgroup_analysis/run_analysis.slurm \
  --output-root subgroup_analysis/reproduced_new
```

主入口使用1 CPU、NumPy，生成统计图还需Matplotlib；无GPU、训练或推理。`--validate-only` 检查数学规则、输入哈希及记录连接，不执行生产bootstrap；它仍需要上列输入。新输出含 `results/`、`figures/` 和报告；日志在 `subgroup_analysis/logs/`。已有完成结果不会被覆盖，重算必须使用新输出目录。

## 补充入口及额外 artifacts

| 子任务 | 入口 | 额外输入与输出 |
|---|---|---|
| 失败原因复核 | `run_failure_causes.sh` / `reassess_failure_causes.py` | 原连接表、header元数据、标签映射审计，以及 `logs/` 中的分布/不平衡审计 JSON 和必要历史源码快照 → 结论报告/审计 JSON |
| CD 波形比较 | `run_cd_waveforms.sh` / `compare_cd_waveforms.py` | 历史 signal-distribution 特征归档、连接表、原生产 manifest；extract/cohort-moments 还需冻结波形 → 比较统计、示例/时间点数组与图 |
| 论文图 | `run_paper_figures.sh` | 原完整生产输出、manifest、所需记录表 → 图与展示包；精选CSV不足以运行全部模式 |
| HPO 表格图 | `run_hyperparameter_paper_tables.sh` | 两份已发布 HPO CSV及绘图依赖 → 表格图；字体选项见脚本 |
| XLSX/展示导出 | `run_export.sh`、`run_hyperparameter_tables.sh` | 完整统计/归档输入，以及 Node.js 和 `@oai/artifact-tool`；不由 Python requirements 提供 |

CD 程序优先读取 `transformer_eeg_normalization/results/signal_distributions_500hz/run_3646354/`，兼容 `1_data_check/signal_distributions_500hz/run_3646354/`；该特征归档及本任务波形图/原始数组均需外部恢复。阶段入口如下，每阶段1 CPU、建议4GB，绘图需Matplotlib：

```bash
# 仅在上述完整依赖恢复后运行；输出为本任务 results/、figures/、logs/
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh prepare
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh extract --data-root /path/to/data_normalized_500hz
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh cohort-moments --data-root /path/to/data_normalized_500hz
PYTHON_BIN=python3 bash subgroup_analysis/run_cd_waveforms.sh render
```

CD 是冻结 benchmark 标签；SVT 在官方 PTB-XL 属于 rhythm，不能称为临床 CD 亚型。CD 分布差异支持描述性证据，不直接证明导致误判；跨数据集标签规则差异与“预测另一原始阳性标签”是不同问题。原数值与解释保留在上述发布报告中。

运行日志含命令、资源、环境/源码哈希、起止与退出状态。`logs/` 中部分审计文件被后续程序作为输入，因此外部归档需保留它们；不能将整目录当作可丢弃缓存。当前仓库缺少 artifacts 不代表历史计算未完成，也不能据历史成功记录声称新 checkout 已复现。
