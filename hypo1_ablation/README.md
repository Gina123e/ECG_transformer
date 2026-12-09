# hypo1_ablation — 当前 best V2 的三个模块消融

本目录是已完成实验的独立复现包：**完整 V2 + 去 PE + 去 CNN fusion + 去 Transformer fusion**，均使用 seed44。它包含实际代码、配置、checkpoint、预测缓存、训练和评估日志、统计结果、图表及校验清单。整个文件夹可以移到另一位置；新入口根据自身位置解析路径，不依赖上一级项目。

**快速查看：[完整指标和 95% CI](baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md) · [图片](figures/README.md) · [逐模型文件索引](provenance/run_index.csv)。** 原项目文件保留；已取消的“去 Patch embedding”实验不属于本复现包。

## 目录

```text
hypo1_ablation/
├── README.md                         # 实验定义、结果与复现命令
├── reproduce.sh / reproduce.py       # 唯一复现入口及调度逻辑
├── requirements.lock                 # 原训练环境的直接依赖
├── requirements-report.txt           # 无 GPU 的统计复现依赖
├── requirements-figures.txt           # 统计图依赖
├── model/
│   ├── architectures/                # 本实验使用的四个架构源码文件
│   ├── common/protocol.py            # 冻结的数据和评估规则
│   ├── configs/                      # 完整模型与三个消融配置
│   ├── train.py / train.slurm        # 原训练、评估程序和 GPU 提交脚本
│   ├── runs/                         # 四个完整运行目录：权重、预测、历史、日志
│   ├── reports/                      # 原 CPU 验证和 GPU preflight 证据
│   └── logs/                         # 原训练 wrapper 和控制日志
├── baseline_bench/
│   ├── benchmark.py / benchmark.slurm
│   ├── protocols/                    # 实验协议、提交记录、冻结源码及独立审计
│   ├── comparisons/main_v2_ablation_v1/  # 原始完整统计报告和结果 CSV
│   └── logs/                         # 原统计、提交和审计日志
├── figures/                          # 表格原图、CSV 生成的 CI 图和绘图源码
├── data/                             # 固定数据/标签清单、校验值及恢复说明
├── tests/test_main_v2_ablation.py     # 七项架构验证
├── provenance/                       # 文件来源、SHA256、运行索引和验收记录
├── logs/                             # 本次整理与此后复现命令日志
└── reproduced/                       # 此后复现输出；不覆盖上面的原实验
```

保留 `model/` 与 `baseline_bench/` 内部相对路径，是为了直接使用原程序、配置和 SHA256，避免通过改写历史记录使校验失效。历史 `command.sh`、manifest、日志中的 TACC 绝对路径是原执行证据；在新机器上使用下面的 `reproduce.sh`，不要照搬旧绝对路径。

## 可以复现什么

| 操作 | 本包是否已包含所需实验数据 | 资源 |
|---|---|---|
| 校验文件完整性 | 是 | Python 标准库，1 CPU |
| 从预测缓存重算全部指标和 95% CI | 是，四个模型共 12 份预测缓存及 best checkpoint | NumPy，1 CPU，无 GPU |
| 重绘统计图 | 是，冻结结果 CSV | Matplotlib，1 CPU，无 GPU |
| 运行架构测试 | 是，合成输入 | PyTorch，1 CPU，无 GPU |
| 从头训练及在三个测试集评估 | 另需原冻结 ECG 波形，约 15.43 GB | 原训练环境，1 A100，8 CPU |

原始 ECG 波形不在本包；实际标签 CSV、分割、归一化统计、文件哈希及许可证已经包含。训练使用原冻结波形，不重新生成标签或归一化。[数据恢复和校验说明](data/README.md)给出准确路径和命令。跨硬件重新训练不保证逐位相同；原预测的统计结果可以独立复算验证。

## 快速复现统计结果

从本目录运行；`HYPO1_PYTHON` 指定可执行的 Python 路径。Python 3.11/3.12 均可运行入口。原训练环境为 Python 3.11.18、PyTorch 2.8.0+cu126、NumPy 2.2.5、scikit-learn 1.9.1；安装清单记录实际环境，未声称已在全新机器验证安装过程。

```bash
cd /absolute/path/to/hypo1_ablation
export HYPO1_PYTHON=/absolute/path/to/python

# 新建独立环境时：统计只需 NumPy；画图再安装 figure 依赖。
"$HYPO1_PYTHON" -m pip install -r requirements-report.txt
"$HYPO1_PYTHON" -m pip install -r requirements-figures.txt

bash reproduce.sh verify
bash reproduce.sh reports
bash reproduce.sh figures
```

`reports` 使用本包中的冻结 `benchmark.py`，从预测缓存重算 1000 次配对 cluster bootstrap，并逐项核对原报告的指标、置信区间和混淆矩阵。新输出放在 `reproduced/` 的独立子目录；既有完整报告不会被覆盖。日志记录完整命令、输入与源码 SHA256、环境、开始/结束时间、进度和退出状态。`figures` 的输入是冻结 CSV；它不再次运行模型。

无需 GPU 的架构验证（需要安装训练依赖）：

```bash
bash reproduce.sh test
```

该入口直接执行本包七项测试并拒绝跳过测试。原 `tests/validate.slurm` 作为历史源码保留；它依赖原大项目的其他测试，故本包使用新的统一入口运行测试。

## 实验定义和公平比较条件

参考模型是用户指定的 `model/configs/best_hyperpara.yaml`，源运行 `main_v2_valf1_earlystop_seed44`；fold9 Macro-F1 为 0.4954673944，最佳 epoch11，停止 epoch23。参考 checkpoint 复用已完成的运行，三个消融均从头训练。

| 模型 | 唯一指定的消融范围 | 参数量 |
|---|---|---:|
| Full V2 | 无 | 3,250,853 |
| Exp1：no_positional | 移除显式 sinusoidal 位置向量及可学习缩放参数 | 3,250,852 |
| Exp2：no_cnn_fusion | 移除完整 Conv1d k7 / BN / GELU / SE fusion；保留独立 patch encoder | 2,774,917 |
| Exp3：no_transformer_fusion | 移除两层完整 Transformer encoder，包括 attention 和 FFN | 620,709 |

Exp3 保留原 CLS+Max 分类头及 512 维输入；CLS 此时是可训练但不随样本变化的常量，ECG 信息来自 patch max pooling。Exp1 不消除 CNN 边界和 W2 分组隐含的位置结构。Exp2 删除整个 CNN/SE block。三个消融先按原顺序初始化完整模型，再移除模块，因此保留模块的初始权重和构造时 RNG 状态一致；后续随机训练轨迹不保证一致。

共同设置：seed44；AdamW；lr=0.0003；weight decay=0.001；batch64；dropout0.3；FFN2048（保留时）；Normal/CD/STTC/HYP 权重 `[1,2,5,2]`；BF16；8 CPU；0 loader workers；无 augmentation、scheduler、gradient clipping。仅 fold9 Macro-F1 的严格全局提升保存 checkpoint 并重置 patience12；平分保留更早 epoch，最多100 epochs，结束后恢复 best。原协议每 epoch 的测试 loss 仅作观察，不决定 checkpoint 或早停。

PTB-XL folds1–8 训练 14,204 条，fold9 验证 1,787 条。三个测试集固定为 PTB-XL fold10 1,798 条（1,604 位患者）、Chapman 8,795 条，以及 Georgia 主分析 8,486 条（从8,544条缓存排除58条原定 all-zero indicators 记录）。同一消融 checkpoint 用于全部三个测试集。

## 完成结果及日志对应

| 模型 | Slurm job.step | Best / stop epoch | PTB-XL Macro-F1 | Chapman Macro-F1 | Georgia Macro-F1 |
|---|---|---:|---:|---:|---:|
| Full V2 | 3648681.26 | 11 / 23 | 0.453204 | 0.412207 | 0.462912 |
| Exp1 | 3646472.27 | 16 / 28 | 0.451916 | 0.421331 | 0.458920 |
| Exp2 | 3648681.30 | 11 / 23 | 0.457108 | 0.416274 | 0.470978 |
| Exp3 | 3649318.8 | 6 / 18 | 0.468107 | 0.403067 | 0.463688 |

原统计步骤为 `3646472.28`。三次消融训练、九次测试和统计均正常退出。逐模型配置、checkpoint、history、训练日志和评估目录见 [run_index.csv](provenance/run_index.csv)。完整主指标、三种异常类 Recall、95% CI 以及完整模型减去消融的配对差值见 [ABLATION_SUMMARY.md](baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md)；其他指标包括 Macro-ROC-AUC 均保留在同目录 `reports/`。

统计采用1000次共享抽样的配对 percentile bootstrap，基础 seed42；PTB-XL、Chapman按患者抽样，Georgia按记录抽样。CI 仅反映这些 seed44 已训练模型的测试抽样不确定性，不包含训练 seed 差异；配对比较未作多重比较校正。9组 Macro-F1 差值 CI 均包含0，类别 Recall 则有改善和下降，不能据此声称完整模型所有指标都更好。测试集此前已被查看，不是新盲测集。

## 重新训练（需数据和 GPU；整理本包时未重新训练）

```bash
export HYPO1_PYTHON=/absolute/path/to/training/environment/bin/python
export ECG_ACCOUNT=YOUR_ACCOUNT
export ECG_PARTITION=YOUR_GPU_PARTITION
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR="$PWD/data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels"

bash reproduce.sh verify-data --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"

# 使用已获得的空闲 A100 allocation；每个模型使用新的 run-id。
bash reproduce.sh train no_positional --run-id replay_exp1_seed44 \
  --allocation YOUR_ALLOCATION_ID \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"

# 或申请新的 Slurm 作业（资源参数按集群要求填写；使用另一个 run-id）：
export HYPO1_PROJECT_ROOT="$PWD"
sbatch --chdir="$PWD" --account="$ECG_ACCOUNT" --partition="$ECG_PARTITION" \
  reproduce.sh train no_positional --run-id replay_exp1_new_job \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"
```

其余模型参数名和提交选项以 `bash reproduce.sh train --help` 为准。训练入口调用包内原 `model/train.slurm` 和同一配置，在独立目录输出，并自动完成三测试集评估；不要复用原 run-id、覆盖原 checkpoint，或把新运行混入原已完成报告。训练所需完整数据校验会读取约15.43 GB文件，应在合适的文件系统和计算资源上运行。

## 验收与溯源

本次打包实际验收已全部通过：本地独立目录重算918行统计结果，核对9,636个数值（最大绝对差4.44×10⁻¹⁶），报告指纹及混淆矩阵一致；TACC新目录运行7项合成测试且零跳过；重新生成的两张PNG与交付图字节一致；原冻结数据和标签的20个文件全部通过SHA256校验。CPU验收步骤为 `3649318.10`，`COMPLETED 0:0`。原实验没有重新训练。

- [import_manifest.json](provenance/import_manifest.json)：原项目到本包的逐文件映射，冻结文件保持原字节。
- [bundle_manifest.json](provenance/bundle_manifest.json)：交付文件 SHA256 和大小；新日志及新复现输出不改变冻结文件。
- [packaging_validation.json](provenance/packaging_validation.json)：本次独立目录复现的实际命令、环境、结果和限制。
- 原完成审计与统计审计保存在 `baseline_bench/protocols/main_v2_ablation_v1.*_audit.json`，完整命令保存在相应 `baseline_bench/logs/`。
- 新整理/复现日志位于 `logs/`；历史失败、重试及最终退出证据保留在原运行的日志路径中。

原训练源码、配置和统计报告没有为了整理目录而更改。外部代码来源和许可证见 [REFERENCE_LICENSES.txt](model/architectures/REFERENCE_LICENSES.txt)，数据许可证保留在 `data/manifests/original/data_normalized_500hz/licenses/`。
