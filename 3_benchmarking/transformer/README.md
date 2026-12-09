# PTB-XL Transformer：论文指标与本次实验记录

## 先看这里

本实验已完成：作业 **3639381**，Slurm **COMPLETED / 0:0**，最终结果 `complete: true`。在现有 **mosaic** 环境、A100 GPU 上运行，2026-12-03 **16:43:10–17:00:40（America/Chicago）**，总耗时 **17 分 30 秒**，包含启动、数据加载、训练和最终评估。

本次是用户确认的 **5 秒 ECG、四类单标签课程任务**，复用参考 Transformer 架构并独立编写训练与评估流程。它与参考论文的 **10 秒、八标签多标签任务**不是同一个评估协议，不能直接比较两边的准确率或把差值解释为复现误差。

- **本次测试 Macro-F1：0.467736；Accuracy：0.642380；Macro-AUROC：0.806762。**
- 共训练 32 个 epoch，按验证集 Macro-F1 选中第 **20** 个 epoch。
- 日常查看本 README、`training_curves.png`、`confusion_matrix.png` 和训练日志即可；无需逐个阅读 JSON。
- 完整实验包为 `ptbxl_transformer_reproduction.zip`，含代码、提交脚本、模型、实际日志和最终结果；大型输入 NPZ 留在集群，包中保留数据清单与校验值。

本文中的相对路径以集群任务目录或实验包解压目录为根：

```text
/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer
```

## 课程架构要求核对与更正

已核对课程 *Project 2: Sequence Modeling with Transformers* 第5部分（现有课程提取文本第050–053段）。课程明确要求：固定长度、非重叠时间 patches；逐多导联 patch 线性投影；加入位置编码；使用2–4个 encoder blocks。

**已完成的作业3639381是参考仓库架构的四类任务基线，不是完全符合第5部分的课程主模型。** 当前 tokenizer 的第一层 kernel=32、stride=16 有重叠，第二层 kernel=7 又融合相邻位置，并包含 BN/GELU/SE，不能等同于要求的逐非重叠 patch 线性投影。此前将数据/任务适配与完整架构符合性混为一谈，现予更正。

后续课程主模型应先显式切分不重叠 patches，再对每个 patch 独立使用共享线性投影，加入位置编码后接2层 encoder。patch 长度需记录，若不能整除2500还需记录补齐或截断策略。此处是设计要求记录，尚未创建或运行该新模型。原始参考代码、日志、权重和测得指标保留不变。

证据来源：既有课程提取文本 `/Users/s441944/Documents/Codex/2026-12-03/submission-feedback-overall-feedback-overall-feedback/work/project_instructions.txt`，第5部分；课程第6部分还要求在其他设置相同的条件下去掉位置编码进行消融。

## 1. 参考论文用了哪些指标，报告了多少

核对来源：Nicholas Kanos，*A Comparative Study of Deep Learning Architectures for Multi-Label Electrocardiogram Classification*，Youngstown State University，2025 年硕士论文。以下是**作者报告值**，定位为印刷页 **26，Table 1**，及印刷页 **27，§5.5 / Table 2**，对应 PDF 文件第 32–33 页。[官方全文](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=ysu176478230319366&disposition=inline)。同名工作的会议版本见 [FLAIRS 2026 DOI](https://doi.org/10.32473/flairs.39.1.141824)；本记录的数值定位以官方学位论文为准。

| 指标 | 论文中的 Transformer |
|---|---:|
| Accuracy | 0.971（97.1%） |
| Micro-F1 | 0.91 |
| Macro-F1 | 0.89 |
| Precision | 0.91 |
| Recall | 0.95 |
| Macro ROC-AUC | 0.984 |

原文逐标签 F1：NORM **0.95**、AFIB **0.93**、PVC **0.94**、LVH **0.84**、IMI **0.84**、ASMI **0.88**、LAFB **0.90**、IRBBB **0.83**。原文还展示 ROC 曲线与混淆矩阵，未在上述结果表中报告 Balanced Accuracy。

原文未清楚定义表中 Accuracy 的聚合公式，以及 Precision/Recall 的平均方式；不能将它们自行解释为本次单标签 top-1 accuracy 或 macro precision/recall。论文也未明确列出划分比例、官方 fold 编号和决策阈值，不补填猜测值。

### 论文超参数与本次实际设置

论文设置来自 §3.4（印刷页 14–15）；本次设置来自完成作业保存的 `config.json`、训练代码与日志。

| 项目 | 原论文 | 本次课程任务 |
|---|---|---|
| 输入 | 12 导联，500 Hz，10 秒 | 12 导联，500 Hz，前 5 秒 |
| 标签 | 八标签多标签 | Normal / CD / STTC / HYP 四类单标签 |
| 数据划分 | 描述为分层划分；具体 fold 未明确 | 官方 folds 1–8 / 9 / 10，患者互斥 |
| 优化器 | AdamW | AdamW |
| 学习率 | 1e-4 | 3e-4 |
| Batch size | 64 | 64 |
| Epochs | 50 | 上限 100；实际 32 |
| 损失 | BCEWithLogitsLoss | 无类别权重的 CrossEntropyLoss |
| Label smoothing | 0.05 | 0 |
| Early stopping | 禁用 | patience=12，min_delta=0.0001 |
| 最佳模型选择 | 最低 validation loss | 最高 validation Macro-F1；第 20 epoch |
| 混合精度 | 启用，具体类型未明确 | CUDA BF16 |
| Weight decay | 上述论文训练段未明确 | 0.01 |
| Scheduler | 上述论文训练段未明确 | 无 |
| 随机种子 | 上述论文训练段未明确 | 42 |

**来源边界：**精确的模型宽度、FFN 宽度等以固定版本源码为依据，不声称论文正文逐项报告了它们。固定仓库 commit 中没有找到可与该 D160 模型直接对应的已提交训练日志或 checkpoint。旧 `Transformer_OSC2.ipynb` 的保存输出（Macro-AUC 0.932596、Macro-F1 0.65、Micro-F1 0.72）属于 D32、2 heads、2 layers 的另一模型，不能混作本架构的论文结果。[旧 notebook](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/notebooks/individual_notebooks/Transformer_OSC2.ipynb)。

## 2. 本次模型和训练超参数

参考仓库：[NicholasKanos/PTBXL-Dataset-Thesiswork](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork)。固定 commit：`ee7a3998d145ef1dea868a408517bb30ec6638d5`。使用的是 `src/models/torch_models/transformer.py` 的 `build_model` 默认架构，原文件及署名保存在 `reference/transformer.py`；详细出处见 `reference/PROVENANCE.md`。

| 设置 | 实际值 |
|---|---|
| 输入 / 输出形状 | `[batch,12,2500]` / `[batch,4]` logits |
| 模型宽度 / attention heads / encoder layers | 160 / 5 / 4 |
| FFN 宽度 | **2560**；遵循源码的 16×160，而非通常的 4×160 |
| 卷积 patch kernel / stride | 32 / 16 |
| Token 数 | 157 个 patch + 1 个 CLS = 158 |
| 通道处理 / 位置编码 | Squeeze-excitation / 正弦位置编码 |
| Pooling / Dropout | CLS 与 patch 均值拼接 / 0.30 |
| 可训练参数 | 3,882,585 |
| 训练 | AdamW，lr=0.0003，weight_decay=0.01，batch=64，seed=42 |
| 训练上限 / 早停 | 100 epochs / patience=12，min_delta=0.0001 |
| 数据增强 / 类别重采样 / 再归一化 | 均未使用 |
| 学习率调度 | 无 |
| 加载与计算 | workers=0，CPU threads=8，CUDA BF16 |

该 Transformer 自带卷积 patch stem，未另外运行 CNN 实验。编码器各层参数互相独立，但保留参考实现中克隆层相同初值的行为。

新主程序 `run_transformer_benchmark.py` 实现课程数据读取、单标签损失、固定官方划分、训练、模型选择、恢复和最终评估。它不是直接提交原仓库未修改的训练流程，也不宣称提出了新架构。

最佳模型按 validation Macro-F1 的严格最大值保存；完全相同时保留较早 epoch。早停用单独的 patience 参照值判断是否提升超过 0.0001。选定 checkpoint 后冻结并记录哈希，再读取测试信号和标签完成最终评估。测试前只读取测试集标识与数据来源信息。

## 3. 本次性能与解释

以下均直接摘录已有 `results/seed42/metrics.json`；整理文档时没有重跑推理或重算指标。测试集推理记录为 **1 次尝试、1 次完成**。

| 数据集 | 记录数 | Accuracy | Balanced Accuracy | Macro-F1 | Macro-AUROC |
|---|---:|---:|---:|---:|---:|
| Train，最佳模型、关闭 dropout | 14204 | 0.740003 | 0.633427 | 0.625615 | 0.911614 |
| Validation | 1787 | 0.635143 | 0.465253 | 0.466790 | 0.803369 |
| Test | 1798 | 0.642380 | 0.464262 | **0.467736** | 0.806762 |

测试集 Macro-Precision **0.472040**，Macro-Recall **0.464262**，Weighted-F1 **0.637870**。本任务的 Balanced Accuracy 等于四类 Recall 的简单平均。

| 测试类别 | 样本数 | Precision | Recall | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
| Normal | 1139 | 0.788265 | 0.813872 | 0.800864 | 0.807536 |
| CD | 176 | 0.333333 | 0.340909 | 0.337079 | 0.806801 |
| STTC | 226 | 0.437500 | 0.402655 | 0.419355 | 0.846022 |
| HYP | 257 | 0.329060 | 0.299611 | 0.313646 | 0.766691 |

已有患者聚类 bootstrap 95% 区间：Accuracy **[0.619288, 0.664818]**；Balanced Accuracy **[0.434853, 0.491693]**；Macro-F1 **[0.438257, 0.493274]**。使用 1604 名测试患者、1000 次重采样、seed=10042；这些区间只表示测试患者抽样不确定性，不代表多训练种子的波动。

本次主要评价指标选 **Macro-F1**，让四类同等参与评分；同时看各类 Recall/F1、Balanced Accuracy 和混淆矩阵。AUROC 衡量概率排序，不能替代最终分类质量。模型在 Normal 上明显优于另外三类，目前可作为首个基线，三个疾病类别的识别仍较弱。它不能直接与论文 0.89 的 Macro-F1 排名，因为标签、时长、划分和训练设置均不同。

曲线中的在线训练指标包含 dropout，不能与表中关闭 dropout 的最佳模型训练集指标逐项等同。只运行了 seed 42；日志记录 CUDA Flash Attention 存在非确定性，因此固定 seed 不保证逐位相同结果。

## 4. 数据、标签与归一化

实际输入：

```text
/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/train.npz
/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/validation.npz
/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/test.npz
```

这些是导出作业 **3638952** 生成的归一化训练文件；不是 `1_data_check/ptbxl_splits_500hz` 内的旧文件。

| 集合 | 官方 fold | 记录数 | 患者数 | Normal | CD | STTC | HYP |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | 1–8 | 14204 | 12685 | 9249 | 1383 | 1630 | 1942 |
| Validation | 9 | 1787 | 1632 | 1130 | 173 | 224 | 260 |
| Test | 10 | 1798 | 1604 | 1139 | 176 | 226 | 257 |

`X` 为 float32 `[N,12,2500]`，`y` 为 int64 `[N]`；类别顺序 `Normal/CD/STTC/HYP=0/1/2/3`。标签来自已保存的 BenchMD split CSV（commit `2d1fe92290c65b685ad524b2f3c42306c704e212`），保留原标签 0/1/3/6 并映射为 0/1/2/3；共保留 17789 条、排除其他类别 4010 条，没有对多标签诊断做 argmax。

上游逐导联 mean/std 用原始训练集全部 17418 条、完整 5000 采样点拟合；之后筛选四类并截取前 2500 点。没有在筛选后数据上重新拟合，也没有在训练器中再次归一化。统计量 ID：`3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`。

真实训练的数据读取已核对清单、哈希、形状、类型、有限值、类别顺序、归一化来源、官方 fold、唯一记录及患者/记录互斥。没有在本次文档整理中另跑检查作业。

## 5. 文件在哪里，分别做什么

| 用途 | 已保存文件 | 阅读建议 |
|---|---|---|
| 实验说明 | `README.md` | 参数、性能、方法和来源集中在这里 |
| 原论文指标表 | `Paper Matrix.xlsx` | Transformer 的 6 项总体指标、8 个标签 F1，附原文页码和来源 |
| 训练代码 | `run_transformer_benchmark.py` | 唯一训练主程序 |
| 提交脚本 | `run_transformer_benchmark.slurm` | Bash 脚本，明确资源、环境、输入、输出和参数 |
| 模型定义和来源 | `reference/transformer.py`、`reference/PROVENANCE.md` | 固定参考版本与署名 |
| 实际训练日志 | `logs/job_3639381.log` | 合并 stdout/stderr，含命令、环境、哈希、进度及退出状态 |
| 最佳模型 | `results/seed42/best.pt` | 本次最终选中的第 20 epoch 模型 |
| 训练曲线 / 混淆矩阵 | `results/seed42/training_curves.png`、`confusion_matrix.png` | 两张最终图 |
| 逐类指标 | `results/seed42/classification_report.txt` | 直接阅读的分类结果 |
| 每轮历史 | `results/seed42/history.csv` | 实际 32 个 epoch 的 train/validation 指标 |
| 最终指标 | `results/seed42/metrics.json` | 完整数值与区间，供程序读取 |
| 运行参数 | `results/seed42/config.json` | 当次参数、环境、数据/代码哈希的原始记录 |
| 模型选择记录 | `results/seed42/selection.json` | 最佳 epoch、验证分数和模型哈希 |
| 恢复训练 | `results/seed42/last.pt` | 最后提交状态、优化器和随机数状态 |
| 最终预测 / 数值矩阵 | `results/seed42/test_predictions.csv`、`confusion_matrix.csv` | 可追溯的预测和混淆矩阵 |
| 最终评估恢复记录 | `results/seed42/heldout_evaluation.npz`、`test_evaluation_started.json` | 缓存和次数记录，避免恢复报告时重复推理 |
| 输入来源 | `input_manifest/training_npz_manifest.json` | 实验包中的数据清单；输入 NPZ 未打包 |

`config.json` 不是额外实验或临时报告，而是该次训练实际用了什么的记录。它的主要内容已转写为上面的表格，原件保留用于复现。`selection.json` 和评估缓存也是这一次真实训练的记录。此次整理不新增测试文件、诊断结果或平行实验目录，不改动已完成训练的代码、模型或指标。

## 6. 环境与可复现命令

| 项目 | 已记录环境 |
|---|---|
| Conda | `/work/11260/jiafeng24/miniconda3/envs/mosaic` |
| Python / PyTorch | 3.11.18 / 2.8.0+cu126 |
| CUDA runtime / cuDNN | 12.6 / 9.10.2 |
| NumPy / scikit-learn | 2.2.5 / 1.9.1 |
| GPU | NVIDIA A100-PCIE-40GB |
| 集群 / 分区 / 账户 | Lonestar6 / gpu-a100-small / MCB25081 |
| 申请资源 | 1 node、1 task、8 CPUs per task、2 小时时限 |
| 前置安装作业 | 3639287，COMPLETED / 0:0，9 分 18 秒 |
| 真实训练作业 | 3639381，COMPLETED / 0:0，17 分 30 秒 |

以下为**已完成运行的历史命令**，仅用于复现记录，不应自动重复提交或覆盖现有结果。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer
sbatch --dependency=afterok:3639287 run_transformer_benchmark.slurm
```

提交脚本调用的训练命令为：

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python -u \
  /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/run_transformer_benchmark.py \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --reference /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/reference/transformer.py \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/results/seed42 \
  --device cuda --precision bf16 --batch-size 64 --epochs 100 --lr 0.0003 \
  --weight-decay 0.01 --patience 12 --min-delta 0.0001 --seed 42 \
  --workers 0 --threads 8 --bootstrap 1000
```

实际 launcher 直接训练，不包含额外 JAX/GPU 检查、self-test、smoke-test 或合成 benchmark；不使用 CPU fallback。训练中的数据读取、validation 模型选择和最终 held-out 评估属于本实验。

未来只有在明确要求新实验时才选择新的输出目录；中断恢复须先确认旧作业已结束，再以相同数据/代码/参数 fingerprint 使用 `--resume`。已完成结果不应重跑。恢复报告使用已有预测缓存；异常与重试记录保留。

## 7. 校验值与完成证据

| 对象 | SHA256 |
|---|---|
| 主程序 | `ff822b0c4ad812e62d615c42bd32c00c506697b73c7fec50ced6c2bfe46980bb` |
| 提交脚本 | `f897778681ae1b0679c3e4fcf78fa45b8ea68248584b132e62257e7fc1cdbccf` |
| 参考模型源码 | `c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9` |
| 最佳模型 | `80e40325685ca0fe50e8f7880fd9860f5a2111490bc5e08b6e7791dd169bd146` |
| train.npz | `8e0a57af1f33c1ecba6f27128c24db8072d83104d037369c1f53c24f8184563a` |
| validation.npz | `65879164b1a3ce88ca3afb208b2739e7146aed2730063132d9598792f8c8e54a` |
| test.npz | `0323505abc81281b2eadff6242ce23ea3380c8d046ee00940895d14e5cbd9cf3` |
| 数据清单 | `63a4089b714c371cb4a2899f60b59b3b7d80db044a451b618606639ce8d380e9` |

Run fingerprint：`16148d5d2e0f04b5ecf29c9f6d175bcdcaff196c18baa476ce82dc3068cce706`。最终指标时间：`2026-12-03T23:00:25.984555+00:00`。单一训练日志以 `EXIT_CODE=0 JOB_ID=3639381` 结束，与 Slurm 完成状态及 `metrics.json complete:true` 一致。监控已暂停，不再自动提交。

### 历史安装与失败记录

保留原日志与必要恢复材料，不将它们当作本次模型结果：

- 3639023：早期独立 scratch 环境安装，8 分 53 秒后取消；未修改 mosaic。3639051 和 3639180 均在运行前取消。
- 3639264：依赖允许列表缺少 cuFile/cuSPARSELt/NVTX，47 秒后在实际安装前停止；修正后使用 3639287 完成 mosaic 原地更新，保留 JAX 0.10.2。
- 3639265：含额外诊断的旧 launcher，在执行前取消，不得恢复。
- 3639381：唯一完成的本次真实训练与 held-out 评估。

既有 `logs/` 保留失败/重试日志、`superseded_gpu_plan_20261203.tar.gz`、`submitted_launcher_3639265.slurm`、环境安装脚本 `submitted_launcher_3639287.slurm` 及 `mosaic_gpu_setup_3639287/` 恢复材料。仅确需环境回滚时使用原安装/恢复脚本，不自动重装。此次文档核对与同步记录于本地已有 `outputs/benchmark_execution.log`。
