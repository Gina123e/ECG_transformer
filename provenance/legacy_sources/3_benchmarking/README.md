# ECG 四类模型比较：TASF、V7、V0、ResNet 与 BiLSTM

## 2026-12-06：benchmark 整理目标（待确认）

[目标目录与迁移/补实验计划](reorganization_plan.md) 将 ECG 工作划分为 `model/`、`hypersearch_bench/`、`baseline_bench/`，列明运行与日志对应规则、历史结果可复用范围、公平性差异、指标/CI 协议及复现验收。当前仅完成盘点和计划，尚未迁移文件、修改训练代码或提交新实验；路径变更与新训练待用户确认。[本次计划审计记录](logs/reorganization_plan_2026-12-06.log)。

## 2026-12-06：最终主模型与Baseline、BiLSTM、ResNet的描述性比较

Baseline在本项目指V0 CNN＋Transformer（原PE模型）；LSTM指已有BiLSTM，Resonate按ResNet理解。只复用已完成测试指标，没有重新训练或推理。

| 测试集 | 主模型D256/W2（三seed均值 ± 样本SD） | Baseline V0（seed42） | BiLSTM（seed42） | ResNet（seed42） |
|---|---:|---:|---:|---:|
| PTB-XL fold 10 | 0.463372 ± 0.014143 | 0.467736 | 0.417938 | 0.438848 |
| Chapman-Shaoxing | 0.441939 ± 0.005027 | 0.425202 | 0.418811 | 0.413493 |
| Georgia | 0.470224 ± 0.016129 | 0.451907 | 0.407022 | 0.408694 |

主模型的三seed均值在三个测试集上均高于现有BiLSTM和ResNet，且三个seed各自也都高于这两者的已有seed42结果。相对V0：PTB-XL均值低0.4364个百分点，Chapman高1.6737个百分点，Georgia高1.8317个百分点。因此现有结果支持外部两个队列数值更高，不能称三队列均优于V0。

比较限制：主模型有三个seed，其他三模型目前只有seed42，训练/调参预算、损失权重及结构也不同；这是同测试口径下的描述性比较，未进行本次配对显著性检验，不能据此归因于W2注意力或宣称显著优越。统一四类等权Macro-F1、PTB-XL fold10、Chapman8,795条、Georgia排除58条全零指示后8,486条；主模型未按测试结果重新选seed。

来源：[主模型汇总](../models/results/patch25_v10_w2_selected_test/macro_f1_summary.csv)、[BiLSTM/ResNet原报告](performance_table.csv)、[V0原比较](current_v7_v0_macro_f1.csv)。本次只读取上述CSV筛选primary Macro-F1，对照既有README身份和分母；不改写冻结原结果。

---
## 2026-12-06 21:16：冻结最佳D256/W2参数的三测试集结果

| 测试集 | 主分析记录数 | seed42 | seed43 | seed44 | 均值 ± 样本SD |
|---|---:|---:|---:|---:|---:|
| PTB-XL fold 10 | 1,798 | 0.475415 | 0.447798 | 0.466902 | **0.463372 ± 0.014143** |
| Chapman-Shaoxing | 8,795 | 0.445543 | 0.436196 | 0.444078 | **0.441939 ± 0.005027** |
| Georgia | 8,486 | 0.469334 | 0.454558 | 0.486780 | **0.470224 ± 0.016129** |

三seed全保留，±为样本SD，不是CI；不是三模型ensemble。配置在fold9冻结后才执行本次9项测试，不按测试分数选seed。Georgia按既有规则排除58条全零标签指示记录。作业3646472.8 COMPLETED/0:0，耗时4分39秒。

[完整报告](../models/results/patch25_v10_w2_selected_test/final_report.md) · [结果CSV](../models/results/patch25_v10_w2_selected_test/macro_f1_summary.csv) · [方法、运行与审计](../models/README.md)。本次数据与源码沿用既有协议；旧模型比较与验证集超参总表保留在下方各自历史段落，本次没有重新推理LSTM或ResNet。

---

## 2026-12-06：D256/W2 全部正式超参数搜索汇总

已合并模型/优化器三轮搜索与随后类别权重搜索：**36个唯一完整配置、42次独立训练、1,195个epoch**；原始45条记录中的3条baseline引用已去重。全部36组都有seed42，只有3组完成42/43/44；最终只比较三seed的 **fold9 validation Macro-F1均值**，单seed筛选榜单独列出。

最终选择：**lr=3e-4、weight_decay=0.01、dropout=0.3、FFN=2048；Normal/CD/STTC/HYP权重=[1,5,2,9249/1942]**。D256、W2、2层encoder、4heads、CLS+Max、batch64与其余协议固定。最终均值±样本SD为 **0.4829284605 ± 0.0248628692**；原比例基准为0.4799955645 ± 0.0099116568；另一FFN512候选为0.4790474611 ± 0.0112008027。新权重均值高0.2933个百分点，但seed43/44低于原基准、波动更大，不宣称稳定或显著提升。

输出：[Excel总表](d256_w2_hyperparameter_benchmark.xlsx)（Summary / Configurations / Runs）、[完整报告](d256_w2_hyperparameter_benchmark.md)、[36配置CSV](d256_w2_hyperparameter_benchmark_configs.csv)、[42训练CSV](d256_w2_hyperparameter_benchmark_trials.csv)、[审计JSON](d256_w2_hyperparameter_benchmark.json)。输入仅为两个已完成搜索的验证元数据；未重新训练、推理或评价测试集。此前的模型/测试集比较保留在下方历史段落，未参与本次排名。

这是顺序搜索，权重只在前一轮最佳模型超参下变化，不是所有参数的完整联合网格。训练folds1–8（14,204条），验证fold9（1,787条）；选中参数保留三个seed的checkpoint，不选择单个最好seed。源数据/协议/配置身份、源选择与榜单一致性、重复引用和选中三个本地checkpoint SHA256核验通过；独立审查见 `logs/d256_w2_hyperparameter_benchmark_independent_review.log`。原始搜索产物未修改。

本地只读统计资源：1 CPU线程，无GPU、无新Slurm作业；Python3.12.14，Excel由随应用提供的artifact-tool生成。主程序为 `summarize_hyperparameter_search.py`，可复现Bash入口为 `summarize_hyperparameter_search.sh`，Excel构建器为 `build_hyperparameter_workbook.mjs`。执行命令：

```bash
bash 3_benchmarking/summarize_hyperparameter_search.sh --project-dir "$PWD" --workbook
```

无artifact-tool环境可省略`--workbook`生成JSON/CSV/报告。运行时间、源码SHA256、环境、错误及退出码保存在 `logs/d256_w2_hyperparameter_benchmark_*.log`，完整输入SHA256见审计JSON。

---

## 2026-12-05 23:17 America/Chicago：当前模型、V7、V0 比较完成

本次用户指定比较三个已有模型：当前模型指已经完成的 **TASF + CLS**，仍使用 5/10/20-token 固定局部窗口，不是讨论中的更大窗口或滑动注意力方案。V7 指原始 `patch25_v7_seed42`，不包含 Gaussian 增强。V0 指原始 CNN-transformer（overlapped patch + pos），原训练位于 `transformer/results/seed42`，其外部评估复用目录为 `../models/results/cnn_transformer_nope_seed42/pe_control`；它不是无 PE 模型，也不是 `patch25_seed42`（V1）。

只读取三模型保存的预测，未重新训练或推理。统计步骤 **3642365.24 / ecg_v0_v7_compare** 在现有 v330-007 节点使用 8 CPU，于 **23:16:55–23:17:03 America/Chicago** 运行 8 秒，最终 **COMPLETED / 0:0**。新模式复用原比较程序的 Macro-F1、共享 bootstrap 和作图逻辑；旧 mean/CLS 比较及其输出保留。

### 三测试集 Macro-F1

每格为点估计 [95% CI]；固定四类 Normal/CD/STTC/HYP，取 softmax argmax 后平均四类 F1，zero-division=0。

| 测试集 | 记录数 | 当前 TASF + CLS | V7 | V0 |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL fold 10 | 1,798 | 0.4326 [0.4036, 0.4600] | 0.4492 [0.4187, 0.4760] | 0.4677 [0.4383, 0.4933] |
| Chapman-Shaoxing | 8,795 | 0.4118 [0.3990, 0.4234] | 0.4434 [0.4315, 0.4554] | 0.4252 [0.4132, 0.4369] |
| Georgia 主分析 | 8,486 | 0.4023 [0.3904, 0.4137] | 0.4558 [0.4445, 0.4674] | 0.4519 [0.4404, 0.4631] |

当前模型三个测试集点估计均最低；V0 的内部 PTB-XL 最高，V7 的两个外部队列最高。V7 对 V0 的参数量约减少 66%，但不能据三个测试集就概括为普遍更强的泛化能力。

### 三组两两配对比较

差值方向固定为左列模型减对照。各队列 1,000 次共享分组 bootstrap；以下均为未经多重比较校正的描述性 95% 区间。

| 测试集 | 比较 | Macro-F1 差值 | 配对 95% CI |
| --- | --- | ---: | --- |
| PTB-XL fold 10 | 当前 TASF + CLS − V7 | -0.0166 | [-0.0475, +0.0164] |
| PTB-XL fold 10 | 当前 TASF + CLS − V0 | -0.0351 | [-0.0681, -0.0025] |
| PTB-XL fold 10 | V7 − V0 | -0.0186 | [-0.0482, +0.0119] |
| Chapman-Shaoxing | 当前 TASF + CLS − V7 | -0.0316 | [-0.0445, -0.0187] |
| Chapman-Shaoxing | 当前 TASF + CLS − V0 | -0.0134 | [-0.0262, -0.0011] |
| Chapman-Shaoxing | V7 − V0 | +0.0182 | [+0.0068, +0.0307] |
| Georgia 主分析 | 当前 TASF + CLS − V7 | -0.0535 | [-0.0674, -0.0411] |
| Georgia 主分析 | 当前 TASF + CLS − V0 | -0.0496 | [-0.0624, -0.0372] |
| Georgia 主分析 | V7 − V0 | +0.0039 | [-0.0077, +0.0159] |

当前模型相对 V0 的三项区间均完全低于 0；相对 V7 的 Chapman 和 Georgia 两项区间完全低于 0，PTB-XL 包含 0。V7−V0 仅 Chapman 区间完全高于 0，PTB-XL 与 Georgia 包含 0。区间包含 0 不等于模型等效。这些区间反映固定 checkpoint 的测试样本抽样，不包括重新训练或多个 seed 的波动。

### 结构及训练协议

| 项目 | 当前 TASF + CLS | V7 | V0 |
| --- | --- | --- | --- |
| 输入 | 12×2500，500 Hz、5秒 | 相同 | 相同 |
| 第一卷积 | 12→128，kernel5/stride5/padding0 | 12→64，kernel51/stride25/padding25 | 12→80，kernel32/stride16/padding16 |
| 第二卷积 | 无 | 64→128，kernel7/stride1/padding3 | 80→160，kernel7/stride1/padding3 |
| 卷积后处理 | 无 BN/GELU/SE | 每层 BN+GELU，再 SE | 每层 BN+GELU，再 SE |
| 卷积局部感受野 | 5点，10 ms | 201点，402 ms | 128点，256 ms |
| patch 数及宽度 | 500×128 | 100×128 | 157×160 |
| Encoder | 三个并行分支，每支1层局部注意力 | 两层串行全局注意力 | 四层串行全局注意力 |
| Encoder D/heads/FFN | 128/4/256 | 128/4/2048 | 160/5/2560 |
| 局部窗口 | 5/10/20 tokens，50/100/200 ms | 全局101 tokens（含CLS） | 全局158 tokens（含CLS） |
| 位置编码 | 固定正弦 | 正弦+可学习整体缩放 | 正弦+可学习整体缩放 |
| 融合与汇总 | 每token三个尺度权重，再独立CLS query注意力读出 | Encoder内CLS与patch时间Max拼接 | Encoder内CLS与patch时间Mean拼接 |
| 分类头 | Dropout→Linear128,4 | LN256→Linear256,128→GELU→Dropout→Linear128,4 | LN320→Linear320,160→GELU→Dropout→Linear160,4 |
| Dropout | 0.1 | 0.3 | 0.3 |
| 参数量 | 485,383 | 1,321,237 | 3,882,585 |
| 数值精度 / 梯度裁剪 | FP32 / norm1.0 | BF16 / 无 | BF16 / 无 |
| 完成epochs / best epoch | 27 / 15 | 23 / 11 | 32 / 20 |
| 最佳fold9 Macro-F1 | 0.43508379265131397 | 0.4637998293149541 | 0.4667898541691401 |

V0 卷积局部范围为 `32+(7−1)×16=128` 点；V7 为 `51+(7−1)×25=201` 点。这是内部位置的局部卷积支持范围，不包括 SE、训练模式 BN 或后续全局注意力的依赖。当前模型的最大局部窗口为 200 ms，三个对齐的并行分支及逐 token 融合不扩大这一局部范围，但最后的 CLS 读出确实汇总所有500个token。V0/V7 则在读出之前已通过全局注意力更新每个 patch 的表征。

三者均使用同一已归一化数据、PTB-XL folds1–8训练/9验证选模/10内部测试，seed42、batch64、AdamW、lr3e-4、weight_decay0.01、无调度器、无增强、无权重交叉熵、max100、patience12、min_delta1e-4。模型规模、卷积、SE、注意力范围与深度、FFN、分类头、pooling、dropout、精度及梯度裁剪同时不同，所以这不是感受野或 pooling 的单因素消融。V0 使用 Mean Pooling 而仍有最高内部测试分数，不能认定 Max 或可学习 Pooling 一定更好。当前比较是已查看过测试结果之后的探索性比较；没有据此重选 checkpoint 或调参。

### 数据核验、来源和输出

- 三者按唯一 record_id 严格对齐，标签与分组逐条相同。内部1,798条/1,604患者，Chapman8,795条/8,795患者；Georgia保留8,486条，统一排除原8,544缓存中的58条全零指示记录。未取静默交集或重新生成标签。
- 归一化 stats_id、内部原有manifest及三个split哈希、外部manifest/records哈希一致。只核验元数据和保存预测，没有扫描或重新哈希波形。
- PTB-XL按患者簇、Chapman按一记录一患者、Georgia按记录重抽样。Georgia缺少患者链接，不能称其为患者级CI。种子分别10042/10043/10044；三模型使用相同抽样。
- 当前模型检查点/源码/冻结选择均校验。V7检查实际best.pt与训练/模型源码。V0检查原best.pt、原训练config/selection/history及内部预测来源；确认旧预测迁移至pe_control后概率、标签、ID、患者映射未改变。
- [CSV](current_v7_v0_macro_f1.csv)、[审计JSON](current_v7_v0_macro_f1.json)、[PNG](current_v7_v0_macro_f1.png)、[PDF](current_v7_v0_macro_f1.pdf)。报告共18行：9模型点估计、9配对差值；complete=true，来源及输出哈希校验通过，图件已目视检查。
- 总记录：`logs/current_v7_v0_comparison_2026-12-05.log`；提交日志：`logs/current_v7_v0_submission_2026-12-05.log`；计算日志：`logs/token_scale_comparison_3642365_24_20261206T051655Z_*.log`。
- 原CLS比较程序快照 `logs/token_scale_cls_macro_f1_source_snapshot.py/.sh` 与原报告来源哈希一致，保留原报告复现证据。

### 已执行的可复现命令

计算入口继续使用同一个 `compare_token_scale.sh`，指定8 CPU、20分钟上限、既有A100 Small分配，仅读取预测。复现时替换有效job/node，并使用新的输出前缀，程序拒绝覆盖已有报告。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
srun --partition=gpu-a100-small --account=MCB25081 --jobid=3642365 --nodelist=v330-007 \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=00:20:00 \
  --job-name=ecg_v0_v7_compare bash compare_token_scale.sh \
  --project-dir /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
  --transformer-evaluation /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_cls_seed42/evaluations/20261206T003327122084Z_649875 \
  --variant current-v7-v0 \
  --v7-results /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v7_seed42 \
  --v0-results /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/cnn_transformer_nope_seed42/pe_control \
  --bootstrap 1000 --seed 42
```

环境：Python 3.11.18、NumPy 2.2.5、Matplotlib 3.11.2。统计源码 SHA256 `1868a783d8501d2e02bdf57f3f120e4f0357559fc739b19bb5bee889c37dfb15`；Bash入口 `42fc432f681b79d9b7732678e333ab6836cea5d00e80665b5a44d9e0fe82e2e1`。模型输入与输出文件的完整校验和见审计JSON。

---

## 2026-12-05 18:34 America/Chicago：CLS 加权汇总实验已完成

在保留原有 patch 正弦位置编码、三个局部单 encoder 分支及 token 尺度门控的基础上，将时间 Mean Pooling 改为单个全局 CLS query 的多头 cross-attention 汇总。其参数从 418,951 增至 485,383。本次不是从“无位置编码”改为“有位置编码”，也不是 V7 的 CLS + Max Pooling。

CLS 模型训练步骤 **3642365.21** 于 **18:28:58–18:32:39** 完成，共 27 轮，第 15 轮最佳，fold 9 验证 Macro-F1 **0.43508379265131397**。测试步骤 **3642365.22** 于 **18:33:09–18:34:04** 完成；统计步骤 **3642365.23** 于 **18:34:36–18:34:40** 完成。全部在 v330-007，均为 **COMPLETED / 0:0**；GPU 功能验收步骤 3642365.20 也已通过。

### 四模型统一主分析

每格为 Macro-F1 点估计 [95% CI]。三测试集分别含 1,798、8,795、8,486 条记录。

| 测试集 | 新版 CLS | 原版 mean | BiLSTM | ResNet |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL fold 10 | 0.4326 [0.4036, 0.4600] | 0.4020 [0.3749, 0.4288] | 0.4179 [0.3903, 0.4446] | 0.4388 [0.4107, 0.4662] |
| Chapman-Shaoxing | 0.4118 [0.3990, 0.4234] | 0.4066 [0.3944, 0.4182] | 0.4188 [0.4075, 0.4315] | 0.4135 [0.4009, 0.4251] |
| Georgia 主分析 | 0.4023 [0.3904, 0.4137] | 0.3833 [0.3719, 0.3946] | 0.4070 [0.3953, 0.4188] | 0.4087 [0.3976, 0.4201] |

新版 CLS 在三个测试集上的点估计均高于原版 mean；PTB-XL 和 Georgia 的配对差值区间完全高于 0，Chapman 区间包含 0。相对于 BiLSTM、ResNet 的六项配对差值区间均包含 0，因此本次没有建立对两基准的明确优势。不能从“区间包含 0”推断模型等效。

| 测试集 | 对照（差值 = CLS − 对照） | 差值 | 配对 95% CI |
| --- | --- | ---: | --- |
| PTB-XL fold 10 | TASF 原版 mean | +0.0306 | [+0.0013, +0.0632] |
| PTB-XL fold 10 | BiLSTM | +0.0147 | [-0.0216, +0.0473] |
| PTB-XL fold 10 | ResNet | -0.0062 | [-0.0372, +0.0270] |
| Chapman-Shaoxing | TASF 原版 mean | +0.0052 | [-0.0073, +0.0175] |
| Chapman-Shaoxing | BiLSTM | -0.0070 | [-0.0204, +0.0054] |
| Chapman-Shaoxing | ResNet | -0.0017 | [-0.0159, +0.0116] |
| Georgia 主分析 | TASF 原版 mean | +0.0189 | [+0.0051, +0.0318] |
| Georgia 主分析 | BiLSTM | -0.0047 | [-0.0192, +0.0096] |
| Georgia 主分析 | ResNet | -0.0064 | [-0.0204, +0.0073] |

### 比较口径及局限

四模型的 record_id、标签和患者/记录分组逐条一致；Georgia 同样过滤 58 条全零指示记录。每队列 1,000 次共享抽样，种子 10042/10043/10044，PTB-XL 1,604 个患者簇、Chapman 8,795 位患者、Georgia 8,486 条记录。Georgia 缺少患者链接，区间不是患者级区间。

原版与 CLS 的 optimization、training_details、data 配置逐项相同，从 seed 42 重新初始化，仅以 fold 9 选模。两者的 readout、参数量和训练停止轮数不同；BiLSTM、ResNet 的学习率调度等训练协议另有不同。区间是未经多重比较校正的描述性单模型测试抽样区间，不包括多 seed 训练波动。原版测试结果已在 CLS 方案提出前查看，因此这属于后续探索性结构实验，不将复用测试集声称为新近未见的验证。

用户随后提到的 V7 已存在于 `../models/patch25_transformer_v7.py`：两层 CNN/BN/GELU/SE → 100 patches + CLS + 位置编码 → 两层全局 Transformer → 拼接 CLS 与逐通道时间 Max Pooling。其已有 README 主分析 Macro-F1 为 0.449178951003652 / 0.4434088504753373 / 0.4558039812109752。这里只读引用该已有结果；V7 不在本次四模型配对统计表内，也未重新推理。V7 有 1,321,237 参数，卷积和全局上下文结构均不同，不能把其优势仅归因于 Max Pooling。

### 输出、验证与复现

- [四模型 CSV](token_scale_cls_macro_f1.csv)、[完整审计 JSON](token_scale_cls_macro_f1.json)、[PNG](token_scale_cls_macro_f1.png)、[PDF](token_scale_cls_macro_f1.pdf)。
- 新版原始预测与指标：`../2_transformer_implementation/results/token_scale_cls_seed42/evaluations/20261206T003327122084Z_649875/`。
- 已确认 21 行（12 模型 + 9 配对差值）、complete=true、输出校验和匹配；原版 mean/BiLSTM/ResNet 的九个点估计及 CI 与先前报告在 1e-12 内一致。全部目标分数由保存预测重新计算并匹配原始 metrics；图已目视确认。
- 比较日志 `logs/token_scale_comparison_3642365_23_*.log`；总任务记录 `../2_transformer_implementation/logs/cls_experiment_2026-12-05.log`；独立审核 `../2_transformer_implementation/logs/cls_design_review_2026-12-05.txt`。
- 原比较源码快照为 `logs/token_scale_macro_f1_source_snapshot.py/.sh`；原报告 CSV/JSON/PNG/PDF 均保留。

```bash
# 已执行的比较命令；仅读取保存预测。重新执行需使用有效分配及新的输出前缀。
cd /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
srun --partition=gpu-a100-small --account=MCB25081 --jobid=3642365 --nodelist=v330-007 \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=00:20:00 \
  --job-name=ecg_cls_compare bash compare_token_scale.sh \
  --project-dir /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
  --transformer-evaluation /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_cls_seed42/evaluations/20261206T003327122084Z_649875 \
  --variant cls \
  --reference-transformer-evaluation /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_seed42/evaluations/20261206T002057483868Z_649570 \
  --output-prefix token_scale_cls_macro_f1 --bootstrap 1000 --seed 42
```

统计源码 SHA256：`44e31597bb15c5dd63a75df85f868386bb36d0827040fcd6df10852aa2015d35`；入口：`73d8fdc75d0f0ef5ea2a127324c2ae196ee6f8bc2b9951d665b8c0c3acd510da`。环境为 Python 3.11.18、NumPy 2.2.5、Matplotlib 3.11.2，8 CPU；所有输入与图件/表格校验和见 JSON。

---
## 2026-12-05 18:24 America/Chicago：三模型、三测试集 Macro-F1 比较完成

用户授权使用已冻结的 Transformer 最佳检查点，与已有 BiLSTM、ResNet 在全部三个测试数据集上比较。Transformer 测试步骤 **3642365.18** 于 **18:20:39–18:22:21 America/Chicago** 完成（00:01:42）；统一统计步骤 **3642365.19** 于 **18:23:55–18:24:00** 完成（00:00:05）。两步均在已有 A100 Small 分配 3642365 的 v330-007 节点执行，状态 **COMPLETED / 0:0**。未重新训练基准模型，也未根据测试结果改变模型选择。

以下为 Macro-F1 点估计 [95% CI]，保留四位小数。三模型固定类别顺序为 Normal/CD/STTC/HYP，使用相同的 500 Hz、12×2500、前 5 秒已归一化信号。

| 测试集 | 记录数 | TASF-Transformer | BiLSTM | ResNet |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL fold 10 | 1,798 | 0.4020 [0.3749, 0.4288] | 0.4179 [0.3903, 0.4446] | 0.4388 [0.4107, 0.4662] |
| Chapman-Shaoxing | 8,795 | 0.4066 [0.3944, 0.4182] | 0.4188 [0.4075, 0.4315] | 0.4135 [0.4009, 0.4251] |
| Georgia 主分析 | 8,486 | 0.3833 [0.3719, 0.3946] | 0.4070 [0.3953, 0.4188] | 0.4087 [0.3976, 0.4201] |

**当前结果：Transformer 在三个测试集上的点估计均低于两个基准。** 下表差值方向为 Transformer 减去对应基准；这是对已冻结模型的比较，不表示差异仅由模型结构引起。

| 测试集 | 对比基准 | Macro-F1 差值 | 配对 95% CI |
| --- | --- | ---: | --- |
| PTB-XL fold 10 | BiLSTM | -0.0159 | [-0.0503, +0.0176] |
| PTB-XL fold 10 | ResNet | -0.0368 | [-0.0708, -0.0026] |
| Chapman-Shaoxing | BiLSTM | -0.0122 | [-0.0263, +0.0016] |
| Chapman-Shaoxing | ResNet | -0.0069 | [-0.0209, +0.0058] |
| Georgia 主分析 | BiLSTM | -0.0237 | [-0.0381, -0.0092] |
| Georgia 主分析 | ResNet | -0.0254 | [-0.0393, -0.0128] |

PTB-XL 对 ResNet、Georgia 对两基准的差值区间完全低于 0；其余三项差值区间包含 0。这里是未经多重比较校正的描述性 95% 区间，不能将包含 0 解读为模型等效。所有结果均为 seed 42 单次训练，区间反映测试样本重抽样，不包含重新训练的不确定性。基准采用固定 50 轮、batch 128、OneCycle 学习率；Transformer 使用 batch 64、固定学习率和早停。因此不能把分数差异单独归因于注意力或融合模块。

### 数据一致性与统计复核

严格以唯一 record_id 对齐，三个模型的标签与分组逐条相同；未使用静默交集或丢弃不匹配记录。PTB-XL 为 1,798 条 / 1,604 位患者；Chapman 为 8,795 条 / 8,795 位患者；Georgia 为 8,486 条。Georgia 基准缓存原有 8,544 条，本次统一使用既有 primary 掩码排除 58 条全零指示记录，与 Transformer 冻结名单完全一致；这 58 条另属既有标签敏感性分析，不混入主分析。

每个数据集用相同的 1,000 次分组重抽样同时计算三模型及配对差值，随机种子依次为 10042/10043/10044。PTB-XL 按患者簇、Chapman 按一条记录一位患者抽样；Georgia 缺少患者连接表，仅按记录抽样。Macro-F1 固定平均四类的 F1，零分母按 0；预测为冻结 softmax 的 argmax。

冻结配置、归一化 stats_id、检查点、源码快照和预测来源校验均通过。由保存预测重新计算的九个点估计与各模型原始 metrics 一致；六个基准点估计及其 CI 与已有 performance_table.csv 在 1e-12 容差内完全一致。输出包含 9 条模型行和 6 条配对差值行，JSON complete=true，下载后的 CSV/PNG/PDF 校验和匹配。PNG 已目视检查，无文字裁切或遮挡。

### 结果与可复现入口

- [完整比较 CSV](token_scale_macro_f1.csv)、[审计 JSON](token_scale_macro_f1.json)、[比较图 PNG](token_scale_macro_f1.png)、[矢量 PDF](token_scale_macro_f1.pdf)。
- Transformer 原始测试结果：`../2_transformer_implementation/results/token_scale_seed42/evaluations/20261206T002057483868Z_649570/`。
- 一个统计主程序 `compare_token_scale.py` 复用已有 `finalize_benchmark.py` 的基准校验器；Bash 入口 `compare_token_scale.sh` 保存环境、命令、源码校验和、作业号、进度和退出状态。
- 持久记录：`logs/token_scale_comparison_2026-12-05.log`、`logs/comparability_review_2026-12-05.txt`、`logs/token_scale_comparison_3642365_19_*.log`；模型测试日志为 `../2_transformer_implementation/logs/token_scale_test_3642365.log`。
- 原有两模型 performance_table.csv、baseline_comparison.json 及图表保持各自历史口径；新增比较使用 token_scale_macro_f1 文件前缀。

```bash
# 以下是已执行的统计命令，只读取保存预测，不执行模型前向。
cd /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
srun --partition=gpu-a100-small --account=MCB25081 --jobid=3642365 --nodelist=v330-007 \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=00:20:00 \
  --job-name=ecg_macro_compare bash compare_token_scale.sh \
  --project-dir /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
  --transformer-evaluation /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_seed42/evaluations/20261206T002057483868Z_649570 \
  --bootstrap 1000 --seed 42
```

运行环境 `/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python`：Python 3.11.18、NumPy 2.2.5、Matplotlib 3.11.2，统计步骤使用 8 CPU。入口拒绝覆盖已存在的比较输出；若需重算，应指定当前有效分配，并用 `--output-dir` 指向另一处已有的空结果目录。

统计源码 SHA256：`9521d3a64c77329cca9370b249bc2e6d6f1150db8b8ce9eea3bba5c849bd1c06`；Bash 入口：`182076415ec560729331c3098bbc807f4a919f80d1ddeb62639d91187dc4842c`。所有输入和输出校验和见审计 JSON。

---
# PTB-XL 四类 ResNet / BiLSTM：内部及外部评估

## 2026-12-04 09:13 UTC：两基线三测试集与正式全指标报告已完成

ResNet与BiLSTM均已完成50轮训练，并完成PTB-XL test、Chapman-Shaoxing和Georgia的正式评估。训练/评估步骤`3642365.1`于2026-12-04 09:04:02 UTC以`COMPLETED 0:0`结束，两模型`metrics.json`及`baseline_comparison.json`均为`complete:true`。正式统计步骤`3642365.3`于09:13:23—09:13:35 UTC运行12秒，以`COMPLETED 0:0`结束；同一正式日志包含`COMPLETE_FINAL_REPORT`和`FINALIZE_END_UTC ... EXIT_CODE=0`。

正式统计入口只读取已保存的预测概率，生成全指标95%CI、配对Macro-F1差值及最终图表，没有重新训练或执行模型前向。全量268行正式结果保存于[performance_table.csv](performance_table.csv)，所有行`report_status=complete`；其报告指纹为`7a8928f3a61270874a4105738f62b7f598b4a29279a7de22e02ee98043352cba`。本节将该已提交CSV直接转录成可读表，未重新计算任何指标。表内数值为点估计[95%CI]，显示四位小数；CSV保存完整精度。Accuracy与Micro-F1在本单标签四类任务中相同，表中合并显示，CSV各自保留。

### 训练与选模证据

| 模型 | 完成轮数 | 验证集选中epoch | 最佳validation Macro-F1 | 参数数 | 模型阶段完成UTC |
|---|---:|---:|---:|---:|---|
| ResNet | 50 | 32 | 0.4436788699889871 | 473220 | 07:47:48 |
| BiLSTM | 50 | 28 | 0.4415834089599827 | 2330500 | 09:03:28 |

两个模型均按预定50轮协议运行，无early stopping。主baseline按预先规定的PTB-XL validation Macro-F1选择，因此为**ResNet**；选择依据不是外部测试集结果。训练过程、每轮train/validation loss与Macro-F1、最佳及最后权重全部保留。训练曲线：[ResNet](resnet/results/seed42/training_curves.png)、[BiLSTM](bistm/results/seed42/training_curves.png)。

ResNet最佳checkpoint SHA256：`5899a97df4ab6849554d096016cafb8fce81b19e3bd5a48c51fe7e914f8df674`；run fingerprint：`9014778956590c90840d073bf02936fe29bfc7faf69285a11fda5a29ceed62b5`。BiLSTM最佳checkpoint SHA256：`9f0036b87100c0fd9b9a52a500e492a784f675962aae873b748271077b51cfb2`；run fingerprint：`53d09a0986f6681ded9039fa5029341b2e971ad1f5e362a1c4065b7d5b35be02`。

### 三测试集主分析与CI口径

| 数据集 | 记录数 | 已知患者数 | bootstrap单位 |
|---|---:|---:|---|
| PTB-XL test | 1798 | 1604 | 官方patient_id患者簇 |
| Chapman-Shaoxing | 8795 | 8795 | 官方一条记录对应一名患者 |
| Georgia | 8486 | 未提供 | 记录 |

各非计数指标均采用1000次bootstrap、2.5/97.5百分位95%CI；正式CSV的236条非support行均有`n_valid_bootstrap=1000`，32条support行是描述性记录计数，不提供CI。两个模型在每个分析口径内使用同一组抽样，以计算配对差值。PTB-XL与Shaoxing采用患者级重抽样；Georgia缺少真实患者连接表，**仅有记录级CI**，`patient_level_ci_requirement_complete=false`保留，不能称Georgia患者级区间已满足。

主分析Georgia排除58条七类指示全零、上游却随机赋类的记录；下文另给包含这些记录的8544条完整CSV标签敏感性分析，复用同一次预测。AUROC采用one-vs-rest；AUPRC采用非插值Average Precision。ECE为15个等宽置信度bin的top-label ECE，只定义为整体指标，不虚构每类ECE。P/R/F1零分母按0处理；AUROC/AP缺少正类或负类时记未定义并保留有效抽样数。外部数据未参与选模或拟合校准。
### ResNet：三个测试集全部总体指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia |
|---|---:|---:|---:|
| Macro-F1 | 0.4388 [0.4107, 0.4662] | 0.4135 [0.4009, 0.4251] | 0.4087 [0.3976, 0.4201] |
| Accuracy / Micro-F1 | 0.6468 [0.6237, 0.6685] | 0.6543 [0.6442, 0.6646] | 0.5086 [0.4978, 0.5194] |
| Balanced accuracy | 0.4351 [0.4098, 0.4604] | 0.4245 [0.4136, 0.4348] | 0.4076 [0.3979, 0.4177] |
| Macro precision | 0.4699 [0.4343, 0.5038] | 0.4368 [0.4210, 0.4517] | 0.4529 [0.4392, 0.4668] |
| Macro recall | 0.4351 [0.4098, 0.4604] | 0.4245 [0.4136, 0.4348] | 0.4076 [0.3979, 0.4177] |
| Macro AUROC | 0.8166 [0.8023, 0.8303] | 0.7860 [0.7788, 0.7935] | 0.7599 [0.7523, 0.7674] |
| Macro AUPRC (AP) | 0.4841 [0.4617, 0.5123] | 0.4319 [0.4238, 0.4425] | 0.4774 [0.4677, 0.4897] |
| ECE（越低越好） | 0.0375 [0.0272, 0.0611] | 0.0457 [0.0384, 0.0559] | 0.0966 [0.0868, 0.1068] |

### ResNet：各类全部指标

| 类别 | 指标 | PTB-XL test | Chapman-Shaoxing | Georgia |
|---|---|---:|---:|---:|
| Normal | Precision | 0.7445 [0.7209, 0.7684] | 0.8080 [0.7971, 0.8181] | 0.5432 [0.5299, 0.5570] |
| Normal | Recall | 0.8543 [0.8326, 0.8747] | 0.8536 [0.8448, 0.8627] | 0.8001 [0.7871, 0.8124] |
| Normal | F1 | 0.7956 [0.7788, 0.8131] | 0.8302 [0.8229, 0.8375] | 0.6470 [0.6353, 0.6591] |
| Normal | AUROC | 0.8161 [0.7964, 0.8340] | 0.8491 [0.8409, 0.8572] | 0.7715 [0.7611, 0.7818] |
| Normal | AUPRC (AP) | 0.8931 [0.8779, 0.9075] | 0.8967 [0.8884, 0.9049] | 0.7298 [0.7143, 0.7458] |
| Normal | Support（记录数） | 1139 | 5616 | 3641 |
| CD | Precision | 0.4048 [0.3158, 0.4918] | 0.2996 [0.2590, 0.3406] | 0.3926 [0.3618, 0.4238] |
| CD | Recall | 0.2898 [0.2234, 0.3580] | 0.1319 [0.1124, 0.1522] | 0.3087 [0.2829, 0.3360] |
| CD | F1 | 0.3377 [0.2652, 0.4056] | 0.1831 [0.1577, 0.2090] | 0.3456 [0.3191, 0.3729] |
| CD | AUROC | 0.8097 [0.7773, 0.8440] | 0.6944 [0.6783, 0.7092] | 0.7783 [0.7641, 0.7930] |
| CD | AUPRC (AP) | 0.3242 [0.2630, 0.3976] | 0.2326 [0.2145, 0.2527] | 0.3407 [0.3168, 0.3677] |
| CD | Support（记录数） | 176 | 1145 | 1137 |
| STTC | Precision | 0.4031 [0.3402, 0.4606] | 0.3588 [0.3371, 0.3811] | 0.5113 [0.4866, 0.5351] |
| STTC | Recall | 0.4602 [0.3917, 0.5249] | 0.5488 [0.5190, 0.5772] | 0.3748 [0.3552, 0.3950] |
| STTC | F1 | 0.4298 [0.3719, 0.4826] | 0.4340 [0.4124, 0.4567] | 0.4326 [0.4122, 0.4524] |
| STTC | AUROC | 0.8610 [0.8374, 0.8816] | 0.7920 [0.7784, 0.8054] | 0.7525 [0.7418, 0.7645] |
| STTC | AUPRC (AP) | 0.4209 [0.3594, 0.4911] | 0.3547 [0.3309, 0.3825] | 0.4992 [0.4780, 0.5225] |
| STTC | Support（记录数） | 226 | 1239 | 2225 |
| HYP | Precision | 0.3271 [0.2391, 0.4220] | 0.2808 [0.2394, 0.3202] | 0.3645 [0.3267, 0.4000] |
| HYP | Recall | 0.1362 [0.0943, 0.1788] | 0.1635 [0.1386, 0.1914] | 0.1470 [0.1292, 0.1651] |
| HYP | F1 | 0.1923 [0.1360, 0.2462] | 0.2067 [0.1769, 0.2365] | 0.2095 [0.1859, 0.2328] |
| HYP | AUROC | 0.7794 [0.7526, 0.8051] | 0.8084 [0.7947, 0.8208] | 0.7375 [0.7239, 0.7501] |
| HYP | AUPRC (AP) | 0.2981 [0.2549, 0.3517] | 0.2438 [0.2226, 0.2700] | 0.3399 [0.3198, 0.3628] |
| HYP | Support（记录数） | 257 | 795 | 1483 |

### BiLSTM：三个测试集全部总体指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia |
|---|---:|---:|---:|
| Macro-F1 | 0.4179 [0.3903, 0.4446] | 0.4188 [0.4075, 0.4315] | 0.4070 [0.3953, 0.4188] |
| Accuracy / Micro-F1 | 0.6290 [0.6055, 0.6521] | 0.6433 [0.6338, 0.6531] | 0.4958 [0.4847, 0.5063] |
| Balanced accuracy | 0.4065 [0.3819, 0.4330] | 0.4197 [0.4086, 0.4317] | 0.4112 [0.4005, 0.4218] |
| Macro precision | 0.4385 [0.4076, 0.4678] | 0.4285 [0.4163, 0.4427] | 0.4447 [0.4316, 0.4578] |
| Macro recall | 0.4065 [0.3819, 0.4330] | 0.4197 [0.4086, 0.4317] | 0.4112 [0.4005, 0.4218] |
| Macro AUROC | 0.7900 [0.7736, 0.8060] | 0.7744 [0.7668, 0.7819] | 0.7396 [0.7319, 0.7468] |
| Macro AUPRC (AP) | 0.4451 [0.4270, 0.4709] | 0.4224 [0.4136, 0.4336] | 0.4509 [0.4421, 0.4621] |
| ECE（越低越好） | 0.1141 [0.0959, 0.1351] | 0.1181 [0.1095, 0.1269] | 0.1897 [0.1795, 0.2000] |

### BiLSTM：各类全部指标

| 类别 | 指标 | PTB-XL test | Chapman-Shaoxing | Georgia |
|---|---|---:|---:|---:|
| Normal | Precision | 0.7428 [0.7202, 0.7681] | 0.7990 [0.7889, 0.8095] | 0.5532 [0.5396, 0.5671] |
| Normal | Recall | 0.8420 [0.8202, 0.8625] | 0.8467 [0.8372, 0.8558] | 0.7907 [0.7769, 0.8037] |
| Normal | F1 | 0.7893 [0.7708, 0.8081] | 0.8222 [0.8149, 0.8295] | 0.6510 [0.6398, 0.6627] |
| Normal | AUROC | 0.7944 [0.7726, 0.8138] | 0.8315 [0.8233, 0.8396] | 0.7493 [0.7389, 0.7599] |
| Normal | AUPRC (AP) | 0.8719 [0.8507, 0.8914] | 0.8850 [0.8756, 0.8939] | 0.7042 [0.6881, 0.7212] |
| Normal | Support（记录数） | 1139 | 5616 | 3641 |
| CD | Precision | 0.3158 [0.2394, 0.3914] | 0.3044 [0.2691, 0.3386] | 0.3397 [0.3122, 0.3659] |
| CD | Recall | 0.2386 [0.1734, 0.3012] | 0.1686 [0.1464, 0.1896] | 0.3615 [0.3333, 0.3898] |
| CD | F1 | 0.2718 [0.2039, 0.3334] | 0.2170 [0.1908, 0.2412] | 0.3502 [0.3249, 0.3752] |
| CD | AUROC | 0.7777 [0.7427, 0.8130] | 0.6983 [0.6808, 0.7142] | 0.7607 [0.7464, 0.7741] |
| CD | AUPRC (AP) | 0.2794 [0.2300, 0.3472] | 0.2497 [0.2297, 0.2723] | 0.3087 [0.2860, 0.3336] |
| CD | Support（记录数） | 176 | 1145 | 1137 |
| STTC | Precision | 0.3957 [0.3278, 0.4651] | 0.3770 [0.3514, 0.4029] | 0.5432 [0.5135, 0.5746] |
| STTC | Recall | 0.3274 [0.2707, 0.3977] | 0.4108 [0.3835, 0.4394] | 0.2517 [0.2341, 0.2702] |
| STTC | F1 | 0.3584 [0.3000, 0.4182] | 0.3932 [0.3692, 0.4172] | 0.3440 [0.3231, 0.3657] |
| STTC | AUROC | 0.8365 [0.8117, 0.8606] | 0.7896 [0.7761, 0.8026] | 0.7410 [0.7296, 0.7530] |
| STTC | AUPRC (AP) | 0.3634 [0.3121, 0.4257] | 0.3413 [0.3172, 0.3685] | 0.4844 [0.4636, 0.5074] |
| STTC | Support（记录数） | 226 | 1239 | 2225 |
| HYP | Precision | 0.2995 [0.2303, 0.3628] | 0.2337 [0.2070, 0.2622] | 0.3429 [0.3149, 0.3707] |
| HYP | Recall | 0.2179 [0.1681, 0.2654] | 0.2528 [0.2232, 0.2833] | 0.2407 [0.2198, 0.2615] |
| HYP | F1 | 0.2523 [0.1986, 0.3029] | 0.2429 [0.2164, 0.2712] | 0.2829 [0.2605, 0.3047] |
| HYP | AUROC | 0.7513 [0.7219, 0.7786] | 0.7782 [0.7642, 0.7924] | 0.7072 [0.6917, 0.7202] |
| HYP | AUPRC (AP) | 0.2656 [0.2284, 0.3134] | 0.2135 [0.1943, 0.2358] | 0.3064 [0.2876, 0.3254] |
| HYP | Support（记录数） | 257 | 795 | 1483 |

### Georgia完整CSV标签敏感性分析（8544条）

以下仍是记录级CI，包含主分析排除的58条零指示记录，仅用于说明标签口径敏感性；不替代8486条主分析结果。

| 总体指标 | ResNet | BiLSTM |
|---|---:|---:|
| Macro-F1 | 0.4072 [0.3955, 0.4179] | 0.4053 [0.3945, 0.4158] |
| Accuracy / Micro-F1 | 0.5068 [0.4966, 0.5174] | 0.4937 [0.4835, 0.5043] |
| Balanced accuracy | 0.4063 [0.3963, 0.4159] | 0.4093 [0.3995, 0.4191] |
| Macro precision | 0.4516 [0.4369, 0.4661] | 0.4433 [0.4311, 0.4556] |
| Macro recall | 0.4063 [0.3963, 0.4159] | 0.4093 [0.3995, 0.4191] |
| Macro AUROC | 0.7579 [0.7509, 0.7658] | 0.7381 [0.7312, 0.7461] |
| Macro AUPRC (AP) | 0.4753 [0.4656, 0.4866] | 0.4496 [0.4407, 0.4615] |
| ECE（越低越好） | 0.0984 [0.0891, 0.1080] | 0.1918 [0.1821, 0.2010] |

| 类别 | 指标 | ResNet | BiLSTM |
|---|---|---:|---:|
| Normal | Precision | 0.5408 [0.5276, 0.5539] | 0.5506 [0.5373, 0.5639] |
| Normal | Recall | 0.7987 [0.7868, 0.8119] | 0.7889 [0.7765, 0.8017] |
| Normal | F1 | 0.6450 [0.6340, 0.6571] | 0.6485 [0.6367, 0.6602] |
| Normal | AUROC | 0.7695 [0.7601, 0.7801] | 0.7476 [0.7374, 0.7585] |
| Normal | AUPRC (AP) | 0.7269 [0.7124, 0.7421] | 0.7020 [0.6867, 0.7188] |
| Normal | Support（记录数） | 3657 | 3657 |
| CD | Precision | 0.3918 [0.3591, 0.4220] | 0.3380 [0.3125, 0.3647] |
| CD | Recall | 0.3059 [0.2797, 0.3322] | 0.3579 [0.3307, 0.3835] |
| CD | F1 | 0.3436 [0.3162, 0.3685] | 0.3476 [0.3240, 0.3720] |
| CD | AUROC | 0.7746 [0.7595, 0.7890] | 0.7580 [0.7444, 0.7715] |
| CD | AUPRC (AP) | 0.3378 [0.3130, 0.3652] | 0.3068 [0.2848, 0.3327] |
| CD | Support（记录数） | 1154 | 1154 |
| STTC | Precision | 0.5104 [0.4869, 0.5335] | 0.5429 [0.5105, 0.5731] |
| STTC | Recall | 0.3749 [0.3561, 0.3948] | 0.2519 [0.2342, 0.2690] |
| STTC | F1 | 0.4323 [0.4127, 0.4515] | 0.3441 [0.3226, 0.3647] |
| STTC | AUROC | 0.7521 [0.7404, 0.7634] | 0.7411 [0.7292, 0.7530] |
| STTC | AUPRC (AP) | 0.4974 [0.4767, 0.5192] | 0.4837 [0.4627, 0.5062] |
| STTC | Support（记录数） | 2235 | 2235 |
| HYP | Precision | 0.3633 [0.3245, 0.4029] | 0.3416 [0.3151, 0.3691] |
| HYP | Recall | 0.1455 [0.1282, 0.1634] | 0.2383 [0.2168, 0.2577] |
| HYP | F1 | 0.2078 [0.1857, 0.2307] | 0.2808 [0.2585, 0.3009] |
| HYP | AUROC | 0.7354 [0.7226, 0.7491] | 0.7058 [0.6932, 0.7196] |
| HYP | AUPRC (AP) | 0.3389 [0.3182, 0.3631] | 0.3058 [0.2877, 0.3262] |
| HYP | Support（记录数） | 1498 | 1498 |

### 配对Macro-F1差值（BiLSTM减ResNet）

| 数据集与分析口径 | 差值[95%CI] | 有效bootstrap次数 |
|---|---:|---:|
| PTB-XL test主分析 | -0.0209 [-0.0501, 0.0107] | 1000 |
| Chapman-Shaoxing主分析 | 0.0053 [-0.0079, 0.0180] | 1000 |
| Georgia主分析 | -0.0017 [-0.0136, 0.0106] | 1000 |
| Georgia完整CSV敏感性分析 | -0.0019 [-0.0132, 0.0105] | 1000 |

三个测试集主分析的配对差值95%CI均包含0，敏感性分析也包含0；本次结果不支持宣称某模型显著优于另一模型。这是单seed、已训练模型条件下的测试样本重抽样区间，不包含多次重新训练的变异。

### 正式图表、复现命令与归档内容

最终正式图表：[Macro-F1与95%CI对比](macro_f1_comparison.png)、[两个外部数据集规范化混淆矩阵](external_confusion_matrices.png)、[三个数据集可靠性与ECE](calibration.png)。每模型原有[evaluation.png（ResNet）](resnet/results/seed42/evaluation.png)及[evaluation.png（BiLSTM）](bistm/results/seed42/evaluation.png)同时保留。相对链接按交付ZIP解压后的目录布局使用。

报告步骤实际入口如下；此报告已经完成，不应重复提交。正式合并日志`logs/job_3642365.log`保留训练、历史失败与恢复、报告步骤ID、命令、源码与环境来源、起止时间、进度、错误和退出状态。父分配3642365由用户持有，完成模型和报告不取消或释放该分配。

```bash
srun -p gpu-a100-small -A MCB25081 -t04:00:00 \
  --jobid=3642365 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --job-name=ecg_baseline_report \
  --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
  --open-mode=append \
  --output=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_3642365.log \
  --error=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_3642365.log \
  bash -c 'printf "REPORT_STEP_ID=%s JOB_ID=%s\n" "$SLURM_STEP_ID" "$SLURM_JOB_ID"; exec bash ./finalize_benchmark.sh'
```

报告源码`finalize_benchmark.py` SHA256为`ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`，Bash入口`finalize_benchmark.sh` SHA256为`c9938f037ccb2d40ae363114415a8950548fbdebbc8f796804b61c73a2282a8a`。本次正式运行复用已有Mosaic环境和保存的预测缓存，没有全波形哈希扫描、独立有限值遍历、测试或独立GPU检查。

唯一交付包已生成：本地`outputs/ptbxl_resnet_bilstm_benchmarks.zip`，54,920,387 bytes，42项正式文件；SHA256=`b4106464562324f01b02e9ddaa73ba08012853db7ff41780ded5f19f3a6e77bd`。归档完成记录保存在既有`outputs/benchmark_execution.log`；包内README保留打包时的结果说明快照，本段是打包后补记的交付元数据，不重新打包。归档包含：

- 根目录及日志14项：三份训练/模型/Bash源码，两份最终统计源码，README、REFERENCE_LICENSES.txt，正式训练与报告合并日志、父分配ID文件，baseline_comparison.json，以及performance_table.csv和三张最终PNG。
- `resnet/results/seed42/`与`bistm/results/seed42/`各14项：best.pt、last.pt、config.json、selection.json、history.csv、metrics.json、evaluation.json；三个集合各自的预测NPZ；Shaoxing和Georgia各自cohort.json；training_curves.png与evaluation.png。

归档不含归一化原始波形，不创建远端临时ZIP，不重跑训练、推理或已完成统计。既有V0内部及V1–V5交付包保持不变。CNN去位置编码/V0外部配对实验及V1外部评估仍按各自任务独立跟踪；本次两基线完成不代表课程Transformer解释、IG或子组分析已完成。

## 历史协议与执行记录（以下旧状态均由上方完成记录取代）

下方保留原计划、启动、失败和恢复记录供复现。涉及“尚未运行”“等待完成”“当前RUNNING/PENDING”等措辞均是对应历史时刻的状态；当前两基线训练、三集评估与正式全指标统计均以上方09:13 UTC完成记录为准，不能据下方旧计划重复提交。

## 2026-12-04 07:48 UTC：取消重复数据扫描并恢复（优先于下方历史状态）

按用户明确要求，直接使用已经归一化的数据；不再对整个NPZ或外部波形文件重新计算SHA256，不再单独遍历全体波形检查有限值。已有归一化manifest中的哈希仅作为历史来源记录；正常读取实际使用的样本、batch及必要错误处理保留。没有重新归一化、测试作业、安装或额外检查文件。

旧步骤`3642365.0`在07:44:56 UTC收到中断请求，07:45:10 UTC以FAILED 1:0结束；保留的KeyboardInterrupt堆栈显示当时正在`open_external_waveforms`内逐块读取整个波形文件计算SHA256，尚未进行Shaoxing预测。父idev分配`3642365 / v330-007`未取消。ResNet已完成50轮训练、best epoch32、权重与PTB-XL预测均保留。

新步骤**3642365.1**于07:46 UTC使用同一资源和原入口`bash ./run_ptbxl_baselines.slurm --resume`启动，追加原`logs/job_3642365.log`；实际命令完整记录在该日志和已有执行日志。模型定义与科学配置不变。恢复只接受原训练源码或本次源码修订、其余配置完全相同；原ResNet fingerprint `9014778956590c90840d073bf02936fe29bfc7faf69285a11fda5a29ceed62b5`保持，`config.execution_revisions`记录真实的新源码和恢复来源，不把旧训练冒充新源码训练。

当前源码SHA256：`run_ptbxl_baselines.py` = `909ae665c9377bac113568b83a2f684d5387e91e20f0c9694684ded4c1f064ac`；`run_ptbxl_baselines.slurm` = `a4b9a749f514afc4c5ec68729f1ec43bc94e55edf6e30239c03a9be3e9332662`。模型`baseline_models.py`仍为`29ae7ff4ee80388c41ba0d6f28f10cb245b673082bcc66ade31c6e1af1abc7bd`。入口也移除了重复环境freeze快照；正式程序仍记录实际运行环境。

真实恢复日志07:47:04确认跳过ResNet训练和train/validation波形读取，并复用PTB-XL预测、没有新内部推理。Shaoxing 69个batch在07:47:06—07:47:14完成（8.5秒），Georgia 67个batch在07:47:16—07:47:44完成（29.8秒）。07:47:48 ResNet模型阶段完成，日志Macro-F1为PTB-XL **0.438848**、Shaoxing **0.413493**、Georgia **0.408694**；全指标正式汇总与最终包仍待整个联合任务完成。BiLSTM随后直接读取归一化NPZ，07:48:31已记录真实训练batch75/110。

后续完成判据使用当前步骤3642365.1（或实际后继），不是旧3642365.0，也不等待48小时父分配退出。两模型训练与评估完成后，仍须运行已实现的`finalize_benchmark.sh`生成全指标CI与最终图表，读取既有预测、不重复模型推理。CNN无PE/V0与V1外部等待任务已重新挂接3642365.1；不得重新启动一份联合训练。

2026-12-04。用户授权两个模型：ResNet Wang 与双向 LSTM，均从头训练。唯一训练主程序 `run_ptbxl_baselines.py`，模型定义 `baseline_models.py`，Bash GPU 提交入口 `run_ptbxl_baselines.slurm`。复用已存在的 `3_benchmarking/resnet/` 与 `3_benchmarking/bistm/`（后者保留原目录拼写）。原 `transformer/` 中的代码、提交脚本、README 和已完成结果均不改动；旧 Colab 入口不执行，也不作为本次依赖。

## 2026-12-04 00:57 America/Chicago：已按用户指令开始执行

用户确认“如果会评估两个外部数据，就可以开始运行”。训练主程序确实在PTB-XL验证集选模并冻结权重后，分别评估PTB-XL test、Chapman-Shaoxing、Georgia；因此已开始正式执行。

原排队作业 **3642438** 于00:55:42取消，`CANCELLED`、elapsed=00:00:00、Start=None，从未训练、无checkpoint，不恢复或重提。使用用户已授权的现有48小时GPU分配 **3642365 / v330-007**，真实训练Slurm步骤 **3642365.0** 于 **00:57:37 America/Chicago（06:57:37 UTC）** 开始，已读取调度器确认RUNNING。整个资源分配仍属于用户的idev，不能因训练结束而取消或释放它。

- 真实训练仍执行原冻结的 `run_ptbxl_baselines.slurm`、`run_ptbxl_baselines.py`、`baseline_models.py`，模型、参数与数据均不改。依次ResNet、BiLSTM，仍为每模型50epochs、batch128、seed42。
- 当前ID文件 `logs/cnn_recurrent_training_job_id.txt` 记录分配ID3642365；正式合并日志为 **`logs/job_3642365.log`**，其中记录旧排队作业、真实步骤ID、启动修复、命令、环境、训练进度和退出状态。历史3642438及未产生训练的启动失败均保留在日志，不冒充训练结果。
- login2持久tmux会话 `eeg_a100_48h` 的 `baseline_train` 窗口承载srun；现有idev窗口保留。可用 `tmux attach -t eeg_a100_48h` 后切换查看。
- 首次srun被TACC站点启动过滤器拒绝，明确错误为缺少partition；在确认没有训练步骤和结果后补入原partition/account/time参数。此为实际启动错误修复，没有GPU测试、依赖安装或模型检查作业。

使用已有分配的可复现入口（运行前必须确认没有活动训练步骤，不能直接复制再次执行）：

```bash
srun -p gpu-a100-small -A MCB25081 -t 04:00:00 \
  --jobid=3642365 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --job-name=ecg_resnet_bilstm \
  --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
  --open-mode=append \
  --output=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_3642365.log \
  --error=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_3642365.log \
  bash ./run_ptbxl_baselines.slurm
```

四小时时限作用于训练step，不缩短48小时idev分配。新的完成判据为 **训练步骤3642365.0（或记录的必要恢复步骤）COMPLETED、退出0:0，正式日志结束码0，两模型metrics complete:true及baseline_comparison complete:true**；不能等待用户48小时分配整体结束才交付。只有训练步骤已终止且不完整时才按原配置`--resume`恢复；绝不因恢复训练而scancel整个3642365分配。

全指标CI和最终表/图的正式汇总入口已实现（仅静态审阅，尚未运行），只读取完成后的概率缓存，新增分析日志追加同一正式日志。最终完整表/图完成另有明确完成标志；两基线初始metrics complete:true不自动代表全部课程解释分析完成。Transformer版本尚未固定，不自行训练或评估所有Transformer版本；Georgia患者映射缺项仍如实记录。

### 已部署的正式最终统计入口（训练完成后执行）

`finalize_benchmark.py` SHA256 `ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`；`finalize_benchmark.sh` SHA256 `c9938f037ccb2d40ae363114415a8950548fbdebbc8f796804b61c73a2282a8a`。只做了源文件阅读与静态审阅，没有导入执行、编译、测试或额外GPU检查。

在确认真实训练步骤成功退出且两模型全部三集合预测已完整保存后，于现有分配内执行 `bash finalize_benchmark.sh`（对外通过同分配srun启动并追加 `logs/job_3642365.log`）。它直接产生根目录 `performance_table.csv`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png`。当前范围是两基线，不声称Transformer IG或子组分析已完成。保存的真实checkpoint、metrics、概率和历史均只读；全指标CI的正式结果集中在CSV，原训练metrics不覆盖。

程序对患者簇的重复次数作权重，使用分数并列阈值精确计算加权AUROC/AP，以同一套抽样比较两模型；没有重复模型推理。CSV记录抽样层级、有效重复次数和简短报告指纹；完整输入/代码校验值在正式日志。完全相同的已完成表/图直接复用，输入、源码或参数变化时拒绝静默覆盖。Georgia真实患者ID表缺失时明确record-level；未来提供可靠表可复用缓存更新统计，但必须记录报告版本变更。

完成标志：日志 `COMPLETE_FINAL_REPORT` 和 `FINALIZE_END_UTC ... EXIT_CODE=0`、报告步骤COMPLETED0:0、CSV所有行report_status=complete，以及三张正式PNG。即使计算完成，Georgia患者级CI缺项和未选择的Transformer分析仍不能宣称已完成。

## 2026-12-04 更新：三测试集完整交付计划（执行进度以上方记录为准）

用户本轮要求先给出具体计划。继续沿用已确认的 ResNet + BiLSTM 两个模型、已有目录和正式训练，不另开平行实验。两处参考仓库分别负责模型/训练基线与数据统一：helme/ecg_ptbxl_benchmarking 提供 ResNet、BiLSTM、官方 fold 与兼容训练配置；BenchMD 提供 ECG 读取、固定标签表和外部数据配置。本任务是四类、500 Hz、5秒协议下的有记录适配，不能宣称逐项复现原论文多标签成绩或重跑完整 BenchMD 自监督预训练。

### 1. 当前已有内容与执行顺序

- 本次只读确认：联合训练作业 `3642438` 仍为 `PENDING (Priority)`；ResNet/BiLSTM尚无正式训练结果。用户的独立交互资源 `3642365` 已在 `v330-007` 运行，时限48小时。本轮未取消、迁移或重新提交任何作业。
- 先保留已有代码与提交记录。后续若在用户已授权的交互资源运行同一训练，须先确认旧作业仍排队，终止旧排队提交并确认终态后才启动一次真实训练；若旧任务已开始或已完成，则复用其进度、checkpoint和缓存，不同时运行第二份。不能终止或释放用户的idev资源。
- 两个模型仅在PTB-XL训练集从头训练，逐epoch评估PTB-XL验证集，以最高validation Macro-F1选择checkpoint。两基线沿用现有50epochs、无早停协议；标记选中epoch，不能虚构早停。相同验证分数取更早epoch。
- 冻结checkpoint后，分别对PTB-XL test、Chapman-Shaoxing、Georgia进行正式评估。每个模型/集合只保存一次完整预测缓存；完整缓存已有时，最终统计与作图全部复用，不重新推理。
- 已提交的训练源码继续冻结。原训练程序已输出所有要求的点估计、训练曲线及部分CI；新增的全指标CI、最终表格和归一化混淆矩阵由一个正式结果汇总入口完成，不改正在排队/运行的训练源码。这是用户要求的最终分析，不是独立诊断或指标复核任务。

### 2. 数据与防止测试集参与选模

PTB-XL固定官方fold1–8/9/10，对应train/validation/test=14204/1787/1798条；四类固定为Normal/CD/STTC/HYP。沿用当前12导联、500Hz、前5秒、训练统计量归一化的数据，不重复预处理或重新划分。只在训练集拟合参数；只在验证集选checkpoint、比较候选baseline；所有测试集不调参、不选阈值、不拟合校准。

Chapman-Shaoxing按固定BenchMD表精确匹配，不能混入Ningbo。Georgia使用固定映射、保留真实波形与标签可追溯关系；原七类指示全零的记录从主分析排除，同一次预测提供包含这些记录的上游标签口径敏感性结果。波形/导联/标签/来源不一致按真实数据处理的必要错误处置执行；说明写入现有README及正式数据纳入记录，不新增check报告。主比较全部模型使用同样的外部记录及排除规则。

### 3. 三个测试集上统一计算的指标与区间

每个模型 × 每个测试集均报告：

- 主指标：Macro-F1。
- 总体补充：accuracy、Micro-F1、balanced accuracy、macro precision、macro recall。
- 各类补充：precision、recall、F1、support、one-vs-rest AUROC、AUPRC（明确为非插值average precision/AP）；另报macro AUROC和macro AP。
- 校准：未校准softmax的top-label ECE，15个等宽置信度区间；可靠性图同时记录每个bin样本数。不用外部标签拟合temperature或其他校准参数。
- 扩展至上述所有性能分数的95% bootstrap CI，而不只给Macro-F1区间；support、样本数、患者数为计数，不套用性能区间。Micro-F1与accuracy、macro recall与balanced accuracy在本任务相同，表中注明。

固定模型、固定预测，对每个集合独立做1000次有放回患者簇抽样，同一患者全部记录随簇进入样本；用2.5/97.5百分位区间。所有模型用同一套患者抽样，主要比较额外报告配对ΔMacro-F1及95%CI。跨数据集不把不同患者配对。AUROC/AP抽样遇缺少正例或负例时记为未定义，报告有效bootstrap次数；不补0或伪造完整区间。区间仅表示固定模型在测试患者抽样下的不确定性，不包含训练seed变化。

PTB-XL使用真实patient_id；Chapman-Shaoxing按官方一记录一患者说明采用记录作为患者单元。Georgia目前缺真实record_id→patient_id连接表：继续计算并明确标注record-level CI，patient级要求保持“未满足”，不把BenchMD文件名列当患者ID。获得可靠连接表后可直接用已有概率缓存补患者级统计，无需重新训练或推理。最终总图必须清楚标注Georgia区间的抽样层级。

### 4. 训练证据、图表、解释和错误分析

- 每模型一个history.csv，记录epoch、train/validation loss与Macro-F1、耗时及选中epoch所需信息；学习率与OneCycle规则保存在config和训练命令中；每模型一张training_curves.png含loss和Macro-F1两个panel。保留已有正式训练日志、最佳权重和恢复权重。训练集曲线标明为训练模式逐batch汇总，与验证eval模式区分。
- 最终macro_f1_comparison.png：按三个测试集分组，模型为不同颜色，误差条为95%CI，数值全部来自正式预测。两基线先完成六组结果；上一条课程要求的第三个Transformer沿用已训练checkpoint，版本待用户固定后加入同一张最终图，不为挑选最好测试成绩遍历多个版本。
- 各基线现有evaluation.png保留；正式external_confusion_matrices.png按真实类别逐行归一化，显示百分比和该类样本数。三模型课程图中的“最强baseline”预先按PTB-XL validation Macro-F1确定，不按外部测试集成绩事后选。
- 上一条要求的Transformer Integrated Gradients保留在完整课程交付范围。固定Transformer版本后，读取其原checkpoint，不改原训练器/模型/结果；选择各类正确与错误实例，固定选例规则（按record_id排序，缺少某种实例就明确缺项），比较三个机构。计划以归一化输入零向量为参考、64积分步、分别解释预测类logit，错误样本同时给真实类logit归因；记录归因目标、参考输入和积分近似误差。生成导联×时间热图，与原始ECG对应。该计算是已授权的正式解释分析，不能用attention替代，也不能只用概率缓存假称完成IG。跨机构不同患者的图只能支持定性讨论，不当作同一个患者的稳定性实验；临床合理性为探索性讨论，不声称临床验证。
- 错误/子组分析：固定各类混淆、年龄段（<40、40–59、60–79、≥80，未知单列）、sex、dataset/site，以及可用的真实signal-quality/device字段；缺字段标缺失，不凭波形猜患者、设备或质量等级。小样本子组注明人数与不确定性，不作确定性结论。观察真实结果后总结至少两种反复出现的错误模式；不足两种时诚实注明，不能预设模型已经存在某类错误。
- 结论报告内部及外部Macro-F1差值、区间、各类/子组表现、ECE与资源代价，判断改善幅度与适用范围。只用一个seed，不声称证明全部机构泛化；剩余最有价值实验作为建议，不擅自再跑新seed/新模型。

### 5. 代码位置与最少最终文件

集群根目录固定 `/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/`，不新建第二套benchmark目录。

| 用途 | 根目录下路径 | 状态 |
|---|---|---|
| 唯一两基线训练主程序 | run_ptbxl_baselines.py | 已存在、已提交、冻结 |
| 模型定义 | baseline_models.py | 已存在、冻结 |
| 可复现训练Bash入口 | run_ptbxl_baselines.slurm | 已存在，资源/环境/输入/参数明确 |
| 单一最终评估与汇总入口 | finalize_benchmark.py | 已实现两基线全指标CI、汇总表和三张PNG；未来固定Transformer后扩展同一入口，不另拆检查脚本 |
| 最终分析Bash入口 | finalize_benchmark.sh | 已实现；使用现有Slurm分配、Mosaic，追加同一正式日志；不申请新资源 |
| ResNet正式结果 | resnet/results/seed42/ | 沿用 |
| BiLSTM正式结果 | bistm/results/seed42/ | 沿用原拼写 |
| 方法、适配、结果、限制与计划 | README.md | 沿用本文 |

用户日常查看的最终交付：

| 正式文件 | 内容 |
|---|---|
| performance_table.csv | 一张完整长表：model、dataset、analysis/subgroup、class、metric、estimate、ci_low、ci_high、bootstrap_unit、n_records、n_patients、n_valid_bootstrap；包含总体、各类、子组与配对差值。README另展示可读的模型×数据集摘要表 |
| macro_f1_comparison.png | 三测试集分组Macro-F1及95%CI，最终包含固定的Transformer与两基线 |
| resnet/results/seed42/training_curves.png | ResNet训练/验证loss和Macro-F1，标选中epoch |
| bistm/results/seed42/training_curves.png | BiLSTM同类训练曲线 |
| 对应已训练Transformer的training_curves.png | 只读复用原训练证据，不改冻结源文件或原结果 |
| external_confusion_matrices.png | Transformer与验证集选出的最强baseline，在两个外部集合的行归一化混淆矩阵 |
| calibration.png | 模型×三个测试集的可靠性图与ECE |
| integrated_gradients.png | Transformer各类正确/错误实例的ECG归因组合图，按数据集分panel；必要时每数据集一张有明确名称的最终图 |
| subgroup_analysis.png | 元数据可用的错误/子组表现与样本数 |
| README.md | 复现方法、结果解读、失败模式、限制与结论 |

为复现保留但无需用户逐个查看的正式支撑文件：每模型history.csv、best.pt/last.pt、config/selection、metrics.json、已有评估记录及cohort纳入明细、三个集合的预测概率NPZ、真实训练log；已有baseline_comparison.json保留。新增Transformer外部预测及IG数值缓存只在确需时保留各一份于上述根目录，作为正式分析证据，不生成重复缓存或另开parallel目录。运行命令、来源commit/SHA、环境版本、jobID、起止、进度、错误和退出状态写正式log；计划及文件操作追加既有本地outputs/benchmark_execution.log。

最终本地交付一个 `outputs/ptbxl_resnet_bilstm_benchmarks.zip`，包含两基线及课程汇总的必要最终代码、日志、权重、数据纳入说明、表和图；原已交付Transformer/V1/V2包不重打包、不覆盖。直接可读说明仍为 `outputs/cnn_recurrent_benchmarks_README.md`。不生成临时check文件、sanity/smoke/self-test结果、独立GPU检查、额外环境快照、临时报告、PDF、重复训练或独立诊断作业。

待固定的信息仅影响对应部分：三模型比较及IG中的Transformer具体版本；Georgia真实患者连接表。已确定的两基线训练和三测试集预测不依赖这两个信息，不因此重新训练。

## 数据和模型来源

- 模型参考 [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking)，固定 commit `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa`。来源 `code/models/resnet1d.py`、`rnn1d.py`、`basic_conv1d.py`、`fastai_model.py` 和 `code/configs/fastai_configs.py`。原代码为 GPL-3.0；许可证随 `REFERENCE_LICENSES.txt` 保留。以原生 PyTorch 实现原网络算子和初始化，不安装旧 fastai/PyTorch。
- 标签与外部配置参考 [BenchMD](https://github.com/rajpurkarlab/BenchMD)，固定 commit `2d1fe92290c65b685ad524b2f3c42306c704e212`，使用 `src/datasets/ecg/{ptbxl,ChapmanShaoxing,Ga}_splits.csv` 的已保存 label。BenchMD在这里提供数据统一依据，不是第二个分类模型。
- PTB-XL 标签表已有 SHA256 `e48f07e91d6b2616707483bfff3863d4c3bd02866274ccf935d8363269713ba9`；Chapman表 `b3ec97578d4f780c7f01c61383194a8780734b286523c8411e2c685795406be9`；Georgia表 `6e47ca14de188d0a5086e2759f8019d5560a529516c39f1ad3183722c3ec306a`。三表保存在既有 `1_data_check/normalization_input_audit/benchmd_labels/`，不重新生成单标签、不手工重新定义映射。读取时核对来源指纹和记录对应关系。

项目根目录：`/work/11260/jiafeng24/ML.course/transformer.EEG`。继续使用 `data_normalized_500hz/train.npz`、`validation.npz`、`test.npz`；shape分别为 `[14204,12,2500]`、`[1787,12,2500]`、`[1798,12,2500]`，500 Hz、前5秒，12标准导联。官方fold1–8/9/10，患者不交叉。原label0/1/3/6映射为输出0/1/2/3，即Normal/CD/STTC/HYP。复用全部已保存归一化数据，统计量ID `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`；不得重新normalize，也不使用外部数据拟合任何参数。

| 模型 | 架构 |
|---|---|
| ResNet Wang | stem12→128，k7/s1；3个128通道残差块，各k5/k3、stride1/2/2；max+mean池化256维；BN/Dropout/Linear分类头256→128→4 |
| BiLSTM | 2层LSTM，每方向256维，双向输出512维；时间mean、max、terminal拼接1536维；同类分类头1536→128→4 |

分类头两段dropout为.25/.5；保留源代码Conv/Linear Kaiming初始化和BN初始化。BiLSTM明确保留源文件的实际terminal行为：全部512通道的最后时刻；原源代码意图中的backward-first切片为空，本次不静默修复成另一网络。LSTM内部dropout=0。

## 训练协议与兼容适配

两个模型均seed42、batch128、50epochs、drop_last=True、AdamW weight_decay=.01、beta2=.99，原fastai1 cosine OneCycle相位公式，beta1=.95→.85→.95，ResNet最大lr=.01、BiLSTM最大lr=.001；BiLSTM梯度裁剪.25。FP32，8线程、0 workers，不额外安装依赖。完成50轮后用**最高validation Macro-F1**对应checkpoint；平分取更早epoch。没有外部调参、重采样、类别权重、focal loss、额外增强、温度拟合或测试集阈值选择。

沿用模型和可兼容的参考配置，同时明确这些课程适配：

- 单标签四类CE/softmax/argmax替代原多标签BCE/sigmoid。
- 与其他项目模型一样，直接输入完整5秒/500Hz，不改成原默认100Hz或随机2.5秒训练裁剪，不做多个重叠窗口的max评分。500Hz下相同卷积核的物理时间范围也与原100Hz不同。
- 已有逐导联z-score替代参考全局标量standardization或BenchMD range normalization；不重复归一化。BenchMD文档称5秒但其loader实际5000点，本任务明确是2500点。
- 课程要求validation Macro-F1选模型，替代原最后epoch或macro-AUC选择。
- 不运行原LR finder、self-test、独立GPU检查或任何诊断任务；真实训练产生运行证据。

这些是相同数据合同下的四类参考基线，不能将结果写成原论文多标签任务的原始成绩。与原Transformer训练配置也存在差异，跨架构性能差异不应解释成单个因素的因果效果。

## 两个外部集合

只在PTB-XL验证集选定并冻结checkpoint后读取外部波形评分。全部采用前2500点，现有标准化数据只读；无需另导出数GB外部NPZ。

- **Chapman-Shaoxing**：从 `external1_ecg_arrhythmia/` 45055条可用记录中，按BenchMD `ChapmanShaoxing_splits.csv` 的精确记录ID选取；该表仅覆盖10247条。保留四类的全部已覆盖记录（既有审计为8795条），不混入Ningbo，不把整个45152条扩展数据称为Shaoxing。
- **Georgia**：从 `external2_georgia/` 10338条可用记录中按 `Ga_splits.csv` 精确匹配。全部已覆盖四类记录既有审计为8544条。本次主分析排除原7类指示列全部为零的行；它们的原标签来自上游随机选择，不能当作有支持的真值。保持原CSV不变，排除理由及实际数量写入cohort审计。同一次预测另外报告包含这些行的原CSV标签口径敏感性结果。
- 使用外部表的**全部已覆盖记录**，而不是只使用BenchMD原val子集。没有在这些外部train/val记录上训练或调参，因此所有这些记录对本次模型都是外部测试。两模型使用完全相同的记录及主分析掩码。
- 已批准的97条ECG-arrhythmia、6条Georgia缺失波形quarantine继续排除；不足2500点、无标签对应项或标签不属于四类的记录均保留审计原因。长度2500点的Georgia记录适合本5秒任务，虽不同于原BenchMD严格5000点筛选。

## 指标含义与95%置信区间

**主指标是Macro-F1，不是Micro-F1。** 每类以one-vs-rest计算 precision=TP/(TP+FP)，recall=TP/(TP+FN)，F1=2TP/(2TP+FP+FN)，再对4类等权平均。没有预测某类时其precision/F1按0处理。Micro-F1在本单标签四分类等于accuracy，两者均保存，但不能代替课程主指标。

额外保存accuracy、balanced accuracy（四类recall的平均）、macro/per-class precision与recall、per-class F1、one-vs-rest AUROC、AUPRC及macro平均。AUPRC明确采用scikit-learn非插值average precision（AP），不是梯形积分。没有某类正例或负例时对应曲线指标为null，四类macro也为null，不隐去缺类。

ECE使用最终未校准softmax的最大概率，按15个等宽区间分组，计算 `sum(n_bin/N * abs(accuracy_bin - mean_confidence_bin))`，越低表示该分箱口径下置信度更接近实际正确率；记录bin人数并输出可靠性图。ECE不是分类正确率，不对外部数据拟合校准参数。

95%区间：从独立患者中有放回抽取同等数量的患者，每次纳入被抽患者的全部记录，重复1000次；取指标分布2.5%与97.5%分位数。不是重训1000次，也不是对模型输出置信度取分位数。区间描述固定已训练模型在当前测试患者抽样下的不确定性，不包含不同训练seed的不确定性。已提交冻结训练器仅给主Macro-F1以及accuracy、balanced accuracy、macro precision/recall区间，AUROC/AP/ECE为点估计；最新完整交付计划将在正式最终汇总中从现有概率缓存补齐全部指标和每类指标CI，见上方计划。

- PTB-XL使用真实官方patient_id。
- Shaoxing按记录作为患者抽样单元，依据[PhysioNet该数据描述](https://physionet.org/content/ecg-arrhythmia/1.0.0/)的每受试者一条ECG；不是仅凭BenchMD的patient列名认定。
- **Georgia目前缺真实患者连接表**。其BenchMD patient列实际是记录文件名；[正式Challenge论文](https://physionet.org/files/challenge-2020/1.0.2/papers/2020ChallengePaper.pdf)明确Georgia有同人多条记录。当前可计算的只能标注record-level bootstrap，**不声称已满足Georgia患者级CI要求**。若用户提供CSV `record_id,patient_id`，可用 `--georgia-patient-map`；不能凭人口学信息猜测患者身份。
- 两模型主要比较用相同抽样单位与抽样序列，报告 **ΔMacro-F1 = BiLSTM − ResNet** 的配对95%区间。比较发生在本正式作业内、使用各自已有预测缓存，不重复推理。不能用两个独立CI是否重叠替代差值区间。

## 提交、输出和恢复

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
sbatch run_ptbxl_baselines.slurm
```

一个正式作业依次训练、评估ResNet和BiLSTM；MCB25081、gpu-a100-small、1node/1task/8CPU、4小时；原Mosaic环境 `/work/11260/jiafeng24/miniconda3/envs/mosaic`。不使用或释放用户另申请的48小时idev资源，不影响V3/V4/V5作业。

- 共用正式合并日志 `logs/job_<JOBID>.log`，当前ID写入 `logs/cnn_recurrent_training_job_id.txt`。日志含提交命令、资源、真实依赖版本、代码与输入指纹、起止时间、每25batch及每epoch进度、错误和退出状态。
- ResNet正式结果 `resnet/results/seed42/`；BiLSTM正式结果 `bistm/results/seed42/`。
- 每模型保留config.json、history.csv、best.pt/last.pt、selection.json、evaluation.json、metrics.json；三个集合的预测NPZ包含真实标签、概率、记录ID、分组ID、主分析掩码和checkpoint指纹；两个外部cohort.json保留纳入与排除明细。
- 最终图为training_curves.png与evaluation.png（包含3集合混淆矩阵和可靠性图）。配对比较为根目录baseline_comparison.json。配置用于精确复现，不额外输出测试报告或临时文件。
- 只有旧作业已终止且结果未完整时，才提交 `sbatch run_ptbxl_baselines.slurm --resume`。恢复last.pt中的optimizer/OneCycle/RNG/epoch，已完成模型直接跳过，已提交预测缓存复用。失败日志保留；不得覆盖不同指纹结果。不能重复提交排队/运行的作业。
- 完成要求：Slurm COMPLETED且退出0:0；两个metrics.json均complete:true，baseline_comparison.json complete:true。Georgia患者级CI限制单独记录，不用计算完成标志掩盖。

## 已提交训练记录（历史；最新状态见上方计划）

已于 **2026-12-04 00:29:35 America/Chicago（06:29:35 UTC）** 提交正式作业 **3642438**，名称 `ecg_resnet_bilstm`。提交确认状态为 `PENDING (Resources)`。一个GPU作业依次运行两个模型，运行时限4小时。作业号保存于 `logs/cnn_recurrent_training_job_id.txt`，正式日志为 `logs/job_3642438.log`。

只进行了已有文件、数据元信息、来源代码与提交文件阅读/静态核对；未执行任何额外测试或GPU检查。提交后的代码冻结，后续完成状态以调度器及正式结果为准。Georgia真实患者连接表尚未获得，患者级CI要求仍待该信息补齐。

提交源文件SHA256：

- `run_ptbxl_baselines.py`: `00f681612ef641c8f360e160e0358fa06654328522788ea0641809391f5d0810`
- `baseline_models.py`: `29ae7ff4ee80388c41ba0d6f28f10cb245b673082bcc66ade31c6e1af1abc7bd`
- `run_ptbxl_baselines.slurm`: `66a43358a3a264a91406e32597b8d2dbaae02ec6d0550b4347ac59e2e23444a9`
