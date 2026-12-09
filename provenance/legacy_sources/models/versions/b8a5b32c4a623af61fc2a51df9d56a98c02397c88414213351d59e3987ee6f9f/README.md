# 当前主模型：D256窗口2（单尺度），搜索选定类别加权交叉熵

**多尺度状态澄清（2026-12-06）：** 当前D256/W2只使用一个窗口尺度2；先前W1/W2/W5/W10是分别训练的独立对照模型，没有在同一D256模型中并行处理或融合不同尺度。因此当前主模型尚未实现用户明确提出的同一模型multi-scale目标。已有三路5/10/20并行、逐token可学习融合的实现位于`../2_transformer_implementation/token_scale_transformer.py`，但其为500tokens/D128的另一套模型，不能与当前100tokens/D256结果混同。本次仅核对与澄清，未改模型或启动新训练。

## 2026-12-06 21:16 America/Chicago：最佳参数的三个测试集评估完成

用户明确授权在超参及权重搜索冻结后评估三个test数据集。本次使用已选定的 `weights_5a508720514921fd` 全部seed42/43/44最佳checkpoint（各自fold9选出的epoch19/9/3），完成3seed × 3cohort共9次推理。无重新训练、无根据test改参数或挑seed、无ensemble。

| 测试集 | 主分析记录数 | seed42 | seed43 | seed44 | 均值 ± 样本SD |
|---|---:|---:|---:|---:|---:|
| PTB-XL fold 10 | 1,798 | 0.475415 | 0.447798 | 0.466902 | **0.463372 ± 0.014143** |
| Chapman-Shaoxing | 8,795 | 0.445543 | 0.436196 | 0.444078 | **0.441939 ± 0.005027** |
| Georgia | 8,486 | 0.469334 | 0.454558 | 0.486780 | **0.470224 ± 0.016129** |

指标为四类Normal/CD/STTC/HYP等权Macro-F1（argmax，zero_division=0）；训练损失权重不用于加权测试指标。±是三个训练seed的样本标准差（ddof=1），不是置信区间。固定D256/W2、2encoder、4heads、FFN2048、dropout0.3、CLS+Max、AdamW训练lr3e-4/WD0.01、类别权重[1,5,2,9249/1942]；推理batch64、BF16、8CPU/0workers，沿用原归一化12×2500输入。

PTB-XL fold10有1,798条/1,604患者，与folds1–8训练及fold9验证患者不重叠；Chapman为8,795条。Georgia缓存8,544条，继续按既有规则排除58条全零标签指示记录后，以8,486条计算。每个cohort的三个seed使用同一标签、ID、顺序及primary mask。外部标签/归一化manifest和原固定规则一致。三个测试队列曾用于更早的结构探索，因此不声称它们从未被查看；本次未根据测试结果重选参数、checkpoint或seed。

作业 **3646472.8** 在原A100 Small分配 **3646472 / v330-001** 上执行，**2026-12-07 03:12:03–03:16:42 UTC（12月6日21:12:03–21:16:42 America/Chicago）**，耗时 **4分39秒**，**COMPLETED / 0:0**。无失败推理或恢复。原父分配及备用3648681均未取消或改动。环境Python3.11.18、PyTorch2.8.0+cu126、CUDA12.6、A100-PCIE-40GB，与搜索环境相同。

[最终报告](results/patch25_v10_w2_selected_test/final_report.md) · [三seed汇总CSV](results/patch25_v10_w2_selected_test/macro_f1_summary.csv) · [9次推理明细CSV](results/patch25_v10_w2_selected_test/per_seed_metrics.csv) · [审计汇总JSON](results/patch25_v10_w2_selected_test/summary.json)。完整预测概率、标签、ID、primary mask、混淆矩阵及逐类F1保存在对应seed目录；evaluation_plan.json和source_snapshot保存冻结输入与源码身份。主审计：`logs/v10_w2_selected_test_2026-12-06.log`；独立复核：`logs/v10_w2_selected_test_independent_review_20261206.log`。

独立完成审核 **PASS**：从9个预测缓存重新累计混淆矩阵、逐类指标及Macro-F1，复算三seed均值/样本SD；同时核对三seed样本一致性、外部标签/primary mask、原检查点和源码身份。详见[完成核验及文件哈希](results/patch25_v10_w2_selected_test/completion_validation.json)。本地保存全部结果与预测缓存，原PTB-XL输入留在远端，其原始划分与标签匹配由冻结评估程序核验。

唯一评估主程序 `evaluate_patch25_v10_w2_selected.py`，Bash入口 `evaluate_patch25_v10_w2_selected.slurm`。已执行命令（结果已完成，请直接读取，勿重复提交）：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash evaluate_patch25_v10_w2_selected.slurm --on-allocation 3646472
```

程序SHA256：`9f1bc83e8ce34e86958bd92f1e666d28306473ee6ef1b5f6dd92932d166a5277`；入口SHA256：`c23f5eb0df72d80e9f935c49fcf0437e9b9079835e20fc265963ff7297060849`；评估指纹：`1aa8407742f290bf4e201eb813812c3c3a476d1c3726fc2fc30155bf86071125`。三个训练checkpoint及原搜索selection保持只读。以下搜索段落中“尚未测试”描述的是当时状态；最终测试状态以本节为准。

---

**全部超参搜索统一总表：** [Excel](../3_benchmarking/d256_w2_hyperparameter_benchmark.xlsx) · [报告](../3_benchmarking/d256_w2_hyperparameter_benchmark.md)。两轮去重后36配置、42训练；3组三seed候选按fold9 validation Macro-F1均值排名。最佳完整参数为lr3e-4/WD0.01/dropout0.3/FFN2048、类别权重[1,5,2,9249/1942]，均值0.482928±样本SD0.024863。详见总表；搜索排名仍仅依据验证集，冻结最佳参数的测试结果见本页最新评估。

架构图：**[按远端源码核对的 v4 PNG](figures/d256_w2_architecture_v4.png)**（2026-12-06更新）。Transformer→MaxPooling标注为Encoded patch tokens，输出框明确列出Normal/CD/STTC/HYP；CLS仍按现有源码与patch-max拼接。已直接读取 `/work/11260/jiafeng24/ML.course/transformer.EEG` 中的主模型、选定配置和评估入口，5份关键文件与本地SHA256一致。上方按真实顺序展示 12-lead ECG → CNN Module → SE → CLS + PE → Transformer × 2 → patch-only MaxPooling → Concat → Predictor Head → Normal/CD/STTC/HYP；encoded CLS支路直接进入Concat。每框仅保留名称，下方保留固定双patch attention示意。完整源码映射、校验和及image_gen编辑prompt见[图说明](figures/d256_w2_architecture_v1.md)。[上版简化图v2](figures/d256_w2_architecture_v2.png)作为历史版本保留。

原详细架构图：[D256 W2主模型架构 v1 PNG](figures/d256_w2_architecture_v1.png)。三阶段展示CNN＋SE、位置编码/CLS、两层W2 encoder和CLS＋Max分类；下方突出50个固定双patch窗口与每头2×2 attention矩阵，保留100个patch输出。图的英文caption、源码核对及生成说明见[图说明](figures/d256_w2_architecture_v1.md)。类别权重现已冻结为[1,5,2,4.762615859938208]，图中使用通用class-weighted CE标注，架构不变。

## 2026-12-06：类别损失权重搜索已完成

本轮按三个seed的 **fold9 validation Macro-F1均值**，选定 **Normal/CD/STTC/HYP = [1,5,2,4.762615859938208]**（HYP保留精确训练比例9249/1942）。D256 W2架构和其余超参保持不变。最终权重ID为 `weights_5a508720514921fd`，详见[最终报告](results/patch25_v10_w2_loss_weight_search/final_report.md)、[冻结选择](results/patch25_v10_w2_loss_weight_search/selection.json)及[多seed汇总](results/patch25_v10_w2_loss_weight_search/finalist_seed_summary.csv)。

| Seed | 最佳epoch | 实际训练epoch | Validation Macro-F1 | 本地best checkpoint |
| --- | ---: | ---: | ---: | --- |
| 42 | 19 | 31 | 0.5116218680 | [seed42](results/patch25_v10_w2_loss_weight_search/trials/weights_5a508720514921fd_seed42/best.pt) |
| 43 | 9 | 21 | 0.4694054927 | [seed43](results/patch25_v10_w2_loss_weight_search/trials/weights_5a508720514921fd_seed43/best.pt) |
| 44 | 3 | 15 | 0.4677580208 | [seed44](results/patch25_v10_w2_loss_weight_search/trials/weights_5a508720514921fd_seed44/best.pt) |
| 均值 ± 样本标准差 | — | — | **0.4829284605 ± 0.0248628692** | 保留全部三个seed，不挑最好seed |

原频率比例 `[1,6.68763557483731,5.674233128834356,4.762615859938208]` 的验证均值±样本标准差为 **0.4799955645 ± 0.0099116568**。本轮均值高 **0.0029328960（0.2933个百分点）**，但seed43和44低于各自原基准、标准差更大。遵循事先约定的均值规则选择新权重；这些结果不能证明稳定或显著提升。fold9已用于模型超参和权重的适应性选择，以上均为验证结果，**尚未进行新模型的fold10或外部测试**。

已完成18个精确权重组合：Normal固定1；CD取2、5、9249/1383；STTC取2、5、9249/1630；HYP取2、9249/1942。所有异常权重严格大于1，不含全1对照。原比例三个seed已核验配置/数据/协议/checkpoint身份后只读引用，未重训或改写；其余17组各新训seed42。全部18组的seed42排名前2为新权重和原比例，因此仅为新权重补seed43/44，实际 **19次新训练、602个新epoch，另有3次复用结果，共22条记录**。最终比较前2与原基准的并集，按三个seed均值选择，样本标准差使用ddof=1。D128 cap5和其他已完成实验不混入本轮。

固定：D256、100patch＋CLS、窗口2、两层encoder、4heads、FFN2048、dropout0.3、CNN＋SE、位置编码、单向CLS、CLS＋Max、AdamW lr3e-4/weight_decay0.01、batch64、BF16、100epochs上限、patience12、min_delta1e-4、8CPU/0workers。每个新trial从头初始化，普通shuffle；无新增scheduler、增强、balanced sampler或梯度裁剪。每个候选使用自己的实际权重；`class_weights.json`仅为训练计数/原始比例审计，实际损失权重在各trial配置中。

数据沿用既有归一化PTB-XL folds1–8训练（14204条）、fold9验证（1787条），patient/record划分核验不变。checkpoint选择严格取最高普通四类等权validation Macro-F1；patience仅在相对参考值提升超过min_delta时重置。所有晋级和最终选模均只用fold9。本轮未读取或运行fold10、Chapman、Georgia测试数据或指标。

作业步骤 **3646472.7** 在现有A100 Small节点 **v330-001** 运行，父分配 **3646472** 保留。实际 **2026-12-07 01:28:00–02:07:22 UTC（12月6日19:28:00–20:07:22 America/Chicago）**，耗时 **39分22秒**，Slurm **COMPLETED，退出0:0**。Python于01:29:31 UTC开始，首trial于01:30:45 UTC开始，搜索于02:07:10 UTC完成；无失败训练或重试。启动时18组GPU加权CE检查通过，最大手算误差2.38419e-07，原模型检查和基准初始化核验通过。此前35–60分钟的估计已由实际完成时间替代。

完成核验 **PASS**：独立重算18组候选、19个history/602epochs、strict-best/patience、每epoch实际类别权重归约总量、同seed初始模型、seed42排名与晋级、三seed均值/样本标准差；七份源码快照、计划/各trial/最终报告身份及远端19个best checkpoint哈希一致；本地选中3个best哈希及原基准3个引用哈希均匹配。见[完成核验](results/patch25_v10_w2_loss_weight_search/completion_validation.json)及[独立审查日志](logs/v10_w2_loss_weight_search_independent_final_review_20261206.log)。全部非checkpoint结果、配置、reference、history、check、source快照及执行日志已同步本地；本地保存选中三个best，所有last及未选中best保留远端。本聊天完成跟踪d256已暂停，避免重复通知；搜索及交付均已完成。

主程序 `search_patch25_v10_w2_loss_weights.py` SHA256：`4315be406f0c04d9a57bf6fc6bdaab1e942e5486465bd1e231950a50d20c13f7`；Bash入口 `search_patch25_v10_w2_loss_weights.slurm` SHA256：`e0d53629885b83970a13236077995af5265b1f533ac3951ee29ff4146634072a`；搜索指纹：`8179c26430e8d9d10a372714d87cdbf1f29903df24bb9ca2f413e49b2c9ea571`。环境为Python3.11.18、PyTorch2.8.0+cu126、CUDA12.6、cuDNN91002、NumPy2.2.5、scikit-learn1.9.1、A100-PCIE-40GB。主审计为 `logs/v10_w2_loss_weight_search_2026-12-06.log`，实际命令和全部环境见执行日志及search_plan.json。

以下为历史复现入口；本轮已完成并冻结，**不要再次提交或resume**：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash search_patch25_v10_w2_loss_weights.slurm --on-allocation 3646472
```

## 2026-12-06：验证集分轮超参数搜索已完成，保留原默认配置

用户要求 **只用validation Macro-F1选超参数** 的分轮搜索已经完成。本节方案替代下方此前12组随机搜索建议；基于主模型D256 W2未封顶类别加权，共完成19个不同配置、23次训练和593个epoch。正式作业步骤 **3646472.6** 于 **2026-12-06 08:00:29–08:36:20 UTC（02:00:29–02:36:20 America/Chicago）** 在现有A100节点 `v330-001` 运行，耗时 **35分51秒**，Slurm状态COMPLETED、退出码0:0，父分配3646472保留。

按三个seed的fold9验证Macro-F1均值，最终选择 **`lr=0.0003, weight_decay=0.01, dropout=0.3, feedforward=2048`**，即原默认配置，配置ID为 `cfg_8297a439ab5f4435`。D256、窗口2、两层encoder、4heads、CLS＋Max及未封顶类别权重均保持。结果见 [最终选择](results/patch25_v10_w2_weighted_search/selection.json)、[两候选多seed汇总](results/patch25_v10_w2_weighted_search/finalist_seed_summary.csv) 和 [全部trial验证排行榜](results/patch25_v10_w2_weighted_search/leaderboard.csv)。

| 最终配置seed | 最佳epoch（fold9选择） | Validation Macro-F1 | 本地best checkpoint |
| --- | ---: | ---: | --- |
| 42 | 23 | 0.4913184114 | [seed42](results/patch25_v10_w2_weighted_search/trials/cfg_8297a439ab5f4435_seed42/best.pt) |
| 43 | 6 | 0.4757783691 | [seed43](results/patch25_v10_w2_weighted_search/trials/cfg_8297a439ab5f4435_seed43/best.pt) |
| 44 | 12 | 0.4728899130 | [seed44](results/patch25_v10_w2_weighted_search/trials/cfg_8297a439ab5f4435_seed44/best.pt) |
| 均值 ± 样本标准差 | — | **0.4799955645 ± 0.0099116568** | 保留全部三个seed |

另一候选 `lr=0.0003, weight_decay=0.05, dropout=0.4, feedforward=512`（`cfg_afff05395cea14c7`）的seed42/43/44分别为0.4918216596、0.4709074012、0.4744133225，均值±样本标准差为0.4790474611±0.0112008027。它在seed42略高，但按预先规定的三seed均值，原默认配置高0.0009481034（约0.095个百分点）而被选中；这只是描述性差异，未做显著性检验，也不构成确定性能提升的结论。最终未选择单个最优seed，未评估ensemble，未进行任何候选的fold10或外部测试。

完成核验通过：独立重算所有阶段候选和晋级、全部19配置的最终前2、23次训练的最佳epoch和patience规则及三seed均值/样本标准差；原配置seed42重跑35轮的所有训练/验证数值指标（时间除外）与旧版逐值相同。6份冻结源码、搜索/各trial身份、最终报告校验和、远端全部23个best checkpoint及本地选定3个best checkpoint均匹配。核验记录见 [完成校验](results/patch25_v10_w2_weighted_search/completion_validation.json) 和 [独立复核日志](logs/v10_w2_weighted_search_independent_final_review_20261206.log)。全部配置、history、selection、检查、源码和执行日志已同步；本地保存选定3个best，其他best及所有last仍完整保留远端。尚未进行新模型测试评估。

提交前AST、Bash语法和独立审查通过；GPU实测基准初始张量完全一致、logits误差0，参数量2,868,773；FFN2048/512/1024三种合成变体均通过局部窗口隔离、CLS全局读取、有限梯度和加权损失核对，手算与实际损失误差均为0。实际encoder维度为 `[B,101,256]`，patch为 `[B,100,256]`。检查记录见 `results/patch25_v10_w2_weighted_search/check.json`；搜索身份为 `cc22c216268022f041dd2d1672e8bc6c1e59eba8f38dbd4204ab8dbba4aa06e4`。

保留启动检查失败历史：步骤3646472.4（07:54:44–07:55:05 UTC）和诊断步骤3646472.5（07:57:26–07:57:46 UTC）均在合成损失检查处退出，未开始任何超参训练。原因是PyTorch2.8的整数标签CE内部使用BF16 log-softmax后再FP32加权归约，原检查提前把logits转换为FP32，比较了不同精度路径。仅修正合成手算参考式，原 `1e-5` 阈值、正式训练损失和全部搜索协议保持不变；FP32/FP64对照差异仍保存。依据：[PyTorch v2.8原生实现](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/LossNLL.cpp#L604-L610)。旧源码、诊断源码和两次失败日志均保留在 `logs/v10_w2_weighted_search_failed_start_3646472_4/` 及同前缀日志中。

正式主程序SHA256为 `ccdf8bbabb35a392c19c3962f91d005a4f181fc23d1e42dba631753bd0c04185`，提交脚本为 `a791fcb215ccfa421dd80831e0b03214ff68633cbbc77e6a8e479ff726473bef`。实际环境为Python3.11.18、PyTorch2.8.0+cu126、CUDA12.6、cuDNN91002、NumPy2.2.5、scikit-learn1.9.1、NVIDIA A100-PCIE-40GB。完整依赖校验和与环境见 `search_plan.json` 和 `source_snapshot/`。本聊天每10分钟完成跟踪已确认正常结束；最终报告、三个选定checkpoint及审计记录已保存，跟踪任务d256现已暂停以避免重复通知。

| 阶段 | 候选与晋级 | 新训练数 |
| --- | --- | ---: |
| R1 | lr `[1e-4,3e-4,1e-3]` × weight_decay `[0.001,0.01,0.05]`；dropout0.3、FFN2048；按fold9 Macro-F1保留前2组 | 9 |
| R2 | 对R1前2组分别试dropout `[0.1,0.2,0.3,0.4]`，其余保持；0.3配置复用本次R1结果；按fold9保留前2组 | 6 |
| R3 | 对R2前2组分别试FFN `[512,1024,2048]`；2048复用本次既有结果 | 4 |
| 多seed复核 | 从全部19个已完成seed42配置中按fold9选前2组，各补seed43/44；按3seed验证Macro-F1均值选最终配置，报告样本标准差，不挑最好seed | 4 |

最多19个不同配置、23次训练；本次重跑当前默认配置作为基准，不导入旧实验的测试分数或训练结果排名。R2/R3仅去重本次已经完成的相同配置。保留全部阶段的候选，最终初筛不排除前轮历史最优。所有新trial从头训练，只有同一trial意外中断后用 `--resume` 恢复其模型/优化器/RNG/进度；共用seed、训练数据及训练预算。

固定：D256、100patch＋CLS、窗口2、两层encoder、4heads、CNN＋SE＋位置编码＋单向CLS、CLS＋Max、batch64、AdamW、BF16、100epochs上限、patience12、min_delta1e-4、无scheduler/额外增强。训练权重 `[1,6.68763557483731,5.674233128834356,4.762615859938208]` 只按训练标签计算，不封顶。dropout候选同时用于encoder及分类头。普通四类等权Macro-F1用于验证checkpoint、早停、阶段晋级和多seed最终选择；训练CE有类权重，验证CE/指标无类权重。

数据只加载既有归一化的 `train.npz`（folds1–8，14204条）和 `validation.npz`（fold9，1787条），沿用预处理并核验manifest、normalization stats身份、类顺序、folds与patient/record隔离。搜索入口没有test/external评估阶段，搜索不打开fold10或外部信号/标签/预测。最终配置先冻结；本次任务交付搜索结果，后续测试评估单独进行。此前已参考测试分数进行架构采用的开发历史仍需保留，不能将本轮结果称为全新盲测。

主程序 `search_patch25_v10_w2_weighted.py`；唯一Bash/Slurm提交入口 `search_patch25_v10_w2_weighted.slurm`。结果目录 `results/patch25_v10_w2_weighted_search/`，每trial保存配置、history、best/last、selection；阶段计划/决策、进度、验证排行榜和最终多seed汇总保存到该结果根目录。源码快照、校验和、运行环境、资源、命令、作业号、开始/结束/错误/退出均保留；日志使用 `logs/v10_w2_weighted_search_*` 前缀，主审计为 `logs/v10_w2_weighted_search_2026-12-06.log`。旧模型、源码与冻结产物不修改。

复用已有A100 Small分配3646472/v330-001，8CPU，Mosaic环境，单次Slurm步骤预留4小时，父分配保留。提交时估计45–90分钟；实际各trial经17–35个epoch早停，共593个epoch，在35分51秒内完成。以下为原始提交命令，已完成目录保持冻结；无需再次提交。同一未完成运行才使用 `--resume`，原程序会核对不可变搜索身份。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash search_patch25_v10_w2_weighted.slurm --on-allocation 3646472
# 仅在原步骤已经结束且同一搜索需要恢复时，添加 --resume。
```

## 2026-12-06：恢复D256加权版为主模型；超参数搜索建议

用户在比较D128上限5实验后，明确决定采用 **D256＋窗口2＋类别加权（未封顶）** 作为主模型。当前基准为 `patch25_v10_w2_weighted_seed42`，最佳模型 [best.pt](results/patch25_v10_w2_weighted_seed42/w2_seed42/best.pt) 由fold9选择于epoch23，验证Macro-F1为0.4913184114，SHA256为 `3139167a64e692ce610c756c3a35134dd0701d4d5721568b235b8aba7b2be31b`。D128 cap5保留为已完成的对照实验，下方为历史记录。此次仅更新采用决定并提供搜索建议，尚未启动超参搜索、修改训练代码或提交新作业。

固定基准结构：两层CNN＋SE，100×256个patch特征，加位置编码和CLS后101×256；两个encoder、4heads、FFN2048、固定窗口2、单向CLS全局读取、CLS＋Max pooling。训练类别权重按folds1–8的标签计数，Normal/CD/STTC/HYP依次为 `[1.0, 6.68763557483731, 5.674233128834356, 4.762615859938208]`，不封顶；普通shuffle，不另加balanced sampler。

建议先固定结构与损失定义，搜索下表前三项；候选范围是针对本项目的有限预算建议，不代表已验证的最优值。

| 优先级 | 参数 | 当前值 | 建议候选 | 目的 |
| --- | --- | --- | --- | --- |
| 首轮 | AdamW学习率 | 3e-4 | 1e-4、3e-4、1e-3 | 调整更新步长与收敛情况 |
| 首轮 | weight decay | 1e-2 | 1e-3、1e-2、5e-2 | 调整权重衰减强度 |
| 首轮 | dropout | 0.3 | 0.1、0.2、0.3、0.4 | 调整正则化；encoder与分类头共用一个候选值 |
| 可选第二轮 | FFN隐藏维度 | 2048 | 512、1024、2048 | 在D256不变时比较2/4/8倍FFN宽度 |
| 可选第二轮 | attention heads | 4 | 4、8 | 每头64/32维，均整除256 |
| 可选第二轮 | batch size | 64 | 32、64、128 | 改变梯度估计与每epoch更新次数；首轮固定64 |

建议的小规模方案：三项首轮候选共有36种组合，预先记录随机搜索种子和候选列表，包含当前基准并抽取11个不同组合，共12组。初筛各用seed42从头训练，仍用最多100epochs、patience12、min_delta1e-4；排序指标仅为fold9普通Macro-F1。前三组各补seed43/44，以三个seed的验证Macro-F1均值选择最终超参数，并报告波动；seed不是可择优搜索的参数。若新入口与原实现的基准等价核验通过，可复用原seed42基准结果，否则重跑基准并说明原因。FFN/heads/batch属于可选扩展，不计入首轮12组预算。层数、CNN kernel/stride、patch数、宽度D256、窗口2、权重公式、CLS连接及pooling本轮建议固定；权重指数/上限若再研究，应单独安排损失消融。

数据协议：folds1–8训练，fold9调参和选checkpoint；冻结最终选择后才统一评估PTB-XL fold10、Chapman-Shaoxing与Georgia，搜索过程不生成或读取候选的test分数。最终报告固定配置的各seed结果及均值/标准差，不选择测试表现最好的seed。既有测试结果已经参与此前架构采用决定，因此后续报告仍需说明探索性开发历史；本轮只用fold9不能将已查看的测试集恢复为完全独立的确认集。

实现检查：现有 `train_patch25_transformer_v10_w2_weighted.py` 虽提供lr/wd/batch等CLI，但第173–177行及551–556行锁定旧配置和输出目录，不能直接用其CLI执行搜索；dropout/FFN/heads/layers在 `patch25_transformer_v10.py` 第121–130行固定。正式执行时应复用数据/训练/评估模块，增加一个职责清晰的搜索主入口及Bash/Slurm提交脚本，将候选配置、seed、数据身份、环境/源码哈希、job、训练进度、错误与选择规则写入独立trial记录；已完成实验保持冻结。本轮不提供可运行搜索命令，避免将建议误写为已实现/已执行。

方法依据：[Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html)支持将随机搜索作为有限预算基线；[scikit-learn模型选择说明](https://scikit-learn.org/stable/modules/cross_validation.html)说明验证集调参与最终测试应分离。具体候选范围和12组预算为本项目建议。

---

# V11：D128窗口2，类别损失权重封顶5（已完成对照实验）

## 2026-12-06：主模型修订、训练和全部测试已完成

用户在完成D256 W2加权版与V0比较后，曾要求特征宽度改回128，且类别损失权重最多为5。当轮模型修订为 **D128＋窗口2＋类别加权（上限5）**，实验标识 `patch25_v11_w2_cap5_seed42`。已完成原A100上的重训、三个测试集评估及七模型比较；旧D256源码、checkpoints及结果保留。此对照的 [epoch11最佳模型](results/patch25_v11_w2_cap5_seed42/w2_seed42/best.pt) 和 [config.json](results/patch25_v11_w2_cap5_seed42/w2_seed42/config.json) 均保留；最新主模型采用决定见本文顶部。

### 两项修改与固定结构

仅将上一版D256的embedding宽度改成128，并对训练损失权重封顶。输入继续为归一化12×2500、500Hz、前5秒；两层CNN为12→64（k51/s25/p25）→128（k7/s1/p3），每层BN/GELU，第二层后接SE。输出100×128，加正弦位置编码及可学习CLS后，encoder实际输入101×128；两个串联encoder、4heads（每头32维）、FFN2048、pre-LN、dropout0.3、固定窗口2和单向CLS沿用。CLS仍可读取全部patch，patch不能读取CLS；两层相同窗口边界，无shift。CLS＋Max汇总为256维，分类头隐层仍为128，输出四类。A100实测参数量 **1,321,237**，比上一D256的2,868,773减少 **53.94%**。两个相邻token的局部路径支持范围仍为226采样点/452ms，不包含SE或CLS全局依赖。

模型在一个新主程序内使用小型adapter复用冻结V7的D128层定义，并显式应用冻结V10的注意力mask。该模型不是原V7全局注意力的直接重训。旧V7、V10及数据/评估辅助模块不修改。

### 权重定义与数据协议

`w_c = min(N_Normal / N_c, 5)`；Normal基准为1，封顶后不再重新缩放。只使用PTB-XL folds1–8实际训练标签计数，同时保存原始比值与最终权重。正式作业已核对实际训练标签，计数如下：

| 类别 | 训练样本数 | 原始Normal/类别比值 | 最终训练损失权重 |
| --- | ---: | ---: | ---: |
| Normal | 9249 | 1.000000 | 1.000000 |
| CD | 1383 | 6.687636 | 5.000000 |
| STTC | 1630 | 5.674233 | 5.000000 |
| HYP | 1942 | 4.762616 | 4.762616 |

CD与STTC权重达到上限；HYP保持原比值。封顶后各类总加权样本量不再完全相等。训练仍采用按batch目标权重和归一化的加权交叉熵，普通shuffle，不叠加balanced sampler。fold9按普通Macro-F1选择best/早停，冻结后评估PTB-XL fold10、Chapman-Shaoxing、Georgia；测试指标不做类别加权。主分析沿用1798/8795/8486条，Georgia同一规则排除58条全零指示记录。

从seed42重新初始化；batch64、AdamW lr3e-4、weight_decay0.01、BF16、最多100epochs、patience12、min_delta1e-4、8CPU/0workers保持，无新增调度器、梯度裁剪或数据增强。不会加载D256模型参数继续微调。宽度与权重上限同时改变，因此与上一版的差异不能归因于其中单独一项。

### 比较、产物与复现入口

主要对照为上一版D256 W2未封顶加权模型；同时复用D256 W2未加权、原V7、V0 with-PE、BiLSTM和ResNet的冻结预测。不重训或重复推理这些旧模型。七模型在三个相同cohort上报告Macro-F1及新模型−各参考的配对差值，1000次共享bootstrap（PTB/Chapman按患者，Georgia按记录），并保存各类precision/recall/F1。正式summary39行、classwise84行。实验是已看过测试结果后的单seed探索性修订，区间不含重训波动，未做多重比较校正。

新主程序 `train_patch25_transformer_v11_w2_cap5.py`，Bash/Slurm入口 `train_patch25_transformer_v11_w2_cap5.slurm`，结果位于 `results/patch25_v11_w2_cap5_seed42/`，候选在 `w2_seed42/`。日志位于既有 `models/logs/`；主审计文件 `v11_w2_cap5_2026-12-06.log`。代码快照、原始/截断权重、环境、配置、model/loss检查、history、best/last、selection、预测和报告均保存。使用原A100 Small分配3646472、v330-001、8CPU，父分配保留；一次必要D128 shape/窗口隔离/CLS方向/Max排除CLS/BF16有限梯度和封顶loss检查集成在正式运行中，使用随机状态保护，不读取测试波形。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch25_transformer_v11_w2_cap5.slurm --on-allocation 3646472 --stage all
# 仅在原步骤已结束且需要继续时，沿用入口添加 --resume。
```

### 实际作业、检查与选模

Slurm步骤 **3646472.3 / ecg_v11_w2_cap5** 于 **2026-12-06 01:26:26—01:32:09 America/Chicago**（07:26:26—07:32:09 UTC）完成，耗时5分43秒，COMPLETED、退出0:0，无失败/重试。节点v330-001、A100-PCIE-40GB、8CPU；Python3.11.18、torch2.8.0+cu126、CUDA12.6、cuDNN91002、NumPy2.2.5，Mosaic环境沿用。父分配3646472继续保留。

D128实测CNN `[2,100,128]`、encoder `[2,101,128]`、logits `[2,4]`；跨窗扰动误差0，同窗token响应0.926813，CLS全局响应0.019776，Max排除CLS及BF16反向有限梯度均通过。权重公式/封顶检查及手算CE通过，最大梯度误差1.49e-8，CE实际为FP32；检查保存于 `check.json`，随机状态恢复、不读取ECG测试数据。日志保留PyTorch nested-tensor关闭提示（pre-LN导致）和memory-efficient attention反向非确定性提示；固定seed不承诺GPU重跑逐位一致。

训练23轮后patience早停。只按 **fold9验证Macro-F1=0.4758260712** 选定 **epoch11**；07:30:26 UTC冻结后开始新测试推理。最佳checkpoint SHA256：`cd6eaddcfc1871c7ce4ae9b76fef213eed0a6df112d8eb904c4eff0174ba0d87`。新trainer SHA256：`31ad3a5f855c861e1448fabf9cf16ab29132f5e6b8049c0ebfd42e4930348202`；launcher：`eeb02d31f0908b43e6f9f21d130b780300ff5b6d0005a5cbe6202688cb059043`。V7层定义及V10 mask仍为既有冻结版本，十份来源快照及SHA记录在config/source_snapshot。

### 三个测试集Macro-F1

| 模型 | PTB-XL fold10 | Chapman-Shaoxing | Georgia主分析 |
| --- | ---: | ---: | ---: |
| BiLSTM | 0.417938 | 0.418811 | 0.407022 |
| ResNet | 0.438848 | 0.413493 | 0.408694 |
| 原V0 | 0.467736 | 0.425202 | 0.451907 |
| 原V7 | 0.449179 | 0.443409 | 0.455804 |
| D256 W2，未加权 | 0.451112 | 0.429674 | 0.441098 |
| 上一版D256 W2，权重未封顶 | 0.479124 | 0.429477 | 0.452743 |
| **本版D128 W2，权重上限5** | **0.464833** | **0.418582** | **0.477463** |
| 本版−上一D256加权版 | −0.014291 | −0.010894 | +0.024720 |
| 上述差值95%配对bootstrap区间 | [−0.040035, 0.010054] | [−0.021591, 0.000841] | [0.012818, 0.034898] |

相比上一版，PTB-XL/Chapman下降约1.43/1.09个百分点，Georgia提高2.47个百分点；前两项差值区间包含0，Georgia差值区间下界大于0。Georgia点估计为此表七模型最高，其对六个参考模型的描述性配对区间均高于0。这不是跨所有测试集的一致改善。相比两benchmark，PTB/Georgia均高于两者；Chapman略低于BiLSTM0.000229、略高于ResNet0.005090，与这两者的差值区间均包含0。当前模型相对V0三集差值为−0.002903/−0.006619/+0.025556；只有Georgia的描述性区间完全高于0。

### 类别变化与结果复核

以下为本版相对上一D256加权版的 **每类F1差值，单位：百分点**：

| 类别 | PTB-XL fold10 | Chapman-Shaoxing | Georgia |
| --- | ---: | ---: | ---: |
| Normal | −3.39 | −3.61 | −2.41 |
| CD | −3.00 | +5.23 | +8.98 |
| STTC | +2.67 | −4.05 | +0.59 |
| HYP | −1.99 | −1.92 | +2.72 |

Georgia的CD召回率由36.68%升至56.55%，CD F1由0.35856升至0.44840，是该集提升的主要部分。Normal召回率在PTB/Chapman/Georgia从64.88%/66.79%/53.45%变为58.03%/60.24%/48.48%；因此这次联合修改并没有自动恢复Normal召回率，不能将所有类别改善或全部变化归因于权重封顶。完整每类precision/recall/F1、support、预测数量及对D256加权版差值见 `classwise_metrics.csv`。

独立静态审阅及正式检查通过；报告有39条汇总与84条分类指标，七模型在各cohort的记录、标签和分组一致，旧Macro-F1重算匹配既有metrics。各组bootstrap单位为1604名PTB患者、8795名Chapman患者和8486条Georgia记录，seed10042/10043/10044。PNG已目视检查，七模型标签、三cohort标题、区间及注释完整可读。

远端完整结果：`/work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v11_w2_cap5_seed42/`；对应结果已同步本项目 `models/results/patch25_v11_w2_cap5_seed42/`，包含best.pt、三个预测cache、配置/计数/检查/源码/history/selection/评估记录、summary.json/csv/png/pdf、classwise_metrics.csv。last.pt（恢复训练）留在远端。日志 `logs/v11_w2_cap5_compute_3646472_3_20261206T072626Z_667899.log` 保存实际命令/环境/进度/退出；配套submission/completion/source_inspection及主审计日志均位于同目录，历史结果未覆盖。

---

# V10 W2：训练集频率加权交叉熵实验

## D256版本原始采用记录（2026-12-06；最新采用与搜索建议见顶部）

当时确定后续实验、模型解释及论文以 **D256＋窗口2＋类别加权 CNN–Transformer** 为主模型，内部实验标识保持 `patch25_v10_w2_weighted_seed42`。结构为两层CNN＋SE，100个256维patch，加位置编码和CLS，两个固定窗口2的Transformer encoder，单向CLS全局读取，CLS＋Max pooling，四类预测；窗口不移位。训练使用类别权重 `[1.0, 6.68763557483731, 5.674233128834356, 4.762615859938208]`，顺序为Normal/CD/STTC/HYP。

当前可复用模型为 [w2_seed42/best.pt](results/patch25_v10_w2_weighted_seed42/w2_seed42/best.pt)，由fold9验证Macro-F1选择的epoch23 checkpoint，SHA256为 `3139167a64e692ce610c756c3a35134dd0701d4d5721568b235b8aba7b2be31b`。配置见 [config.json](results/patch25_v10_w2_weighted_seed42/w2_seed42/config.json)，训练与评估入口见 [主程序](train_patch25_transformer_v10_w2_weighted.py)及 [提交脚本](train_patch25_transformer_v10_w2_weighted.slurm)。测试Macro-F1为PTB-XL fold10 **0.479124**、Chapman-Shaoxing **0.429477**、Georgia **0.452743**。

本次确认记录用户在看到既有测试结果后的模型采用决定；checkpoint仍由fold9选择。后续报告保留这一探索性选择过程、已有对照结果及少数类召回率与Normal召回率的取舍。本次仅记录采用决定，不触发重训，也不改写冻结的配置、权重、selection或评估产物。

### 2026-12-06：主模型与V0的结构和既有测试结果比较

V0指原始 **CNN-transformer（overlapped patch + pos）**，对应 `results/cnn_transformer_nope_seed42/pe_control/` 的with-PE评估，原checkpoint SHA256 `80e40325685ca0fe50e8f7880fd9860f5a2111490bc5e08b6e7791dd169bd146`；不使用该父目录的noPE模型替代V0。两者共同骨架为CNN/BN/GELU＋SE → CLS及正弦位置编码 → Transformer → 拼接汇总 → 四类MLP。

| 项目 | V0 | 当前D256 W2 weighted |
| --- | --- | --- |
| 第一层卷积 | 12→80，kernel32/stride16/padding16 | 12→64，kernel51/stride25/padding25 |
| 第二层卷积 | 80→160，kernel7/stride1/padding3 | 64→256，kernel7/stride1/padding3 |
| patch特征，不含CLS | 157×160 | 100×256 |
| encoder实际输入，含CLS | 158×160 | 101×256 |
| Transformer深度/heads/FFN | 4层/5heads/2560 | 2层/4heads/2048 |
| patch注意力 | 全局，patch和CLS双向读取 | 固定相邻2-token窗口；patch不能读取CLS |
| CLS读取范围 | 全部tokens | 全部tokens |
| 汇总 | CLS＋Mean | CLS＋Max |
| 训练交叉熵 | 无类别权重 | 训练频率反比权重1/6.6876/5.6742/4.7626 |
| 参数量 | 3,882,585 | 2,868,773（减少26.11%） |

两个CNN局部支持范围的内部位置分别为128采样点/256ms与201采样点/402ms；当前窗口2在局部路径上联合226点/452ms。该描述不包含SE和CLS的全局信息依赖，不能当作整个网络严格的感受野。两者是同一CNN–Transformer框架下的不同设计；此次比较同时改变了多个因素，不能把全部性能差异单独归因于窗口2或类别加权。

| 测试集 | V0 Macro-F1 | 当前主模型 Macro-F1 | 当前−V0，百分点 |
| --- | ---: | ---: | ---: |
| PTB-XL fold10 | 0.467736 | 0.479124 | +1.1388 |
| Chapman-Shaoxing | 0.425202 | 0.429477 | +0.4275 |
| Georgia主分析 | 0.451907 | 0.452743 | +0.0836 |

复用两者既有冻结metrics和预测缓存，未重训或重复推理。已逐字段核验三个缓存的record_id、y、groups、primary的dtype/shape及数据字节完全一致，主分析样本量1798/8795/8486（Georgia原缓存8544条，其中58条由同一primary mask排除）。当前主模型点估计均略高，Georgia近乎持平；此次只比较现有点估计，未新增V0对当前模型的配对bootstrap或多seed实验，不据此宣称统计显著或稳定优于V0。现有五模型summary保持原样，V0补充比较保存在本节及同一实验审计日志。

## 2026-12-05：加权训练与三个测试集评估已完成

用户要求在刚完成的 **V10 D256、窗口2** 模型上，按照异常类别相对Normal的训练样本数量增加少数类损失权重。本轮只改变训练交叉熵的类别权重；复用 `patch25_transformer_v10.py` 的window2，100个patch×256维、两层encoder、单向CLS、CLS+Max，2,868,773参数。既有未加权W2、V7、BiLSTM和ResNet的源码、模型与结果保留。新训练从seed42重新初始化，与未加权W2保持相同初始化和shuffle，不从旧best继续微调。

### 权重来源与定义

正式作业只读取PTB-XL **folds1–8 train.npz 的y** 计算类别数，核验类别顺序、fold和既有数据来源。fold9与测试集不参与权重计算；不重新归一化，不完整扫描或哈希波形。实际训练标签已核对，计数与既有W2日志完全一致：

| 类别 | 训练记录数 | 占训练集 | 比Normal少多少条 | 权重 N_Normal / N_class |
| --- | ---: | ---: | ---: | ---: |
| Normal | 9249 | 65.12% | 0 | 1.000000 |
| CD | 1383 | 9.74% | 7866 | 6.687636 |
| STTC | 1630 | 11.48% | 7619 | 5.674233 |
| HYP | 1942 | 13.67% | 7307 | 4.762616 |

N=14204。Normal权重设为1；越少的类别相对权重越高。使用PyTorch `cross_entropy(weight=w, reduction="mean")`：每个batch的损失为加权逐样本负对数概率之和除以该batch目标类别权重之和。Epoch加权loss按对应权重分母汇总，避免简单对batch均值平均。仅训练优化器使用加权loss；validation/test仍报告普通交叉熵、未经类别加权的Macro-F1。没有同时过采样、focal loss或额外增强。

### 固定训练与比较协议

原W2训练设置沿用：seed42、batch64、AdamW lr3e-4/wd0.01、BF16、无scheduler/梯度裁剪、最多100epochs、patience12、min_delta1e-4、8CPU/0workers。folds1–8训练，fold9按最高Macro-F1选best和早停，冻结后在 **fold10 test、Chapman-Shaoxing及Georgia** 统一评估。主分析1798/8795/8486条，Georgia排除58条既定全零指示记录。

主要对照为未加权D256 W2；同时报告V7、BiLSTM和ResNet既有冻结预测，均不重训或重复推理。总Macro-F1及新加权模型−各对照的差值采用1000次共享bootstrap；PTB/Shaoxing按患者，Georgia按记录；附四类precision/recall/F1点估计，观察异常类改善与Normal表现。BiLSTM/ResNet原训练调度与Transformer不同，不把差异只归因于结构。本轮由已查看的测试成绩启发，属于单seed探索性实验；区间描述固定模型的测试抽样波动，不含重训波动，未进行多重比较校正。

### 复现入口与产物

单个主程序 `train_patch25_transformer_v10_w2_weighted.py`，Bash/Slurm入口 `train_patch25_transformer_v10_w2_weighted.slurm`；直接复用冻结V10模型及训练/评估辅助模块，不新增模型定义副本。结果 `results/patch25_v10_w2_weighted_seed42/`，候选在 `w2_seed42/`；类别权重、源代码快照、环境、配置、history、best/last、selection、预测、summary与执行日志保留。审计日志 `logs/v10_w2_weighted_2026-12-05.log`。

已使用已有A100 Small分配3646472、v330-001、8CPU完成计算；未取消父分配。复用同源码、同环境的既有V10模型GPU检查；新加权损失通过手算公式、权重同比缩放不变性、反向梯度与有限值检查，最大梯度误差2.98e-8，BF16 autocast下CE实际计算为FP32。检查没有读取测试标签/波形，也没有消耗训练随机数。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch25_transformer_v10_w2_weighted.slurm --on-allocation 3646472 --stage all
# 仅在原步骤结束、需要恢复时，沿用入口并添加 --resume。
```

### 正式运行、选模与验证

Slurm步骤 **3646472.2** 于2026-12-05 **23:56:30—23:59:40 America/Chicago**（2026-12-06 05:56:30—05:59:40 UTC）完成，耗时3分10秒，状态COMPLETED、退出0:0。无训练失败或重试。环境为A100-PCIE-40GB、Python3.11.18、torch2.8.0+cu126、CUDA12.6、cuDNN91002、NumPy2.2.5。执行日志保留了PyTorch memory-efficient attention反向的非确定性算法提示：固定seed、初始化与采样设置不等同于保证重跑逐位一致。

训练35轮后按patience12早停；只由fold9选出的最佳checkpoint是 **epoch23，验证Macro-F1=0.4913184114**，原未加权W2为0.44476644。05:59:09 UTC冻结后才开始新模型的测试推理。新模型参数数与未加权W2相同（2,868,773）。测试集不用于本次checkpoint选择。

代码SHA256：trainer `0ea304d8342ad11d2fffaf3aefedd91e3b4ed830eaf40fc387cdb546f950c82a`；launcher `21a04d0b93a5fa116dbbc5e692fca0bd61ccc91354b1f736f029608224be6737`。模型定义仍为下方V10的冻结版本。最佳checkpoint SHA256：`3139167a64e692ce610c756c3a35134dd0701d4d5721568b235b8aba7b2be31b`。

### 所有测试集结果

下表均为四类等权平均的 **测试Macro-F1**，并非验证分数或weighted-F1。加权只用于新模型训练损失。

| 模型 | PTB-XL fold10，n=1798 | Chapman-Shaoxing，n=8795 | Georgia，n=8486 |
| --- | ---: | ---: | ---: |
| BiLSTM | 0.417938 | 0.418811 | 0.407022 |
| ResNet | 0.438848 | 0.413493 | 0.408694 |
| 原V7 | 0.449179 | 0.443409 | 0.455804 |
| D256 W2，未加权 | 0.451112 | 0.429674 | 0.441098 |
| **D256 W2，类别加权** | **0.479124** | **0.429477** | **0.452743** |
| 加权−未加权W2 | +0.028011 | −0.000197 | +0.011645 |
| 上述差值95%配对bootstrap区间 | [−0.001276, 0.058625] | [−0.013906, 0.013420] | [−0.000771, 0.023637] |

新模型在三个测试集的点估计均高于BiLSTM和ResNet；与未加权W2相比，PTB-XL与Georgia提高，Chapman-Shaoxing基本持平。相对原V7只有PTB-XL提高，两个外部集仍较低。对未加权W2的三个差值区间均包含0，因此本次单seed结果不能作为稳定改善的确认。相对BiLSTM，PTB/Chapman/Georgia差值为+0.061186/+0.010666/+0.045721，Chapman差值区间包含0；相对ResNet为+0.040276/+0.015984/+0.044049，三者描述性区间下界均大于0。完整27行点估计及差值区间见summary.csv。

### 类别层面的变化

所有异常类别的召回率点估计都有提高，同时三个数据集的Normal召回率下降。以下为 **加权−未加权W2召回率差值，单位：百分点**：

| 类别 | PTB-XL fold10 | Chapman-Shaoxing | Georgia |
| --- | ---: | ---: | ---: |
| Normal | −17.03 | −16.08 | −21.64 |
| CD | +16.48 | +1.75 | +0.53 |
| STTC | +8.85 | +8.23 | +17.30 |
| HYP | +20.23 | +20.63 | +13.08 |

PTB-XL上CD召回率由25.57%升至42.05%，HYP由27.63%升至47.86%，Normal由81.91%降至64.88%。CD/HYP的F1分别提高0.08836/0.08391；Normal/STTC的F1分别下降0.05477/0.00546。外部结果同样有precision/recall取舍：Georgia的CD召回略升但F1下降0.02900，Chapman的STTC召回上升但F1下降0.00166。因此提高损失权重确实改变了模型对少数类的重视程度，但不保证每一类F1都提高。完整60行每类precision/recall/F1、support、预测计数及相对W2差值见classwise_metrics.csv。

### 结果保存与复核

完整结果位于远端 `/work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v10_w2_weighted_seed42/`，对应文件已同步到本项目 `models/results/patch25_v10_w2_weighted_seed42/`。本地包含best.pt、三个预测cache、配置/源码快照/权重计数/检查证据/history/selection/评估记录、summary.json/csv/png/pdf及classwise_metrics.csv。恢复训练使用的last.pt保留远端。

结果报告核验五模型在三个测试集的record IDs、标签、分组完全一致；PTB为1604名患者，Chapman为8795名患者，Georgia为8486条记录。所有Macro-F1从缓存预测重算后与既有metrics一致，共享bootstrap每个cohort1000次、seed10042/10043/10044；没有重复旧模型推理。检查计数/权重、source与best校验和、report的27行及60行每类结果，且已目视确认PNG标注完整。原始命令、参数、环境、进度和退出记录位于 `logs/v10_w2_weighted_compute_3646472_2_20261206T055630Z_666817.log`；提交、完成状态和独立复核记录分别见同目录 `v10_w2_weighted_submission_2026-12-05.log`、`v10_w2_weighted_completion_2026-12-05.log`、`v10_w2_weighted_2026-12-05.log`。

---

# V10：V7 基础上的 D256 注意力窗口基准

## 2026-12-05：实现、训练与测试已完成

用户要求基于 V7 将100个patch的特征宽度由128改为256，并比较不同patch注意力范围。关于口述窗口含义已发起异步澄清；尚未收到回复时，已向用户说明按**四个独立模型 W1/W2/W5/W10**准备，并增加匹配宽度的 **D256 global（W100）** 对照。没有将四种窗口并行装入同一个模型。原 V7、V0及已有结果只读保留。

### 固定结构和窗口定义

输入已归一化 `[B,12,2500]`，500 Hz、前5秒。第一卷积保持V7的12→64、k51/s25/p25，第二卷积改为64→256、k7/s1/p3；每层BN/GELU、SE reduction8保持。CNN输出 `[B,100,256]`，加CLS后 encoder实际输入为 `[B,101,256]`。保留正弦位置编码及可学习整体缩放、两层串行encoder、4 heads、FFN2048、dropout0.3。CLS与100个patch的逐通道时间Max拼接后为512维，分类头为LN512→Linear512,128→GELU→Dropout0.3→Linear128,4。head隐层128未随embedding加宽。

所有新版本采用相同的单向CLS：CLS query可以读全部patch及自身；patch query不能读CLS，仅能读本窗口patch。两层边界相同，不做shift。这样避免第二层经CLS广播全局信息、使局部注意力限制失效。原D128 V7允许patch读取CLS，所以与旧V7比较同时改变了宽度及CLS连接；**只有D256各窗口与D256global之间是注意力范围对照**，不能声称旧V7到D256global是纯宽度消融。

| 新版本 | 每个patch可读取的patch数 | 窗口数 | CNN与窗口合起来的内部局部支持范围 |
| --- | ---: | ---: | --- |
| W1 | 1（自身） | 100 | 201点，402ms |
| W2 | 2 | 50 | 226点，452ms |
| W5 | 5 | 20 | 301点，602ms |
| W10 | 10 | 10 | 426点，852ms |
| Global | 100 | 1 | 全部patch |

局部范围由 `201+(W−1)×25` 点计算，仅说明内部位置的局部卷积路径；边缘有padding，SE及训练BN仍有更广依赖，不能将其当作整网的严格感受野。W1的patch attention softmax只有一个key，但前面的CNN/SE、后面的CLS/Max仍融合信息。100可被四个局部窗口整除，不需patch padding。实现使用101×101完整布尔mask，不宣称稀疏计算加速。A100 实例化核验：每个版本均为2,868,773可训练参数。

### 数据、训练和评估协议

沿用V7：PTB-XL folds1–8训练、9选模、10测试；三个已有归一化数据集与既定类别Normal/CD/STTC/HYP。固定seed42、batch64、AdamW、lr3e-4、weight_decay0.01、BF16、无梯度裁剪、无调度器、无增强、无类别权重、最多100epoch、patience12、min_delta1e-4。按最高fold9 Macro-F1保存best；各候选训练并冻结后才统一读取测试波形。

保留每个候选的config、history、best/last checkpoint、选择来源及预测。测试为PTB-XL fold10、Chapman-Shaoxing和Georgia；主分析分别1798、8795、8486条，Georgia一致排除58条全零指示记录。以Macro-F1比较所有新模型与原V7，并以D256global作为局部窗口的主要匹配对照。1000次共享分组bootstrap；PTB/Chapman按患者，Georgia因无患者链接仅按记录，报告未经多重比较校正的描述性95%区间。不重复扫描或哈希完整归一化波形。

本轮是单seed探索性实验，旧测试成绩已查看过；不得把复用测试集称为新的独立确认。只有fold9用于checkpoint与候选选择，测试性能用于报告。

### 文件和运行入口

- 模型：`patch25_transformer_v10.py`；单个主程序：`train_patch25_transformer_v10.py`；Bash/Slurm入口：`train_patch25_transformer_v10.slurm`。
- 主结果目录：`results/patch25_v10_seed42/`；候选各在 `w1_seed42/`、`w2_seed42/`、`w5_seed42/`、`w10_seed42/`、`global_seed42/`。
- 总日志：`logs/v10_attention_windows_2026-12-05.log`；提交/计算日志由launcher按job/step和时间单独保存，失败与恢复保留。
- 已复用A100 Small分配3646472，v330-001完成本轮；提交时该节点剩余时间充足。旧3642365仅剩约1小时，因此不放置五版本串行队列。两项分配都保留，不取消。
- 新模型先进行一次必要的无数据检查：shape、参数量、CLS方向、两层跨窗隔离、W100等价、Max排除CLS、训练模式BF16前后向/有限梯度。验证从encoder输入层开始，避免把CNN/SE的依赖误认为attention泄漏。实际检查结果与作业完成状态见下文。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
# 通过已有分配持久启动；入口自行记录命令、环境、代码校验和、job/step和退出码。
bash train_patch25_transformer_v10.slurm --on-allocation 3646472 --windows 1 2 5 10 global --stage all
# 若上一次步骤已结束但任务未完成，沿用同一代码与输出，显式添加 --resume。
```


### A100 检查与正式提交

合成检查步骤 **3646472.0** 在v330-001于2026-12-06 05:27:38—05:29:45 UTC（12月5日23:27:38—23:29:45 America/Chicago）完成，退出0。五版本均通过实际shape/参数/CLS方向/Max排除CLS检查；两层encoder跨窗扰动误差为0，global等价误差为0；训练模式BF16反向传播有限且CNN、CLS和attention梯度非零。检查不读取ECG数据，结果为 `results/patch25_v10_seed42/check.json`。环境：A100-PCIE-40GB、Python3.11.18、torch2.8.0+cu126、CUDA12.6、cuDNN91002、NumPy2.2.5、8 CPU threads。

独立静态审阅通过。源码冻结SHA256：model `4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6`；trainer `4540d1e967743dfcf3da8615334dba837ee469a41ad4da2fca9291dbcb500d63`；launcher `6dbacde1e42a9ff05fda95303f870328a5f5dbc891b7e7a08b74d4520de5c4b5`。正式五版本完整运行已按上述入口提交至同一分配；实际完成状态与测试结果见下节。持久启动同时使用跨登录节点共享锁防止重复训练。


### 正式完成：五个候选与原 V7 的统一测试结果

实际步骤 **3646472.1 / ecg_v10_windows**，节点v330-001，**2026-12-05 23:29:53—23:41:05 America/Chicago（12月6日05:29:53—05:41:05 UTC）**，耗时11分12秒，**COMPLETED 0:0**。五个候选均 `metrics.complete=true`、`model_stage_complete=true`；报告 `summary.complete=true`，45行完整统计。全部候选于05:38:37.607 UTC冻结，首次测试于05:38:37.704 UTC开始，未用测试成绩调整窗口或选择检查点。现有两项A100分配均未取消。

独立复核通过：源码快照、配置fingerprint、best checkpoint SHA及内部选择元数据、完整history、患者/记录配对与预测来源一致；PNG三个面板、标签、数值与区间已目视检查，无裁切。合成检查、训练和评估日志均保留，未发生失败或重试。

| 候选 | 完成epoch | best epoch | fold9 Macro-F1 |
| --- | ---: | ---: | ---: |
| D256 W1 | 26 | 14 | 0.446873839 |
| D256 W2 | 26 | 14 | 0.444766440 |
| D256 W5 | 23 | 11 | 0.446448506 |
| D256 W10 | 31 | 19 | 0.458921999 |
| D256 Global | 23 | 11 | 0.454130234 |

**本轮按fold9选择的是W10**，不是按某个测试集最高值选择。原V7验证Macro-F1为0.4637998293，高于全部新候选。

下表为 Macro-F1 [95% bootstrap CI]，保留6位小数；完整精度见 `results/patch25_v10_seed42/summary.csv`。

| 模型 | PTB-XL fold10 | Chapman-Shaoxing | Georgia主分析 |
| --- | --- | --- | --- |
| 原V7 D128 | 0.449179 [0.418701, 0.476042] | 0.443409 [0.431493, 0.455385] | 0.455804 [0.444460, 0.467421] |
| D256 W1 | 0.435022 [0.406151, 0.461886] | 0.418499 [0.406474, 0.429920] | 0.436869 [0.425579, 0.448096] |
| D256 W2 | 0.451112 [0.423278, 0.476569] | 0.429674 [0.417357, 0.441223] | 0.441098 [0.429693, 0.452061] |
| D256 W5 | 0.436328 [0.408345, 0.464070] | 0.434636 [0.422878, 0.446734] | 0.440211 [0.428973, 0.451358] |
| D256 W10 | 0.429921 [0.402636, 0.457005] | 0.429503 [0.417902, 0.440875] | 0.448601 [0.437648, 0.458792] |
| D256 Global | 0.434551 [0.405962, 0.459536] | 0.460649 [0.448297, 0.473226] | 0.442210 [0.430929, 0.454230] |

配对差值 **新模型−原V7** [95% CI]，单位为Macro-F1（乘100为百分点）；不是两条独立CI相减。

| 模型 | PTB-XL fold10 | Chapman-Shaoxing | Georgia主分析 |
| --- | --- | --- | --- |
| D256 W1 | -0.014157 [-0.039413, +0.011167] | -0.024910 [-0.036456, -0.014001] | -0.018935 [-0.030685, -0.006638] |
| D256 W2 | +0.001933 [-0.023312, +0.029616] | -0.013735 [-0.024716, -0.002418] | -0.014706 [-0.026616, -0.003702] |
| D256 W5 | -0.012851 [-0.037976, +0.011318] | -0.008773 [-0.020475, +0.002543] | -0.015593 [-0.027541, -0.004337] |
| D256 W10 | -0.019258 [-0.048222, +0.009346] | -0.013905 [-0.025921, -0.002313] | -0.007203 [-0.020087, +0.003921] |
| D256 Global | -0.014628 [-0.038262, +0.006805] | +0.017240 [+0.005485, +0.029503] | -0.013594 [-0.025444, -0.001873] |

配对差值 **局部窗口−D256 Global** [95% CI]，单位为Macro-F1（乘100为百分点）；不是两条独立CI相减。

| 模型 | PTB-XL fold10 | Chapman-Shaoxing | Georgia主分析 |
| --- | --- | --- | --- |
| D256 W1 | +0.000471 [-0.024923, +0.029209] | -0.042150 [-0.054348, -0.029156] | -0.005341 [-0.016594, +0.006186] |
| D256 W2 | +0.016562 [-0.009706, +0.043636] | -0.030975 [-0.043923, -0.017523] | -0.001112 [-0.012451, +0.010628] |
| D256 W5 | +0.001777 [-0.022933, +0.025545] | -0.026013 [-0.036841, -0.014483] | -0.001999 [-0.012753, +0.008721] |
| D256 W10 | -0.004630 [-0.035336, +0.024036] | -0.031146 [-0.043632, -0.018666] | +0.006391 [-0.005476, +0.017092] |

本轮没有哪个新版本在三集上稳定优于原V7。W2在PTB-XL点估计仅高0.1933个百分点，配对CI含0；D256 Global在Shaoxing高1.7240个百分点，CI为+0.5485至+2.9503个百分点，但PTB-XL与Georgia点估计下降。四个局部窗口在Shaoxing均低于匹配的D256 Global，配对CI均完全低于0；在PTB-XL和Georgia上，所有局部窗口−Global的CI均包含0。按验证集选中的W10三集点估计都低于原V7，Shaoxing差值CI低于0，另外两集包含0。结果不支持本次固定局部窗口能稳定改善泛化；不能据此宣称所有多尺度或移动窗口设计无效。

这是单seed、复用测试集的探索性结果，区间不包含训练随机性并未经多重比较校正；Georgia仍为记录级CI。与旧V7比较同时改变宽度及CLS连接，不能把差异全部归因于加宽。D256模型2,868,773参数，原V7为1,321,237参数。

可复核产物位于 `results/patch25_v10_seed42/`：`config.json`、`check.json`、`selection.json`、`source_snapshot/`、各候选`best.pt/config.json/selection.json/history.csv/metrics.json/evaluation.json/*_predictions.npz`、`summary.csv/json/png/pdf`及`logs/`。本地已同步上述文件；各候选完整恢复用`last.pt`留在远端原结果目录，可用同一入口加`--resume`。复核时主程序会复用已完成训练/预测/统计，不重复推理。总体日志为 `logs/v10_attention_windows_2026-12-05.log`，调度器最终状态为 `logs/v10_completion_status_2026-12-05.log`，实际执行日志为 `logs/v10_compute_3646472_1_20261206T052953Z_666431.log`。

实验fingerprint：`f1af1808b40f0578721670e3fca8a81fcbb7834ae106248ef5cd048a4c794832`；报告fingerprint：`0accf5f87e7508ab201953983cae2604e4afeaa974d171f4769bfe75355d0e0c`。

- `summary.csv` SHA256：`247e1898072a036a216e917d9bca40a3ff10ccd8891bffa242234e95993547ca`。
- `summary.pdf` SHA256：`04737070133c14e16e7cf8f9a9c3841e8bff5e71d3165e419d41826e4921cea2`。
- `summary.png` SHA256：`06e52019702bf2686bc7c63bc99562319da836f1cdb31278f56457d300b9c337`。

---

# 自定义 Transformer 与位置编码消融实验

## 2026-12-04：V7＋训练集独立高斯噪声（三集评估与配对报告已完成）

用户要求在V7训练数据中给每个individual加入不同高斯噪声。本次复用原V7模型，从头训练一个独立增强实验，不微调原best，也不覆盖旧模型/结果。噪声强度未由用户指定；已提出可选0.02/0.05/0.10，本次按已告知默认 **均值0、标准差0.05（既有归一化信号单位）** 实施。该数值不表示每个人振幅的5%，也不固定SNR。每条训练记录每次读取生成新的12×2500独立高斯噪声，各记录、导联、时间点独立，所有训练记录应用概率1；不裁剪、不再次归一化、不原地修改输入，也不生成加噪NPZ副本。同一患者的不同记录独立抽噪声，不共享固定患者扰动。

仅训练优化器batch使用加噪Dataset包装器，干净train对象保留。用于选模型的validation、训练结束后best的train/validation评估、PTB-XL test/Chapman-Shaoxing/Georgia均用原始归一化输入。逐epoch训练loss/F1来自加噪且启用dropout的训练batch；最终train指标来自干净数据且无dropout，二者口径明确区分。专用CPU torch.Generator的seed为1000042，不消耗模型初始化、dropout或shuffle的随机数；状态与每个完整epoch的last.pt一同保存，恢复时还原，避免重新使用相同噪声序列。

架构完整沿用V7：Conv1 12→64 k51/s25/p25，Conv2 64→128 k7/s1/p3，BN/GELU、SE128/r8、100patch＋CLS、正弦PE、D128/4heads/**2层encoder**/FFN2048/dropout0.3，CLS＋patch-max和256→128→4分类头，1,321,237参数。不改为V8/V9的4层。

协议保持既有PTBXL fold1–8/9/10，14204/1787/1798记录、患者隔离，12×2500/500Hz，四类Normal/CD/STTC/HYP；seed42、batch64、BF16、AdamW lr3e−4/wd.01默认betas、unweightedCE、无scheduler/重采样/类别权重、workers0/threads8、max100/patience12/min_delta.0001/drop_lastFalse。最高干净validation Macro-F1选best，min_delta仅用于早停。训练结束后三测试集各一次前向并缓存；固定BenchMD映射/顺序，Shaoxing8795，Georgia主8486/完整CSV8544敏感性，不在外部选模/校准。

预先指定原V7为唯一配对对照，只读 `results/patch25_v7_seed42` 的三个预测缓存、选择及来源，不重训/新forward。V7原23epochs、best11、validation Macro-F1 0.4637998293149541；checkpoint SHA `b33f84d5820a9fe962def73d6057491bc3270a5201b6e32370aa7aaf817376a9`，run fingerprint `dafd8886cafeaeff998da2d7957259a878b5054b2d3f4d66a34e0ed8805ae4d8`。正式报告使用冻结统计模块，1000共享簇bootstrap给出全部总体/每类指标和新模型−原V7的配对Macro-F1差值95%CI；Georgia缺真实患者映射仍为记录级CI，flag=false。单seed区间不包含重训不确定性，不预设性能提升。Macro-F1是主指标，单标签Micro-F1等于accuracy。

唯一主程序 `models/train_patch25_transformer_v7_gaussian.py`；Bash入口 `models/train_patch25_transformer_v7_gaussian.slurm`；直接导入冻结 `patch25_transformer_v7.py`，无新模型副本。结果唯一 `models/results/patch25_v7_gaussian_seed42`，正式log `models/logs/v7_gaussian_job_3642365.log`，父ID `models/logs/patch25_v7_gaussian_training_job_id.txt`，持久窗口 `eeg_a100_48h:v7_gaussian`。同一主程序完成训练、评估、配对统计和图表，不另起finalizer。提交资源MCB25081/gpu-a100-small/1node1task8CPU/4h，使用原Mosaic及父分配3642365。23:40UTC只读检查父分配在v330-007 RUNNING，无活跃数字step、login2仅bash窗口；前置3642365.11为COMPLETED0:0。

已于 **2026-12-04 23:42:56 UTC（17:42:56 America/Chicago）** 实际启动 **3642365.12 / ecg_patch25_v7_gaussian**，节点v330-007，正式日志确认主程序启动。以下为实际执行入口，启动器自行创建唯一持久窗口，不要重复提交：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch25_transformer_v7_gaussian.slurm --on-allocation 3642365 --after-step 3642365.11
```

已完成独立静态审阅，启动器补齐互斥锁与窗口查询失败退出；执行前进行上传身份核对；不做测试、编译、诊断、GPU试跑、安装或环境freeze。绝不完整扫描/哈希normalized NPZ/signals/offsets，不独立全X有限值遍历；正常样本读取/错误处理保留。父分配不释放。只有实际失败且旧step终止、无冲突活跃窗口/step后才同入口--resume，保留日志，完整预测及正式报告复用。

完成需要真实step COMPLETED0:0、metrics complete/model_stage_complete、268行完整CSV、training_curves及macro_f1_comparison/external_confusion_matrices/calibration三图，以及COMPLETE_V7_GAUSSIAN_COMPARISON/COMPLETE_V7_GAUSSIAN/END_V7_GAUSSIAN/END_UTC/QUEUE_END退出0。完成后在此直接转录三集全部指标和CI，只生成一个 `outputs/ptbxl_patch25_v7_gaussian.zip`，包含新两源码、原V7只读模型及对照来源、冻结依赖/license、正式log/ID、权重/历史/配置/选择/指标/缓存/cohort/CSV/PNG；旧包不重打。

冻结来源及新源码SHA256：

- `train_patch25_transformer_v7_gaussian.py`：`3329a0d07ba1e4dda7cf5a076b685438feab4e66f3974a7f88d9caa168e38656`。
- `train_patch25_transformer_v7_gaussian.slurm`：`e3631e359c1a49fe44abdc6ecce599fa4a3cc5cc80a87358dff0bfca0ede2b12`。
- 原V7模型：`89261f524df0dfc73795793e112e34de2d4d0fba7b7a9896777a95dbb411e97a`；原V7trainer：`d8b3bfe4dfe790d068b62360d149245b8b9e0ade0b569054c7635fda7bc279ef`。
- 只读helper `train_cnn_transformer_nope.py`：`782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441`；helper model：`7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29`。
- 冻结统计 `3_benchmarking/finalize_benchmark.py`：`ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`。

### 正式完成结果：三个数据集统一报告

实际步骤 **3642365.12 / ecg_patch25_v7_gaussian** 于 **2026-12-04 23:42:56—23:48:07 UTC（17:42:56—17:48:07 America/Chicago）** 执行，耗时 **5分11秒**，状态 **COMPLETED 0:0**。正式日志包含全部完成标记及END_UTC、QUEUE_END_UTC退出0。训练 **26 epochs**，patience早停，best **epoch14**，干净validation Macro-F1 **0.437969740098342**。模型参数仍为 **1321237**。`metrics.complete=true`、`model_stage_complete=true`；正式CSV268行全部complete，所有非support指标和配对差值均1000有效bootstrap；三个测试集缓存、训练曲线和三张最终PNG齐全。本节直接转录正式CSV/JSON，没有重新推理或计算统计。

- 模型阶段完成UTC：`2026-12-04T23:47:57.674525+00:00`；完整报告完成UTC：`2026-12-04T23:48:06.190290+00:00`。
- 新run fingerprint：`126ea918f9f61b2aaaa132c374d1ecf9d701fc7d625ccc290e2fe870a060da87`。
- 新best checkpoint SHA256：`757eab7a6bcd9dae38c0add3e88f5e60a19e40279b74c52fe5db696de9fbd82c`。
- 新报告fingerprint：`ce559b4ae43e7444434a57d0ae0c74d5143311e28ff8905bed4d1e713ff2009c`。
- performance_table.csv SHA256：`bfdf4e05f70d3464e2e8ff5e88441db61fc1a4d23c184fbd7ce19d53efda351d`。

每格为 **Macro-F1点估计 [95% CI下界, 上界]**。差值方向为新加噪训练模型减原V7，按同一测试记录共享抽样，并非独立区间相减。

| 模型/差值 | PTB-XL test | Chapman-Shaoxing | Georgia主分析 |
|---|---|---|---|
| 原V7（干净训练） | 0.449178951003652 [0.4187013525204873, 0.47604233404079893] | 0.4434088504753373 [0.4314925774131345, 0.4553851474842481] | 0.4558039812109752 [0.44445981558660597, 0.46742070238343] |
| V7＋Gaussian σ0.05 | 0.4228947599462295 [0.395286292883074, 0.44716829732696184] | 0.4401626740905471 [0.4273566862656936, 0.4520442910393283] | 0.4419327930248866 [0.430924000201439, 0.45381557917312104] |
| 加噪−原V7配对差值 | -0.026284191057422523 [-0.04895743173452717, -0.0021305917915366373] | -0.0032461763847901892 [-0.014091787819266274, 0.00727085017197266] | -0.013871188186088623 [-0.025659859875475616, -0.0032939079075408758] |

本次σ0.05加噪训练的三个主Macro-F1点估计均低于原V7：PTB-XL下降2.6284个百分点、Shaoxing下降0.3246个百分点、Georgia下降1.3871个百分点。PTB-XL和Georgia的配对95%CI完全低于0，Shaoxing区间包含0；这不支持本次配置提高F1，但不能推广为所有高斯噪声强度都无效。

区间仅描述当前固定checkpoint的测试抽样不确定性，不包含多seed重训波动。Georgia仍只能使用记录级CI，`patient_level_ci_requirement_complete=false`，不宣称满足患者级要求。主Macro-F1与Micro-F1严格区分；本单标签四类任务Micro-F1等于accuracy。

### 加噪V7：三个主分析数据集全部总体与每类指标

以下均为正式CSV原始数值，support仅计数不附CI。AUROC为one-vs-rest，AUPRC为非插值AP，ECE为15等宽bin top-label ECE。

| 类别/指标 | PTB-XL test | Chapman-Shaoxing | Georgia主分析 |
|---|---|---|---|
| all / accuracy | 0.6362625139043382 [0.6128674431503051, 0.6581159590292252] | 0.6545764638999432 [0.644457077885162, 0.6641273450824332] | 0.5194437897713882 [0.5094213999528636, 0.5309951685128447] |
| all / micro_f1 | 0.6362625139043382 [0.6128674431503051, 0.6581159590292252] | 0.6545764638999432 [0.644457077885162, 0.6641273450824332] | 0.5194437897713882 [0.5094213999528636, 0.5309951685128447] |
| all / balanced_accuracy | 0.4196980769155348 [0.3937724598580534, 0.44399734910538113] | 0.4450715813783887 [0.43348356775549446, 0.45643631172221794] | 0.44934126981362926 [0.4391334479647613, 0.4603656407820122] |
| all / macro_precision | 0.43884461927970186 [0.4078839993946924, 0.4687207917257803] | 0.45277645748141565 [0.4392285129280849, 0.46618884145373957] | 0.45424760081557586 [0.44160513769346976, 0.46762990982966346] |
| all / macro_recall | 0.4196980769155348 [0.3937724598580534, 0.44399734910538113] | 0.4450715813783887 [0.43348356775549446, 0.45643631172221794] | 0.44934126981362926 [0.4391334479647613, 0.4603656407820122] |
| all / macro_f1 | 0.4228947599462295 [0.395286292883074, 0.44716829732696184] | 0.4401626740905471 [0.4273566862656936, 0.4520442910393283] | 0.4419327930248866 [0.430924000201439, 0.45381557917312104] |
| all / macro_auroc | 0.8073332114217393 [0.7931709014756596, 0.8217420013876858] | 0.7896044247129458 [0.7824712307368217, 0.7969924015693761] | 0.7527715619130247 [0.7458711300433889, 0.7599137820404138] |
| all / macro_auprc_ap | 0.4644501816281257 [0.4439957849449228, 0.48962364265548775] | 0.4350914217569286 [0.4266763008069872, 0.4455896662404328] | 0.4657315639700952 [0.4560272711684066, 0.47734285586820735] |
| all / ece | 0.06818391003120727 [0.05543691558269677, 0.09009485274092735] | 0.0686060771540934 [0.06105411696655971, 0.07808362950759899] | 0.09929113848968522 [0.0885505278041881, 0.10915655979112707] |
| Normal / precision | 0.7544956997654417 [0.7310821049731367, 0.7784002378528739] | 0.826784140969163 [0.8173050604803743, 0.8358083824924818] | 0.6006615214994487 [0.5864542124542125, 0.6156287585774811] |
| Normal / recall | 0.8472344161545216 [0.8251208673907808, 0.8680740611825644] | 0.8354700854700855 [0.8255985806904748, 0.8446896064716322] | 0.748146113705026 [0.7351698678348123, 0.7623176659888974] |
| Normal / f1 | 0.7981803143093466 [0.7817322412287742, 0.8153005719243729] | 0.8311044194491187 [0.8240120402969873, 0.8378531782802076] | 0.6663405088062623 [0.6551342439093935, 0.6784748401129556] |
| Normal / auroc | 0.8080165094371043 [0.7872326082013776, 0.8275533050471475] | 0.847508556418591 [0.8388677557774525, 0.8558777665425902] | 0.7629169738408091 [0.7525912782945718, 0.7732845809332582] |
| Normal / auprc_ap | 0.8815617682443353 [0.8635545171433594, 0.8987441210645748] | 0.8915109042237579 [0.8826930679909906, 0.8999506315828923] | 0.7157433620979776 [0.6994737802511487, 0.7318440015231494] |
| CD / precision | 0.3137254901960784 [0.24403617216117215, 0.38509421688769513] | 0.3760330578512397 [0.3412056243702957, 0.40945102759770735] | 0.4076005961251863 [0.37961447457194053, 0.43251505723175293] |
| CD / recall | 0.2727272727272727 [0.21110971524288108, 0.3333333333333333] | 0.23842794759825328 [0.21239506552006554, 0.26271221229578917] | 0.4810905892700088 [0.45103324348607365, 0.5115782989705475] |
| CD / f1 | 0.2917933130699088 [0.22889847679004305, 0.34808306261902094] | 0.2918225547835382 [0.2622706716595536, 0.31897735460627896] | 0.44130697862041146 [0.41689162169715993, 0.46472689473774886] |
| CD / auroc | 0.8092107106826589 [0.7784866829134638, 0.8423353319602219] | 0.7961839769386648 [0.7839723801232474, 0.8076161654205358] | 0.8197656529651872 [0.8085521138181238, 0.8318542013684886] |
| CD / auprc_ap | 0.2889929461460843 [0.23862006455817444, 0.35489335499690566] | 0.3113073391244707 [0.2899126942667883, 0.33459893444828603] | 0.38869629408813416 [0.3616014593894915, 0.41823698251869684] |
| STTC / precision | 0.39826839826839827 [0.3316805627931214, 0.45750301325833664] | 0.357023875624653 [0.3350849627391976, 0.378466916021017] | 0.4822501365374113 [0.45960960673546486, 0.5046228361776541] |
| STTC / recall | 0.40707964601769914 [0.3417024145115823, 0.47213617797681984] | 0.5189669087974172 [0.4904823559652122, 0.5472309388852483] | 0.39685393258426965 [0.37676916294017676, 0.4162301285991491] |
| STTC / f1 | 0.4026258205689278 [0.34002778705700143, 0.45401174168297453] | 0.4230263157894737 [0.401722929117136, 0.44517923909674545] | 0.4354043392504931 [0.4171290557353592, 0.4537793156240933] |
| STTC / auroc | 0.8576836902429688 [0.834788827994966, 0.8789336303314182] | 0.7778151812177976 [0.763473742190424, 0.7917615594524315] | 0.7357033822719206 [0.7242472892833077, 0.7481127840380304] |
| STTC / auprc_ap | 0.4198097346021888 [0.3602382871796197, 0.48141944765457945] | 0.3476214050714916 [0.3234639091733786, 0.3753611761874415] | 0.47274526040507175 [0.4519841177119699, 0.49411479315559703] |
| HYP / precision | 0.28888888888888886 [0.21802034155155328, 0.3724318064848173] | 0.25126475548060706 [0.21583666790522194, 0.2847409863767764] | 0.3264781491002571 [0.29506008010680906, 0.3582350200165319] |
| HYP / recall | 0.1517509727626459 [0.11231259370314843, 0.19678714859437751] | 0.18742138364779873 [0.16122961480500284, 0.2123052614910275] | 0.1712744436952124 [0.15222954467648064, 0.1907122377699248] |
| HYP / f1 | 0.1989795918367347 [0.14871428571428572, 0.2524791558103179] | 0.21469740634005763 [0.18607886904761906, 0.24154568229617715] | 0.22467934542237947 [0.2019096544648031, 0.24699253934799248] |
| HYP / auroc | 0.7544219353242247 [0.7284607142124986, 0.7806105588832147] | 0.7369099842767296 [0.7204213129767792, 0.7520450678160596] | 0.6927002385741821 [0.6787131684291928, 0.7057566655762261] |
| HYP / auprc_ap | 0.2674362775198944 [0.23023823483299988, 0.31541583640990506] | 0.1899260386079942 [0.17134792853262437, 0.21109101595371307] | 0.28574133928919726 [0.2695921644224579, 0.30514243164555954] |
| Normal / support | 1139 | 5616 | 3641 |
| CD / support | 176 | 1145 | 1137 |
| STTC / support | 226 | 1239 | 2225 |
| HYP / support | 257 | 795 | 1483 |

### Georgia完整8544记录CSV敏感性：全部指标

主分析为8486条记录；下表复用同一次完整预测，包含上游七项指标全零但随机赋类的58条记录，不单独推理。

| 类别/指标 | 原V7 | V7＋Gaussian σ0.05 |
|---|---|---|
| all / accuracy | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5177902621722846 [0.5080758426966292, 0.5287950608614232] |
| all / micro_f1 | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5177902621722846 [0.5080758426966292, 0.5287950608614232] |
| all / balanced_accuracy | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.44767809488383875 [0.43699180472981636, 0.45802655654744046] |
| all / macro_precision | 0.46996902188493295 [0.4566871818620365, 0.48300928261401255] | 0.4528281392120579 [0.44063262956629967, 0.4661370643647027] |
| all / macro_recall | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.44767809488383875 [0.43699180472981636, 0.45802655654744046] |
| all / macro_f1 | 0.45395630758089867 [0.44204821439698455, 0.4657782661497434] | 0.4403734601403375 [0.4292318536250104, 0.4520410282707084] |
| all / macro_auroc | 0.766573063004867 [0.7591782828417111, 0.7739350012460532] | 0.7508418951052817 [0.7435169758067737, 0.7578357004456924] |
| all / macro_auprc_ap | 0.48498805158246705 [0.47454055219507935, 0.49720606717579285] | 0.46382617099586787 [0.45360826810687294, 0.47482610036899303] |
| all / ece | 0.08173237707856554 [0.0713360948161107, 0.09169899095355599] | 0.10082272373223572 [0.09092812547468919, 0.11054024665288571] |
| Normal / precision | 0.6031746031746031 [0.5903380744995443, 0.6185164631852371] | 0.5986409469530908 [0.5852955057918013, 0.6128207693159927] |
| Normal / recall | 0.7689362865736943 [0.7550264877433274, 0.7831203584706459] | 0.7467869838665573 [0.7334670354425311, 0.7607335059853291] |
| Normal / f1 | 0.6760427936050006 [0.6651255710590139, 0.6875857988165681] | 0.6645577320841951 [0.6533277726371176, 0.6765781248966356] |
| Normal / auroc | 0.7808842990776678 [0.770814340389195, 0.7903813307894715] | 0.7612742260009213 [0.7511388895996328, 0.7709857992846647] |
| Normal / auprc_ap | 0.7379627464271836 [0.7239805115318142, 0.7538013551751461] | 0.7132586063925254 [0.6977577581985, 0.730234978043223] |
| CD / precision | 0.4309021113243762 [0.40142862727683715, 0.4600456408345753] | 0.4056047197640118 [0.37885071553319605, 0.4333843467456023] |
| CD / recall | 0.38908145580589254 [0.360951867747424, 0.4152377893742914] | 0.47660311958405543 [0.4504772924130367, 0.5039357558456011] |
| CD / f1 | 0.4089253187613843 [0.3813322973590301, 0.43297391354857057] | 0.43824701195219123 [0.41306432668957394, 0.46083147373007805] |
| CD / auroc | 0.8279483258795084 [0.8158822403237664, 0.8393607871640255] | 0.8152953309427936 [0.8021335558259529, 0.8265403151788845] |
| CD / auprc_ap | 0.40562194160644865 [0.37782703419165453, 0.4362797766182866] | 0.3847203469583254 [0.3575524531022374, 0.41420815464252897] |
| STTC / precision | 0.5103448275862069 [0.4872506735502345, 0.5351424805538352] | 0.48184281842818427 [0.4566730505010853, 0.5038927448337827] |
| STTC / recall | 0.39731543624161075 [0.37611594496664913, 0.4184279183986148] | 0.3977628635346756 [0.37656920629947827, 0.418558448555239] |
| STTC / f1 | 0.4467924528301887 [0.4267389842996021, 0.4663724900727565] | 0.4357843137254902 [0.41574967454642975, 0.4547463025176809] |
| STTC / auroc | 0.7434516508677104 [0.7311700101276927, 0.7551439871812586] | 0.7357961691741814 [0.7238897532983611, 0.7471824292254702] |
| STTC / auprc_ap | 0.4841933705302501 [0.4623692224077577, 0.5076556782613894] | 0.4720770286307249 [0.44888722691303107, 0.49328073119288024] |
| HYP / precision | 0.33545454545454545 [0.3095548900557926, 0.3644210341326251] | 0.32522407170294493 [0.29440508379460756, 0.35955329228500826] |
| HYP / recall | 0.24632843791722298 [0.22482919622557263, 0.26993328589218996] | 0.16955941255006676 [0.15263027745780539, 0.18910462157132338] |
| HYP / f1 | 0.2840646651270208 [0.2616366140137708, 0.30733224249479796] | 0.22290478279947346 [0.20182117369742192, 0.24560758622485065] |
| HYP / auroc | 0.7140079761945817 [0.700823323984044, 0.7266315119776745] | 0.6910018543032304 [0.6777514247036492, 0.7046914495203734] |
| HYP / auprc_ap | 0.3121741477659858 [0.29245260558628194, 0.3346476590932444] | 0.2852487020018957 [0.26785400252281916, 0.30487795672862433] |
| Normal / support | 3657 | 3657 |
| CD / support | 1154 | 1154 |
| STTC / support | 2235 | 2235 |
| HYP / support | 1498 | 1498 |
| 配对Macro-F1差值（加噪−原V7） | — | -0.013582847440561152 [-0.024243256810163014, -0.0027190858566411165] |

完整模型及对照全部指标/CI保留在新目录的performance_table.csv；原V7源文件和结果未改写。唯一最终包为 `outputs/ptbxl_patch25_v7_gaussian.zip`，归档成功后在包外补记文件数、大小和SHA，不为写入自身hash重打包。

### 最终交付记录

唯一 `outputs/ptbxl_patch25_v7_gaussian.zip` 已完成，**45项文件，32,356,479 bytes**；SHA256 **`e269385134cc75936b3ba130d3668d046f51024eebd3472665f93a7a1752b679`**。包内README为完整结果与方法快照，SHA `cc1032ab9e7ac206526811d9c6f0a54fcf377e7e18f2cce55a9c1c06226d775a`；本段为包外归档身份，不重新打包。已核对包内清单与README快照，并目视检查原始训练曲线、Macro-F1比较、外部混淆矩阵和校准图，内容可读。实际单次三集预测与268行全指标报告均完成；父分配3642365保留，既有heartbeat维持暂停，旧V0–V9及其他已交付结果和ZIP保持原样。

## 2026-12-04：V9.30tp / V9.40tp / V9.50tp 三数据集评估及 V8.20tp 配对报告均已完整完成

用户授权的30、40、50点三版均已实际完成。唯一login2窗口 `eeg_a100_48h:v9` 按30→40→50串行执行，每版Slurm步骤均 **COMPLETED 0:0**。下表时间均为2026-12-04 UTC；America/Chicago分别为17:12:48—17:15:52、17:15:52—17:18:45、17:18:46—17:21:51。三版均在父分配3642365的v330-007执行，均patience早停，父分配继续保留。既有V0–V8及其他已交付源码、权重、缓存、报告和ZIP不改动。

| 版本 | 实际步骤 | 起止UTC | 耗时 | epochs / best | validation Macro-F1 | 实际参数量 |
|---|---|---|---|---|---|---|
| V9.30tp | 3642365.9 / ecg_patch30_v9 | 23:12:48—23:15:52 | 3分04秒 | 19 / 7 | 0.4451897067339346 | 2,514,965 |
| V9.40tp | 3642365.10 / ecg_patch40_v9 | 23:15:52—23:18:45 | 2分53秒 | 23 / 11 | 0.4611163152997538 | 2,530,325 |
| V9.50tp | 3642365.11 / ecg_patch50_v9 | 23:18:46—23:21:51 | 3分05秒 | 26 / 14 | 0.434952229580847 | 2,545,685 |

三版 `metrics.json` 的 `complete=true`、`model_stage_complete=true`；每版正式CSV均268行全部complete，所有非support指标和配对差值均有1000次有效bootstrap。正式日志均含 `COMPLETE_V9_COMPARISON`、`COMPLETE_V9`、`END_V9 exit_status=0` 及 `END_UTC ... EXIT_CODE=0`。30tp日志保存总队列结束：`V9_QUEUE_END_UTC=2026-12-04T23:21:51Z EXIT_CODE=0 ALLOCATION=3642365 CURRENT=complete COMPLETED=30,40,50`。以下所有指标和区间均直接转录既有正式CSV/JSON，没有新指标计算、bootstrap或推理。

**最终交付记录（2026-12-04 23:27 UTC）**：唯一 `outputs/ptbxl_patch_v9.zip` 已生成，包含 **86项正式文件，155,955,508 bytes**，SHA256 **`2965bb22173a684b1e3944bff5965f496dbb94b37cc55e87f71f84e9fb1d5f0b`**。归档清单、三版完成metrics及README快照均已确认；包内README快照SHA256为 `c4cc2df6a529d4a1e0b987d802fd123e11279366f65ef2d0c32c4fff545e5362`。此身份只补记外部README与既有执行日志，不为写入自身ZIP哈希重新打包。三版统一交付，完成监控随交付暂停；父分配3642365保留，聊天不归档。包内保存来源与结果，归一化输入数据和Mosaic环境不随包复制；异地复现须提供相同输入并适配既有入口中的项目绝对路径。

### V9三版统一结果：三个主分析数据集的Macro-F1与配对CI

每格为正式CSV原始 **点估计 [95% CI下界, 上界]**。固定对照为V8.20tp；配对差值均为 **对应V9版本−V8.20tp**。

| 模型 / 配对差值 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| V8.20tp | 0.44112339858824845 [0.41210539466430995, 0.46656931986330963] | 0.42338161395695134 [0.41154255680581486, 0.4355770455863984] | 0.4544055197712377 [0.4433083210218422, 0.46535294086369655] |
| V9.30tp | 0.4213072916020332 [0.3934257213278881, 0.4461889408032887] | 0.41888987637024694 [0.4074274749978595, 0.4307462407870951] | 0.4453275839802775 [0.43378427639111233, 0.4579133114136437] |
| V9.40tp | 0.4306685121064449 [0.40219361957998134, 0.4534540312557725] | 0.4306589545297351 [0.4177580683416006, 0.44291782734900154] | 0.4498820773943182 [0.43888288552556126, 0.46198793977365393] |
| V9.50tp | 0.45173714758254524 [0.4218531058989086, 0.47598316273568325] | 0.41867204451521944 [0.40746184799338403, 0.4294166385386715] | 0.43642140020310877 [0.4252718994988676, 0.44769372200700985] |
| V9.30tp−V8.20tp | -0.019816106986215276 [-0.050040636154310515, 0.009077788970761554] | -0.004491737586704403 [-0.017757585845972108, 0.009070314195088646] | -0.009077935790960223 [-0.02216069717693634, 0.0038900892039486767] |
| V9.40tp−V8.20tp | -0.010454886481803538 [-0.039748622318398937, 0.019463170122579674] | 0.007277340572783786 [-0.005789851470566591, 0.02101115946588649] | -0.00452344237691954 [-0.017299648366476558, 0.009200985221036262] |
| V9.50tp−V8.20tp | 0.01061374899429679 [-0.018841114812178608, 0.039901870743858286] | -0.004709569441731898 [-0.017037698054194084, 0.008935945655680006] | -0.017984119568128953 [-0.03172719120345801, -0.00600313870684626] |

**本次增大patch步距没有给出提高主Macro-F1的明确证据。** 30tp和40tp在三个主分析数据集的配对95%CI均包含0；50tp的PTB-XL点估计较高，但其配对CI同样包含0，Shaoxing也未确认差异。50tp在Georgia的差值为−0.017984119568128953，配对CI完全低于0；完整CSV敏感性结果的差值CI也完全低于0，支持本次固定模型在该数据集上下降。三版的validation Macro-F1以40tp最高；checkpoint始终只按各自PTB-XL validation Macro-F1选择，不依据外部结果选模型。

所有区间均为单seed固定checkpoint的测试抽样区间，不包含重训随机性；三项V9对V8.20tp比较为探索性，未调整多重比较。没有新增30/40/50彼此的直接配对统计。V9和V8.20tp均4层encoder，但patch设置同时改变token数、CNN物理感受野、首层参数、PE物理间距和max汇聚位置数，不能把效果单独归因于相邻patch融合或某一单项。**Georgia仍仅记录级CI，患者级要求未满足。**

### V9架构与数据读取范围

三个实验沿用V8的4层encoder、D128、4 heads、FFN2048、SE、PE、第二层CNN 64→128 k7/s1/p3及CLS+patch-max读出；第一层仍按 `kernel=2P+1,stride=P,padding=P` 设置。“P点patch”是名义窗口中心间隔，实际窗口重叠，不能称为P点独立非重叠切片。

| 名义步距P | 第一层Conv1d（12→64） | Patch tokens / 含CLS | 两层CNN局部感受野 | 正式程序实际参数量 |
|---|---|---|---|---|
| 30点 / 60ms | k61/s30/p30 | 84 / 85 | 241点 / 482ms | 2,514,965 |
| 40点 / 80ms | k81/s40/p40 | 63 / 64 | 321点 / 642ms | 2,530,325 |
| 50点 / 100ms | k101/s50/p50 | 50 / 51 | 401点 / 802ms | 2,545,685 |

按输入2500点，token数为 `ceil(2500/P)`，两层CNN内部位置局部感受野为 `8P+1` 点（不包括SE、训练时BN及attention的全局依赖）。正式程序记录的参数量与静态设计值一致：已完成V8.20tp的2,499,605加上 `12×64×[(2P+1)−41]`。首层窗口分别61/81/101点，相邻重叠31/41/51点。30点最后窗口2460…2520、40点2440…2520、50点2400…2500；原始索引0…2499以外使用卷积padding，分别有21/21/1个右侧补零点，不额外截断或延长输入。

### V9固定对照、科学协议与结果范围

三版固定以 **V8.20tp** 为配对对照，读取已完成的 `models/results/patch20_v8_seed42/` 三个预测缓存，不重训、不新增对照前向，不写入旧目录。V8.20tp来源：26epochs、best14、validation Macro-F1 0.457403711995424，run fingerprint `14a549cfb861bc675186ada8f99d60b2c3fc625ff3c4de48b2b597d5673e309c`，best SHA256 `f7cfa13483e67388e34baee2681bed95dce8a173a106ae9348a99b49f129b560`。三集既有主Macro-F1为0.44112339858824845 / 0.42338161395695134 / 0.4544055197712377。同为4层使深度保持固定，但首层参数量、token数、卷积物理感受野、PE物理间距和max汇聚位置仍随patch设置一起变化；同seed也不等于相同随机初始化轨迹。

三版各自从头训练，保持既有归一化12×2500/500Hz四分类Normal/CD/STTC/HYP；PTB-XL fold1–8/9/10=14204/1787/1798条、患者隔离；seed42、batch64、CUDA BF16、AdamW lr0.0003/weight_decay0.01/默认betas、无scheduler/增强/重采样/类权重、unweighted CE、workers0、threads8、drop_last=False、max100epochs、patience12/min_delta0.0001。最高PTB-XL validation Macro-F1选best，min_delta只控制早停；外部数据只用于评估，不按外部指标选模型。

每版best冻结后对PTB-XL test、Chapman-Shaoxing、Georgia各一次前向缓存，沿用既有BenchMD标签CSV/映射/顺序/主分析掩码。Shaoxing8795条，Georgia主分析8486条及完整CSV8544条敏感性。全部总体与每类P/R/F1/AUROC/AP、accuracy/micro-F1、BA、15-bin top-label ECE均按既有正式统计模块做1000次共享簇bootstrap、95%百分位CI及有效重复数；support是计数。主要差值为各 **V9版本−V8.20tp**，CSV参考标签 `v8_20tp`、差值标签 `v9_minus_v8_20tp`、metrics字段 `paired_v9_minus_v8_20tp`。三项比较为单seed探索性、未调整多重比较的固定模型区间，不覆盖重训随机性。Georgia仍无真实患者映射，只能记录级CI，`patient_level_ci_requirement_complete=false`；Micro-F1=accuracy仅当前单标签任务，主指标始终Macro-F1。全部报告在同一主程序内完成，无额外finalizer。

### V9实际程序、提交入口、资源与恢复

只新增 `models/patch_transformer_v9.py`、`models/train_patch_transformer_v9.py`、`models/train_patch_transformer_v9.slurm`；本地对应既有 `work/models/`。三个版本共用这一主程序，以 `--patch-points 30|40|50` 区分。总入口 `--patch-points all` 在唯一login2窗口 `eeg_a100_48h:v9` 按 **30→40→50** 顺序执行；失败立即停止。每版各自4h Slurm step，复用父3642365/v330-007，显式gpu-a100-small/MCB25081、1node/1task/8CPU、overlap/exact；不另申请或释放allocation。Mosaic环境 `/work/11260/jiafeng24/miniconda3/envs/mosaic` 沿用，环境版本在真实主程序日志中记录。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch_transformer_v9.slurm --patch-points all --on-allocation 3642365 --after-step 3642365.8
```

| 版本 | 唯一结果目录 | 正式日志 | 父ID文件 |
|---|---|---|---|
| V9.30tp | `models/results/patch30_v9_seed42/` | `models/logs/v9_30tp_job_3642365.log` | `models/logs/patch30_v9_training_job_id.txt` |
| V9.40tp | `models/results/patch40_v9_seed42/` | `models/logs/v9_40tp_job_3642365.log` | `models/logs/patch40_v9_training_job_id.txt` |
| V9.50tp | `models/results/patch50_v9_seed42/` | `models/logs/v9_50tp_job_3642365.log` | `models/logs/patch50_v9_training_job_id.txt` |

队列级状态固定追加30tp正式日志，即单独恢复40或50也不另开队列日志。真实stepID以START日志及sacct为准，父ID不是计算完成判据。启动器自建tmux窗口，不再外包一层；同名窗口/数字活跃step/flock阻止重复提交，前置必须COMPLETED0:0。失败恢复先确认旧step已终止、结果未complete、没有活跃冲突，再同配置增加 `--resume`；完整版本跳过，完整预测缓存复用，已提交报告表可恢复metrics不重复bootstrap。所有失败和恢复保留原日志。

只读冻结依赖：`train_cnn_transformer_nope.py` SHA `782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441`；`cnn_transformer_nope.py` SHA `7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29`；`3_benchmarking/finalize_benchmark.py` SHA `ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`。参考V8模型SHA `78fe6c0dcddf616ee380e0a4357092ce3d2d08592c0640e1f1e762ff47aa7518`、参考trainer SHA `48b55013cea6225ac70a5e18d61620b7dc7b899c7a58bde219e0ae34778e6534`。旧源码及共享依赖不修改。禁止全波形NPZ/signals/offsets哈希或独立有限值遍历，不添加测试/编译/诊断/GPU检查/安装/环境freeze/CPUfallback；只保留正式训练/评估所需batch读取和必要错误处理。

### V9冻结源码身份

以下源码经静态diff和独立静态审阅，未运行测试、编译或试跑；正式训练启动后保持冻结：

| 文件 | SHA256 |
|---|---|
| `models/patch_transformer_v9.py` | `3ca935f9d02e22e1d313f58f0c482691348979b0d215d4a8ebb0bb1d3b9338c8` |
| `models/train_patch_transformer_v9.py` | `edc610f82e7afe4f03b8fa5a81b32873b1d56dc583bb86efcae32f74323cc1d8` |
| `models/train_patch_transformer_v9.slurm` | `023a06df3f5be493171b35ed9cbd7e8099e95ce17d7b07bc63fdae4e708a9dc2` |

### V9正式结果身份与完成时间

以下来源身份和时间直接取自各版 `metrics.json`；全部三正式PNG及训练曲线由正式程序生成。每版结果目录和日志/父ID文件见上表。

| 来源身份 | V9.30tp | V9.40tp | V9.50tp |
|---|---|---|---|
| run fingerprint | `a0a449b4060b78bee77e68fa287d5c1aa04e88b41d7b28814bb97cdea8481d12` | `0bc900059f612abf6aa0e5249fd30b43cfd675143e7305f4a4b2d2c9d95f74d4` | `04ad4460a31fa2e8cc81eed0942e9a338806bd77b57c95fc09bd0e052e29a762` |
| 最佳checkpoint SHA256 | `0f7e7047c7e6fc1057ff59e965bd0aa6ca63fb9d086129c0d8abf022119d7c53` | `259cb45fcb29f64b539c66623b6d9992bb256025f8d399b399b6e89d49d4ebb6` | `5bec755f050c53c07f22770423e28973dcd17c3233a1da1e4dd72acab7278c25` |
| report fingerprint | `d43a7e877cbb0cbd8d0c091685a82bd690464df6c827c69627b7d8739d3c50fe` | `3ad68b91cfa31706e16c8aa23747056f27669244b914c05ba9b6444da45cba49` | `bf2d830d65c69fef979f2ab76bd29ab6e97421c4c6ed4b0fd6125c76e1b98f04` |
| performance_table.csv SHA256 | `f79e049832c87b7ec7961a0630d1cb74cce98218bd182b5e104dd158422d9eff` | `f77267d2acd4cd0556ac6ad17f821df7b40da7c050db21b74fd4a9410cc2fea4` | `b955cb290f50173205e67167db9cacf4132041ba0a9ca9ad49ead1a99ce79841` |
| 模型阶段完成UTC | `2026-12-04T23:15:42.738610+00:00` | `2026-12-04T23:18:36.356614+00:00` | `2026-12-04T23:21:42.084905+00:00` |
| 完整报告完成UTC | `2026-12-04T23:15:51.364040+00:00` | `2026-12-04T23:18:44.700109+00:00` | `2026-12-04T23:21:50.663381+00:00` |
| macro_f1_comparison.png SHA256 | `fc4b55be2cd536e47ed3b4831369dce2ec3d6bebe115b17f9f7c25f700956715` | `7d328defa06d068566c54ed040324d36f3465268b46a310c8e5d95387e95de07` | `90596e47d4bdd72630da058bb0373b62ebe192287e556eb1a287bb51f4a4e594` |
| external_confusion_matrices.png SHA256 | `7663baaf152d65c6d8a4ff8fcab3cfea28883e000fa036dfbb21d89a09a8ff71` | `1dbdf415e807c1f612ff469ab9caf2009ac626bbb037214e26f40d66b228a901` | `48c390d6c8e78db40b275f87e895ec57db60282de890fdd25c06c7fb1d5f57e5` |
| calibration.png SHA256 | `7240271cbc289a91b062c58ddf0adaf9ac8b0eeb14d3440f06dcaade5837ec59` | `e20984f3f055879cc12776a41cff04de9e93e00c6238b9bc701c4afbcd9db337` | `9c2bdc1844926dc81cb4bd05dcf6ce522bfbe1546c6b5d16ba3ed49a677bbe7d` |

### V9三个测试集的一次预测证据

各版 `evaluation.json` 中每个数据集均只有一个 `status=completed` 的预测尝试，且checkpoint与上述best一致；V8.20tp对照直接只读复用既有预测缓存，无对照新增前向或重训。

| 版本 | 测试集 | 开始UTC | 结束UTC | 完成预测尝试数 |
|---|---|---|---|---|
| V9.30tp | PTB-XL test | 2026-12-04T23:15:08.001826+00:00 | 2026-12-04T23:15:08.670429+00:00 | 1 |
| V9.30tp | Chapman-Shaoxing | 2026-12-04T23:15:08.993557+00:00 | 2026-12-04T23:15:16.973568+00:00 | 1 |
| V9.30tp | Georgia（记录级CI） | 2026-12-04T23:15:17.144533+00:00 | 2026-12-04T23:15:40.831894+00:00 | 1 |
| V9.40tp | PTB-XL test | 2026-12-04T23:18:17.988268+00:00 | 2026-12-04T23:18:18.515999+00:00 | 1 |
| V9.40tp | Chapman-Shaoxing | 2026-12-04T23:18:18.855354+00:00 | 2026-12-04T23:18:26.742902+00:00 | 1 |
| V9.40tp | Georgia（记录级CI） | 2026-12-04T23:18:26.951939+00:00 | 2026-12-04T23:18:34.591956+00:00 | 1 |
| V9.50tp | PTB-XL test | 2026-12-04T23:21:24.386058+00:00 | 2026-12-04T23:21:24.839457+00:00 | 1 |
| V9.50tp | Chapman-Shaoxing | 2026-12-04T23:21:25.179167+00:00 | 2026-12-04T23:21:32.817826+00:00 | 1 |
| V9.50tp | Georgia（记录级CI） | 2026-12-04T23:21:33.004264+00:00 | 2026-12-04T23:21:40.301328+00:00 | 1 |

### V9全部指标的共同统计与队列范围

三个主分析数据集始终放在同一张表中。每版总体9项与四类各precision/recall/F1/AUROC/AP/support共33项全部列出；非support项均为1000次有效bootstrap的95%百分位CI，support仅描述性计数。Accuracy=Micro-F1仅限本任务单标签四分类；Macro-F1是主指标。AP为非插值average precision，ECE为15等宽bin top-label ECE，未拟合外部校准。PTB-XL按真实patient_id抽样，Shaoxing按官方一记录一患者抽样，Georgia缺可信患者映射，`patient_level_ci_requirement_complete=false`。

| 数据集 / 分析 | 记录数 | 患者数 | 抽样单位数 | 抽样单位 | bootstrap seed | 患者级CI要求满足 |
|---|---|---|---|---|---|---|
| PTB-XL test / primary | 1798 | 1604 | 1604 | patient (official PTB-XL patient_id) | 10042 | True |
| Chapman-Shaoxing / primary | 8795 | 8795 | 8795 | patient (one-record-per-subject per PhysioNet ecg-arrhythmia documentation) | 10043 | True |
| Georgia / primary | 8486 | 未知 | 8486 | record; patient identity unavailable, NOT patient-level CI | 10044 | False |
| Georgia / 完整CSV敏感性 | 8544 | 未知 | 8544 | record; patient identity unavailable, NOT patient-level CI | 20044 | False |

### V9.30tp：三个主分析数据集的全部总体与每类指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.646273637374861 [0.6242951520238796, 0.6681490335511809] | 0.6719727117680501 [0.6618533257532689, 0.6820949403069927] | 0.5384162149422579 [0.5283967711524864, 0.549142705632807] |
| Micro-F1 | 0.646273637374861 [0.6242951520238796, 0.6681490335511809] | 0.6719727117680501 [0.6618533257532689, 0.6820949403069927] | 0.5384162149422579 [0.5283967711524864, 0.549142705632807] |
| Balanced accuracy | 0.4192839925686652 [0.393993870585059, 0.44284190600884416] | 0.43289887572141694 [0.42294693207077716, 0.4438548133097829] | 0.4447425501167754 [0.4343956466972418, 0.45582434426073043] |
| Macro precision | 0.4607923662915627 [0.4248912049241749, 0.4951485621328898] | 0.4569497109129138 [0.4389447676792621, 0.4750964142990952] | 0.4862472548707935 [0.47142801685750707, 0.5013435833253365] |
| Macro recall | 0.4192839925686652 [0.393993870585059, 0.44284190600884416] | 0.43289887572141694 [0.42294693207077716, 0.4438548133097829] | 0.4447425501167754 [0.4343956466972418, 0.45582434426073043] |
| Macro-F1（主指标） | 0.4213072916020332 [0.3934257213278881, 0.4461889408032887] | 0.41888987637024694 [0.4074274749978595, 0.4307462407870951] | 0.4453275839802775 [0.43378427639111233, 0.4579133114136437] |
| Macro AUROC | 0.8129251711705612 [0.7973595455043704, 0.8274314731554931] | 0.7884799665428064 [0.780977699495004, 0.795611378843841] | 0.7649991638498498 [0.7578324553641267, 0.772383127860386] |
| Macro AUPRC（AP） | 0.4785205010790471 [0.4567523286794741, 0.5057671888656659] | 0.43601034635761887 [0.4274285647448444, 0.4466925728047776] | 0.4928074861724053 [0.48204507884924086, 0.5049781537953378] |
| Top-label ECE（15 bins） | 0.05332692033788386 [0.040360499110616684, 0.07382376138120444] | 0.03209761048054546 [0.02605424398578589, 0.04135304914161588] | 0.0668735911851499 [0.05802140637877526, 0.0771954998507439] |
| Normal precision | 0.740990990990991 [0.7176009878135714, 0.7635001237404393] | 0.8120026525198939 [0.8023020632361885, 0.8214688620577437] | 0.5856486108335 [0.5726798283206068, 0.5996391975217625] |
| Normal recall | 0.8665496049165935 [0.845463818638079, 0.8846548260090973] | 0.8721509971509972 [0.862907346603173, 0.8808587894699732] | 0.804723976929415 [0.7920373626709938, 0.8164218996834643] |
| Normal F1 | 0.7988668555240793 [0.7802463493822032, 0.8146694626137613] | 0.8410027472527473 [0.8334712219125596, 0.8482355112587671] | 0.6779268857010643 [0.6666666666666666, 0.6889836462801865] |
| Normal AUROC | 0.8093128040063895 [0.789614492424456, 0.8282678557965135] | 0.8556897775107117 [0.8471417809428817, 0.8639276738242048] | 0.7745203194100896 [0.7639654496649317, 0.7845551565204457] |
| Normal AUPRC（AP） | 0.8836548685235182 [0.8664816415431243, 0.9006685176711094] | 0.9017554100439407 [0.8935231402241091, 0.9096469498382342] | 0.7277589992803495 [0.713571792267407, 0.7437679740375137] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3684210526315789 [0.2843690496797646, 0.453030303030303] | 0.375 [0.3370131460365973, 0.41472602085641164] | 0.4689507494646681 [0.43848478241614486, 0.5000130890052356] |
| CD recall | 0.23863636363636365 [0.17713417521704813, 0.30647104547221143] | 0.19388646288209607 [0.1717899577319473, 0.21558218309144422] | 0.38522427440633245 [0.35841855115840815, 0.4151290872048362] |
| CD F1 | 0.2896551724137931 [0.2222002635046113, 0.3540405020703934] | 0.2556131260794473 [0.22821082464126777, 0.2822444215377153] | 0.42298406566875907 [0.39691696228958673, 0.4501761335159952] |
| CD AUROC | 0.8175337686358032 [0.7862869402753616, 0.8482366146633867] | 0.7621834061135371 [0.7491819624343916, 0.7747504397421779] | 0.8165237182785205 [0.804642734665714, 0.8297286514730952] |
| CD AUPRC（AP） | 0.3216754120947382 [0.26563907000129927, 0.3953856991293349] | 0.28123471325454324 [0.2605834460645875, 0.30505505448698217] | 0.42106248794332857 [0.3926167273069751, 0.4542476449375726] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.3893129770992366 [0.3294416509532788, 0.4440013986013986] | 0.37583892617449666 [0.35524439166130023, 0.39775666939403836] | 0.49075462268865566 [0.46757301296987613, 0.5130034581060982] |
| STTC recall | 0.45132743362831856 [0.3855768207928516, 0.5167464114832536] | 0.5875706214689266 [0.5605283186136759, 0.6170534684793393] | 0.44134831460674157 [0.4204980184636743, 0.46282098427313495] |
| STTC F1 | 0.4180327868852459 [0.3610283975659229, 0.46850562429696285] | 0.45843828715365237 [0.4370853445290489, 0.4811084210587232] | 0.4647420728821581 [0.44520543103242766, 0.483940330701251] |
| STTC AUROC | 0.8651624670674863 [0.842428392749874, 0.8860700600645569] | 0.801618616509241 [0.7880073975425985, 0.8149040793464772] | 0.7508557881947996 [0.740072405460431, 0.7624191180262078] |
| STTC AUPRC（AP） | 0.424766572645198 [0.36711798289102143, 0.4896422899710517] | 0.3795527623171702 [0.35269190644509046, 0.40830581947819355] | 0.48606008104889586 [0.4652225538937455, 0.5084570178506359] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.34444444444444444 [0.24386548410938655, 0.45004032258064514] | 0.26495726495726496 [0.2097363175063429, 0.32328220081135906] | 0.39963503649635035 [0.3605313092979127, 0.4397370494794907] |
| HYP recall | 0.12062256809338522 [0.08169628772741613, 0.1577097048516927] | 0.0779874213836478 [0.059508040349124734, 0.09686313546326554] | 0.14767363452461227 [0.13028276261831576, 0.16632312106627176] |
| HYP F1 | 0.1786743515850144 [0.12499114730878187, 0.22941417550626808] | 0.12050534499514091 [0.0934324183738008, 0.14773231576116191] | 0.21565731166912852 [0.19219174598075045, 0.24013445823926946] |
| HYP AUROC | 0.7596916449725657 [0.7317861004397812, 0.7866215795463498] | 0.7344280660377358 [0.7177146800935077, 0.7498719311432098] | 0.7180968295159892 [0.7034504410297419, 0.7311699238201264] |
| HYP AUPRC（AP） | 0.2839851510527337 [0.2424938305955118, 0.33474434017877713] | 0.1814984998148215 [0.16547121236049658, 0.2011861473628753] | 0.3363483764170471 [0.3159487867714357, 0.3587956345631589] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### V9.40tp：三个主分析数据集的全部总体与每类指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.6368186874304783 [0.6141768883240384, 0.657824553756515] | 0.6579874928936896 [0.647640704945992, 0.6681097214326323] | 0.5280461937308508 [0.5182594862125854, 0.5393589441432949] |
| Micro-F1 | 0.6368186874304783 [0.6141768883240384, 0.657824553756515] | 0.6579874928936896 [0.647640704945992, 0.6681097214326323] | 0.5280461937308508 [0.5182594862125854, 0.5393589441432949] |
| Balanced accuracy | 0.42038277010668124 [0.393945068522799, 0.4431722262639031] | 0.4291959763808828 [0.41686573152147066, 0.44058022072694725] | 0.4502189844108613 [0.44033504145047436, 0.4618251081560713] |
| Macro precision | 0.44798170839217455 [0.4162197074660881, 0.47486116781403565] | 0.44730411793691593 [0.43291890191973725, 0.46096443802430226] | 0.47247677335157134 [0.46068596886082963, 0.48542747870867864] |
| Macro recall | 0.42038277010668124 [0.393945068522799, 0.4431722262639031] | 0.4291959763808828 [0.41686573152147066, 0.44058022072694725] | 0.4502189844108613 [0.44033504145047436, 0.4618251081560713] |
| Macro-F1（主指标） | 0.4306685121064449 [0.40219361957998134, 0.4534540312557725] | 0.4306589545297351 [0.4177580683416006, 0.44291782734900154] | 0.4498820773943182 [0.43888288552556126, 0.46198793977365393] |
| Macro AUROC | 0.7983651521127002 [0.7819597291790948, 0.8142768173128843] | 0.78176609395023 [0.7739518926249176, 0.7890211833834685] | 0.7622286786446922 [0.7544255506625458, 0.7693853419974718] |
| Macro AUPRC（AP） | 0.4752620250814226 [0.45228571460465333, 0.5021361125438223] | 0.4322659564062502 [0.4236580723343238, 0.4419801443467369] | 0.4827215535927241 [0.47228585285351143, 0.4943585046733529] |
| Top-label ECE（15 bins） | 0.07122324002664267 [0.056946556835959, 0.0921889578709916] | 0.05984943258687812 [0.05160140851204405, 0.06933392319813446] | 0.11195335961964342 [0.10165618139835157, 0.12171107284196164] |
| Normal precision | 0.7576470588235295 [0.7342166796570537, 0.7816835829241017] | 0.8057734023026865 [0.7965916515111147, 0.8160939013528908] | 0.5890467366687255 [0.5760266376319259, 0.6043415932828179] |
| Normal recall | 0.8481123792800702 [0.8269125980819528, 0.8677791311125187] | 0.8598646723646723 [0.850998788854341, 0.8685627348499255] | 0.7857731392474595 [0.7727247942896798, 0.7993496169551169] |
| Normal F1 | 0.8003314001657 [0.7827181208053692, 0.8167349776739635] | 0.8319407356361443 [0.8248159759518962, 0.8390594914277998] | 0.67333490232996 [0.6625663723341975, 0.6855346574511755] |
| Normal AUROC | 0.8056577329366734 [0.7859063704978938, 0.8247134758871477] | 0.8489224155314121 [0.840308061014605, 0.8568974431141992] | 0.7722393370537188 [0.7620351406415243, 0.7829107907482535] |
| Normal AUPRC（AP） | 0.8773771415135606 [0.8594264251671239, 0.8956449628383585] | 0.9037466173389992 [0.8958533061709302, 0.9109111666248502] | 0.7373451970038254 [0.7226092813949443, 0.7525183363361738] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.36423841059602646 [0.2940980392156863, 0.43196944899072554] | 0.3632286995515695 [0.3276365306897393, 0.4003263021780417] | 0.43054357204486626 [0.40298793559569424, 0.45800226445380804] |
| CD recall | 0.3125 [0.24277316347718728, 0.3825222482435597] | 0.21222707423580786 [0.18906615061703805, 0.2355595238095238] | 0.4388742304309587 [0.4109927000620417, 0.469523192827394] |
| CD F1 | 0.3363914373088685 [0.26934501262626265, 0.3965552864063836] | 0.2679162072767365 [0.24106972464558343, 0.2955575746634694] | 0.4346689895470383 [0.4103006273513104, 0.45950616074957246] |
| CD AUROC | 0.814475675372716 [0.7812086345632528, 0.8462980324022128] | 0.730870565402289 [0.7153443163411706, 0.7456918807739482] | 0.816731597511816 [0.8050279814019567, 0.828669396110354] |
| CD AUPRC（AP） | 0.34452331994058466 [0.2836035197691568, 0.41570690065635224] | 0.2706590956580153 [0.2501078722191911, 0.2939626556747694] | 0.38549130098196754 [0.35785206714428364, 0.41526353951576267] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.39779005524861877 [0.32619729961296423, 0.46316086827237585] | 0.3664072632944228 [0.3428679512435361, 0.39094186400005176] | 0.4971997510889857 [0.473233105665606, 0.5207258419052438] |
| STTC recall | 0.3185840707964602 [0.25444070674044267, 0.375617472953664] | 0.45601291364003227 [0.42776347494881484, 0.4840923797636608] | 0.3591011235955056 [0.3398993010281047, 0.37965995416951503] |
| STTC F1 | 0.3538083538083538 [0.29353098637248537, 0.40742630385487527] | 0.40632865875584323 [0.3834510779604129, 0.4300701143550757] | 0.41701461377870563 [0.3977705254035614, 0.43662413468177186] |
| STTC AUROC | 0.8416480893512577 [0.8154380397729005, 0.8651352869959744] | 0.7841398697099857 [0.770929194272429, 0.7976202618792896] | 0.7375371705349147 [0.7252220375930652, 0.7494857608261138] |
| STTC AUPRC（AP） | 0.4181483512763863 [0.34937959318611905, 0.485368058743977] | 0.359975009856809 [0.3336137107526041, 0.3862494412250215] | 0.4698817097658352 [0.44764707855274083, 0.491461676514494] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.27225130890052357 [0.20649383078730904, 0.33668738428987044] | 0.25380710659898476 [0.21888428386178138, 0.28855890327648687] | 0.373117033603708 [0.34352703505644683, 0.4042559181521947] |
| HYP recall | 0.20233463035019456 [0.15093965259059597, 0.2530132776001967] | 0.18867924528301888 [0.16132710105985967, 0.21718301169235749] | 0.21712744436952125 [0.19659915321451898, 0.2379744501687351] |
| HYP F1 | 0.23214285714285715 [0.17671132082637095, 0.2824661438059264] | 0.21645021645021645 [0.18781351763803594, 0.24597223184504072] | 0.27450980392156865 [0.25210756348674895, 0.2982255425285165] |
| HYP AUROC | 0.7316791107901535 [0.7005940746811296, 0.7592046556949045] | 0.7631315251572327 [0.7484363459899115, 0.777353181579935] | 0.7224066094783191 [0.7077191928235895, 0.735166286512967] |
| HYP AUPRC（AP） | 0.260999287595159 [0.2231472041787194, 0.30656539615116385] | 0.19468310277117737 [0.17870354324219334, 0.2146187571662428] | 0.33816800661926827 [0.3174623308213345, 0.36061481215777885] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### V9.50tp：三个主分析数据集的全部总体与每类指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.6318131256952169 [0.6097838878890537, 0.6529029340636421] | 0.6364980102330869 [0.6266031836270608, 0.6459351904491188] | 0.5124911619137402 [0.5016468300730614, 0.523568230025925] |
| Micro-F1 | 0.6318131256952169 [0.6097838878890537, 0.6529029340636421] | 0.6364980102330869 [0.6266031836270608, 0.6459351904491188] | 0.5124911619137402 [0.5016468300730614, 0.523568230025925] |
| Balanced accuracy | 0.45844246101807146 [0.42885233801864175, 0.4842839965429004] | 0.4323990431650525 [0.4217843518194863, 0.4432905358385122] | 0.44345243555978603 [0.43266610825845386, 0.45476871538423475] |
| Macro precision | 0.45630999323124166 [0.42584194495892586, 0.4834174290061938] | 0.4249217721290437 [0.4126591857460362, 0.4374062108293881] | 0.446618664402742 [0.43407889906475117, 0.4599566965924463] |
| Macro recall | 0.45844246101807146 [0.42885233801864175, 0.4842839965429004] | 0.4323990431650525 [0.4217843518194863, 0.4432905358385122] | 0.44345243555978603 [0.43266610825845386, 0.45476871538423475] |
| Macro-F1（主指标） | 0.45173714758254524 [0.4218531058989086, 0.47598316273568325] | 0.41867204451521944 [0.40746184799338403, 0.4294166385386715] | 0.43642140020310877 [0.4252718994988676, 0.44769372200700985] |
| Macro AUROC | 0.79343638978874 [0.7763941163990844, 0.808418744947968] | 0.7575311096217505 [0.7498426090753796, 0.7657029606499633] | 0.7372379652101863 [0.7297102201264304, 0.744667190439835] |
| Macro AUPRC（AP） | 0.4615476200147145 [0.4391553647312353, 0.48869816314975584] | 0.4081765029423706 [0.400573433832068, 0.41762449865535045] | 0.4483418191881167 [0.43903176976298797, 0.45928218765702317] |
| Top-label ECE（15 bins） | 0.10121175611973869 [0.08314984605050874, 0.12199680938296682] | 0.12052921882198912 [0.11175745166435778, 0.12914794321804646] | 0.16399415669338954 [0.15357599327932922, 0.17425387825412117] |
| Normal precision | 0.7728813559322034 [0.7502130747731123, 0.7969549534970871] | 0.8301540719002201 [0.8199404590630462, 0.8400251720888361] | 0.6047047970479705 [0.5902386283507902, 0.6201412485677428] |
| Normal recall | 0.800702370500439 [0.7761842126112136, 0.8235848476809652] | 0.8059116809116809 [0.7955607430601347, 0.8167204162714845] | 0.7201318319143093 [0.7055069860635712, 0.7347173028931114] |
| Normal F1 | 0.7865459249676585 [0.7686272781479273, 0.8045092907357222] | 0.8178532706902782 [0.8094836403260341, 0.8252183109913447] | 0.6573899962391877 [0.644994952315554, 0.6697058622405969] |
| Normal AUROC | 0.7950961962480733 [0.77444524098137, 0.8140441298323483] | 0.8341748041142505 [0.8249683993714965, 0.84270610440534] | 0.7532379910145008 [0.7425994368022992, 0.7641501660356762] |
| Normal AUPRC（AP） | 0.8702492281744386 [0.8493201104630757, 0.8883645690887219] | 0.8814747505829723 [0.8717099709881628, 0.8904463603234801] | 0.7000394305504113 [0.6839663231595166, 0.7165772740533497] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3142857142857143 [0.2468810916179337, 0.37581131078224095] | 0.32840549102428723 [0.2975278479011161, 0.3564794460924989] | 0.38074074074074077 [0.3548698629854063, 0.40721025725737986] |
| CD recall | 0.3125 [0.23778080872913993, 0.3858695652173913] | 0.27161572052401745 [0.24540571360629512, 0.29623800401725936] | 0.4520668425681618 [0.4242153598683226, 0.4838403664469424] |
| CD F1 | 0.31339031339031337 [0.24449881489410505, 0.37209625322997414] | 0.29732313575525815 [0.2706109070459398, 0.32136360576459483] | 0.4133494169682348 [0.38813728197566905, 0.43843204643525413] |
| CD AUROC | 0.7896431173635242 [0.751311438311791, 0.8229388086181785] | 0.7159632388617747 [0.6989319476539931, 0.7322660111757864] | 0.7798474547000992 [0.765905860074608, 0.7939335066568802] |
| CD AUPRC（AP） | 0.28579353869782825 [0.22968038299170543, 0.35058047577312157] | 0.26889186037498014 [0.2467928306079335, 0.2929501672572626] | 0.35127443941812075 [0.32603118318016344, 0.3793413453684083] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.41114982578397213 [0.35214858517585057, 0.4648009585289515] | 0.343480466768138 [0.3227218028790118, 0.3645939141175417] | 0.4724950884086444 [0.4514723082981347, 0.4913962078534372] |
| STTC recall | 0.5221238938053098 [0.453813491852874, 0.5862151856763925] | 0.546408393866021 [0.5196773278356754, 0.5734721701555462] | 0.43235955056179776 [0.4116599283677827, 0.4511196753699519] |
| STTC F1 | 0.4600389863547758 [0.40073724007561434, 0.5069393384244869] | 0.42180685358255454 [0.40064283243111243, 0.443631395379273] | 0.4515371978408824 [0.4340157917220845, 0.46796578546685574] |
| STTC AUROC | 0.8483077754509221 [0.8233311858532901, 0.8697879479562763] | 0.7708850590329895 [0.7577740509809556, 0.7849498341939858] | 0.7236797797673847 [0.7119875489002426, 0.7355353667967881] |
| STTC AUPRC（AP） | 0.40887400366846166 [0.34370740581107906, 0.4760446086220981] | 0.3166387210017036 [0.29493538827662835, 0.341511739431014] | 0.4529920068350173 [0.43273053151280977, 0.4744216164831217] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.3269230769230769 [0.2533271604938272, 0.3989057271067843] | 0.1976470588235294 [0.16278413565016536, 0.23499113139795216] | 0.3285340314136126 [0.2948175176389415, 0.3623587517157161] |
| HYP recall | 0.19844357976653695 [0.15079365079365079, 0.24903656126482213] | 0.10566037735849057 [0.08553072933907094, 0.12704640863588135] | 0.16925151719487525 [0.14993130552415712, 0.18923361859135338] |
| HYP F1 | 0.2469733656174334 [0.1913278063251576, 0.30151935419672615] | 0.1377049180327869 [0.11283934089940324, 0.1633720889786764] | 0.22340898976412996 [0.1998230654112365, 0.2462965243568692] |
| HYP AUROC | 0.7406984700924408 [0.7098347806810326, 0.7698902080984578] | 0.7091013364779875 [0.6928236138602334, 0.725616171239263] | 0.6921866353587601 [0.6773223633522029, 0.705478099644828] |
| HYP AUPRC（AP） | 0.2812737095181294 [0.2404643960659766, 0.3336540788275585] | 0.16570067980982628 [0.15143074809996007, 0.1843810052348287] | 0.2890613999489176 [0.2703808041437704, 0.3085952424219053] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### V9与V8.20tp：Georgia完整CSV敏感性全部指标

本分析使用同一次Georgia预测中的全部8544条记录，包括主分析排除的上游七指标全零行；这是固定CSV标签敏感性分析，不重新预测或改变主分析。下表四模型全部总体和每类指标及95%CI直接转录正式CSV；V8.20tp数值在三份报告中一致，仅列一次。区间均为记录级，1000次有效bootstrap，seed20044，患者级CI要求仍未满足。

| 指标 | V8.20tp | V9.30tp | V9.40tp | V9.50tp |
|---|---|---|---|---|
| Accuracy | 0.5225889513108615 [0.5119323501872659, 0.533941947565543] | 0.5369850187265918 [0.5259831460674157, 0.5475275046816479] | 0.526685393258427 [0.5161487593632959, 0.5373361423220974] | 0.5110018726591761 [0.5008192883895131, 0.5215385065543071] |
| Micro-F1 | 0.5225889513108615 [0.5119323501872659, 0.533941947565543] | 0.5369850187265918 [0.5259831460674157, 0.5475275046816479] | 0.526685393258427 [0.5161487593632959, 0.5373361423220974] | 0.5110018726591761 [0.5008192883895131, 0.5215385065543071] |
| Balanced accuracy | 0.45228992201238916 [0.4407297113887718, 0.4639915653764436] | 0.4434801672229421 [0.43307387235859773, 0.4539989828053473] | 0.4488141967701479 [0.43819618798337295, 0.4589240490001271] | 0.44191700820886093 [0.4310844356165461, 0.4526512120919826] |
| Macro precision | 0.4616746797037445 [0.44960387523782136, 0.4743155347016094] | 0.48497514551828597 [0.47061888684884, 0.5001714631835343] | 0.47158496437996406 [0.45919310736185115, 0.4838830468539781] | 0.4452332173249273 [0.4329954078222134, 0.4577340186949732] |
| Macro recall | 0.45228992201238916 [0.4407297113887718, 0.4639915653764436] | 0.4434801672229421 [0.43307387235859773, 0.4539989828053473] | 0.4488141967701479 [0.43819618798337295, 0.4589240490001271] | 0.44191700820886093 [0.4310844356165461, 0.4526512120919826] |
| Macro-F1（主指标） | 0.4540663040262713 [0.44252465061408647, 0.4659698261342152] | 0.443871633419348 [0.4321354527830791, 0.45546703263199684] | 0.448658344680206 [0.4367010928600748, 0.45975936030540004] | 0.43488971954811007 [0.4240757109159123, 0.44586142836022585] |
| Macro AUROC | 0.750542706658305 [0.7434258936577077, 0.757801611978004] | 0.7634739100093253 [0.7566342345266931, 0.7706257546598342] | 0.7607223159893383 [0.75370652187264, 0.7682958157399914] | 0.7356514013493338 [0.7286238132620751, 0.7435416577550833] |
| Macro AUPRC（AP） | 0.4646612764442861 [0.4552238596701979, 0.4759224337181616] | 0.4909729461775528 [0.4802527086294695, 0.5038066022350934] | 0.48146954683468834 [0.471568704492359, 0.49318554623871774] | 0.44689255556535423 [0.43733188455051314, 0.4589763887715817] |
| Top-label ECE（15 bins） | 0.07491149333016145 [0.06544055447046913, 0.08544843075212705] | 0.0679672271927142 [0.059474292633207415, 0.07734715990767525] | 0.11296126325981001 [0.10344917704743657, 0.12275802687870875] | 0.16528193859822965 [0.15547224520287067, 0.1744717538995103] |
| Normal precision | 0.6189703153988868 [0.6051250860683957, 0.6337154695953106] | 0.5835649067090115 [0.5696116522145533, 0.5969509306648808] | 0.5868410298324479 [0.5732584143010664, 0.6004504602270547] | 0.6033019949552855 [0.5900352488115748, 0.6177208675619196] |
| Normal recall | 0.7298331966092425 [0.7161831576472231, 0.7438818675682043] | 0.8039376538146021 [0.7913191743236174, 0.8158150003232715] | 0.7853431774678699 [0.7718914565785667, 0.7980567388164561] | 0.7194421657095981 [0.7040888368414796, 0.7333178099792091] |
| Normal F1 | 0.6698456519011168 [0.658098495901469, 0.6818024464070609] | 0.6762507188039103 [0.6644314085008278, 0.6872170068222357] | 0.6717343000818617 [0.6602722575896881, 0.6830865874827496] | 0.656273384884011 [0.6453384075972021, 0.668479151799737] |
| Normal AUROC | 0.7685489995696563 [0.7580791328913359, 0.7785924807770128] | 0.7732275821311153 [0.7631638968377006, 0.7833806539017478] | 0.7712687374533195 [0.7614509998067205, 0.7816392405694116] | 0.7522586332996097 [0.7419124800343458, 0.762835589309924] |
| Normal AUPRC（AP） | 0.7232583847005393 [0.7081673446605209, 0.7397965221940129] | 0.7259051493988954 [0.7104665673358928, 0.7424084904202118] | 0.7354394416835721 [0.7212894413112761, 0.7511610413232102] | 0.6981700895294429 [0.6829956954157479, 0.7157523155414777] |
| Normal support（条数） | 3657（计数，无CI） | 3657（计数，无CI） | 3657（计数，无CI） | 3657（计数，无CI） |
| CD precision | 0.38248048568950566 [0.35528064631907974, 0.4104494324653391] | 0.46709129511677283 [0.4356981028788032, 0.49844960749757156] | 0.4309012875536481 [0.40205976971000523, 0.45865364291602373] | 0.3784773060029283 [0.3531062035991617, 0.40498873738787367] |
| CD recall | 0.3821490467937608 [0.3531892568721851, 0.40954833188236855] | 0.38128249566724437 [0.3558140942847917, 0.40773439472355466] | 0.43500866551126516 [0.4064504052939278, 0.4622483966795302] | 0.4480069324090121 [0.41853204448558734, 0.47625309343616007] |
| CD F1 | 0.3823146944083225 [0.3559881950696461, 0.40653973218550904] | 0.4198473282442748 [0.39377059031569767, 0.44498662933833477] | 0.4329452350150927 [0.40630584323183505, 0.45866663622659287] | 0.4103174603174603 [0.38628643009452485, 0.43525895607067594] |
| CD AUROC | 0.8054546403285155 [0.7926894087239366, 0.8177544231103068] | 0.8133504571965957 [0.8002868910698366, 0.8262486033617522] | 0.8134179989352796 [0.8012544433920149, 0.8254680599698152] | 0.7769035982392244 [0.7625370599290777, 0.7914024358612003] |
| CD AUPRC（AP） | 0.3565775559738526 [0.3318481969157745, 0.3835610576201782] | 0.41704459613106376 [0.38628649502245194, 0.44569289768302484] | 0.3832850841172909 [0.3553303858431154, 0.4118409393760865] | 0.3489401341914857 [0.322485696698773, 0.37908819056893345] |
| CD support（条数） | 1154（计数，无CI） | 1154（计数，无CI） | 1154（计数，无CI） | 1154（计数，无CI） |
| STTC precision | 0.5102925243770314 [0.48632097396073104, 0.5333402813965606] | 0.4910625620655412 [0.46842256423661954, 0.5137527209613522] | 0.4969059405940594 [0.47329830144385177, 0.5221060877248114] | 0.4714773281326182 [0.4487850789404287, 0.49296475081511715] |
| STTC recall | 0.4214765100671141 [0.400515032024004, 0.4424286971669862] | 0.4425055928411633 [0.4218872525243347, 0.46339161234929865] | 0.3592841163310962 [0.34043497558810476, 0.3809544907905563] | 0.43266219239373604 [0.41247589078852603, 0.4531062727818336] |
| STTC F1 | 0.46165155599117863 [0.4419853037297978, 0.4810383468759103] | 0.46552129912920687 [0.4460226433810107, 0.4851627577764288] | 0.4170345364840301 [0.3978138415628948, 0.43768177543107006] | 0.4512365842277182 [0.4330944388137576, 0.46957230513859066] |
| STTC AUROC | 0.7425339249387349 [0.731027352354311, 0.7539794926017909] | 0.7511630875674572 [0.740027247332325, 0.7629058333695816] | 0.738014724889659 [0.7260151035069741, 0.7503890977379544] | 0.7237772962384974 [0.7118658025757334, 0.735854218906277] |
| STTC AUPRC（AP） | 0.49091492864706404 [0.4684646894517637, 0.5129907221060211] | 0.48545447628831484 [0.4640394636605844, 0.5079117354254894] | 0.46980295618563345 [0.4494097356974599, 0.4909315866384268] | 0.4521597946341442 [0.43115335542691413, 0.4737680972349862] |
| STTC support（条数） | 2235（计数，无CI） | 2235（计数，无CI） | 2235（计数，无CI） | 2235（计数，无CI） |
| HYP precision | 0.33495539334955393 [0.30896211880435964, 0.36003236245954695] | 0.3981818181818182 [0.359396894965894, 0.440679535467671] | 0.3716915995397008 [0.339094894445153, 0.4016493232831443] | 0.3276762402088773 [0.2951648398657705, 0.36011187637783115] |
| HYP recall | 0.2757009345794392 [0.25331521244654714, 0.2985489705110187] | 0.14619492656875835 [0.12915626340211703, 0.1636645330133952] | 0.21562082777036048 [0.1942431787727018, 0.23521690410496088] | 0.16755674232309747 [0.14954122031394587, 0.18485746649654886] |
| HYP F1 | 0.3024533138044672 [0.27903070802789204, 0.324408570703631] | 0.2138671875 [0.19173792612061685, 0.2368553419269752] | 0.2729193071398395 [0.24912233503500306, 0.2946645907541755] | 0.22173144876325088 [0.1986635476300803, 0.24198027794587418] |
| HYP AUROC | 0.6856332617963131 [0.6721799435182185, 0.6991828822560148] | 0.7161545131421325 [0.7029742778845746, 0.7297431618800466] | 0.7201878026790949 [0.7071915590413163, 0.7339912580389524] | 0.6896660776200039 [0.6774662210199021, 0.7030480913137049] |
| HYP AUPRC（AP） | 0.2878942364556888 [0.2704260923018586, 0.3075105433481419] | 0.3354875628919374 [0.3140097662613557, 0.3600292052134039] | 0.3373507053522569 [0.31549623057056997, 0.36058137543328495] | 0.288300203906344 [0.2705523196727634, 0.3078733153032018] |
| HYP support（条数） | 1498（计数，无CI） | 1498（计数，无CI） | 1498（计数，无CI） | 1498（计数，无CI） |

| Georgia完整CSV敏感性配对Macro-F1差值 | 点估计 [95% CI下界, 上界] |
|---|---|
| V9.30tp−V8.20tp | -0.010194670606923306 [-0.023015393683122488, 0.002584657996224955] |
| V9.40tp−V8.20tp | -0.005407959346065305 [-0.018706676436154146, 0.007213567482221079] |
| V9.50tp−V8.20tp | -0.01917658447816123 [-0.03165942001385547, -0.006090901009864404] |

30tp和40tp敏感性差值CI均包含0，50tp敏感性差值CI完全低于0，与其Georgia主分析下降方向一致。该区间仍仅描述固定模型、固定标签规则下的记录抽样不确定性。

### V9统一归档与交付范围

三版实际计算、全部指标/CI、配对报告和正式图表均已完整完成。唯一最终归档路径固定为 `outputs/ptbxl_patch_v9.zip`，包含新三源码、共享冻结依赖与出处、README/必要license、三个正式log/ID、三个版本的权重/history/config/selection/metrics/evaluation/预测/cohort/CSV/PNG及V8.20tp只读对照来源；不重打旧包。归档身份（文件数、字节数、SHA256）在生成成功后补记于外部README和既有执行日志；包内README是打包前的方法与完整结果快照。统一交付后暂停既有heartbeat，保留父分配和聊天；不扩展其他模型、IG、子组或新seed。

## 2026-12-04：V8.20tp / V8.15tp 三数据集评估及 V7 配对报告均已完整完成

用户授权的V8两版均已实际完成，保留 **4层encoder、D128 / 4 heads / FFN2048**。唯一both队列在login2窗口 `eeg_a100_48h:v8` 按20tp→15tp串行完成。**V8.20tp步骤3642365.7 / ecg_patch20_v8：COMPLETED 0:0**，2026-12-04 **22:53:15—22:57:39 UTC（16:53:15—16:57:39 America/Chicago）**，4分24秒，26epochs、best14、validation Macro-F1 **0.457403711995424**，实际参数 **2,499,605**。**V8.15tp步骤3642365.8 / ecg_patch15_v8：COMPLETED 0:0**，**22:57:40—23:02:23 UTC（16:57:40—17:02:23 America/Chicago）**，4分43秒，36epochs、best24、validation Macro-F1 **0.46881252309683935**，实际参数 **2,491,925**。两版均在v330-007执行，均patience早停。父分配3642365继续保留；既有V7及所有已交付源码、权重、缓存、报告和ZIP不改动。全部正式结果已准备，唯一交付包固定为 `outputs/ptbxl_patch_v8.zip`；归档身份在成功后记入外部README。

两版 `metrics.json complete=true`，各自268行正式报告全部complete，所有非support指标和配对差值均有1000次有效bootstrap。正式日志含 `COMPLETE_V8_COMPARISON`、`COMPLETE_V8`、`END_V8 exit_status=0` 及 `END_UTC ... EXIT_CODE=0`；20tp日志还保存总队列结束 **`V8_QUEUE_END_UTC=2026-12-04T23:02:24Z EXIT_CODE=0 CURRENT=complete COMPLETED=20,15`**。完整表格与图表均由正式程序一次生成；本节只读取既有CSV/JSON转录，没有新指标计算或推理。


**最终交付记录（2026-12-04 23:05 UTC）**：唯一 `outputs/ptbxl_patch_v8.zip` 已生成，包含 **66项正式文件，102,076,664 bytes**，SHA256 **`15a0b64c9c911affac66380fe9fb1279275117039ccbb7a3879e92a00d4f0fd3`**。归档清单、两版完成metrics和包内README快照均已确认；快照SHA256为 `473163bd24f6208465243b1029a3f343fdcb378d86bf18c7950f2bb16a5acd45`。包内README保留完整方法与结果，不为写入自身ZIP哈希重新打包。既有执行日志记录归档命令、时间、文件清单和退出状态。完成监控已暂停；父分配3642365仍保留，聊天未归档。

### V8两版统一结果：三个主分析数据集的Macro-F1与配对CI

下表每格为正式CSV原始 **点估计 [95% CI下界, 上界]**。主对照固定为V7，主差分别为V8.20tp−V7和V8.15tp−V7，均由各正式报告共享患者/记录bootstrap输出。

| 模型 / 配对对照 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| V7 | 0.449178951003652 [0.4187013525204873, 0.47604233404079893] | 0.4434088504753373 [0.4314925774131345, 0.4553851474842481] | 0.4558039812109752 [0.44445981558660597, 0.46742070238343] |
| V8.20tp | 0.44112339858824845 [0.41210539466430995, 0.46656931986330963] | 0.42338161395695134 [0.41154255680581486, 0.4355770455863984] | 0.4544055197712377 [0.4433083210218422, 0.46535294086369655] |
| V8.15tp | 0.42031549797184636 [0.3930191016908076, 0.44533559507934617] | 0.44624071638561397 [0.4344937236731376, 0.45871426360610834] | 0.44475083345812993 [0.4335479257984792, 0.45612023626402165] |
| V8.20tp−V7 | -0.008055552415403566 [-0.03754911793080177, 0.01936918283571703] | -0.02002723651838595 [-0.032489325847296274, -0.006770979178536947] | -0.0013984614397374862 [-0.013377909353394307, 0.010289892597819443] |
| V8.15tp−V7 | -0.028863453031805653 [-0.0567340127389266, 0.0011482461920651085] | 0.0028318659102766763 [-0.010187511643725264, 0.015739903730584304] | -0.011053147752845272 [-0.02292477710849029, 0.0004929697011372745] |

**本次两种更细patch加4层encoder的组合，没有给出改善主Macro-F1的明确证据。** 20tp相对V7在PTB-XL、Shaoxing、Georgia分别变化 **−0.8056、−2.0027、−0.1398个百分点**；只有Shaoxing的配对CI完全低于0。15tp分别变化 **−2.8863、+0.2832、−1.1053个百分点**，三个主分析配对CI都包含0，其Georgia敏感性CI也包含0。15tp的Shaoxing点估计略高，不能据此称为明确提升。

所有区间限于单seed、固定checkpoint的测试抽样，不包含重训随机性；V8与V7同时改变patch步距、CNN物理感受野、token数和encoder深度，不能分开归因于其中一项。两版对V7的探索性配对区间未作多重比较调整；没有新增20tp与15tp直接配对统计。**Georgia仍仅记录级CI，患者级要求未满足。** 两版全部总体、每类指标与敏感性结果分列如下，三主数据集始终放在同一表中。

### V8.20tp 正式完成证据与来源

`results/patch20_v8_seed42/metrics.json` 中 `complete=true`、`model_stage_complete=true`，模型阶段完成时间 `2026-12-04T22:57:30.104257+00:00`，报告完成时间 `2026-12-04T22:57:38.489638+00:00`。正式CSV共 **268行**，全部complete；全部非support指标及配对差值均为 **1000次有效bootstrap**。以下数值只转录正式CSV/JSON，不重新计算指标、区间或运行推理。

| 来源身份 | 正式记录 |
|---|---|
| V8.20tp run fingerprint | `14a549cfb861bc675186ada8f99d60b2c3fc625ff3c4de48b2b597d5673e309c` |
| V8.20tp最佳checkpoint SHA256 | `f7cfa13483e67388e34baee2681bed95dce8a173a106ae9348a99b49f129b560` |
| V7/V8.20tp report fingerprint | `274ce116777ba38278d9fa215a95cc979d3bc4feba0ae1d869aa8fc009072e38` |
| performance_table.csv SHA256 | `2bc10b815d26afe7aa85ee0ed4661dcd6503fa5983f68079975c3173900613d1` |
| macro_f1_comparison.png SHA256 | `51435e032b57a9e7a6ee5be6849541c46ea2225d2b4dd548a9f4f8fbebf328f1` |
| external_confusion_matrices.png SHA256 | `c2fa691cbbd684b06155042c874397fbd6c993c9f42b44c57b9b321a5a34eeca` |
| calibration.png SHA256 | `9dbcea4528a1f5217e9c5b1868c412db2641768fab71ec38045cfa7757cd1393` |

`evaluation.json` 记录20tp各测试集一次完成的预测；V7对照直接只读复用缓存，无V7新增前向或重训。

| V8.20tp测试集 | 开始UTC | 结束UTC | 完成预测尝试数 |
|---|---|---|---:|
| PTB-XL test | 2026-12-04T22:56:05.435178+00:00 | 2026-12-04T22:56:05.889383+00:00 | 1 |
| Chapman-Shaoxing | 2026-12-04T22:56:06.228273+00:00 | 2026-12-04T22:57:20.248343+00:00 | 1 |
| Georgia | 2026-12-04T22:57:20.422385+00:00 | 2026-12-04T22:57:28.139097+00:00 | 1 |

### V8.20tp 对 V7：三数据集主Macro-F1与配对差值

每格为 **点估计 [95% CI下界, 上界]**，保留CSV原始数值文本。差值为共享患者/记录抽样的 **V8.20tp−V7**。

| 模型 / 对照 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| V7 | 0.449178951003652 [0.4187013525204873, 0.47604233404079893] | 0.4434088504753373 [0.4314925774131345, 0.4553851474842481] | 0.4558039812109752 [0.44445981558660597, 0.46742070238343] |
| V8.20tp | 0.44112339858824845 [0.41210539466430995, 0.46656931986330963] | 0.42338161395695134 [0.41154255680581486, 0.4355770455863984] | 0.4544055197712377 [0.4433083210218422, 0.46535294086369655] |
| V8.20tp−V7 配对Macro-F1差值 | -0.008055552415403566 [-0.03754911793080177, 0.01936918283571703] | -0.02002723651838595 [-0.032489325847296274, -0.006770979178536947] | -0.0013984614397374862 [-0.013377909353394307, 0.010289892597819443] |

20tp相对V7的主Macro-F1点估计变化分别为 **−0.8056、−2.0027、−0.1398个百分点**。只有Chapman-Shaoxing配对95%CI完全低于0，支持本次固定模型在该外部集上的Macro-F1下降；PTB-XL和Georgia配对CI包含0，不能确认明确差异。后文Georgia完整CSV敏感性的配对CI也包含0。当前结果没有支持20tp改善主Macro-F1；它同时改变patch步距、局部窗口、token数和encoder深度，不能把下降单独归因于某一项。15tp最终结果见统一汇总及对应完整表。区间为单seed固定checkpoint的测试抽样区间，不包含重训随机性，两项V8对V7探索性比较未作多重比较调整。

### V8.20tp：三个主分析数据集的全部总体与每类指标

总体9项与四类各P/R/F1/AUROC/AP/support全部列出。每项非support指标都有1000次有效bootstrap的95%百分位CI；support是计数。PTB-XL真实患者簇、Shaoxing官方一记录一患者；**Georgia只能给记录级CI，`patient_level_ci_requirement_complete=false`**。Accuracy=Micro-F1仅限当前单标签四分类；Macro-F1仍为主指标。AP为非插值average precision，ECE为15等宽bin top-label ECE，未拟合外部校准。

| 数据集 / 分析 | 记录数 | 患者数 | 抽样单位数 / 单位 | bootstrap seed | 患者级CI要求满足 |
|---|---:|---:|---|---:|---|
| PTB-XL test / primary | 1798 | 1604 | 1604 / 真实患者 | 10042 | True |
| Chapman-Shaoxing / primary | 8795 | 8795 | 8795 / 官方一记录一患者 | 10043 | True |
| Georgia / primary | 8486 | 未知 | 8486 / 记录 | 10044 | False |
| Georgia / 完整CSV敏感性 | 8544 | 未知 | 8544 / 记录 | 20044 | False |

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.625139043381535 [0.6014466743307803, 0.6470967094399079] | 0.6339965889710063 [0.6237606594656054, 0.6441188175099489] | 0.5234503888757954 [0.5135517322649069, 0.5340560923874617] |
| Micro-F1 | 0.625139043381535 [0.6014466743307803, 0.6470967094399079] | 0.6339965889710063 [0.6237606594656054, 0.6441188175099489] | 0.5234503888757954 [0.5135517322649069, 0.5340560923874617] |
| Balanced accuracy | 0.4378677013473227 [0.4095024108307711, 0.4640376168182035] | 0.43727780660261334 [0.4255699061021492, 0.4498958524704215] | 0.45273742324252014 [0.44192339792833174, 0.4633869615384377] |
| Macro precision | 0.44730037407925594 [0.41770695985219525, 0.4746716346228487] | 0.42698743178507426 [0.4147155915596867, 0.4405022554311417] | 0.4618699334316236 [0.4500691536492817, 0.47302062192885325] |
| Macro recall | 0.4378677013473227 [0.4095024108307711, 0.4640376168182035] | 0.43727780660261334 [0.4255699061021492, 0.4498958524704215] | 0.45273742324252014 [0.44192339792833174, 0.4633869615384377] |
| Macro-F1（主指标） | 0.44112339858824845 [0.41210539466430995, 0.46656931986330963] | 0.42338161395695134 [0.41154255680581486, 0.4355770455863984] | 0.4544055197712377 [0.4433083210218422, 0.46535294086369655] |
| Macro AUROC | 0.8048216917449531 [0.7902595328586264, 0.8199915804939676] | 0.7805774954115994 [0.7728924943458689, 0.7883941797017736] | 0.7516896137004396 [0.7446315705220186, 0.7590337482712809] |
| Macro AUPRC（AP） | 0.46324275253807246 [0.44419092145939354, 0.4905920539483108] | 0.4259664304540215 [0.41762281515218797, 0.4364243362851513] | 0.4655943053892664 [0.45640456315675976, 0.4769397999613463] |
| Top-label ECE（15 bins） | 0.04945702424834382 [0.03812422750874855, 0.07196318038637714] | 0.06439218188362274 [0.05650506059068926, 0.07382399026925011] | 0.0744518574582724 [0.06467072056501492, 0.08459385674479307] |
| Normal precision | 0.7684563758389261 [0.7437148397589608, 0.7928270288123409] | 0.8336383601756955 [0.8239814298331242, 0.843176909531829] | 0.6206252916472235 [0.6064478053173129, 0.6354518963927779] |
| Normal recall | 0.8042142230026339 [0.7812314804653204, 0.8254933430809872] | 0.8110754985754985 [0.800071447907221, 0.8212905685217434] | 0.7305685251304587 [0.7162234621272663, 0.7443630506464992] |
| Normal F1 | 0.7859287859287859 [0.7667169191457588, 0.8040171019910859] | 0.822202166064982 [0.8143474454913855, 0.8297562740377904] | 0.6711240065598587 [0.6594335547081123, 0.6828604945353985] |
| Normal AUROC | 0.8013112159456223 [0.7820004750468033, 0.820046534521854] | 0.8518462506351779 [0.8434144188010227, 0.8596651116574223] | 0.7698389996510898 [0.7587947333551994, 0.780436073479363] |
| Normal AUPRC（AP） | 0.8804215487167916 [0.8625564756280987, 0.8970760134133016] | 0.899925873400715 [0.8919414892465952, 0.9076255299504458] | 0.7249415063829451 [0.7102688632476142, 0.7403311612967892] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3333333333333333 [0.2571287593984962, 0.4069431160332242] | 0.2861788617886179 [0.24958869174767861, 0.3208489887129763] | 0.38178633975481613 [0.3534302434479607, 0.407821240876018] |
| CD recall | 0.2784090909090909 [0.21110441767068272, 0.34394841269841264] | 0.1537117903930131 [0.13236108311373207, 0.17441631189699375] | 0.3834652594547054 [0.3547304766006317, 0.4114472541784241] |
| CD F1 | 0.30340557275541796 [0.23667087011349305, 0.36481291973137187] | 0.2 [0.17396192512395942, 0.22422240108338765] | 0.3826239578762615 [0.3569805967558724, 0.40633156219300587] |
| CD AUROC | 0.8056937282815828 [0.7745203610026054, 0.8380400183325888] | 0.7661724462710848 [0.7527096542158307, 0.7785085488135396] | 0.8074616437682366 [0.7957568632943276, 0.8196523355051972] |
| CD AUPRC（AP） | 0.2948289483457892 [0.24099415958477519, 0.3599689804270463] | 0.2667026496196915 [0.2464542070095939, 0.2856852124159963] | 0.35700738912083124 [0.33280492471769424, 0.3835611664565937] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.3836734693877551 [0.3221737733690627, 0.4393956379942927] | 0.35314285714285715 [0.3312959379979582, 0.376167056626234] | 0.5114628820960698 [0.48852010934149886, 0.5362592838797213] |
| STTC recall | 0.415929203539823 [0.35121680216802165, 0.4819860038610039] | 0.49878934624697335 [0.4713236255210551, 0.5270503334370392] | 0.42112359550561795 [0.40134912753149904, 0.4419131246221221] |
| STTC F1 | 0.3991507430997877 [0.34029644268774706, 0.44754542487215754] | 0.4135162261625962 [0.39055144051016794, 0.43560709337482145] | 0.46191767315750554 [0.4431194982054008, 0.48185243584774606] |
| STTC AUROC | 0.855102569299016 [0.8315508400732021, 0.8759715382209002] | 0.7779009545514557 [0.7644936599622881, 0.7919358187299158] | 0.7426789345134586 [0.7310349268557981, 0.7552743229936467] |
| STTC AUPRC（AP） | 0.38680813302601025 [0.330889100096752, 0.450577721547395] | 0.34755673768704703 [0.3233226124930514, 0.37604337059153603] | 0.4928087787268778 [0.4717013074766473, 0.5158627073269487] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.3037383177570093 [0.2416346153846154, 0.3681723955977687] | 0.2349896480331263 [0.20770731678777454, 0.2609563937233522] | 0.333605220228385 [0.3082186166629239, 0.3588377958434281] |
| HYP recall | 0.2529182879377432 [0.20161134033508377, 0.3102256004238286] | 0.28553459119496855 [0.25433925358771603, 0.3168199918317337] | 0.27579231287929873 [0.25350475034776687, 0.29937724607116] |
| HYP F1 | 0.2760084925690021 [0.22085825664621678, 0.32816822155532355] | 0.2578080636002271 [0.23003071928565313, 0.2846100032052622] | 0.3019564414913252 [0.2809880273679449, 0.3244302998384687] |
| HYP AUROC | 0.7571792534535915 [0.7296805656086887, 0.78330693138225] | 0.7263903301886793 [0.709214711292012, 0.7422801052185695] | 0.6867788768689731 [0.6739002418277406, 0.6999521654116171] |
| HYP AUPRC（AP） | 0.2909123800636987 [0.2492631850514428, 0.34123514729706145] | 0.18968046110863276 [0.17006007706325765, 0.2108411076301667] | 0.28761954732641143 [0.2701400335073017, 0.3068049074800081] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### V8.20tp：Georgia完整CSV敏感性全部指标与配对差值

主分析8486条，完整CSV敏感性8544条；后者包含7项指标全零的上游赋类记录，每模型均复用相同的一次Georgia预测。下表CI仍为记录级，主结论仍以主分析为准。

| 指标 | V7：完整CSV敏感性 | V8.20tp：完整CSV敏感性 |
|---|---|---|
| Accuracy | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5225889513108615 [0.5119323501872659, 0.533941947565543] |
| Micro-F1 | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5225889513108615 [0.5119323501872659, 0.533941947565543] |
| Balanced accuracy | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.45228992201238916 [0.4407297113887718, 0.4639915653764436] |
| Macro precision | 0.46996902188493295 [0.4566871818620365, 0.48300928261401255] | 0.4616746797037445 [0.44960387523782136, 0.4743155347016094] |
| Macro recall | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.45228992201238916 [0.4407297113887718, 0.4639915653764436] |
| Macro-F1（主指标） | 0.45395630758089867 [0.44204821439698455, 0.4657782661497434] | 0.4540663040262713 [0.44252465061408647, 0.4659698261342152] |
| Macro AUROC | 0.766573063004867 [0.7591782828417111, 0.7739350012460532] | 0.750542706658305 [0.7434258936577077, 0.757801611978004] |
| Macro AUPRC（AP） | 0.48498805158246705 [0.47454055219507935, 0.49720606717579285] | 0.4646612764442861 [0.4552238596701979, 0.4759224337181616] |
| Top-label ECE（15 bins） | 0.08173237707856554 [0.0713360948161107, 0.09169899095355599] | 0.07491149333016145 [0.06544055447046913, 0.08544843075212705] |
| Normal precision | 0.6031746031746031 [0.5903380744995443, 0.6185164631852371] | 0.6189703153988868 [0.6051250860683957, 0.6337154695953106] |
| Normal recall | 0.7689362865736943 [0.7550264877433274, 0.7831203584706459] | 0.7298331966092425 [0.7161831576472231, 0.7438818675682043] |
| Normal F1 | 0.6760427936050006 [0.6651255710590139, 0.6875857988165681] | 0.6698456519011168 [0.658098495901469, 0.6818024464070609] |
| Normal AUROC | 0.7808842990776678 [0.770814340389195, 0.7903813307894715] | 0.7685489995696563 [0.7580791328913359, 0.7785924807770128] |
| Normal AUPRC（AP） | 0.7379627464271836 [0.7239805115318142, 0.7538013551751461] | 0.7232583847005393 [0.7081673446605209, 0.7397965221940129] |
| Normal support（条数） | 3657（计数，无CI） | 3657（计数，无CI） |
| CD precision | 0.4309021113243762 [0.40142862727683715, 0.4600456408345753] | 0.38248048568950566 [0.35528064631907974, 0.4104494324653391] |
| CD recall | 0.38908145580589254 [0.360951867747424, 0.4152377893742914] | 0.3821490467937608 [0.3531892568721851, 0.40954833188236855] |
| CD F1 | 0.4089253187613843 [0.3813322973590301, 0.43297391354857057] | 0.3823146944083225 [0.3559881950696461, 0.40653973218550904] |
| CD AUROC | 0.8279483258795084 [0.8158822403237664, 0.8393607871640255] | 0.8054546403285155 [0.7926894087239366, 0.8177544231103068] |
| CD AUPRC（AP） | 0.40562194160644865 [0.37782703419165453, 0.4362797766182866] | 0.3565775559738526 [0.3318481969157745, 0.3835610576201782] |
| CD support（条数） | 1154（计数，无CI） | 1154（计数，无CI） |
| STTC precision | 0.5103448275862069 [0.4872506735502345, 0.5351424805538352] | 0.5102925243770314 [0.48632097396073104, 0.5333402813965606] |
| STTC recall | 0.39731543624161075 [0.37611594496664913, 0.4184279183986148] | 0.4214765100671141 [0.400515032024004, 0.4424286971669862] |
| STTC F1 | 0.4467924528301887 [0.4267389842996021, 0.4663724900727565] | 0.46165155599117863 [0.4419853037297978, 0.4810383468759103] |
| STTC AUROC | 0.7434516508677104 [0.7311700101276927, 0.7551439871812586] | 0.7425339249387349 [0.731027352354311, 0.7539794926017909] |
| STTC AUPRC（AP） | 0.4841933705302501 [0.4623692224077577, 0.5076556782613894] | 0.49091492864706404 [0.4684646894517637, 0.5129907221060211] |
| STTC support（条数） | 2235（计数，无CI） | 2235（计数，无CI） |
| HYP precision | 0.33545454545454545 [0.3095548900557926, 0.3644210341326251] | 0.33495539334955393 [0.30896211880435964, 0.36003236245954695] |
| HYP recall | 0.24632843791722298 [0.22482919622557263, 0.26993328589218996] | 0.2757009345794392 [0.25331521244654714, 0.2985489705110187] |
| HYP F1 | 0.2840646651270208 [0.2616366140137708, 0.30733224249479796] | 0.3024533138044672 [0.27903070802789204, 0.324408570703631] |
| HYP AUROC | 0.7140079761945817 [0.700823323984044, 0.7266315119776745] | 0.6856332617963131 [0.6721799435182185, 0.6991828822560148] |
| HYP AUPRC（AP） | 0.3121741477659858 [0.29245260558628194, 0.3346476590932444] | 0.2878942364556888 [0.2704260923018586, 0.3075105433481419] |
| HYP support（条数） | 1498（计数，无CI） | 1498（计数，无CI） |
| V8.20tp−V7 配对Macro-F1差值 | — | 0.00010999644537262876 [-0.011985576403401817, 0.013448186563185912] |

Georgia敏感性点估计变化约 **+0.0110个百分点**，配对CI包含0；不据这项接近零的差值宣称改进。20tp与15tp完整报告均已完成，按单一合并包交付约定保留。


### V8.15tp 正式完成证据与来源

`results/patch15_v8_seed42/metrics.json` 的 `complete=true`、`model_stage_complete=true`，模型阶段完成时间 `2026-12-04T23:02:14.305863+00:00`，全指标报告完成时间 `2026-12-04T23:02:22.703155+00:00`。正式CSV为268行且全complete，全部非support指标和配对差值为1000次有效bootstrap；训练曲线、三张最终报告PNG和必要结果均齐全。以下只转录该正式CSV/JSON，不计算新指标。

| 来源身份 | 正式记录 |
|---|---|
| V8.15tp run fingerprint | `ef6f53185044a7943b551cfddfa49d8a7fa1d58d3439641d16531d2ebbfae544` |
| V8.15tp最佳checkpoint SHA256 | `e24df9975b3cc594a95ebe240e4bdd5b35e5537dfe4750780c1f1cb95b60ca8e` |
| V7/V8.15tp report fingerprint | `644b90dbb89b2375477376268bc0589d92167d8690fdd84093b5840e812f083b` |
| performance_table.csv SHA256 | `58c0221f0bcb2b8a8df8d724abef4d441948782ab916b4076300f5810d3060b3` |
| macro_f1_comparison.png SHA256 | `e0042e6a0c8ef8cc4a9629e65358e4c9eb7b8dca07446fbdf02ba0b63a1ff51e` |
| external_confusion_matrices.png SHA256 | `590e0fc65ddc722c537c359367a509ea5aaee4cea540201520494b3e7944c34e` |
| calibration.png SHA256 | `90e029a9562bcda0789bcd0abae891fcfb185aeef48bd775499b87e3934cbd32` |

V8.15tp各测试集均只有一次完成的正式预测；V7控制组只读复用已保存三集缓存。

| V8.15tp测试集 | 开始UTC | 结束UTC | 完成预测尝试数 |
|---|---|---|---:|
| PTB-XL test | 2026-12-04T23:01:15.507494+00:00 | 2026-12-04T23:01:15.968903+00:00 | 1 |
| Chapman-Shaoxing | 2026-12-04T23:01:16.400262+00:00 | 2026-12-04T23:02:04.587425+00:00 | 1 |
| Georgia | 2026-12-04T23:02:04.802503+00:00 | 2026-12-04T23:02:12.490224+00:00 | 1 |

### V8.15tp：三个主分析数据集全部总体与每类指标

同20tp报告，全部总体9项及四类各P/R/F1/AUROC/AP/support完整列出；非support为点估计及95%CI，1000次有效bootstrap。PTB-XL使用1798条/1604真实患者；Shaoxing8795条/8795官方患者；Georgia主分析8486条/8486记录抽样单位，完整CSV敏感性8544条/8544记录单位。主分析bootstrap seed依次10042/10043/10044，Georgia敏感性20044。**Georgia患者数未知，`patient_level_ci_requirement_complete=false`**。support仅计数，Macro-F1为主指标，Micro-F1=accuracy仅适用于当前单标签任务。

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.6129032258064516 [0.5902454819878754, 0.6335268285629907] | 0.6344513928368392 [0.6248948266060261, 0.6438914155770324] | 0.5057742163563517 [0.4944585199151544, 0.5169750176761725] |
| Micro-F1 | 0.6129032258064516 [0.5902454819878754, 0.6335268285629907] | 0.6344513928368392 [0.6248948266060261, 0.6438914155770324] | 0.5057742163563517 [0.4944585199151544, 0.5169750176761725] |
| Balanced accuracy | 0.41709566894230676 [0.38997993305158374, 0.4426020406766586] | 0.455620220179051 [0.44341478846641985, 0.4683338115944138] | 0.44827218126461493 [0.43726450970253355, 0.459630205334201] |
| Macro precision | 0.42423112003815167 [0.3952430388439736, 0.4505531223279505] | 0.4468792518879909 [0.435348787844865, 0.45933189745005504] | 0.4551769661067936 [0.44413969595093017, 0.46689643473239106] |
| Macro recall | 0.41709566894230676 [0.38997993305158374, 0.4426020406766586] | 0.455620220179051 [0.44341478846641985, 0.4683338115944138] | 0.44827218126461493 [0.43726450970253355, 0.459630205334201] |
| Macro-F1（主指标） | 0.42031549797184636 [0.3930191016908076, 0.44533559507934617] | 0.44624071638561397 [0.4344937236731376, 0.45871426360610834] | 0.44475083345812993 [0.4335479257984792, 0.45612023626402165] |
| Macro AUROC | 0.7931393853885064 [0.7775101472199806, 0.8095525988790342] | 0.7906059579046711 [0.7827037448037516, 0.7982773724113298] | 0.7433276411865026 [0.7360215016229046, 0.7507007864538829] |
| Macro AUPRC（AP） | 0.4452701060348075 [0.4256237064665054, 0.47235920627744094] | 0.4371075529043861 [0.42821591173366325, 0.4477818174760463] | 0.4553674048067708 [0.4455838534945439, 0.4674012872301609] |
| Top-label ECE（15 bins） | 0.1183085874535218 [0.10013558633687768, 0.1379459083220843] | 0.12540699667114638 [0.11717124974290508, 0.1338399428024151] | 0.17135516497399372 [0.16018627317494558, 0.18191741072001422] |
| Normal precision | 0.7717666948436179 [0.7481285615747865, 0.7969924812030075] | 0.8375653472740852 [0.8283368895930109, 0.8475129965295227] | 0.5944151979858091 [0.5798920954503597, 0.6109846519088068] |
| Normal recall | 0.8015803336259877 [0.7794190708813652, 0.824178946053946] | 0.7987891737891738 [0.7891489809537754, 0.8086196642830968] | 0.7132655863773688 [0.6981076482426394, 0.7288841815161307] |
| Normal F1 | 0.7863910422049957 [0.7690313950065645, 0.8041471157349954] | 0.8177178271965002 [0.8102856556652804, 0.8252592669988387] | 0.6484394506866417 [0.6359333364103329, 0.6623637805185191] |
| Normal AUROC | 0.8000628829431349 [0.7806023806029287, 0.8209281251708466] | 0.8516401818737459 [0.8433594222847624, 0.8597278224242332] | 0.7496921172666873 [0.7390768964247975, 0.7605728314169828] |
| Normal AUPRC（AP） | 0.8726475304763087 [0.8530971473979664, 0.8932030317697824] | 0.8965343235020697 [0.8878487156593438, 0.9051637900222276] | 0.7025787846942421 [0.6866534240031041, 0.7194799135680449] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3157894736842105 [0.24719101123595505, 0.3841916558018253] | 0.35128518971848227 [0.3161666988603439, 0.38378102300242134] | 0.37174721189591076 [0.34686589350366465, 0.39623356745390304] |
| CD recall | 0.3068181818181818 [0.24199819010824544, 0.3779225791617396] | 0.25065502183406113 [0.22587106291189105, 0.27575131707287004] | 0.4397537379067722 [0.4111226821243723, 0.46875] |
| CD F1 | 0.3112391930835735 [0.24925566246041023, 0.3760217983651226] | 0.29255861365953106 [0.26501987509425307, 0.3180212556128276] | 0.40290088638195004 [0.38021086181058317, 0.4265949123511873] |
| CD AUROC | 0.7872996300863132 [0.7504680338600599, 0.8265066656692014] | 0.7874995005280132 [0.7747997994752697, 0.7997595111090414] | 0.7931955274729102 [0.7805086779719199, 0.806127991701392] |
| CD AUPRC（AP） | 0.2843713440259586 [0.2292943418854465, 0.35312187409884116] | 0.3254939786861408 [0.2996696309365248, 0.35191803006639083] | 0.3512279987557067 [0.3267601681252197, 0.37741459661049176] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.3140096618357488 [0.24877842232290298, 0.37256365232660227] | 0.3422562141491396 [0.3184691245760086, 0.3662621320850027] | 0.5075757575757576 [0.4837802275960171, 0.535089765495971] |
| STTC recall | 0.28761061946902655 [0.22707673579187523, 0.3480225377595972] | 0.43341404358353514 [0.4061176608982067, 0.462715947733419] | 0.33123595505617975 [0.3140308681805882, 0.35109276249527727] |
| STTC F1 | 0.3002309468822171 [0.24135986518019187, 0.35294766913387876] | 0.38247863247863245 [0.35934763315730744, 0.40623600029668244] | 0.400870274680446 [0.38260373431430683, 0.42179121526851554] |
| STTC AUROC | 0.8288944808484766 [0.8049632661884887, 0.8519833513696774] | 0.7677288033049758 [0.7539976435398611, 0.7825462437052805] | 0.7348793763425808 [0.7237950455269767, 0.747872027034341] |
| STTC AUPRC（AP） | 0.34642011723072785 [0.2938091497867948, 0.40325984665190184] | 0.3155660550801958 [0.2935962788449863, 0.34178541119444833] | 0.4671555781997716 [0.44716573273928273, 0.48971097460612145] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.29535864978902954 [0.2335907662024796, 0.35616715656369585] | 0.2564102564102564 [0.2301896124010067, 0.2825925813455611] | 0.346969696969697 [0.320637763850077, 0.3712381397719515] |
| HYP recall | 0.2723735408560311 [0.21508096580640498, 0.33054576271186437] | 0.33962264150943394 [0.3068319452286844, 0.37116281304365417] | 0.3088334457181389 [0.2839708623430733, 0.332205620512411] |
| HYP F1 | 0.2834008097165992 [0.22718052738336714, 0.3359158753801278] | 0.2922077922077922 [0.2652426588733974, 0.31844709024969553] | 0.326792722083482 [0.30362253675320616, 0.3492831758812821] |
| HYP AUROC | 0.756300547676101 [0.7268016174075851, 0.7825035435681723] | 0.7555553459119497 [0.739095150374691, 0.77199149974878] | 0.695543543663832 [0.6806410376960756, 0.7093855246797747] |
| HYP AUPRC（AP） | 0.27764143240623457 [0.23770397043430136, 0.32914825961844446] | 0.2108358543491381 [0.18977097921975003, 0.2336439240964434] | 0.3005072575773629 [0.28029960181533214, 0.32174028315180864] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### V8.15tp：Georgia完整CSV敏感性全部指标及配对差值

完整CSV8544条包含7项指标全零的上游赋类记录，每模型复用原同一次Georgia预测。下表区间为记录级，主结论仍以8486条主分析为准。

| 指标 | V7：完整CSV敏感性 | V8.15tp：完整CSV敏感性 |
|---|---|---|
| Accuracy | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5042134831460674 [0.4930945692883895, 0.5148642322097379] |
| Micro-F1 | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] | 0.5042134831460674 [0.4930945692883895, 0.5148642322097379] |
| Balanced accuracy | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.4468418098672261 [0.43556517925501975, 0.4580234317571196] |
| Macro precision | 0.46996902188493295 [0.4566871818620365, 0.48300928261401255] | 0.45391489770561183 [0.442067533116242, 0.46635882929842437] |
| Macro recall | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] | 0.4468418098672261 [0.43556517925501975, 0.4580234317571196] |
| Macro-F1（主指标） | 0.45395630758089867 [0.44204821439698455, 0.4657782661497434] | 0.4434746143254122 [0.43173226749606974, 0.4550478840378345] |
| Macro AUROC | 0.766573063004867 [0.7591782828417111, 0.7739350012460532] | 0.7415820305846159 [0.7340231339097648, 0.7492649531514327] |
| Macro AUPRC（AP） | 0.48498805158246705 [0.47454055219507935, 0.49720606717579285] | 0.4535091798130859 [0.4430144013795463, 0.4652898416833992] |
| Top-label ECE（15 bins） | 0.08173237707856554 [0.0713360948161107, 0.09169899095355599] | 0.1726174419571398 [0.16311168236420787, 0.18307944448753732] |
| Normal precision | 0.6031746031746031 [0.5903380744995443, 0.6185164631852371] | 0.5929384965831435 [0.579176906054861, 0.6074561964173101] |
| Normal recall | 0.7689362865736943 [0.7550264877433274, 0.7831203584706459] | 0.7117856166256494 [0.6963940327094229, 0.7258001682094558] |
| Normal F1 | 0.6760427936050006 [0.6651255710590139, 0.6875857988165681] | 0.6469491736050702 [0.6347883578491834, 0.6587107317486909] |
| Normal AUROC | 0.7808842990776678 [0.770814340389195, 0.7903813307894715] | 0.7484904255926906 [0.737664181987669, 0.7589160643129743] |
| Normal AUPRC（AP） | 0.7379627464271836 [0.7239805115318142, 0.7538013551751461] | 0.7010174413424951 [0.6864803970249693, 0.7174652812586476] |
| Normal support（条数） | 3657（计数，无CI） | 3657（计数，无CI） |
| CD precision | 0.4309021113243762 [0.40142862727683715, 0.4600456408345753] | 0.36977256052824653 [0.3443916434699971, 0.39421094846109317] |
| CD recall | 0.38908145580589254 [0.360951867747424, 0.4152377893742914] | 0.43674176776429807 [0.4092819496373711, 0.4650799029187417] |
| CD F1 | 0.4089253187613843 [0.3813322973590301, 0.43297391354857057] | 0.40047675804529204 [0.3769616348977224, 0.42314433719919914] |
| CD AUROC | 0.8279483258795084 [0.8158822403237664, 0.8393607871640255] | 0.7900465639313045 [0.7770009336457018, 0.8018392774063537] |
| CD AUPRC（AP） | 0.40562194160644865 [0.37782703419165453, 0.4362797766182866] | 0.3483494715508178 [0.3200839527052929, 0.3745035461805444] |
| CD support（条数） | 1154（计数，无CI） | 1154（计数，无CI） |
| STTC precision | 0.5103448275862069 [0.4872506735502345, 0.5351424805538352] | 0.50580997949419 [0.4789961327408305, 0.5334831582019013] |
| STTC recall | 0.39731543624161075 [0.37611594496664913, 0.4184279183986148] | 0.33109619686800895 [0.31146851573668893, 0.34962301195549383] |
| STTC F1 | 0.4467924528301887 [0.4267389842996021, 0.4663724900727565] | 0.4002163331530557 [0.37962497790892324, 0.41983995841066885] |
| STTC AUROC | 0.7434516508677104 [0.7311700101276927, 0.7551439871812586] | 0.7343157372923096 [0.7223493300175392, 0.7454613793953186] |
| STTC AUPRC（AP） | 0.4841933705302501 [0.4623692224077577, 0.5076556782613894] | 0.46492473618790525 [0.44377622763154534, 0.48751980373727644] |
| STTC support（条数） | 2235（计数，无CI） | 2235（计数，无CI） |
| HYP precision | 0.33545454545454545 [0.3095548900557926, 0.3644210341326251] | 0.34713855421686746 [0.3216659401125945, 0.37317951253989085] |
| HYP recall | 0.24632843791722298 [0.22482919622557263, 0.26993328589218996] | 0.30774365821094796 [0.2851430917194464, 0.331338012950477] |
| HYP F1 | 0.2840646651270208 [0.2616366140137708, 0.30733224249479796] | 0.32625619249823073 [0.3030157018667026, 0.3493872592303014] |
| HYP AUROC | 0.7140079761945817 [0.700823323984044, 0.7266315119776745] | 0.693475395522159 [0.6789589085945226, 0.7071866202217236] |
| HYP AUPRC（AP） | 0.3121741477659858 [0.29245260558628194, 0.3346476590932444] | 0.29974507017112545 [0.2794151986413432, 0.3207533928327247] |
| HYP support（条数） | 1498（计数，无CI） | 1498（计数，无CI） |
| V8.15tp−V7 配对Macro-F1差值 | — | -0.01048169325548648 [-0.023450179760161213, 0.001701575747113848] |

15tp Georgia完整CSV敏感性点估计变化 **−1.0482个百分点**，配对CI包含0。两版各三主分析及敏感性差值共八条均来自已有正式CSV，没有独立重算。

### patch含义与首层规则

V7名义“25 timepoints = 1 patch”对应第一层卷积的 **stride25**；实际卷积窗口为51点并与邻近窗口重叠，因此token并非只依赖25个独立采样点。本方案将“调小patch”解释为同时缩小名义步距与首层局部窗口，保留V7的规则 **kernel=2P+1、stride=P、padding=P**。这项设计已实现；20tp与15tp步骤已按同一规则顺序完整完成。若只改stride而固定kernel51，则回答的是固定首层窗口下更密集采样的问题，与本方案不同。

| 设置 | V7（已有对照） | V8.20tp（已完整完成） | V8.15tp（已完整完成） |
|---|---:|---:|---:|
| 名义patch步距P | 25点 / 50ms | 20点 / 40ms | 15点 / 30ms |
| 第一层Conv1d | 12→64, k51/s25/p25 | 12→64, k41/s20/p20 | 12→64, k31/s15/p15 |
| 首层实际窗口 | 51点 / 102ms | 41点 / 82ms | 31点 / 62ms |
| 首层相邻窗口重叠 | 26点 / 52ms | 21点 / 42ms | 16点 / 32ms |
| 第二层Conv1d | 64→128, k7/s1/p3 | 保持相同 | 保持相同 |
| patch tokens（输入2500点） | 100 | 125 | 167 |
| 加CLS后的encoder长度 | 101 | 126 | 168 |
| 位置表最小长度 | 101 | 126 | 168 |
| 两层卷积局部感受野 | 201点 / 402ms | 161点 / 322ms | 121点 / 242ms |
| Transformer encoder层数 | 2 | **4（与V0相同）** | **4（与V0相同）** |
| embedding / heads / FFN | 128 / 4 / 2048 | 保持相同 | 保持相同 |
| 参数量 | 1,321,237（实际值） | **2,499,605（实际值）** | **2,491,925（实际值）** |
| 单层attention矩阵元素数相对V7单层 | 1倍 | 约1.56倍 | 约2.77倍 |
| 全部encoder层attention矩阵元素数相对V7两层 | 1倍 | 约3.11倍 | 约5.53倍 |

输出长度公式为 floor((2500+2P−(2P+1))/P)+1 = ceil(2500/P)。**15不能整除2500，因此15tp使用167个token，不截断为166个，不丢弃末尾10点，也不另外补成2505点输入。** 两个版本都保持原始输入12×2500，使用首层既定零padding处理边界；token中心为P×j，15tp最后中心为2490，最后首层窗口为2475…2505，其中2500…2505为卷积边界补零。20tp最后中心为2480，最后窗口为2460…2500。位置编码与max池化都使用实际token数，不另加token mask；边缘token包含有效原始采样，应保留。

两层CNN局部感受野为(2P+1)+6P=8P+1，只描述内部位置的卷积支持；不包含SE、训练时BatchNorm与self-attention引入的全局依赖。encoder增至4层不改变这项局部CNN感受野。单层attention比例按含CLS的长度平方计算，全部encoder层的比例还乘以4/2；这里只表示注意力得分矩阵元素数量，不是总显存或实测训练时间。较小P让token网格更密集，同时使卷积覆盖的物理时间更短；是否提高Macro-F1须由真实实验回答。

### encoder深度与保留的V7结构

两个V8版本的encoder由V7的2层增为 **4层**，从第4层输出读取CLS与patch max；四层各自拥有独立可训练参数，沿用原TransformerEncoder的克隆初始化规则。BN/GELU、SE128/reduction8、正弦位置编码及learned scale、D128、4 heads、FFN2048、pre-LN、dropout0.3均保持V7。V0的D160、5 heads和FFN2560不属于本次层数对齐要求。正弦位置编码仍使用token序号0…N，不引入按采样点重新缩放PE的新规则；因此同样的PE索引间隔对应不同的物理时间步距，应在实现配置中如实记录。

保留learned CLS和 **CLS128 + patch-max128 → 256维原分类头**。max沿所有patch token取值，排除CLS；20tp为125个位置，15tp为167个位置。没有新增channel gate、attention pooling或特征权重。相对V7的参数差别来自首层kernel缩小以及新增两层encoder；D128/FFN2048的标准encoder层每层593,024参数，两层新增1,186,048。位置表为buffer，不增加可训练参数；相同seed不保证不同卷积形状、深度及dropout调用下训练随机轨迹一致。

相对V7，该实验比较“更细的token步距、按同一规则缩小局部窗口、encoder由2层增加至4层”的联合修改；不能将V8−V7的效果单独归因于patch尺度或encoder深度。两个V8版本之间的encoder深度、宽度、heads与FFN一致，但token数量、CNN物理感受野、首层参数量、PE的物理时间尺度及max汇聚位置数随P改变，不能声称容量完全相同。第二层CNN仍融合左右各3个token，不改kernel去补偿物理感受野。

### 已授权训练、对照与三数据集交付

两个版本分别从头训练，沿用V7：既有归一化12×2500/500Hz输入，Normal/CD/STTC/HYP，PTB-XL fold1–8/9/10=14204/1787/1798条患者隔离；seed42、batch64、CUDA BF16、AdamW lr3e-4/weight_decay0.01/默认betas、unweighted CE、无scheduler/增强/重采样/类权重，workers0、threads8、drop_last=False、max100epochs、patience12/min_delta0.0001。只按最高PTB-XL validation Macro-F1选best，min_delta只控制早停；外部数据不选模、不调参、不拟合校准。

主对照是V7已有的三集预测，读取 `models/results/patch25_v7_seed42/`，不重新训练或推理V7；来源run fingerprint `dafd8886cafeaeff998da2d7957259a878b5054b2d3f4d66a34e0ed8805ae4d8`、best epoch11、best SHA256 `b33f84d5820a9fe962def73d6057491bc3270a5201b6e32370aa7aaf817376a9`。V7三集主Macro-F1为0.449178951003652 / 0.4434088504753373 / 0.4558039812109752。

各新版本best冻结后，对PTB-XL test、Chapman-Shaoxing和Georgia各一次正式前向并缓存，全部沿用既有记录顺序、标签CSV及Georgia主分析8486/完整CSV敏感性8544规则。用已冻结统计模块完成总体及每类全部指标与1000次共享患者簇bootstrap95%CI，主要配对差值分别为 **V8.20tp−V7**、**V8.15tp−V7**；support仅计数。主指标Macro-F1，Micro-F1=accuracy仅限本单标签任务。Georgia继续是记录级CI并标记patient_level_ci_requirement_complete=false。两项配对区间按探索性、未作多重比较调整的区间报告；单seed不覆盖重训随机性。

### 实际源码、顺序提交入口与日志

已实现一个可配置模型 `models/patch_transformer_v8.py`、唯一训练/评估/报告主程序 `models/train_patch_transformer_v8.py` 和Bash入口 `models/train_patch_transformer_v8.slurm`；本地对应文件位于既有 `work/models/`。主程序按 `--patch-points 20` 或 `15` 选择版本，Bash总入口 `--patch-points both` 在 **一个持久tmux窗口内按20tp→15tp顺序执行**，不复制两套主程序或并发运行GPU任务。若前一版失败，则停止顺序流程并保留失败记录；只有确认旧step已终止且结果不完整后才按同配置 `--resume` 恢复，恢复会跳过已完整完成的版本并复用完整预测缓存。

| 用途 | V8.20tp | V8.15tp |
|---|---|---|
| 结果 | `models/results/patch20_v8_seed42/` | `models/results/patch15_v8_seed42/` |
| 合并正式日志 | `models/logs/v8_20tp_job_3642365.log` | `models/logs/v8_15tp_job_3642365.log` |
| 父分配ID记录 | `models/logs/patch20_v8_training_job_id.txt` | `models/logs/patch15_v8_training_job_id.txt` |
| 每版正式报告 | 268行 `performance_table.csv`、三张最终报告PNG及训练曲线 | 相同文件约定，版本独立 |

每版独立保留config/fingerprint、真实日志/ID、best/last/history/selection、三个预测缓存与cohort依据、metrics/evaluation，以及 `performance_table.csv`、`training_curves.png`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png`。268行报告包含V7只读对照和对应V8版本的全部指标、主分析/Georgia敏感性及配对Macro-F1差值，不将两版互相替代或混写。

**提交前22:50:29 UTC只读状态**：父分配 **3642365** 在 **v330-007** 为 `RUNNING`；仅有父分配管理用 `.batch`，没有活跃数字计算step；login2既有tmux会话仅有`bash`窗口，前置V7步骤 **3642365.6已完成**。核对后于 **22:53:15 UTC** 使用同一有效父分配建立唯一持久窗口 `eeg_a100_48h:v8`，20tp实际步骤为 **3642365.7**。父分配未取消或释放，未额外嵌套tmux；已有窗口和活跃步骤存在时不重复提交。后续实际Slurm已确认15tp为 **3642365.8**，于22:57:40 UTC顺序启动；步骤号依据正式记录，并非由.7猜测。

以下主提交命令已于 **22:53:15 UTC** 成功实际执行：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch_transformer_v8.slurm --patch-points both --on-allocation 3642365 --after-step 3642365.6
```

上传后本地/远端核对一致的冻结源码如下，静态审阅未运行测试、编译、模型试跑或诊断：

| 文件 | SHA256 |
|---|---|
| `models/patch_transformer_v8.py` | `78fe6c0dcddf616ee380e0a4357092ce3d2d08592c0640e1f1e762ff47aa7518` |
| `models/train_patch_transformer_v8.py` | `48b55013cea6225ac70a5e18d61620b7dc7b899c7a58bde219e0ae34778e6534` |
| `models/train_patch_transformer_v8.slurm` | `572bc31f5aaf2ffe18f9cb065ef94cbfc38e121107b310034a7bc6d11d15c2e8` |

实际命令、源码身份、参数、环境、父/step号、开始/结束时间、进度、错误与退出状态保存在各版正式日志，并继续追加既有本地 `outputs/benchmark_execution.log`。15tp实际step3642365.8已于22:57:40—23:02:23 UTC完整执行，最终epoch和结果已据正式日志及CSV更新。继续直接使用既有归一化数据，禁止全NPZ/signals.npy/offsets.npy波形SHA扫描、独立全X有限值遍历、测试/编译/诊断/GPU检查/安装/环境freeze快照；正常实际batch读取及必要错误处理保留。原有完整结果与交付包保持只读。

### 完成与最终交付约定

两版均已满足真实计算step **`COMPLETED 0:0`**、`metrics.json complete=true`、各268行正式CSV及三张最终报告PNG/训练曲线、正式日志完整成功标记和退出码0，整个顺序队列也以0结束。只在两版都完整完成并实际交付后暂停监控，不等待48小时父分配结束，也不释放分配。

本实验唯一交付包路径为 **`outputs/ptbxl_patch_v8.zip`**，包含20tp与15tp两版完整必要结果、新源码/唯一入口、正式日志/ID、冻结依赖及V7只读对照来源。**SHA256、字节数和文件数在归档成功后补记于外部README及既有执行日志，包内README保留打包时方法与完整结果快照。** 两版各自PTB-XL test、Chapman-Shaoxing、Georgia的全部总体与每类指标、CI、配对差值和限制已统一列于上文，Georgia敏感性亦保留。本次不追加其他patch、更多seed、IG或子组实验。

## 2026-12-04：V7 三数据集评估与 V6 配对报告已完成（step 3642365.6）

用户已明确选择：**保留CLS，仅把mean替换为max；首层采用最早建议的 `kernel_size=51,stride=25,padding=25`；第二层保留V6的kernel7。** 此选择覆盖后来提出的kernel75建议及此前池化A/B澄清草案。V7实际步骤 **3642365.6 / ecg_patch25_v7** 于 **2026-12-04 22:25:16—22:28:56 UTC（16:25:16—16:28:56 America/Chicago）** 在 **v330-007** 执行，耗时 **3分40秒**，最终 **COMPLETED 0:0**。训练共 **23 epochs**，patience早停，最高PTB-XL validation Macro-F1选中 **epoch11**，validation Macro-F1 **0.4637998293149541**；实际参数量 **1,321,237**。全部三个测试集及与V6的正式配对统计已完成；既有V6及所有已交付源码、结果、统计与ZIP保持原样。


### 正式完成证据与来源

`results/patch25_v7_seed42/metrics.json` 的 `complete=true`、`model_stage_complete=true`，模型阶段完成时间 `2026-12-04T22:28:46.857293+00:00`，全指标报告完成时间 `2026-12-04T22:28:55.395205+00:00`。正式 `performance_table.csv` 共 **268行**，全部 `report_status=complete`、`report_row_count=268`，所有非support指标和配对差值的有效bootstrap次数均为1000。正式结果共 **18项文件**，包含训练曲线和三张最终报告PNG；合并日志 `logs/v7_job_3642365.log` 含 `COMPLETE_V7_COMPARISON`、`COMPLETE_V7`、`END_V7 exit_status=0`、`END_UTC ... EXIT_CODE=0`、`QUEUE_END_UTC ... EXIT_CODE=0`。本节仅直接转录已完成CSV/JSON的结果与来源，未重新计算指标、bootstrap或运行模型。

| 来源身份 | 正式记录 |
|---|---|
| V7 run fingerprint | `dafd8886cafeaeff998da2d7957259a878b5054b2d3f4d66a34e0ed8805ae4d8` |
| V7最佳checkpoint SHA256 | `b33f84d5820a9fe962def73d6057491bc3270a5201b6e32370aa7aaf817376a9` |
| V6/V7 report fingerprint | `3205183d055031ce4d605f1ae8979727598f63f95035ea5b33460420e889a644` |
| performance_table.csv SHA256 | `e8f7386184101c4a23a709f4f3e80204c7ef958692ef21849f614d05bb54f431` |
| macro_f1_comparison.png SHA256 | `9e7397920967941da12eb5f53813739ad7964888eed7a4487aa9d351b80d8f76` |
| external_confusion_matrices.png SHA256 | `3b253d54a979267de104284aa6fcc67121b10c51f00bf555462b1534d6390454` |
| calibration.png SHA256 | `a32dda77d1a1783217812df49c2c55888b697d051674121dd0ee9f0299bbf8a8` |

`evaluation.json` 对三个数据集各记录一次完成的预测尝试，使用同一冻结best；主对照V6的三集缓存只读复用，没有重新训练或推理，也没有改写V6原报告。V7实际预测时间如下：

| V7测试集 | 预测开始UTC | 预测结束UTC | 完成尝试数 |
|---|---|---|---:|
| PTB-XL test | 2026-12-04T22:27:25.057275+00:00 | 2026-12-04T22:27:25.546092+00:00 | 1 |
| Chapman-Shaoxing | 2026-12-04T22:27:25.981407+00:00 | 2026-12-04T22:28:18.713329+00:00 | 1 |
| Georgia | 2026-12-04T22:28:18.912916+00:00 | 2026-12-04T22:28:44.783627+00:00 | 1 |

### V6 与 V7 的 Macro-F1：三个主分析数据集一起比较

每格为 **点估计 [95% CI下界, 上界]**，保留正式CSV数值文本。主指标为Macro-F1；配对差值为同一批测试记录与共享患者/记录重抽样下的 **V7−V6**，不是独立区间相减。

| 模型 / 对照 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| V6：首层k25 + CLS/mean | 0.4420748256837424 [0.41258566011614023, 0.4697275519958208] | 0.41021861962899175 [0.39774581104878043, 0.4221554323496198] | 0.42228978952481433 [0.4110545027261672, 0.4333496432388102] |
| V7：首层k51 + CLS/max | 0.449178951003652 [0.4187013525204873, 0.47604233404079893] | 0.4434088504753373 [0.4314925774131345, 0.4553851474842481] | 0.4558039812109752 [0.44445981558660597, 0.46742070238343] |
| V7−V6 配对Macro-F1差值 | 0.0071041253199096155 [-0.0232455807471455, 0.036727979169262806] | 0.033190230846345536 [0.01981226436277324, 0.04610397822796467] | 0.03351419168616088 [0.021052549598074004, 0.046264637387516475] |

V7相对V6的主Macro-F1点估计提高：PTB-XL **0.7104个百分点**、Chapman-Shaoxing **3.3190个百分点**、Georgia **3.3514个百分点**。**两个外部数据集的配对95%CI均完全高于0**，支持本次固定checkpoint下V7在这两个测试集的Macro-F1较高；PTB-XL配对CI包含0，尚不能确认内部test的明确提升。Georgia的区间仍是记录级。该结论限于当前单seed模型与测试抽样，不包括重训随机性；首层窗口、中心与池化同时改变，不能把效果分别归因于max池化、首层重叠或位置编码。

### V7：三个主分析数据集全部总体与每类指标

下表无省略地列出总体9项和四类各自P/R/F1/AUROC/AP及support。所有非support性能指标及配对差值均有 **1000次有效bootstrap、2.5/97.5百分位95%CI**；support为计数，无CI。Accuracy=Micro-F1仅适用于当前单标签四分类，不能与主Macro-F1混用。AUROC/AP缺类时不补0，P/R/F1的zero-division为0；AP为非插值average precision，ECE为15等宽bin top-label ECE，未在外部拟合校准。

| 数据集 / 分析 | 记录数 | 患者数 | 抽样单位数 / 单位 | bootstrap seed | 患者级CI要求满足 |
|---|---:|---:|---|---:|---|
| PTB-XL test / primary | 1798 | 1604 | 1604 / 真实患者 | 10042 | True |
| Chapman-Shaoxing / primary | 8795 | 8795 | 8795 / 官方一记录一患者 | 10043 | True |
| Georgia / primary | 8486 | 未知 | 8486 / 记录 | 10044 | False |
| Georgia / 完整CSV敏感性 | 8544 | 未知 | 8544 / 记录 | 20044 | False |

**Georgia没有可信真实患者映射，主分析及敏感性分析继续为记录级CI，`patient_level_ci_requirement_complete=false`。** 这些区间不包含训练seed的不确定性。

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.6457174638487208 [0.6234899950327776, 0.6687219730941704] | 0.6644684479818078 [0.655031267765776, 0.6737976122797044] | 0.5306386990337025 [0.5205014140938015, 0.5420722366250295] |
| Micro-F1 | 0.6457174638487208 [0.6234899950327776, 0.6687219730941704] | 0.6644684479818078 [0.655031267765776, 0.6737976122797044] | 0.5306386990337025 [0.5205014140938015, 0.5420722366250295] |
| Balanced accuracy | 0.44263147695926763 [0.414337655569156, 0.4690542807950274] | 0.4481325581840204 [0.4365622896069108, 0.4596080583211026] | 0.4522204377468001 [0.4417839408101717, 0.4632492206959251] |
| Macro precision | 0.4614181012869123 [0.42870341050436167, 0.4898046314377314] | 0.46504867812513 [0.4513894339400814, 0.4796621583044152] | 0.47179797588502226 [0.45991919107492757, 0.48426633871562863] |
| Macro recall | 0.44263147695926763 [0.414337655569156, 0.4690542807950274] | 0.4481325581840204 [0.4365622896069108, 0.4596080583211026] | 0.4522204377468001 [0.4417839408101717, 0.4632492206959251] |
| Macro-F1（主指标） | 0.449178951003652 [0.4187013525204873, 0.47604233404079893] | 0.4434088504753373 [0.4314925774131345, 0.4553851474842481] | 0.4558039812109752 [0.44445981558660597, 0.46742070238343] |
| Macro AUROC | 0.8175313920687544 [0.8033870150085989, 0.832415168505072] | 0.8084470879383745 [0.8020167986179871, 0.8153591480992641] | 0.7681882358147223 [0.7613587240384999, 0.7757095102671102] |
| Macro AUPRC（AP） | 0.48551628088463367 [0.4630619962026417, 0.5128177334523351] | 0.4559978667439108 [0.44643200059172344, 0.466861511284728] | 0.48641302784055096 [0.47620791716539046, 0.4990056834739199] |
| Top-label ECE（15 bins） | 0.043198342947859125 [0.03308450592287844, 0.06456141789010553] | 0.03400709500632684 [0.027919878087696397, 0.04317451930659409] | 0.08023491340961317 [0.07020633595141984, 0.09019385376822658] |
| Normal precision | 0.7715205148833467 [0.7495861946783201, 0.7966872328620747] | 0.8260570642832589 [0.8165231919572198, 0.8360534850542923] | 0.6048769961156668 [0.5922692790739362, 0.6209788694007466] |
| Normal recall | 0.8419666374012291 [0.8195395097368389, 0.8616972118494167] | 0.8557692307692307 [0.8462596731673196, 0.86488595103978] | 0.7698434496017578 [0.7561243543704819, 0.7827877573698774] |
| Normal F1 | 0.8052057094878253 [0.7892722755285911, 0.8224910763591545] | 0.8406506909218121 [0.833449019739038, 0.8475060672510202] | 0.6774622356495468 [0.6662549812558971, 0.6903984022970562] |
| Normal AUROC | 0.8192355192705578 [0.800126888698825, 0.837652972614048] | 0.8653559091491617 [0.8575780174241299, 0.8729210295083473] | 0.7818642118811415 [0.7718769029604239, 0.7922312402264157] |
| Normal AUPRC（AP） | 0.8870064567198868 [0.8687202805426264, 0.9042097503876935] | 0.9105045417412918 [0.9023312086750698, 0.9176539255498745] | 0.7397301246679091 [0.7253259677451581, 0.7560179357826626] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3469387755102041 [0.2721338155515371, 0.4276315789473684] | 0.4064272211720227 [0.36672650385147076, 0.445589525363211] | 0.4331395348837209 [0.40287956725665425, 0.462065587588705] |
| CD recall | 0.2897727272727273 [0.22285714285714286, 0.35796090569877886] | 0.18777292576419213 [0.16608383927144912, 0.21043962530356353] | 0.39313984168865435 [0.3639555735433757, 0.42426928504005224] |
| CD F1 | 0.3157894736842105 [0.24998052959501557, 0.37748908207409837] | 0.25686977299880526 [0.23026099108355308, 0.28360725508134127] | 0.41217150760719223 [0.3834087075450194, 0.4387419113674344] |
| CD AUROC | 0.8281302544557785 [0.7966765843225937, 0.8599831886110103] | 0.8026960070782316 [0.7903130175029349, 0.813863547768069] | 0.8317298388558959 [0.8201481215770721, 0.8434724266530869] |
| CD AUPRC（AP） | 0.3297616255911595 [0.2720856788208665, 0.39839207040610614] | 0.34000486098945837 [0.31499934106574434, 0.36554615083225894] | 0.40822968560060086 [0.37959839160273223, 0.4362907291119268] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.4266666666666667 [0.3640251196172249, 0.48931932836382797] | 0.36875725900116146 [0.3456669302754712, 0.39103144189403244] | 0.5115606936416185 [0.48855604295830596, 0.53567288092407] |
| STTC recall | 0.4247787610619469 [0.35872073888180356, 0.4871859296482412] | 0.5125100887812752 [0.48413736685743547, 0.5412987999215355] | 0.39775280898876403 [0.37706075796138805, 0.4186781617774381] |
| STTC F1 | 0.42572062084257206 [0.36624601073699314, 0.47853022914372606] | 0.42890915231340765 [0.4064409244395857, 0.4516139824517856] | 0.4475347661188369 [0.42798242307929263, 0.46780997684413306] |
| STTC AUROC | 0.8528620324708955 [0.8286776246495218, 0.8733795797025231] | 0.7837355707462301 [0.7702395837081345, 0.7974008589175228] | 0.7434667255293604 [0.7322146170728883, 0.7551958228713516] |
| STTC AUPRC（AP） | 0.42442917257822044 [0.3624465002820861, 0.48543371756327774] | 0.36686157758105303 [0.33918745892101454, 0.39454699919718195] | 0.48528304296440183 [0.4644954305249301, 0.5085080808069666] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.3005464480874317 [0.23032161555721764, 0.37108207031652746] | 0.25895316804407714 [0.22793577755952077, 0.29115777080062794] | 0.3376146788990826 [0.3115338684593907, 0.36424678960010426] |
| HYP recall | 0.2140077821011673 [0.1630901287553648, 0.2680049808429119] | 0.23647798742138365 [0.20826802009412645, 0.26625188060179256] | 0.24814565070802427 [0.2259805675549079, 0.27141946505691916] |
| HYP F1 | 0.25 [0.19437472253951787, 0.3021326076199901] | 0.24720578566732412 [0.21846746655230537, 0.2758710547006627] | 0.2860474154683249 [0.2637876918242927, 0.3094434285487949] |
| HYP AUROC | 0.7698977620777857 [0.7418125769023187, 0.7965578011525616] | 0.7820008647798742 [0.767901218458028, 0.7941906834573552] | 0.7156921669924912 [0.702215027772766, 0.7277523992449008] |
| HYP AUPRC（AP） | 0.300867868649268 [0.25725719419247767, 0.35321634708453764] | 0.20662048666383998 [0.1888849363130866, 0.226800850705855] | 0.31240925812929177 [0.29352543451140034, 0.3335910028146324] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### Georgia完整CSV敏感性分析：两模型全部指标及配对差值

主分析为8486条记录；完整CSV敏感性分析为8544条，纳入7项指标全零的上游赋类记录。各模型均复用自身同一次Georgia预测，以下区间继续为记录级；主结论以主分析为准。

| 指标 | V6：完整CSV敏感性 | V7：完整CSV敏感性 |
|---|---|---|
| Accuracy | 0.5030430711610487 [0.49227235486891385, 0.513810861423221] | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] |
| Micro-F1 | 0.5030430711610487 [0.49227235486891385, 0.513810861423221] | 0.5287921348314607 [0.5187207397003746, 0.5403792134831461] |
| Balanced accuracy | 0.429602822744389 [0.41913314191256035, 0.44013285752604686] | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] |
| Macro precision | 0.4390626811666636 [0.4269957172341601, 0.45251004035841347] | 0.46996902188493295 [0.4566871818620365, 0.48300928261401255] |
| Macro recall | 0.429602822744389 [0.41913314191256035, 0.44013285752604686] | 0.4504154041346051 [0.43923233159938757, 0.4617267421336329] |
| Macro-F1（主指标） | 0.4202058437708866 [0.40907996638150623, 0.43160086358926525] | 0.45395630758089867 [0.44204821439698455, 0.4657782661497434] |
| Macro AUROC | 0.7322486665975086 [0.7247022493800905, 0.740358526622028] | 0.766573063004867 [0.7591782828417111, 0.7739350012460532] |
| Macro AUPRC（AP） | 0.4376511417013722 [0.4284162095668466, 0.4486416048055369] | 0.48498805158246705 [0.47454055219507935, 0.49720606717579285] |
| Top-label ECE（15 bins） | 0.24733735189497583 [0.2370712100294478, 0.2573737252851571] | 0.08173237707856554 [0.0713360948161107, 0.09169899095355599] |
| Normal precision | 0.5846706081081081 [0.5706090019352543, 0.5990408653359376] | 0.6031746031746031 [0.5903380744995443, 0.6185164631852371] |
| Normal recall | 0.7571780147662018 [0.7438378271646527, 0.7714997963416749] | 0.7689362865736943 [0.7550264877433274, 0.7831203584706459] |
| Normal F1 | 0.6598355772667699 [0.6481047400965073, 0.6715522862134071] | 0.6760427936050006 [0.6651255710590139, 0.6875857988165681] |
| Normal AUROC | 0.7493438110932449 [0.7389979195371273, 0.7602217819350814] | 0.7808842990776678 [0.770814340389195, 0.7903813307894715] |
| Normal AUPRC（AP） | 0.6917558751695937 [0.6752997471373751, 0.7099510862950376] | 0.7379627464271836 [0.7239805115318142, 0.7538013551751461] |
| Normal support（条数） | 3657（计数，无CI） | 3657（计数，无CI） |
| CD precision | 0.35104236718224613 [0.3274892632524708, 0.37390827416066075] | 0.4309021113243762 [0.40142862727683715, 0.4600456408345753] |
| CD recall | 0.45233968804159447 [0.4259030208171842, 0.4811060632535384] | 0.38908145580589254 [0.360951867747424, 0.4152377893742914] |
| CD F1 | 0.3953048087845513 [0.37321688075295234, 0.4178357010883867] | 0.4089253187613843 [0.3813322973590301, 0.43297391354857057] |
| CD AUROC | 0.7783307692488092 [0.7647902119607394, 0.7919078477219168] | 0.8279483258795084 [0.8158822403237664, 0.8393607871640255] |
| CD AUPRC（AP） | 0.3225550511263575 [0.29861949662819975, 0.34858311252246227] | 0.40562194160644865 [0.37782703419165453, 0.4362797766182866] |
| CD support（条数） | 1154（计数，无CI） | 1154（计数，无CI） |
| STTC precision | 0.48338762214983716 [0.459511955507091, 0.5072186853958736] | 0.5103448275862069 [0.4872506735502345, 0.5351424805538352] |
| STTC recall | 0.3319910514541387 [0.31275305147652777, 0.35116202806833985] | 0.39731543624161075 [0.37611594496664913, 0.4184279183986148] |
| STTC F1 | 0.39363395225464193 [0.3734695903981638, 0.4126498627470634] | 0.4467924528301887 [0.4267389842996021, 0.4663724900727565] |
| STTC AUROC | 0.7215909022407888 [0.7096970763634797, 0.7341000588478995] | 0.7434516508677104 [0.7311700101276927, 0.7551439871812586] |
| STTC AUPRC（AP） | 0.45217063597730206 [0.43151502945210146, 0.4744183612879475] | 0.4841933705302501 [0.4623692224077577, 0.5076556782613894] |
| STTC support（条数） | 2235（计数，无CI） | 2235（计数，无CI） |
| HYP precision | 0.3371501272264631 [0.30499773901808785, 0.368845946798056] | 0.33545454545454545 [0.3095548900557926, 0.3644210341326251] |
| HYP recall | 0.17690253671562084 [0.15711667226156872, 0.19761427425821973] | 0.24632843791722298 [0.22482919622557263, 0.26993328589218996] |
| HYP F1 | 0.23204903677758318 [0.20893546957864872, 0.2558667797266116] | 0.2840646651270208 [0.2616366140137708, 0.30733224249479796] |
| HYP AUROC | 0.6797291838071918 [0.6659117746404957, 0.6938380862514888] | 0.7140079761945817 [0.700823323984044, 0.7266315119776745] |
| HYP AUPRC（AP） | 0.2841230045322357 [0.2662625383740201, 0.30400486601127436] | 0.3121741477659858 [0.29245260558628194, 0.3346476590932444] |
| HYP support（条数） | 1498（计数，无CI） | 1498（计数，无CI） |
| V7−V6 配对Macro-F1差值 | — | 0.033750463810012066 [0.02134106363582064, 0.04659843212775126] |

Georgia完整CSV敏感性Macro-F1点估计提高 **3.3750个百分点**，配对95%CI同样完全高于0，方向与主分析一致；仍保留单seed、固定checkpoint和记录级抽样限制。

### 本次交付状态

唯一最终包 **`outputs/ptbxl_patch25_v7.zip`** 已生成：**46项正式文件，32,252,368 bytes**，SHA256 **`9c986c09bcd4d482cc6bf5125bce6c67bd739a4cbd227460ebb64853c49ba2df`**。清单与包内README快照已核对；快照SHA256为 `fe5eaa25bb396fbc3999190b6f89d285f7d844c3f5e25bf01414d223c64302f3`。本段为归档后的包外交付记录，未重打包旧版本或当前ZIP。完整归档清单、命令、时间和退出状态记录在既有 `outputs/benchmark_execution.log`。

V7训练、三个测试集评估以及V7−V6正式全指标配对报告已经完成。本次最终交付使用唯一 **`outputs/ptbxl_patch25_v7.zip`**，归档新源码、只读V6对照及共享依赖、正式日志/ID、权重、训练记录、缓存、指标CSV与图表。本README为打包时快照；归档文件数、字节数及SHA256在包外既有README补记，不为写入包自身hash而重复打包。父idev3642365保留，V6及更早结果保持只读；本次未执行多seed、IG或子组分析。

### 用户选定的结构与池化含义

| 模块 | V6（主对照） | V7（本次执行方案） |
|---|---|---|
| 第一层CNN | `Conv1d(12,64,k25,s25,p0)` | `Conv1d(12,64,k51,s25,p25)` |
| 第二层CNN | `Conv1d(64,128,k7,s1,p3)` | 保持V6相同 |
| CNN后的patch token数 | 100 | 100；加CLS后101 |
| Transformer输出摘要 | CLS128维 + patch mean128维 | **CLS128维 + patch max128维** |
| 分类头输入 | 拼接256维 | 保持拼接256维 |
| 其他结构 | BN/GELU、SE、PE、D128、4 heads、2层encoder、FFN2048、dropout0.3 | 全部保持V6相同 |

具体池化为：保留最后encoder输出的CLS向量；对其余 **100个patch输出沿token轴逐通道取最大值**，得到128维max特征；将CLS与max拼接为256维，再使用原分类头。CLS仍参与self-attention，但不纳入patch max的100个位置。max是学习特征通道的最大激活摘要，**没有新增门控、sigmoid/softmax权重或乘回特征的操作**，不是归一化通道重要性、注意力权重或12个输入导联的权重。

首层相邻窗口的内部重叠为 **26个采样点**；仍维持25点步距与100个token。两层CNN局部感受野由V6的175点/350 ms变为 **201点/402 ms**，不把SE或self-attention的全局依赖计入该局部数值。首层内部窗口中心由V6的 `25j+12` 变为V7的 `25j`，即向前移动 **12点（24 ms）**；边界使用零填充。该中心变化是用户选择k51/s25/p25后明确保留的结构差异，不再替换为保持旧中心的k75方案。

实际参数量 **1,321,237**，比V6增加19,968（来自首层卷积核变宽），与静态预计一致；max替代mean本身不增加可训练参数。本次同时改变首层窗口及最终patch池化，V7−V6回答的是这组联合修改的效果，不能单独归因于max池化或首层重叠。V7从头训练，保留seed42和初始化规则；改变卷积形状会改变随机数消耗，不承诺V6与V7的其他权重初值逐位一致。

### 训练、三集评估与正式配对报告

训练完全沿用V6：既有归一化12×2500、500 Hz、5秒输入，PTB-XL官方fold1–8/9/10、14204/1787/1798条记录，Normal/CD/STTC/HYP；seed42、batch64、AdamW lr3e-4/wd0.01、默认betas、无scheduler、无权重CE、无增强/重采样、drop_last=False、CUDA BF16、workers0、threads8、max100epochs、patience12/min_delta0.0001。最高PTB-XL validation **Macro-F1**选best，min_delta仅控制早停。保留逐epoch训练/验证loss与Macro-F1、训练曲线、best/last权重及完整配置和来源。

冻结best后，对 **PTB-XL test、Chapman-Shaoxing、Georgia** 各进行一次正式预测并缓存。外部沿用同一BenchMD标签CSV、映射、记录顺序和Georgia主分析掩码；完整CSV敏感性分析复用同一次预测。主对照仅为 **V6**，只读使用 `models/results/patch25_v6_seed42/` 的已有三集缓存，不重新训练、推理、改写V6指标或重做其已交付报告。V6来源身份固定为run fingerprint `efec21f702cd10bc3e28effdcc055d5c6f6afd2cc07686e88ac12b1c25913c3a`，最佳epoch22、checkpoint SHA256 `cc37de2b2a019f705d271d76e3ba0330097d8cd390600a3fde799b06d1d444c3`；完整V6报告及来源见下文。

本次新报告在V7目录一次生成：主Macro-F1，Accuracy/Micro-F1、balanced accuracy、macro及每类precision/recall/F1、AUROC、AUPRC(AP)、15bin top-label ECE的全部95%CI和有效重复次数；support仅为计数。1000次共享患者簇bootstrap给出 **V7−V6配对Macro-F1差值及95%CI**，包含三个主分析和Georgia完整CSV敏感性。PTB-XL使用真实患者，Shaoxing官方一记录一患者；Georgia无可信真实患者连接表，继续明确 **记录级CI、`patient_level_ci_requirement_complete=false`**。同一个seed的固定checkpoint区间不包括训练随机性，不预设性能提升或显著性。

### 新实验文件、执行入口与完成要求

| 用途 | 唯一对应位置（远端项目根下） |
|---|---|
| 新模型 | `models/patch25_transformer_v7.py` |
| 唯一训练/评估/配对统计主程序 | `models/train_patch25_transformer_v7.py` |
| Bash提交入口 | `models/train_patch25_transformer_v7.slurm` |
| 结果 | `models/results/patch25_v7_seed42/` |
| 合并正式日志 | `models/logs/v7_job_3642365.log` |
| 父分配ID记录 | `models/logs/patch25_v7_training_job_id.txt` |
| 最终表与图 | 结果目录内 `performance_table.csv`、`training_curves.png`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png` |
| 唯一最终交付包 | `outputs/ptbxl_patch25_v7.zip` |

已在启动前读取现有活跃step/window和父分配状态，使用既有父 **3642365 / v330-007** 与Mosaic环境，`MCB25081 / gpu-a100-small / 1node / 1task / 8CPU / 4h`；login2持久会话 `eeg_a100_48h` 内唯一窗口为 `v7`，前置为已完成的V6步骤 **3642365.5**。父分配继续保留。以下原计划命令已成功实际执行，得到计算步骤 **3642365.6**：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch25_transformer_v7.slurm --on-allocation 3642365 --after-step 3642365.5
```


本地与远端核对后冻结的源码SHA256如下；静态审阅不包含任何测试、编译、模型试跑或GPU检查：

| 新源码 | SHA256 |
|---|---|
| `models/patch25_transformer_v7.py` | `89261f524df0dfc73795793e112e34de2d4d0fba7b7a9896777a95dbb411e97a` |
| `models/train_patch25_transformer_v7.py` | `d8b3bfe4dfe790d068b62360d149245b8b9e0ade0b569054c7635fda7bc279ef` |
| `models/train_patch25_transformer_v7.slurm` | `c8f05067a75025ff1cffe11242326c34901924f02fc89146baeb0d508004424d` |

实际命令、源码身份、参数、环境与Slurm父/step号、起止时间、进度、错误和退出状态保存在 `models/logs/v7_job_3642365.log`，本地操作记录继续追加既有 `outputs/benchmark_execution.log`。正式计算由 `/work/11260/jiafeng24/miniconda3/envs/mosaic` 内Python执行，没有安装或改变环境。

不重复申请或释放父分配，不额外嵌套tmux；不得重复启动已有V7窗口或step。延续用户输入政策：直接使用已归一化数据，不重新扫描或哈希完整NPZ/signals.npy/offsets.npy，不做独立全X有限值遍历；不增加测试、编译、诊断、GPU检查、安装或环境freeze。仅进行授权的真实训练与最终评估、统计，完整缓存恢复时复用，不重复前向。失败只依据实际错误最小修复，确认旧step终止且结果不完整后同配置原入口`--resume`恢复，保留同一正式日志中的失败与重试证据。

本次已满足完成判据：V7实际计算步骤 **3642365.6 COMPLETED 0:0**、完整metrics、三个测试集及Georgia敏感性全指标/配对报告、最终CSV与PNG齐全且正式日志成功结束。三个主分析结果在本节统一列出，唯一V7 ZIP待随后归档并补交付身份；不要把此前启动记录误读为当前仍在训练。本次不自动新增kernel75、门控、V7无PE、多seed、IG、子组或其他模型。

## 2026-12-04：V6 三数据集评估与 V1 配对报告已完成（step 3642365.5）

用户已明确授权在 **V1** 基础上修改第二层 CNN，使其融合相邻 patch 信息，并实际训练、比较 F1。V6 实际步骤 **3642365.5 / ecg_patch25_v6** 于 **2026-12-04 21:44:06—21:52:03 UTC（15:44:06—15:52:03 America/Chicago）** 在 **v330-007** 执行，耗时 **7分57秒**，最终 **COMPLETED 0:0**。训练共 **34 epochs**，patience早停，最高 PTB-XL validation Macro-F1 选中 **epoch22**，validation Macro-F1 **0.4734120286972223**；实际参数量 **1,301,269**。本节覆盖下文“V6仅计划”及启动阶段的历史状态，保留原计划与真实启动失败/修复证据。


### 正式完成证据、来源与结论

`results/patch25_v6_seed42/metrics.json` 的 `complete=true`，模型阶段完成时间为 `2026-12-04T21:51:41.006630+00:00`，全指标报告完成时间为 `2026-12-04T21:51:49.469346+00:00`。正式CSV共有 **268行**，所有行 `report_status=complete`、`report_row_count=268`。正式训练曲线与三张最终报告PNG齐全；合并日志 `logs/v6_job_3642365.log` 含 `COMPLETE_V6_COMPARISON`、`COMPLETE_V6`、`END_V6 exit_status=0`、`END_UTC ... EXIT_CODE=0` 和 `QUEUE_END_UTC ... EXIT_CODE=0`。本节全部指标与区间直接转录正式CSV文本，未重新计算指标、bootstrap、训练或推理。

| 来源身份 | 正式记录 |
|---|---|
| V6 run fingerprint | `efec21f702cd10bc3e28effdcc055d5c6f6afd2cc07686e88ac12b1c25913c3a` |
| V6最佳checkpoint SHA256 | `cc37de2b2a019f705d271d76e3ba0330097d8cd390600a3fde799b06d1d444c3` |
| V1/V6 report fingerprint | `a8ae5402cae5c1d6b08d0c1ef75d782bdd76a23424f582dcf436dc3a89e61019` |
| performance_table.csv SHA256 | `d41b5c2f2ddbe7cf9c264ec32097579a71aa311facae21cd9f33ad5537568641` |
| macro_f1_comparison.png SHA256 | `c5c44af83ae28e6bd4e411dee32d90df6c5fdae9fcdefb4681529c8565562ff0` |
| external_confusion_matrices.png SHA256 | `b3cf3318937dd3e18278a0ce33ad686bb8f54d00c68ab7c4cee29c8011da4dac` |
| calibration.png SHA256 | `c3a56194dbd7577acb813b8e046b56c8b13a3da0fb34c53cd3d28e7f6dc18315` |

`evaluation.json` 对PTB-XL test、Chapman-Shaoxing、Georgia均记录一次完成的预测尝试，使用同一冻结best checkpoint；V1内部及外部结果均只读复用，没有新增V1前向或改动旧结果。每集实际预测起止时间如下：

| V6测试集 | 预测开始UTC | 预测结束UTC | 完成尝试数 |
|---|---|---|---:|
| PTB-XL test | 2026-12-04T21:49:47.316019+00:00 | 2026-12-04T21:49:50.646038+00:00 | 1 |
| Chapman-Shaoxing | 2026-12-04T21:49:51.040582+00:00 | 2026-12-04T21:51:01.651490+00:00 | 1 |
| Georgia | 2026-12-04T21:51:01.881017+00:00 | 2026-12-04T21:51:33.537626+00:00 | 1 |

### V1 与 V6 的 Macro-F1：三个主分析数据集一起比较

下表每格为 **点估计 [95% CI下界, 上界]**，均保留正式CSV的数值文本。V1两外部和内部预测只读复用；差值为共享患者/记录抽样的 **V6−V1配对差值**，不是把两个独立区间相减。

| 模型 / 对照 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| V1：第二层kernel1 | 0.44108315875929094 [0.41341711309484397, 0.466603857514793] | 0.4099494674296048 [0.3980589602439323, 0.4217746677541624] | 0.41590866674433347 [0.40529901471681634, 0.4265781973074652] |
| V6：第二层kernel7局部融合 | 0.4420748256837424 [0.41258566011614023, 0.4697275519958208] | 0.41021861962899175 [0.39774581104878043, 0.4221554323496198] | 0.42228978952481433 [0.4110545027261672, 0.4333496432388102] |
| V6−V1 配对Macro-F1差值 | 0.000991666924451462 [-0.030997495885495916, 0.03197569332230932] | 0.0002691521993869461 [-0.013651212124976244, 0.014465311618323835] | 0.0063811227804808635 [-0.007134539074121714, 0.019570621601009596] |

V6相对V1的主Macro-F1点估计变化为PTB-XL **+0.0992个百分点**、Chapman-Shaoxing **+0.0269个百分点**、Georgia **+0.6381个百分点**；前两者接近持平，Georgia点估计略高。三个主分析及下文Georgia敏感性分析的配对95% CI **均包含0**，因此当前单seed结果没有给出局部融合明确提高Macro-F1的区间证据，不能总结成“提高1～5%”。这是本次固定训练与测试划分的观察；并未证明两结构等效，也不排除参数量、训练随机性和数据差异的影响。

### V6：三个主分析数据集的全部总体与每类指标

下表包括总体9项，以及四类各自的P/R/F1/AUROC/AP和support，无指标省略。**所有非support性能指标及全部配对差值均有1000次有效bootstrap、95%区间（2.5/97.5百分位）**；support为计数，无CI。Accuracy与Micro-F1在本单标签四分类中相等；主指标始终为Macro-F1，不互相混用。P/R/F1的zero-division为0；缺类AUROC/AP不补0，记录有效次数；AP为非插值average precision，ECE为15等宽bin的top-label ECE，未在外部拟合校准。

| 数据集 / 分析 | 记录数 | 患者数 | 抽样单位数 / 单位 | bootstrap seed | 患者级CI要求满足 |
|---|---:|---:|---|---:|---|
| PTB-XL test / primary | 1798 | 1604 | 1604 / 真实患者 | 10042 | True |
| Chapman-Shaoxing / primary | 8795 | 8795 | 8795 / 官方一记录一患者 | 10043 | True |
| Georgia / primary | 8486 | 未知 | 8486 / 记录 | 10044 | False |
| Georgia / 完整CSV敏感性 | 8544 | 未知 | 8544 / 记录 | 20044 | False |

**Georgia尚无可信真实患者映射，主分析和敏感性分析均为记录级CI，`patient_level_ci_requirement_complete=false`，不能当作患者级区间。** 区间不包含重新训练或多seed的不确定性。

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级CI） |
|---|---|---|---|
| Accuracy | 0.6351501668520578 [0.610922522790111, 0.6572249313708449] | 0.6366117111995452 [0.6266060261512223, 0.6467339397384878] | 0.5051850106057035 [0.4944614659439076, 0.5163828658967712] |
| Micro-F1 | 0.6351501668520578 [0.610922522790111, 0.6572249313708449] | 0.6366117111995452 [0.6266060261512223, 0.6467339397384878] | 0.5051850106057035 [0.4944614659439076, 0.5163828658967712] |
| Balanced accuracy | 0.44416507454298604 [0.414960702554676, 0.4721816003338745] | 0.41291851130616763 [0.4010259127984637, 0.4248870938859077] | 0.43190821853595546 [0.42075072825430304, 0.4428199673803062] |
| Macro precision | 0.4485540105790866 [0.4173868517683622, 0.4785493613967916] | 0.4132800398113288 [0.40043574764487133, 0.42622737907772196] | 0.44099007150053104 [0.4282528902997612, 0.4541195514949533] |
| Macro recall | 0.44416507454298604 [0.414960702554676, 0.4721816003338745] | 0.41291851130616763 [0.4010259127984637, 0.4248870938859077] | 0.43190821853595546 [0.42075072825430304, 0.4428199673803062] |
| Macro-F1（主指标） | 0.4420748256837424 [0.41258566011614023, 0.4697275519958208] | 0.41021861962899175 [0.39774581104878043, 0.4221554323496198] | 0.42228978952481433 [0.4110545027261672, 0.4333496432388102] |
| Macro AUROC | 0.7974597607555688 [0.7816443233485302, 0.8129164369429817] | 0.7627780747692294 [0.7547706747806439, 0.7711012613374855] | 0.7340413681738025 [0.7264107646480158, 0.7415775795870683] |
| Macro AUPRC（AP） | 0.4601679462648536 [0.4380780999484465, 0.48641926650926004] | 0.40947243825183843 [0.40176668838812774, 0.4198606401503032] | 0.4394221880511481 [0.42991221501405397, 0.4504713102110962] |
| Top-label ECE（15 bins） | 0.16706030954243212 [0.14854475234880726, 0.18980713118734024] | 0.19573925131759295 [0.1865757807699573, 0.20501559120897814] | 0.24526254615004323 [0.23500642792407125, 0.2560963848174222] |
| Normal precision | 0.7646103896103896 [0.7394978768618362, 0.7886682422074605] | 0.8172323759791122 [0.8079782172568652, 0.8272959803769407] | 0.5869103272418189 [0.5739625752942648, 0.6012470388325253] |
| Normal recall | 0.8270412642669008 [0.8041848736695798, 0.8487500242572432] | 0.8360042735042735 [0.8266941761946327, 0.8449723471972981] | 0.7585828069211755 [0.7450774363901433, 0.77275592922711] |
| Normal F1 | 0.7946014339940953 [0.7755239220898059, 0.8126375506929898] | 0.8265117507261684 [0.8187887780345716, 0.8334504642542897] | 0.6617946567629088 [0.6503321939253581, 0.6741867953532436] |
| Normal AUROC | 0.8026894448581869 [0.7821108219719701, 0.8220980098325442] | 0.8375188985050577 [0.8286885121183731, 0.8461925447239634] | 0.7505859904782393 [0.7402458918739152, 0.7614099950976927] |
| Normal AUPRC（AP） | 0.8742179180765347 [0.8542459105360357, 0.8940599590864861] | 0.8864140683223631 [0.8772366568965105, 0.8955627867606504] | 0.6936230432600735 [0.6781346873107192, 0.7106642122155118] |
| Normal support（条数） | 1139（计数，无CI） | 5616（计数，无CI） | 3641（计数，无CI） |
| CD precision | 0.3617021276595745 [0.2930929352396972, 0.42857142857142855] | 0.2729559748427673 [0.24197805043393278, 0.30451270943857106] | 0.35369993211133743 [0.32970450776420923, 0.3777978178679802] |
| CD recall | 0.38636363636363635 [0.313953488372093, 0.46071644315573274] | 0.18951965065502183 [0.16736095080075025, 0.21255003436094666] | 0.45822339489885666 [0.42831870945048073, 0.48778518579115765] |
| CD F1 | 0.37362637362637363 [0.30629570747217805, 0.4350340909090909] | 0.22371134020618558 [0.19914354931501924, 0.24912515868639917] | 0.3992337164750958 [0.37613206480783723, 0.4219345011424219] |
| CD AUROC | 0.812027098979935 [0.7777549062616866, 0.8454771102395111] | 0.7319444016325599 [0.7170508731338658, 0.7461918189306156] | 0.7826117578265573 [0.7683937714755441, 0.7966058707139774] |
| CD AUPRC（AP） | 0.3207102035027724 [0.26218349994742746, 0.39314810652374854] | 0.25863113295911894 [0.23831813821429707, 0.2817023550705281] | 0.32610350966179474 [0.302729706693592, 0.35146270515504596] |
| CD support（条数） | 176（计数，无CI） | 1145（计数，无CI） | 1137（计数，无CI） |
| STTC precision | 0.4025974025974026 [0.33771513435487455, 0.45788996694743567] | 0.35036496350364965 [0.3260976113088789, 0.37543476112840274] | 0.4849081364829396 [0.45924406276505514, 0.5108557944679992] |
| STTC recall | 0.41150442477876104 [0.3461492890995261, 0.4784887438537693] | 0.4261501210653753 [0.4001516287871804, 0.45368782161234994] | 0.3321348314606742 [0.31286024897680764, 0.35109787008087967] |
| STTC F1 | 0.40700218818380746 [0.3486636950620001, 0.4608587925415557] | 0.38455935906773486 [0.3608933046902972, 0.4084423796913524] | 0.39423846359029074 [0.37433061615953916, 0.41386649329163805] |
| STTC AUROC | 0.836226890945529 [0.8089401221980146, 0.8604733207434128] | 0.7731152725242056 [0.7592689779838149, 0.7870848818614257] | 0.721460261400609 [0.70944790208227, 0.7342587001843557] |
| STTC AUPRC（AP） | 0.3918399830151193 [0.3314647047374507, 0.45413240744256006] | 0.3126203609427052 [0.2907457932669719, 0.33810081314735274] | 0.4533411292756597 [0.4323511347286257, 0.4758331390258782] |
| STTC support（条数） | 226（计数，无CI） | 1239（计数，无CI） | 2225（计数，无CI） |
| HYP precision | 0.2653061224489796 [0.1954626148705096, 0.3409134954193093] | 0.21256684491978609 [0.18480317056833212, 0.2417213267191013] | 0.3384418901660281 [0.3073906295929094, 0.36990976946334087] |
| HYP recall | 0.1517509727626459 [0.108, 0.20155038759689922] | 0.2 [0.1725374168221932, 0.2270967741935484] | 0.17869184086311532 [0.1595856524427953, 0.19825424523864277] |
| HYP F1 | 0.19306930693069307 [0.14070155464824122, 0.24822304738136483] | 0.20609202851587816 [0.18027433050293926, 0.23250221747700395] | 0.23389232127096204 [0.2119329122805977, 0.25719683776671215] |
| HYP AUROC | 0.7388956082386242 [0.7103689446248116, 0.7657816178672927] | 0.7085337264150944 [0.6919169592366087, 0.7260915936483604] | 0.6815074629898042 [0.6674338849101584, 0.6957607055686367] |
| HYP AUPRC（AP） | 0.2539036804649879 [0.21868807668021337, 0.2967150911002326] | 0.18022419078316648 [0.16221518532326237, 0.20207021180431267] | 0.2846210700070643 [0.2677382995727935, 0.303925291013125] |
| HYP support（条数） | 257（计数，无CI） | 795（计数，无CI） | 1483（计数，无CI） |

### Georgia完整CSV敏感性分析：全部指标与配对差值

主分析使用8486条记录；本敏感性分析使用8544条完整CSV记录，包含7项指标全零的上游赋类记录，复用各模型相同的一次Georgia预测。以下保留V1和V6全部总体及每类指标，区间仍为记录级；主结论以主分析为准。

| 指标 | V1：完整CSV敏感性 | V6：完整CSV敏感性 |
|---|---|---|
| Accuracy | 0.4866573033707865 [0.476123595505618, 0.4973080524344569] | 0.5030430711610487 [0.49227235486891385, 0.513810861423221] |
| Micro-F1 | 0.4866573033707865 [0.476123595505618, 0.4973080524344569] | 0.5030430711610487 [0.49227235486891385, 0.513810861423221] |
| Balanced accuracy | 0.4175480228959737 [0.4074335002406237, 0.4284716063719044] | 0.429602822744389 [0.41913314191256035, 0.44013285752604686] |
| Macro precision | 0.4286904799896209 [0.41730754848604706, 0.4414783865701821] | 0.4390626811666636 [0.4269957172341601, 0.45251004035841347] |
| Macro recall | 0.4175480228959737 [0.4074335002406237, 0.4284716063719044] | 0.429602822744389 [0.41913314191256035, 0.44013285752604686] |
| Macro-F1（主指标） | 0.41499211507065065 [0.40454938082830555, 0.4262961096900168] | 0.4202058437708866 [0.40907996638150623, 0.43160086358926525] |
| Macro AUROC | 0.7034595609973127 [0.6954045863116788, 0.7118946646462249] | 0.7322486665975086 [0.7247022493800905, 0.740358526622028] |
| Macro AUPRC（AP） | 0.41368621501662806 [0.40501897233261624, 0.42470459240332337] | 0.4376511417013722 [0.4284162095668466, 0.4486416048055369] |
| Top-label ECE（15 bins） | 0.18343414709823075 [0.17355900625959875, 0.19394163270027476] | 0.24733735189497583 [0.2370712100294478, 0.2573737252851571] |
| Normal precision | 0.563765618267988 [0.5494945578514019, 0.578351996311789] | 0.5846706081081081 [0.5706090019352543, 0.5990408653359376] |
| Normal recall | 0.7156138911676238 [0.700351835096565, 0.7306847845154623] | 0.7571780147662018 [0.7438378271646527, 0.7714997963416749] |
| Normal F1 | 0.6306783949873479 [0.6184399359046533, 0.6426776848958263] | 0.6598355772667699 [0.6481047400965073, 0.6715522862134071] |
| Normal AUROC | 0.7175868083270371 [0.7061010982011556, 0.7294065213378955] | 0.7493438110932449 [0.7389979195371273, 0.7602217819350814] |
| Normal AUPRC（AP） | 0.6593539436414451 [0.6427347470127828, 0.6762323790242262] | 0.6917558751695937 [0.6752997471373751, 0.7099510862950376] |
| Normal support（条数） | 3657（计数，无CI） | 3657（计数，无CI） |
| CD precision | 0.36096049573973665 [0.3351749942132512, 0.38661750416610025] | 0.35104236718224613 [0.3274892632524708, 0.37390827416066075] |
| CD recall | 0.4038128249566724 [0.37609086227933686, 0.43061784304845696] | 0.45233968804159447 [0.4259030208171842, 0.4811060632535384] |
| CD F1 | 0.38118609406952964 [0.3560823947804113, 0.40496978419434565] | 0.3953048087845513 [0.37321688075295234, 0.4178357010883867] |
| CD AUROC | 0.7212840317727596 [0.7033658778177795, 0.7386017711795685] | 0.7783307692488092 [0.7647902119607394, 0.7919078477219168] |
| CD AUPRC（AP） | 0.2954445717352602 [0.27303757281125396, 0.32012714163968464] | 0.3225550511263575 [0.29861949662819975, 0.34858311252246227] |
| CD support（条数） | 1154（计数，无CI） | 1154（计数，无CI） |
| STTC precision | 0.4563515954244431 [0.4322358223277047, 0.48063590420069374] | 0.48338762214983716 [0.459511955507091, 0.5072186853958736] |
| STTC recall | 0.33914988814317676 [0.3195435614515664, 0.3596763543301508] | 0.3319910514541387 [0.31275305147652777, 0.35116202806833985] |
| STTC F1 | 0.3891170431211499 [0.3682725806451613, 0.40878970196500986] | 0.39363395225464193 [0.3734695903981638, 0.4126498627470634] |
| STTC AUROC | 0.6924658605316151 [0.679642553173082, 0.7052821683791827] | 0.7215909022407888 [0.7096970763634797, 0.7341000588478995] |
| STTC AUPRC（AP） | 0.413158861245585 [0.3941873984070247, 0.4345698179787184] | 0.45217063597730206 [0.43151502945210146, 0.4744183612879475] |
| STTC support（条数） | 2235（计数，无CI） | 2235（计数，无CI） |
| HYP precision | 0.3336842105263158 [0.3048441813825077, 0.36109997479057854] | 0.3371501272264631 [0.30499773901808785, 0.368845946798056] |
| HYP recall | 0.2116154873164219 [0.1924893903114558, 0.23195483400027497] | 0.17690253671562084 [0.15711667226156872, 0.19761427425821973] |
| HYP F1 | 0.2589869281045752 [0.23677781694687372, 0.2799686242960579] | 0.23204903677758318 [0.20893546957864872, 0.2558667797266116] |
| HYP AUROC | 0.6825015433578389 [0.6680946263439147, 0.6966452658454446] | 0.6797291838071918 [0.6659117746404957, 0.6938380862514888] |
| HYP AUPRC（AP） | 0.28678748344422195 [0.26851503824261386, 0.3052009851979445] | 0.2841230045322357 [0.2662625383740201, 0.30400486601127436] |
| HYP support（条数） | 1498（计数，无CI） | 1498（计数，无CI） |
| V6−V1 配对Macro-F1差值 | — | 0.005213728700235953 [-0.007211876867009112, 0.017507858543662092] |

Georgia敏感性Macro-F1点估计变化为 **+0.5214个百分点**，其配对CI同样包含0，与主分析“尚未确认明确提升”的结论一致。以上四个配对差值均为一次正式共享bootstrap直接输出，没有额外独立统计复核。

### 本次交付状态

V6训练、三个测试集评估及V1配对全指标报告均已完成。唯一最终包 **`outputs/ptbxl_patch25_v6.zip`** 已生成：**55个正式文件，31,880,479 bytes**，SHA256 **`91fcd580994df1db8fe3aeb93904bec5a43f2ac8ffc555c40facaf091a84d675`**。包内包含V6三份新源码、冻结依赖及许可证、真实日志/作业ID、best/last权重、训练记录、三个预测缓存及cohort审计、完整CSV与最终图表；并包含只读V1来源、最佳权重和既有预测对照。归档直接从远端正式文件流入本地，未创建远端临时ZIP。包内README为归档前快照（SHA256 `12b6a83254eeebd34f60b2cccf917f84fe9cd5ba8134d1a9c7c8e855ed1d8e7f`），本段交付hash在归档后补记于外部既有README，不因此重复打包。原V0–V5、CNN-noPE和ResNet/BiLSTM既有结果及交付包不重跑或重打包，父idev3642365继续保留；本次不代表IG、子组或多seed任务完成。

### 唯一结构变化与对照

V6 保留 V1 第一层 `Conv1d(12,64,kernel_size=25,stride=25,padding=0)`，输入仍为12导联、500 Hz、5秒（12×2500）。只把第二层 `Conv1d(64,128,kernel_size=1,stride=1,padding=0)` 改为 `kernel_size=7,stride=1,padding=3`，因此每个内部位置融合自身及左右各3个 patch 的特征；边界使用零填充。输出仍为 **100个 patch token**，加 CLS 后序列长度101。局部 CNN 感受野由25点扩大到175点，即 **350 ms**；原始25点切片仍不重叠，融合后的局部支持发生重叠。

其余 V1 架构保持一致：BN/GELU、SE、位置编码、D128、4 heads、2层 Transformer、FFN2048、dropout0.3、CLS+mean 池化和分类头不变。V1 已有 self-attention 跨 patch 交互，SE 也共享全局信息；本实验新增的是 Transformer 前的显式局部卷积融合，不能把 V1 描述为 patch 之间完全没有信息交互。

实际参数量为 **1,301,269**（V1为1,252,117），与静态形状计算增加 `64×128×(7−1)=49,152` 个参数一致。V6 从头训练，不加载 V1 已训练权重，沿用 seed42 和相同初始化规则；卷积形状改变会改变随机数消耗，不承诺其他权重初值逐位相同。已有消融结果不足以概括为“attention+位置编码必然提高1～5%”；本次保持位置编码不变，检验局部融合的 Macro-F1 变化，并明确参数量同时增加，不能作排除容量影响的因果证明。

### 冻结训练、评估与统计协议

直接复用既有 `data_normalized_500hz`，PTB-XL官方 fold1–8/9/10，对应14204/1787/1798条记录，四类Normal/CD/STTC/HYP。训练严格沿用 V1：seed42、batch64、AdamW lr3e-4、weight_decay0.01、默认betas、无scheduler、无类别权重交叉熵、无数据增强或重采样、drop_last=False、CUDA BF16、workers0、threads8、max100epochs、patience12、min_delta0.0001。以最高 PTB-XL validation **Macro-F1** 选 best；min_delta 仅控制早停计数。保存每轮训练/验证 loss 与 Macro-F1、best/last 权重、selection/config 和标明 best/停止轮次的训练曲线。

冻结 best 后，对 **PTB-XL test、Chapman-Shaoxing、Georgia** 各进行一次正式预测，保存完整预测缓存；恢复时复用完整缓存，不重复前向。外部数据复用既定 BenchMD CSV、标签映射及记录顺序；Georgia 主分析排除7项指标全零的上游随机赋类记录，完整 CSV 敏感性分析复用同一次预测。V1 对照读取其已完成的内部及外部预测、指标和训练来源，保持 `results/patch25_seed42/` 及 `external_evaluation/` 全部只读，不重训、重选模或重新推理。

统一报告 Macro-F1（主指标）、Accuracy/Micro-F1、balanced accuracy、macro及每类precision/recall/F1、AUROC、AUPRC（AP）、15等宽bin top-label ECE；全部性能指标给1000次bootstrap的95%区间和有效重复次数，support为计数。使用相同测试记录及共享重抽样，给出 **V6−V1 的配对 Macro-F1 差值及95% CI**，不由单独区间的重叠情况代替配对结果。PTB-XL按真实患者簇，Shaoxing按官方一记录一患者；**Georgia继续仅为记录级CI，`patient_level_ci_requirement_complete=false`**，没有真实患者映射时不猜测患者关系。区间只描述固定checkpoint的测试抽样不确定性，不包含训练seed随机性；本次仍是单seed实验。

### 文件、提交与完成条件

| 用途 | 唯一对应位置（远端项目根下） |
|---|---|
| 模型源码 | `models/patch25_transformer_v6.py` |
| 训练、三集评估和配对统计主程序 | `models/train_patch25_transformer_v6.py` |
| Bash提交入口 | `models/train_patch25_transformer_v6.slurm` |
| 结果 | `models/results/patch25_v6_seed42/` |
| 正式合并日志 | `models/logs/v6_job_3642365.log` |
| 父分配ID记录 | `models/logs/patch25_v6_training_job_id.txt` |
| 全指标与图表 | 结果目录内 `performance_table.csv`、`training_curves.png`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png` |

本次使用现有父 idev **3642365 / v330-007**，资源为 `MCB25081 / gpu-a100-small / 1node / 1task / 8CPU / 4h`，既有环境为 `/work/11260/jiafeng24/miniconda3/envs/mosaic`。已读取现有step/window状态，确认原V1外部步骤 **3642365.4 COMPLETED 0:0**，没有其他活跃数字计算step后，由入口在login2的既有 tmux 会话 `eeg_a100_48h` 中建立唯一窗口 `v6` 并启动实际step；未重复申请或释放父分配，未额外嵌套tmux。

原login2本地SSH master已失效，本次复用有效的login1连接，控制路径 `/Users/s441944/.ssh/tacc-jiafeng24@login1.ls6.tacc.utexas.edu-22`、主机 `jiafeng24@login1.ls6.tacc.utexas.edu`，再从login1内部SSH到login2执行队列入口；无需用户重新登录。

实际执行命令：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_patch25_transformer_v6.slurm --on-allocation 3642365 --after-step 3642365.4
```


首次入口在 **21:43:30 UTC** 排队后以退出码2结束：防并发检查将父分配的 `.batch` 管理step误判为其他活跃计算step，因而没有创建V6模型step或checkpoint。随后依据此实际错误，仅修正launcher的活跃step筛选，忽略 `.batch` / `.extern`，继续检查全部数字计算step；**21:44:06 UTC** 按同一入口重试并成功启动 **3642365.5**。失败、修复与重试保留在同一正式 `models/logs/v6_job_3642365.log` 和已有本地执行日志中，没有重训、模型试跑或额外诊断。

上传后核对并冻结的源码如下：

| 文件 | SHA256 |
|---|---|
| `models/patch25_transformer_v6.py` | `694956ef209f909491f6c232e703dd6dd2751ae26b28d3f8af68411c9fcef484` |
| `models/train_patch25_transformer_v6.py` | `e32de86c8c0dd2b15fc36d90a1836195ac09d42000fccf1947036bdceeaa5e4a` |
| `models/train_patch25_transformer_v6.slurm` | `c57fd3d4c21f8f4dba8f37bc63a27472e47412b32b693828f74cec73ff9a23a9` |
| 只读数据/训练辅助模块 `models/train_cnn_transformer_nope.py` | `782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441` |
| 只读统计模块 `3_benchmarking/finalize_benchmark.py` | `ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690` |

仅执行已授权真实训练、最终评估和正式统计。**不扫描或重新哈希完整归一化NPZ、signals.npy、offsets.npy，不做独立全X有限值遍历；不增加测试、编译、诊断、GPU检查、安装或环境freeze快照。** 归一化manifest的既有哈希仅作来源记录，正常batch读取与必要错误处理保留。已有冻结V0–V5、CNN-noPE、ResNet/BiLSTM源码、结果及交付包不改动；共享数据/统计模块只读复用。本次不追加V6无PE、更多seed、IG或子组实验。

本次已满足完成判据：实际V6步骤 **3642365.5**`COMPLETED 0:0`、`metrics.json` 为 `complete=true`、配对 `performance_table.csv` 实际268行且全部完成、三张最终报告PNG（`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png`）齐全，以及日志包含 `COMPLETE_V6_COMPARISON`、`COMPLETE_V6`、`END_V6 exit_status=0`、`END_UTC ... EXIT_CODE=0` 和 `QUEUE_END_UTC ... EXIT_CODE=0`。训练曲线、history、必要权重及缓存同时保留。日志保留命令、资源参数、源码哈希、现有环境信息、实际父/step号、起止时间、进度、错误和退出状态。若出现真实失败，只在确认旧step终止且结果未完整后，同配置原入口 `--resume` 恢复，保留失败日志并复用已有缓存。完整V6评估报告已存在，唯一 **`outputs/ptbxl_patch25_v6.zip`** 将按上述交付约定归档；包的最终身份将在生成后追加，不能将此前启动状态误读为当前仍在训练。


## 2026-12-04：CNN-noPE/V0 配对报告与 V1 外部评估已完成

CNN-noPE/V0 实际步骤 **3642365.2 / ecg_cnn_nope** 于 **09:04:18—09:35:48 UTC** 运行并以 **COMPLETED 0:0** 结束。CNN-noPE 完成26轮训练，最高 PTB-XL validation Macro-F1 选择 epoch14，validation Macro-F1 为 **0.4676730926136393**；参数量3,882,584。run fingerprint 为 `87a7aeebf64971c751d4d053e86f0920545ff7d5647a123a85e9fcb4d3345ece`，最佳 checkpoint SHA256 为 `f4ea3595562c53aa83a870246e7d6f68c4d91dda09b9d96cb585a451ff03ac1c`。NoPE 是去掉显式位置编码的新训练模型，**不是 V0**。V0 对应正式表中的 `with_pe`，即原始 CNN-transformer（overlapped patch + pos）；其原训练32轮、源码和结果保持只读，复用 epoch20 checkpoint 及原 PTB-XL test 缓存，仅补两个外部数据集各一次预测。

NoPE 和 V0 的三个测试集评估及一次正式全指标配对统计均已完成；两组 `metrics.json` 均为 `complete=true`，正式日志 `logs/cnn_transformer_nope_job_3642365.log` 包含 `COMPLETE_NOPE_COMPARISON` 和退出码0的结束记录。结果位于 `results/cnn_transformer_nope_seed42/`；其中 `pe_control/` 保存 V0 新增评估。正式 `performance_table.csv` 共 **268行**，所有行 `report_status=complete`、`report_row_count=268`，包含两模型主分析、Georgia 完整 CSV 敏感性分析及4条配对 Macro-F1 差值；报告 fingerprint 为 `421a3510b1ad9c9067d3955db0f2cf9d907ae1e91601b61de26d0b81d1df5693`。

V1 外部步骤 **3642365.4 / ecg_patch25_eval** 于 **09:36:13—09:36:56 UTC** 运行并以 **COMPLETED 0:0** 结束。V1 原训练42轮、最佳 epoch30；本次只读复用原 `best.pt`（SHA256 `f801fa7a02a18e205527a94ab73e046f514f53e76c8fc4f9df93de2559c1f3fe`）和原 PTB-XL test 预测，两个外部数据集各一次预测，未重训、未重新选择模型、未重复内部 test 前向。新增结果唯一位于 `results/patch25_seed42/external_evaluation/`，`metrics.json` 为 `complete=true`；正式日志 `logs/v1_external_job_3642365.log` 含 `COMPLETE_V1_EXTERNAL`、`END_V1_EXTERNAL exit_status=0` 和 `END_UTC ... EXIT_CODE=0`。正式 `performance_table.csv` 共 **132行**，所有行 `report_status=complete`、`report_row_count=132`；报告 fingerprint 为 `44f5b76a53cc2a1dec995cab1a7f91c7b34fc8debd3ed0dee09883d24c4eea4b`。本次 V1 报告没有模型间配对差值。

来源身份分别保留：V0 原训练 fingerprint 为 `16148d5d2e0f04b5ecf29c9f6d175bcdcaff196c18baa476ce82dc3068cce706`，原最佳 checkpoint SHA256 为 `80e40325685ca0fe50e8f7880fd9860f5a2111490bc5e08b6e7791dd169bd146`；本次 `pe_control` 评估 run fingerprint 为 `36fa8eca020109f958c8c65e19d570cf33e7a3a0beeaa0c201b323f64e8f97de`。V1 原训练 fingerprint 为 `dbdb92c3f1d4d99d1617be1e132d4817636199b21f96d70e2567e04d6d3a3060`，本次新增外部评估 run fingerprint 为 `e3e7a825c0bdad7a5c280ae1c8f70c3a43d450af6d02473100020799068bca86`。评估 run fingerprint、原训练 fingerprint 与正式报告 fingerprint 各自含义不同，不相互替代。两份正式 CSV 的 SHA256 分别为 CNN-noPE/V0 `a3aab3d5cc016a2d50edcad9ea45bca27886d1d8205fe6f93bbd4595485d10fe`、V1 `61746c37c61f92fd9c6cda92a41da9d34d6720511d9b95317ac0c7b7c7e28a56`。

两份正式报告各有 `performance_table.csv`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png`。训练 history、training_curves、checkpoint、selection/config、实际日志与三个预测缓存按各实验原约定保留；V1 原 history 和训练曲线只读引用。共享统计程序 `3_benchmarking/finalize_benchmark.py` 保持冻结 SHA256 `ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`，没有修改或重复计算。本节仅直接转录正式 CSV 字段，未计算新指标、未重新 bootstrap、未读波形或运行测试。

最终归档使用两个唯一包名：`outputs/ptbxl_cnn_transformer_nope.zip` 和 `outputs/ptbxl_patch25_v1_external.zip`。包内 README 是打包前的方法与结果快照，实际交付字节数与 SHA256 随后记录在外部同名说明和既有执行日志中。原 V0 内部及 V1–V5 的已交付 ZIP 不改动。 两个新增包按 `models/` 与 `3_benchmarking/` 的相对层级保存新正式结果及必要的只读原训练来源；launcher 仍保留原 TACC 绝对路径。归一化输入数据和 Mosaic 环境不随包提供，复现需具备对应数据、环境并按实际目录处理路径，不能称任意机器解压即可运行。

ResNet/BiLSTM 三测试集及正式统计已于此前完成并交付唯一 `outputs/ptbxl_resnet_bilstm_benchmarks.zip`（42项、54,920,387 bytes，SHA256 `b4106464562324f01b02e9ddaa73ba08012853db7ff41780ded5f19f3a6e77bd`），不重新训练、推理、汇总或重打包；其完整结果见 `3_benchmarking/README.md` 及对应本地说明。父 idev 分配3642365继续保留。V6只保留已有设计计划，IG及子组分析仍未执行，本次完成不代表全部课程任务完成。

### 最终归档交付记录

两个新增最终包均已生成，归档命令、显式文件清单、开始/结束时间及退出状态保存在既有 `outputs/benchmark_execution.log`；读取 ZIP 成员目录确认对应正式文件，未重新计算实验指标或运行推理。

| 唯一交付包 | 正式文件数 | 字节数 | SHA256 |
|---|---:|---:|---|
| `outputs/ptbxl_cnn_transformer_nope.zip` | 56 | 93992390 | `d70343fd25b7f442f254b0dae75fbd2605cfd4dbc26fe93194cb0a8ce29a7820` |
| `outputs/ptbxl_patch25_v1_external.zip` | 38 | 6320198 | `7953a23e4bfd74dd2fe80d9289b8f090508f2404889fd58aa27d3b0579ff6ae6` |

两包内 `models/README.md` 是完整方法与结果的打包时快照，其 SHA256 均为 `7aba40b4d5500477f7dee481685316b6ad610d1c5b596e51aa27a2a1d97d028f`。本段交付字节数与包哈希于打包后写入外部 README，因此不再次重打包。ResNet/BiLSTM、CNN-noPE/V0 和 V1 外部三项授权交付已全部完成；监控达到停止条件。父 idev 分配3642365仍保留，V6、IG与子组分析未执行。

### 全指标与区间的读取方式

下表按模型把 **PTB-XL test、Chapman-Shaoxing、Georgia 三个主分析数据集放在一起**。每个非 support 单元格为原 CSV 的 **点估计 [95% CI下界, 上界]**，保留原数值文本；每个这样的区间及后文每条配对差值的 `n_valid_bootstrap=1000`，`bootstrap_repetitions=1000`。`support` 为描述性计数，没有 CI，也不填有效 bootstrap 数。下表涵盖正式 CSV 的全部总体指标（含 ECE），以及各类 P/R/F1/AUROC/AP 和 support，无指标省略。

区间为2.5/97.5百分位。PTB-XL 按真实患者簇重抽样，Chapman-Shaoxing 官方为一条记录对应一位患者。**Georgia 没有可信的真实患者对应表，主分析及敏感性分析均只能给记录级 CI，`patient_level_ci_requirement_complete=false`，不能称患者级区间。** Georgia 主分析排除7项指标全零的上游随机赋类记录，完整 CSV 敏感性分析使用同一次预测缓存，见后表。

| 数据集 / 分析 | 记录数 | 已知患者数 | 重抽样单位数 / 单位 | bootstrap seed | 患者级 CI 要求满足 |
|---|---:|---:|---|---:|---|
| PTB-XL test / primary | 1798 | 1604 | 1604 / 真实患者 | 10042 | true |
| Chapman-Shaoxing / primary | 8795 | 8795 | 8795 / 官方一记录一患者 | 10043 | true |
| Georgia / primary | 8486 | 未知 | 8486 / 记录 | 10044 | **false** |
| Georgia / 完整 CSV 敏感性 | 8544 | 未知 | 8544 / 记录 | 20044 | **false** |

单标签四分类中 accuracy 等于 micro-F1，balanced accuracy 等于 macro recall；二者仍各按正式字段列出。P/R/F1 的 zero-division 取0；缺乏正/负类时 AUROC/AP 未定义，不补0。AUPRC 为非插值 average precision，ECE 为15个等宽分箱的 top-label ECE；不在外部数据拟合校准。CNN-noPE 与 V0 的正式配对统计使用相同的重抽样；这些区间仅反映当前固定 checkpoint 与单 seed 下的测试样本抽样，不包括重新训练的随机性。

### CNN-noPE：overlapped patch，无显式位置编码：三个数据集主分析全部指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级 CI） |
|---|---|---|---|
| Accuracy | 0.6245828698553949 [0.6022167063503008, 0.6466071555443097] | 0.6395679363274588 [0.6296759522455941, 0.649806708357021] | 0.5082488805090738 [0.49823238274805565, 0.5181504831487156] |
| Micro-F1 | 0.6245828698553949 [0.6022167063503008, 0.6466071555443097] | 0.6395679363274588 [0.6296759522455941, 0.649806708357021] | 0.5082488805090738 [0.49823238274805565, 0.5181504831487156] |
| Balanced accuracy | 0.440351797108488 [0.4123016757244486, 0.46845584965804077] | 0.440555683287575 [0.42904833865024833, 0.45349911122607706] | 0.4514819769602727 [0.4408912217887283, 0.46149930456722865] |
| Macro precision | 0.44711174260220954 [0.41775512588267527, 0.4754311256367053] | 0.43398635963669 [0.4216152428121505, 0.4469468448702747] | 0.4482576969462532 [0.43746230152422616, 0.4584725490225583] |
| Macro recall | 0.440351797108488 [0.4123016757244486, 0.46845584965804077] | 0.440555683287575 [0.42904833865024833, 0.45349911122607706] | 0.4514819769602727 [0.4408912217887283, 0.46149930456722865] |
| Macro-F1（主指标） | 0.44273830409533926 [0.4141966228706792, 0.4699007469833211] | 0.4325969631217097 [0.421138740257963, 0.44523598291288075] | 0.443545350197721 [0.4331813023281133, 0.4536114679462812] |
| Macro AUROC | 0.8052430610363291 [0.7895662207668307, 0.8209233131594432] | 0.7848652314457704 [0.7774577535737226, 0.7922271544294941] | 0.7481338458408555 [0.7411163283095842, 0.7551991319906418] |
| Macro AUPRC（AP） | 0.461879953211483 [0.44052639944835736, 0.4896113625767788] | 0.4266093089552127 [0.41857839347587683, 0.4376570218492935] | 0.4543443638112923 [0.44528406685265054, 0.4658178682189395] |
| Top-label ECE（15 bins） | 0.06775313677127422 [0.05215531683379118, 0.08753239411241391] | 0.07875412210881405 [0.07016280212402005, 0.08794331406084836] | 0.1024198764805633 [0.09351644892971625, 0.11266766109130881] |
| Normal precision | 0.7691015952980689 [0.7458419959986587, 0.7928701454610657] | 0.8228509641376824 [0.8125784915876685, 0.8327010964267734] | 0.6206980717598243 [0.6062215281466619, 0.6366731725060889] |
| Normal recall | 0.8042142230026339 [0.7782648977796442, 0.8273817821566567] | 0.813034188034188 [0.8031007102561604, 0.8221902317118273] | 0.6984344960175776 [0.6834096955536931, 0.7133591343278781] |
| Normal F1 | 0.7862660944206008 [0.767190949803938, 0.8039875457019316] | 0.8179131213613973 [0.809838502902414, 0.8252731393855118] | 0.6572757818557767 [0.6456921022689159, 0.669460177872259] |
| Normal AUROC | 0.8054185912355566 [0.7864506430561277, 0.8246825348541826] | 0.8448386804788189 [0.8360684334535149, 0.853097327411352] | 0.7638590595752026 [0.7534780410169389, 0.7746537472132417] |
| Normal AUPRC（AP） | 0.875742494978705 [0.8565936227269025, 0.8948075107390108] | 0.8852682166158888 [0.8755153009912133, 0.894849256946979] | 0.7157788613620785 [0.7005715291297483, 0.7325525569261778] |
| Normal support（条数） | 1139（计数，无 CI） | 5616（计数，无 CI） | 3641（计数，无 CI） |
| CD precision | 0.32967032967032966 [0.26153846153846155, 0.39787513591881113] | 0.309462915601023 [0.27374495967741935, 0.3427178751924823] | 0.3496143958868895 [0.32490087748396485, 0.3718260284191648] |
| CD recall | 0.3409090909090909 [0.2699160723739528, 0.41341213187116355] | 0.211353711790393 [0.1883018421090983, 0.23514887737972948] | 0.47845206684256814 [0.4507207041028749, 0.5066327786151527] |
| CD F1 | 0.33519553072625696 [0.26836865892620587, 0.3956268221574344] | 0.2511676180591593 [0.22489127832962294, 0.27719866833360557] | 0.40401039732640176 [0.38062212574396265, 0.42558602005047474] |
| CD AUROC | 0.8001625378320816 [0.7640320604398678, 0.8330604399835151] | 0.7558559237377629 [0.741513493817413, 0.7687544867202799] | 0.7912821289801483 [0.7798132520506732, 0.804044310444489] |
| CD AUPRC（AP） | 0.3061831713721803 [0.24688610747195794, 0.3710261536831622] | 0.2744979085746442 [0.2544200892105051, 0.29602656514040704] | 0.3303269142289902 [0.30726493226287765, 0.35526329620905883] |
| CD support（条数） | 176（计数，无 CI） | 1145（计数，无 CI） | 1137（计数，无 CI） |
| STTC precision | 0.3789954337899543 [0.3137964444787228, 0.44035039941902687] | 0.3882850241545894 [0.36473358908780906, 0.4125009328358209] | 0.5089751013317892 [0.48482723170783665, 0.5311635616678592] |
| STTC recall | 0.3672566371681416 [0.3062875375375375, 0.4324425171440097] | 0.5189669087974172 [0.49174760706474446, 0.5474893588720404] | 0.3950561797752809 [0.3745533685064935, 0.4159858310626703] |
| STTC F1 | 0.37303370786516854 [0.3152347114556417, 0.429758144629257] | 0.4442141623488774 [0.42174459476118453, 0.4673486968994353] | 0.44483805668016196 [0.42484393954911004, 0.46363385366561716] |
| STTC AUROC | 0.8589390664054584 [0.8375802358891463, 0.8792770785150923] | 0.798588884459581 [0.7866582535416908, 0.8116506294225228] | 0.7445376317456557 [0.7331905734424601, 0.7562950545888457] |
| STTC AUPRC（AP） | 0.38708612253164604 [0.33051262481344484, 0.45372616365230495] | 0.3636822289304566 [0.3389312979022635, 0.3909936064728673] | 0.4935216711903259 [0.472692115168888, 0.5159025539961009] |
| STTC support（条数） | 226（计数，无 CI） | 1239（计数，无 CI） | 2225（计数，无 CI） |
| HYP precision | 0.3106796116504854 [0.24669603524229075, 0.37309017585951654] | 0.21534653465346534 [0.18813408835787002, 0.24542661204132524] | 0.31374321880650996 [0.28854168786998874, 0.34162949870049775] |
| HYP recall | 0.2490272373540856 [0.19730233217197057, 0.3004339856596043] | 0.2188679245283019 [0.192114518112874, 0.24969411318292084] | 0.2339851652056642 [0.21433247666099733, 0.25346087527085176] |
| HYP F1 | 0.27645788336933047 [0.22219902574808628, 0.3272042456159401] | 0.21709295071740486 [0.1915305887475612, 0.24630807033257124] | 0.2680571649285438 [0.24662790109490898, 0.2902057449329888] |
| HYP AUROC | 0.75645204867222 [0.7293207217067224, 0.7834854186502358] | 0.7401774371069182 [0.7240161922237727, 0.7563606048064035] | 0.6928565630624155 [0.6794251009869312, 0.7056345440734475] |
| HYP AUPRC（AP） | 0.2785080239634007 [0.24060067164456, 0.33077622130474743] | 0.18298888169986122 [0.16668360804677165, 0.2049231830363423] | 0.27775000846377473 [0.26204333524127343, 0.2965687928207443] |
| HYP support（条数） | 257（计数，无 CI） | 795（计数，无 CI） | 1483（计数，无 CI） |

### V0：CNN-transformer（overlapped patch + pos）：三个数据集主分析全部指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级 CI） |
|---|---|---|---|
| Accuracy | 0.6423804226918799 [0.619287983989311, 0.6648179489510911] | 0.6327458783399659 [0.6231949971574758, 0.6426492325184764] | 0.5091916097101108 [0.4992870610417157, 0.5205043601225547] |
| Micro-F1 | 0.6423804226918799 [0.619287983989311, 0.6648179489510911] | 0.6327458783399659 [0.6231949971574758, 0.6426492325184764] | 0.5091916097101108 [0.4992870610417157, 0.5205043601225547] |
| Balanced accuracy | 0.46426166762275806 [0.4348529713957514, 0.49169275280379815] | 0.43149548924085535 [0.41963748021570824, 0.44389475785709304] | 0.4584139670643738 [0.4472188928469529, 0.46973967594260163] |
| Macro precision | 0.4720396171289028 [0.442268009639128, 0.49734869985032715] | 0.4322943935444273 [0.4194451494445122, 0.44440356462746944] | 0.45834070937222704 [0.4472375280252547, 0.46970228942255204] |
| Macro recall | 0.46426166762275806 [0.4348529713957514, 0.49169275280379815] | 0.43149548924085535 [0.41963748021570824, 0.44389475785709304] | 0.4584139670643738 [0.4472188928469529, 0.46973967594260163] |
| Macro-F1（主指标） | 0.4677357606154656 [0.43825717405097075, 0.4932743335466396] | 0.42520151079422736 [0.41321890348686696, 0.43691657869504136] | 0.4519069760867709 [0.4404124105665785, 0.4630918029391688] |
| Macro AUROC | 0.8067623555422233 [0.7912158550292622, 0.822044947035918] | 0.7808730361013189 [0.77319550549575, 0.7882069563945711] | 0.7474547089973468 [0.7405515876073322, 0.7544830071778442] |
| Macro AUPRC（AP） | 0.470991147312428 [0.44930042059402114, 0.4990958981276979] | 0.42580234867675454 [0.4172978390475595, 0.4360814092568724] | 0.4526991708999487 [0.44336482029230545, 0.46284224668058543] |
| Top-label ECE（15 bins） | 0.05586630175588393 [0.04602283120999075, 0.07856435270532079] | 0.09268647581084741 [0.08422662830635728, 0.10140343084329904] | 0.11274186257495089 [0.10322824714548627, 0.12313586879787639] |
| Normal precision | 0.7882653061224489 [0.76538889266189, 0.810537516044087] | 0.8226184044660544 [0.8123629502163191, 0.8328595487829266] | 0.6171442330845173 [0.6036093383120199, 0.632508238372961] |
| Normal recall | 0.8138718173836699 [0.7906966296830272, 0.8342168930390492] | 0.8133903133903134 [0.8035343111841602, 0.8232377148370081] | 0.7039274924471299 [0.6896407538289173, 0.7187306783497782] |
| Normal F1 | 0.8008639308855292 [0.7820446269363922, 0.8182211051744028] | 0.8179783328856657 [0.810202654870359, 0.8253392893264968] | 0.657685399024891 [0.6460469176341157, 0.6704689493245304] |
| Normal AUROC | 0.8075355615033819 [0.787690785703664, 0.8271680122588115] | 0.8470831440122097 [0.8381344157154399, 0.8549584154139857] | 0.7615641604941316 [0.7515754265374506, 0.7721185360428078] |
| Normal AUPRC（AP） | 0.8793179586730199 [0.8597525220184896, 0.8979103658523189] | 0.8983968161777472 [0.8905805096818865, 0.9059958649665286] | 0.7228779791459603 [0.7082379515610621, 0.7382141867540326] |
| Normal support（条数） | 1139（计数，无 CI） | 5616（计数，无 CI） | 3641（计数，无 CI） |
| CD precision | 0.3333333333333333 [0.26395549811591046, 0.401163661049993] | 0.3446244477172312 [0.30823214197396803, 0.37826380728554637] | 0.39587775408670933 [0.3708173011639496, 0.4207359110056993] |
| CD recall | 0.3409090909090909 [0.2666576086956522, 0.4054091591591592] | 0.20436681222707423 [0.1809133027502545, 0.22642018460703137] | 0.48988566402814426 [0.4589846750951423, 0.5171277698095319] |
| CD F1 | 0.33707865168539325 [0.26966116022683245, 0.3953552261691796] | 0.2565789473684211 [0.2296786285642586, 0.2805019330454783] | 0.4378930817610063 [0.41434091362196823, 0.4606623215862354] |
| CD AUROC | 0.8068006669655868 [0.7715239784390645, 0.8409726268099157] | 0.7661281502411736 [0.751783921956862, 0.7796932308945393] | 0.8044362050706496 [0.7924146316722264, 0.8168859440923987] |
| CD AUPRC（AP） | 0.28401229853154963 [0.23343920718502223, 0.3458221475505833] | 0.30403625772472326 [0.2812885340827087, 0.32933062815554] | 0.3427598554169199 [0.32019802692366545, 0.3685130202152367] |
| CD support（条数） | 176（计数，无 CI） | 1145（计数，无 CI） | 1137（计数，无 CI） |
| STTC precision | 0.4375 [0.3711253330244411, 0.4973338064221811] | 0.3433846153846154 [0.3192451917422038, 0.36606402048655573] | 0.5153374233128835 [0.49130066833868097, 0.5403361638342433] |
| STTC recall | 0.4026548672566372 [0.33653111353711795, 0.46725750040433445] | 0.45036319612590797 [0.42225685575090127, 0.47855098306039134] | 0.33977528089887643 [0.3204102182129162, 0.360740213610957] |
| STTC F1 | 0.41935483870967744 [0.35678391959798994, 0.47060767038092766] | 0.38966480446927376 [0.36596525243309, 0.4119691443944598] | 0.409534127843987 [0.3897755680301763, 0.43068868186854375] |
| STTC AUROC | 0.8460222027066585 [0.822108628444995, 0.8690894801982467] | 0.7741292778248481 [0.7607550523790572, 0.7871205996534751] | 0.7297858869513252 [0.7180847224734757, 0.7418936320163698] |
| STTC AUPRC（AP） | 0.4024832635510751 [0.3427502228689708, 0.46671583871180095] | 0.323668297609209 [0.2997732615389412, 0.3487737548931542] | 0.46851891435894594 [0.4479759280848276, 0.49045172759102706] |
| STTC support（条数） | 226（计数，无 CI） | 1239（计数，无 CI） | 2225（计数，无 CI） |
| HYP precision | 0.32905982905982906 [0.26819638053313766, 0.390659375] | 0.21855010660980811 [0.19229414951245938, 0.2453539078674948] | 0.3050034270047978 [0.2815068493150685, 0.3280644799421531] |
| HYP recall | 0.29961089494163423 [0.24388852823889456, 0.35715525793650793] | 0.2578616352201258 [0.22778178788216427, 0.290455116232683] | 0.3000674308833446 [0.277361478462144, 0.3229555912217151] |
| HYP F1 | 0.3136456211812627 [0.2589200036075036, 0.368240836831926] | 0.23658395845354876 [0.21010060589807839, 0.2643630145867605] | 0.3025152957171992 [0.2813005031783876, 0.32392070352842095] |
| HYP AUROC | 0.7666909909932658 [0.7388282865298093, 0.7941480166181009] | 0.736151572327044 [0.7200893338493863, 0.7513096774590904] | 0.6940325834732808 [0.6798321299070498, 0.7072677213531388] |
| HYP AUPRC（AP） | 0.31815106849406755 [0.2706812824711385, 0.3763888600501215] | 0.17710802319533875 [0.16161071033134805, 0.19594503359438414] | 0.27663993467796866 [0.2605848669868308, 0.2939239538583624] |
| HYP support（条数） | 257（计数，无 CI） | 795（计数，无 CI） | 1483（计数，无 CI） |

### V1：CNN-transformer（non-overlapped patch + pos）：三个数据集主分析全部指标

| 指标 | PTB-XL test | Chapman-Shaoxing | Georgia（记录级 CI） |
|---|---|---|---|
| Accuracy | 0.6201334816462737 [0.5967972949926791, 0.6427360792768518] | 0.6106878908470722 [0.6001137009664582, 0.6212620807276862] | 0.4878623615366486 [0.47772802262550085, 0.49835022389818523] |
| Micro-F1 | 0.6201334816462737 [0.5967972949926791, 0.6427360792768518] | 0.6106878908470722 [0.6001137009664582, 0.6212620807276862] | 0.4878623615366486 [0.47772802262550085, 0.49835022389818523] |
| Balanced accuracy | 0.4402058106447132 [0.41333877003637803, 0.46752340957319066] | 0.41407689547415494 [0.4025183823132702, 0.4258676003929311] | 0.41869559568626924 [0.40810155952523564, 0.42918049800099956] |
| Macro precision | 0.44428551496279833 [0.414555002999197, 0.47098516129148504] | 0.41608228101260947 [0.4032727350389588, 0.4289298091337675] | 0.4293638973406335 [0.4180649637966553, 0.44110170401410825] |
| Macro recall | 0.4402058106447132 [0.41333877003637803, 0.46752340957319066] | 0.41407689547415494 [0.4025183823132702, 0.4258676003929311] | 0.41869559568626924 [0.40810155952523564, 0.42918049800099956] |
| Macro-F1（主指标） | 0.44108315875929094 [0.41341711309484397, 0.466603857514793] | 0.4099494674296048 [0.3980589602439323, 0.4217746677541624] | 0.41590866674433347 [0.40529901471681634, 0.4265781973074652] |
| Macro AUROC | 0.76181669096848 [0.7422784529167945, 0.7804515986550489] | 0.724141584015388 [0.7154415034503605, 0.7327631688385048] | 0.7045564244342006 [0.6959609906470614, 0.7122400251718646] |
| Macro AUPRC（AP） | 0.42691130412092604 [0.40721618585649805, 0.4542326525537269] | 0.3908323011684781 [0.3832069880240265, 0.40132586004741133] | 0.4146385386214735 [0.4053363467971549, 0.42529934783677076] |
| Top-label ECE（15 bins） | 0.11116956348413885 [0.09516932495646716, 0.13231117679388293] | 0.13181190616776822 [0.12290295583965291, 0.14231540678694818] | 0.18241703161197592 [0.17296289584779204, 0.19297911682590446] |
| Normal precision | 0.7649536647009267 [0.7413328995565838, 0.7891756682476692] | 0.7815970386039133 [0.7708865167025424, 0.7923788638526948] | 0.5658494250379692 [0.5515573901702363, 0.5804195770604458] |
| Normal recall | 0.797190517998244 [0.7736943751508811, 0.8182627519007898] | 0.7895299145299145 [0.7793234593659872, 0.8003215653923299] | 0.7162867344136227 [0.7019310809029151, 0.7305319204312033] |
| Normal F1 | 0.7807394668959587 [0.7609966384694867, 0.8003416700678465] | 0.7855434493754982 [0.7772615535547176, 0.7937742280453264] | 0.6322424242424243 [0.6194115146703854, 0.6442269338474085] |
| Normal AUROC | 0.7805358639277059 [0.7572450978606666, 0.8019383635388757] | 0.7810085595552724 [0.7712944214760262, 0.7901951845799359] | 0.7186967653393626 [0.7075781167553892, 0.729781821139832] |
| Normal AUPRC（AP） | 0.8490389950304803 [0.8249476434486264, 0.871256258761156] | 0.8445158024212112 [0.8333245934458866, 0.854929081759563] | 0.6612236453512677 [0.6451304907843977, 0.6793474579175077] |
| Normal support（条数） | 1139（计数，无 CI） | 5616（计数，无 CI） | 3641（计数，无 CI） |
| CD precision | 0.3298429319371728 [0.26346517491333127, 0.3947868993135011] | 0.31693198263386396 [0.28241781481721334, 0.3500777023138022] | 0.36087295401402963 [0.33306448345271084, 0.3874314050135944] |
| CD recall | 0.35795454545454547 [0.2857142857142857, 0.42444032344292965] | 0.19126637554585152 [0.16909055871461554, 0.21447806790379131] | 0.4072119613016711 [0.3764070274341535, 0.4350905613420592] |
| CD F1 | 0.34332425068119893 [0.27959703962158955, 0.4010698810196658] | 0.238562091503268 [0.21353053104999134, 0.26359162580042994] | 0.38264462809917354 [0.35702196039913775, 0.40692364146765536] |
| CD AUROC | 0.7307721948212084 [0.6853293002605848, 0.7697276280567511] | 0.6479450866227131 [0.6305764276942564, 0.6648938337938868] | 0.7232095189301149 [0.706298823474215, 0.7411807378038398] |
| CD AUPRC（AP） | 0.2530750827312253 [0.20191631823069356, 0.317504028829282] | 0.23676589031909318 [0.21634840311343953, 0.25974993346029746] | 0.2962225791502335 [0.2725574397660995, 0.3229317979015591] |
| CD support（条数） | 176（计数，无 CI） | 1145（计数，无 CI） | 1137（计数，无 CI） |
| STTC precision | 0.391705069124424 [0.3276456551998409, 0.4611872146118721] | 0.33377395902181095 [0.30930323590253855, 0.35669967052178586] | 0.4566929133858268 [0.4335067319461445, 0.4809210080289779] |
| STTC recall | 0.37610619469026546 [0.3121582435791218, 0.44398340248962653] | 0.4075867635189669 [0.37916007383966244, 0.43480334554503347] | 0.338876404494382 [0.31905153220701843, 0.35756954149577586] |
| STTC F1 | 0.3837471783295711 [0.32214274021934847, 0.4435578082604763] | 0.36700581395348836 [0.3431234765852785, 0.38968755520988385] | 0.3890608875128999 [0.3701723832364259, 0.4083718856022001] |
| STTC AUROC | 0.7943941543380846 [0.7627261175747788, 0.8241484991341024] | 0.7426020766760195 [0.7278730340470282, 0.7575371807361162] | 0.69258681798686 [0.6802622913472388, 0.7055115118601976] |
| STTC AUPRC（AP） | 0.34706231802593346 [0.29102293510582156, 0.41294669446323184] | 0.29060007127941273 [0.2703336991184559, 0.3131049099584345] | 0.4137535295377865 [0.39418936586919445, 0.4345054127956603] |
| STTC support（条数） | 226（计数，无 CI） | 1239（计数，无 CI） | 2225（计数，无 CI） |
| HYP precision | 0.29064039408866993 [0.2263111610685004, 0.34978715050319276] | 0.23202614379084968 [0.20412257957344157, 0.26139411971624554] | 0.3340402969247084 [0.3027129827068425, 0.36205491024287223] |
| HYP recall | 0.22957198443579765 [0.17643144710355627, 0.27953170724349113] | 0.2679245283018868 [0.2369850769086614, 0.29907265601447086] | 0.21240728253540123 [0.19183600488309757, 0.23200026899798254] |
| HYP F1 | 0.2565217391304348 [0.19910405555881147, 0.3052263447093815] | 0.2486865148861646 [0.22037262682632716, 0.2766439909297052] | 0.25968672712283597 [0.23673944023050064, 0.28180921428898015] |
| HYP AUROC | 0.7415645507869214 [0.7131067566021273, 0.7679757899995817] | 0.7250106132075471 [0.7074485467483056, 0.7417867865472607] | 0.683732595480465 [0.6688752039482019, 0.6970788256821658] |
| HYP AUPRC（AP） | 0.25846882069606497 [0.22230299561744712, 0.3004707947013263] | 0.1914474406541952 [0.1731754985984653, 0.21282428000654735] | 0.2873544004466063 [0.26925083318609194, 0.3063508652295938] |
| HYP support（条数） | 257（计数，无 CI） | 795（计数，无 CI） | 1483（计数，无 CI） |

### Georgia 完整 CSV 敏感性分析：三个模型的全部指标

正式分析标识为 `frozen_csv_sensitivity_including_zero_indicators`，共8544条记录；包含主分析排除的全零指标记录。本表来自各模型原预测缓存的既定正式统计，**全部 CI 为记录级**；所有非 support 指标有效 bootstrap 均为1000，support 仅计数。

| 指标 | CNN-noPE / without_pe | V0 / with_pe | V1 / patch25_v1_with_pe |
|---|---|---|---|
| Accuracy | 0.506437265917603 [0.49602059925093633, 0.5173220973782772] | 0.5076076779026217 [0.4973080524344569, 0.5180360486891386] | 0.4866573033707865 [0.476123595505618, 0.4973080524344569] |
| Micro-F1 | 0.506437265917603 [0.49602059925093633, 0.5173220973782772] | 0.5076076779026217 [0.4973080524344569, 0.5180360486891386] | 0.4866573033707865 [0.476123595505618, 0.4973080524344569] |
| Balanced accuracy | 0.44991082083944456 [0.43931950499676176, 0.46055858650852033] | 0.4566732983700156 [0.4455226313848627, 0.4674423395515306] | 0.4175480228959737 [0.4074335002406237, 0.4284716063719044] |
| Macro precision | 0.4471048808107753 [0.4360285728102233, 0.45824558862169534] | 0.45713842521340203 [0.44614148131613035, 0.4686364571081987] | 0.4286904799896209 [0.41730754848604706, 0.4414783865701821] |
| Macro recall | 0.44991082083944456 [0.43931950499676176, 0.46055858650852033] | 0.4566732983700156 [0.4455226313848627, 0.4674423395515306] | 0.4175480228959737 [0.4074335002406237, 0.4284716063719044] |
| Macro-F1（主指标） | 0.44216708693622353 [0.43133477035040657, 0.4529479440429573] | 0.4505083252572893 [0.4395470330814541, 0.4612990824813549] | 0.41499211507065065 [0.40454938082830555, 0.4262961096900168] |
| Macro AUROC | 0.7468323238913637 [0.7396617754735114, 0.7545732997264013] | 0.7457485305072697 [0.7386267886149961, 0.753117790975321] | 0.7034595609973127 [0.6954045863116788, 0.7118946646462249] |
| Macro AUPRC（AP） | 0.4529363230451929 [0.44409192994201746, 0.46442914627638615] | 0.4509465652509752 [0.4418749881666158, 0.4624398776844246] | 0.41368621501662806 [0.40501897233261624, 0.42470459240332337] |
| Top-label ECE（15 bins） | 0.10389160333473361 [0.09460578651964482, 0.11363531259779752] | 0.11405349043564181 [0.10490740131663528, 0.12470748017102563] | 0.18343414709823075 [0.17355900625959875, 0.19394163270027476] |
| Normal precision | 0.6181465308102863 [0.6035021796405338, 0.6329576196253968] | 0.6151268549545237 [0.601142045697613, 0.6304301443782289] | 0.563765618267988 [0.5494945578514019, 0.578351996311789] |
| Normal recall | 0.6967459666393219 [0.6826781679648072, 0.7120597703905759] | 0.7027618266338529 [0.6890280359888913, 0.7171800386488344] | 0.7156138911676238 [0.700351835096565, 0.7306847845154623] |
| Normal F1 | 0.6550970561768865 [0.6433642219461766, 0.667860687688927] | 0.6560306317804723 [0.6441721377902164, 0.6685236768802229] | 0.6306783949873479 [0.6184399359046533, 0.6426776848958263] |
| Normal AUROC | 0.7623783702544332 [0.7521219896802606, 0.7730831176498818] | 0.7599470203240767 [0.749646518826627, 0.7697396003493121] | 0.7175868083270371 [0.7061010982011556, 0.7294065213378955] |
| Normal AUPRC（AP） | 0.7138731689332715 [0.6988043725339746, 0.730727328153072] | 0.7203417165877519 [0.7059167392526542, 0.7363152674617914] | 0.6593539436414451 [0.6427347470127828, 0.6762323790242262] |
| Normal support（条数） | 3657（计数，无 CI） | 3657（计数，无 CI） | 3657（计数，无 CI） |
| CD precision | 0.3483502538071066 [0.32446667342212376, 0.37156212759648993] | 0.39408866995073893 [0.369668223334088, 0.41832513100305174] | 0.36096049573973665 [0.3351749942132512, 0.38661750416610025] |
| CD recall | 0.475736568457539 [0.4475789233795519, 0.5038939099175618] | 0.4852686308492201 [0.45555456702253855, 0.5132516592937101] | 0.4038128249566724 [0.37609086227933686, 0.43061784304845696] |
| CD F1 | 0.4021978021978022 [0.3783308168000193, 0.42521096282304616] | 0.4349514563106796 [0.4106570162634085, 0.45748484198387374] | 0.38118609406952964 [0.3560823947804113, 0.40496978419434565] |
| CD AUROC | 0.7890592350429054 [0.7766203887930286, 0.8008360146158766] | 0.8007943776192944 [0.7876782042265702, 0.8131746977166112] | 0.7212840317727596 [0.7033658778177795, 0.7386017711795685] |
| CD AUPRC（AP） | 0.3281851048781493 [0.30354640613971506, 0.3543812545465936] | 0.3401461101136228 [0.316346709115048, 0.3665637242770201] | 0.2954445717352602 [0.27303757281125396, 0.32012714163968464] |
| CD support（条数） | 1154（计数，无 CI） | 1154（计数，无 CI） | 1154（计数，无 CI） |
| STTC precision | 0.5080738177623991 [0.48490966805948593, 0.5323078807862263] | 0.5145762711864407 [0.48939683838187553, 0.5401833138786301] | 0.4563515954244431 [0.4322358223277047, 0.48063590420069374] |
| STTC recall | 0.3941834451901566 [0.37494124111124233, 0.4143974187577667] | 0.3395973154362416 [0.3217632682004633, 0.35927254573289136] | 0.33914988814317676 [0.3195435614515664, 0.3596763543301508] |
| STTC F1 | 0.4439405391786344 [0.42463457820184103, 0.462478686512541] | 0.4091644204851752 [0.38960201743226286, 0.4291398171451518] | 0.3891170431211499 [0.3682725806451613, 0.40878970196500986] |
| STTC AUROC | 0.7443378178895034 [0.7322108907038987, 0.7563459413979776] | 0.7295303431800669 [0.7167394069927239, 0.7413292855463592] | 0.6924658605316151 [0.679642553173082, 0.7052821683791827] |
| STTC AUPRC（AP） | 0.4918432644384587 [0.46856315212969746, 0.5155803825787287] | 0.4669252620329416 [0.44400859803216325, 0.4899619074617911] | 0.413158861245585 [0.3941873984070247, 0.4345698179787184] |
| STTC support（条数） | 2235（计数，无 CI） | 2235（计数，无 CI） | 2235（计数，无 CI） |
| HYP precision | 0.31384892086330934 [0.2874520729106864, 0.3402942533225136] | 0.3047619047619048 [0.28100981106453976, 0.32617914727393615] | 0.3336842105263158 [0.3048441813825077, 0.36109997479057854] |
| HYP recall | 0.232977303070761 [0.21254615332975296, 0.2529510747581728] | 0.29906542056074764 [0.27538995912856773, 0.32175867740619546] | 0.2116154873164219 [0.1924893903114558, 0.23195483400027497] |
| HYP F1 | 0.2674329501915709 [0.24515285778385734, 0.2891034064893459] | 0.3018867924528302 [0.2802590986221994, 0.32144701847704366] | 0.2589869281045752 [0.23677781694687372, 0.2799686242960579] |
| HYP AUROC | 0.6915538723786129 [0.678828041071435, 0.7051074034973946] | 0.6927223809056412 [0.6794843179565251, 0.7065218419318957] | 0.6825015433578389 [0.6680946263439147, 0.6966452658454446] |
| HYP AUPRC（AP） | 0.27784375393089206 [0.261327247180217, 0.2967291112729126] | 0.2763731722695846 [0.260943533025308, 0.29341398466588875] | 0.28678748344422195 [0.26851503824261386, 0.3052009851979445] |
| HYP support（条数） | 1498（计数，无 CI） | 1498（计数，无 CI） | 1498（计数，无 CI） |

### CNN-noPE − V0：配对 Macro-F1 差值

差值方向固定为 `without_pe_minus_with_pe`（CNN-noPE减V0），使用两模型同一批重抽样；不是 V1 与其他模型比较。每行 `n_valid_bootstrap=1000`。

| 数据集 / 分析 | 配对 Macro-F1 差值 [95% CI] | 区间单位 |
|---|---|---|
| PTB-XL test / primary | -0.02499745652012636 [-0.0556647315183418, 0.004615433268747673] | 真实患者 |
| Chapman-Shaoxing / primary | 0.007395452327482344 [-0.00491584032991917, 0.019555223170389626] | 官方一记录一患者 |
| Georgia / primary | -0.008361625889049873 [-0.01993099265401833, 0.0031635584513315996] | 记录级 |
| Georgia / 完整 CSV 敏感性 | -0.008341238321065758 [-0.019690828683782958, 0.004527123260816619] | 记录级 |

三个主分析及 Georgia 完整 CSV 敏感性分析的配对95% CI均包含0。因此，这次单 seed、固定 checkpoint 实验未提供 CNN-noPE 与 V0 的 Macro-F1 存在明确差异的区间证据，不宣称去掉位置编码显著改善或显著损害泛化。也不以未做配对统计的 V1 点估计推断与其他模型的统计显著优劣。

### 历史执行记录的阅读顺序

以下内容保留模型来源、科学协议、运行命令、失败及恢复历史。下方早先记录中的“排队”“运行中”“尚未生成”等描述只反映当时时点，当前完成状态、最新源码修订与完整正式结果以上述完成段落及07:48修订记录为准。

## 2026-12-04 07:48 UTC：直接使用归一化数据（源码修订历史）

用户明确禁止重复扫描已经归一化的波形。本次已移除CNN无PE/V0及V1外部评估中对整个NPZ、signals.npy、offsets.npy的重新哈希，以及独立全波形有限值遍历。已有manifest哈希只作历史来源；实际样本读取、模型前向中的必要错误处理保留。未运行测试、编译、模型试跑或GPU检查，未修改V0原目录及V1–V5已完成代码/结果。V6仍仅为计划，用户当前不继续设计新模型，未实现或执行V6。

当前冻结源码覆盖下方旧SHA：`train_cnn_transformer_nope.py`为`782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441`；`evaluate_patch25_transformer.py`为`5e001e9e8e13bac290885651fd5d35e01a63fd2b0ec6b70ece776cc765793b7f`，后者已固定引用前者新SHA。模型、两个launcher、共享统计程序均未修改。两个任务在修订前都尚未进行GPU训练/评估，没有已生成的实验配置需要覆盖。

前置ResNet/BiLSTM旧步骤3642365.0因用户要求停止全文件哈希而主动中断，07:45:10 UTC结束FAILED 1:0；原日志保留。其现已用原checkpoint在**3642365.1**恢复，ResNet没有重训或重复PTB-XL推理，07:47:48 UTC已完成两外部实际预测，随后开始BiLSTM训练。父idev **3642365 / v330-007**持续保留。

旧等待窗口在中断前已停止；07:46:48 UTC重新建立同名持久等待窗口，日志仍追加既有文件，实际命令：

```bash
bash train_cnn_transformer_nope.slurm --on-allocation 3642365 --after-step 3642365.1
bash evaluate_patch25_transformer.slurm --on-allocation 3642365 --after-step 3642365.1 --after-window cnn_nope
```

login2的`eeg_a100_48h:cnn_nope`和`:v1_external`分别承载上述等待；不重复执行这些命令。最新依赖是**3642365.1**而非下方历史3642365.0。CNN无PE/V0先执行，V1外部随后执行；实际新GPU步骤号启动后读取日志，不预设。两条正式日志仍分别为`logs/cnn_transformer_nope_job_3642365.log`、`logs/v1_external_job_3642365.log`，父ID文件不变，失败与重挂接记录保留。评估数据划分、模型、训练参数、标签规则、全部指标与CI定义及最终输出路径均沿用下方协议。

本目录 `/work/11260/jiafeng24/ML.course/transformer.EEG/models` 保存用户设计的模型和独立消融实验。原参考baseline保留在 `/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer`，其源码、训练器、提交脚本、README和结果均不改动。既有Patch25 V1–V5不导入baseline；新增CNN Transformer无PE实验独立训练，只在对照评估阶段读取原PE模型及已完成权重/预测，所有新增结果仍写本目录。不要将新模型加入原baseline训练器。

## 状态与迁移记录

旧自定义排队作业3642247于2026-12-03 22:52:06（America/Chicago）取消，Slurm显示CANCELLED，运行时间0，未开始训练、未生成checkpoint。取消原因是用户要求将自定义模型和训练代码移出baseline目录。独立目录真实GPU作业 **3642294** 于2026-12-03 22:54:04（America/Chicago）提交，现已真实训练完成：Slurm为COMPLETED、ExitCode=0:0，metrics.json的complete=true。运行时间2026-12-03 23:21:00—23:36:21（America/Chicago），即2026-12-04 05:21:00—05:36:21 UTC，总计15分21秒。不使用旧配置或旧fingerprint恢复。真实日志为`logs/job_3642294.log`，作业号保存在`logs/patch25_training_job_id.txt`。

baseline训练器与提交脚本已从既有完成实验包恢复原始字节，远端已核对恢复后SHA256与原版一致：训练器`ff822b0c4ad812e62d615c42bd32c00c506697b73c7fec50ced6c2bfe46980bb`，提交脚本`f897778681ae1b0679c3e4fcf78fa45b8ea68248584b132e62257e7fc1cdbccf`。原模型源码SHA256始终为`c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9`。旧训练作业3639381的结果、权重、日志和原实验包保持不变。

## 文件职责

| 文件 | 用途 |
|---|---|
| `patch25_transformer.py` | 独立模型定义：卷积embedding、SE、CLS、位置编码、Transformer、分类头 |
| `train_patch25_transformer.py` | 唯一训练主程序：同一NPZ读取、训练、验证选模型、早停、保存及最终held-out评估 |
| `train_patch25_transformer.slurm` | 真实GPU提交脚本：资源、Mosaic环境、数据路径、全部参数与日志 |
| `logs/patch25_training_job_id.txt` | 当前自定义训练作业号；以实际调度状态为准，不重复提交 |
| `logs/previous_training_job_id.txt` | 旧路径下已取消且未运行的3642247 |
| `logs/job_<jobid>.log` | 每个真实训练作业合并stdout/stderr的日志，含命令、环境、哈希、进度、错误及退出状态 |
| `results/patch25_seed42/` | 本次训练唯一结果目录，最佳/最后权重、参数记录、history.csv、最终指标、预测缓存和两张PNG |

## 模型设计

- 输入`[B,12,2500]`：12导联、500 Hz、5秒。类别顺序Normal/CD/STTC/HYP，对应0/1/2/3。
- 第一层Conv1d：12→64，kernel25、stride25、padding0、无bias；BN+GELU；输出`[B,64,100]`。
- 第二层Conv1d：64→128，kernel1、stride1、padding0、无bias；BN+GELU；输出`[B,128,100]`。
- SE：跨100个位置平均池化，128→16→128，GELU和sigmoid，为每个样本的128个学习特征通道生成权重。
- 100个patch，每个25采样点（50ms）；无补零或截断；相邻原始窗口不重叠。第二层1×1卷积不扩大时间窗口。
- Learned CLS：`[1,1,128]`，截断正态std0.02，训练中更新；加后101tokens。位置编码为正弦表加可学习全局scale，初值1，位置表长度101。
- Encoder：D128、4heads、2layers、FFN2048、GELU、pre-LN、dropout0.30。FFN保留参考16D比例；层参数独立，沿用克隆初值行为。
- Head：CLS和其余100个token的均值拼接，LayerNorm256→Linear128→GELU→Dropout0.30→Linear4，输出logits。

SE提供全局通道调制，训练期BN共享统计量，attention融合各patch，因此“不重叠”限定原始时间窗口，不表示后续token完全独立。SE权重不直接等于原始导联重要性或因果解释。本次按用户明确指定保留非线性两层卷积和SE，不等同于课程原文的纯线性patch投影。

## 数据与训练协议

输入目录`/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz`，使用原train.npz、validation.npz、test.npz及training_npz_manifest.json。官方fold1–8/9/10，患者互斥；记录数14204/1787/1798。沿用已有归一化，不重算、不二次归一化，不更改标签或划分。

seed42、batch64、AdamW lr3e-4、weight_decay0.01、无scheduler、无数据增强或类别重采样、无类别权重的交叉熵；最多100epoch，patience12、min_delta0.0001。最高validation Macro-F1选best.pt，冻结checkpoint后读取测试信号与标签做最终held-out评估。保留评估缓存避免恢复报告时重复推理。患者bootstrap1000用于最终结果的抽样区间，不运行独立诊断/测试作业。

Mosaic环境`/work/11260/jiafeng24/miniconda3/envs/mosaic`，已有PyTorch2.8.0+cu126，GPU训练使用CUDA BF16，workers0、CPU线程8。Slurm账户MCB25081、gpu-a100-small、1节点1任务8CPU、2小时时限；不另建环境、不CPU fallback。

训练代码和模型代码的SHA256均进入config及run fingerprint。提交后冻结两份源码；不能静默改写checkpoint身份。仅在旧作业已终止、结果未完成、代码与参数完全相同时使用`--resume`。

## 运行

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
sbatch train_patch25_transformer.slurm
```

提交脚本调用：

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python -u \
  /work/11260/jiafeng24/ML.course/transformer.EEG/models/train_patch25_transformer.py \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_seed42 \
  --device cuda --precision bf16 --batch-size 64 --epochs 100 --lr 0.0003 \
  --weight-decay 0.01 --patience 12 --min-delta 0.0001 --seed 42 \
  --workers 0 --threads 8 --bootstrap 1000
```

中断恢复命令是`sbatch train_patch25_transformer.slurm --resume`；先确认旧作业不再运行。完成要求Slurm COMPLETED/0:0且metrics.json中complete=true。V1实际完成结果见下节；原baseline的test Macro-F1=0.4677357606、Accuracy=0.6423804227、Balanced Accuracy=0.4642616676、Macro-AUROC=0.8067623555，作为同协议对照。新模型同时改了embedding、宽度和深度，不能解释为只改embedding的单因素消融。


## V1实际完成结果

结果直接读取真实作业3642294的Slurm记录、合并训练日志及`results/patch25_seed42/metrics.json`，未另跑模型、测试或独立指标复核。训练在第42个epoch触发patience12早停；最高validation Macro-F1选中的checkpoint是第30个epoch。模型参数量为1,252,117。以下train指标也是最佳checkpoint关闭dropout后的评估值，区别于history.csv中的在线训练指标。

| 数据划分 | Accuracy | Balanced Accuracy | Macro-F1 | Macro-AUROC |
|---|---:|---:|---:|---:|
| Train | 0.765207 | 0.660758 | 0.653024 | 0.922750 |
| Validation | 0.631226 | 0.452897 | 0.458220 | 0.753343 |
| Test | 0.620133 | 0.440206 | 0.441083 | 0.761817 |

Test包含1798条记录、1604位患者。正式评估内1000次患者簇bootstrap的95%区间：Macro-F1 `[0.413417, 0.466604]`；Accuracy `[0.596797, 0.642736]`；Balanced Accuracy `[0.413339, 0.467523]`。各类test F1为Normal 0.780739、CD 0.343324、STTC 0.383747、HYP 0.256522。只执行并完成一次held-out推理（attempts=1、completed_passes=1），随后复用同一预测缓存生成报告。

本次V1的test Macro-F1 0.441083低于参考baseline的0.467736；该比较限于当前固定划分和单个seed，不据此声称统计显著差异或外部泛化结论。研究主线的位置编码消融仍按预先确定的V1对V3进行，不据test结果更换对照。

- 作业开始/结束：2026-12-04 05:21:00—05:36:21 UTC（America/Chicago为2026-12-03 23:21:00—23:36:21）；总wall time 15分21秒，包含数据读取、训练及最终评估/报告。
- 真实日志：`logs/job_3642294.log`；最终记录`END_UTC=2026-12-04T05:36:21Z EXIT_CODE=0 JOB_ID=3642294`。
- 最佳模型：`results/patch25_seed42/best.pt`；SHA256 `f801fa7a02a18e205527a94ab73e046f514f53e76c8fc4f9df93de2559c1f3fe`。
- Run fingerprint：`dbdb92c3f1d4d99d1617be1e132d4817636199b21f96d70e2567e04d6d3a3060`。
- 正式指标：`results/patch25_seed42/metrics.json`，`complete=true`，完成记录时间2026-12-04 05:36:07.270069 UTC。
- 曲线与混淆矩阵：`results/patch25_seed42/training_curves.png`和`confusion_matrix.png`；其余必要文件包括last.pt、config.json、selection.json、history.csv、classification_report.txt、test_predictions.csv、heldout_evaluation.npz、test_evaluation_started.json及confusion_matrix.csv。
- 单一交付包：本地`outputs/ptbxl_patch25_transformer.zip`，包含V1三份源码、打包时README、作业日志/编号及上述完整结果；不复制输入NPZ、不混入baseline/V2/V3权重或训练源码。

## 来源与代码版本

SE和正弦位置编码来自Nicholas Kanos的[PTBXL-Dataset-Thesiswork](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork)，commit `ee7a3998d145ef1dea868a408517bb30ec6638d5`的`src/models/torch_models/transformer.py`；自定义模型将这些组件放在本目录独立维护，不依赖baseline文件。参考README声明MIT许可，固定版本仓库未核实到单独LICENSE全文；保留作者和来源记录。本目录不是未经修改的参考模型提交，也不声称直接复现原论文八标签性能。

- `patch25_transformer.py` SHA256：`f44b9bfb01430bae49d285616c54040cc57b0b72e77942a5d84e94d48eee1540`
- `train_patch25_transformer.py` SHA256：`1831819fbd8fdc724c0177607241d5b2d1ff7721125987e36746ab0965bc5f78`
- `train_patch25_transformer.slurm` SHA256：`d9a43d1437d8e673468e4217026b950396482e93d7e0a6fdc776fd0b75cd646f`

本次仅做代码分离、文件校验及真实训练提交，不运行合成batch、GPU/JAX sanity、smoke/self-test或独立指标复核。执行记录继续写入本地既有outputs/benchmark_execution.log。


## V2：内部 CLS attention 决定 patch 汇总权重

V2是独立实验，代码、提交脚本、日志及结果与上文V1分开。V1源码、训练脚本和原作业不变；baseline不变。V2真实GPU作业 **3642321** 于2026-12-04 05:11:24 UTC（2026-12-03 23:11:24 America/Chicago）提交，现已成功完成：Slurm COMPLETED、ExitCode=0:0，metrics.json complete=true。实际运行时间2026-12-03 23:37:07—23:49:12 America/Chicago（2026-12-04 05:37:07—05:49:12 UTC），用时12分05秒。作业号保存在`logs/patch25_v2_training_job_id.txt`，真实训练合并日志为`logs/job_3642321.log`；完整结果及实际patch权重位于`results/patch25_v2_seed42/`。

### 结构和权重含义

V2保留V1的25点不重叠patch、Conv64/128+BN/GELU+SE、100patch+CLS、正弦位置编码、2层/4头/D128/FFN2048、dropout0.3及分类头。只将分类前的等权patch均值分支替换为内部attention加权汇总，不新增可学习参数，不额外引入打分网络。CLS分支仍保留。

对于最后一个encoder层的pre-dropout softmax矩阵`A[B,4,101,101]`：

1. 取CLS query那一行，得到`A[:,:,0,:]`，保存为`cls_attention[B,4,101]`。第0个key是CLS，其余100个key依次对应patch。
2. 先平均4个head，去掉CLS key，再将剩下100个值除以它们的总和，得到`w[B,100]`。极端数值情况下总patch概率为0或subnormal时使用均匀权重；正常情况下每行非负、和为1。
3. 使用这些权重池化**最后一层残差及FFN之后**的100个patch输出：`pooled = sum(w_i * z_i)`。
4. 将`pooled[B,128]`与最终CLS输出`[B,128]`拼接，输入原分类头。权重不detach，分类损失同时优化权重及特征。

例如`w_i=0.03`表示该patch在这个加权汇总分支中的系数为3%，均匀分配时每个patch为1%。**这不表示该patch贡献了最终分类结果的3%，也不是3%的异常概率。** 特征向量本身的大小、方向、分类头和保留的CLS分支都影响预测。该权重是每条ECG的共享池化权重，不是每个诊断类别独立的解释；patch经过encoder已混合全局上下文，不能仅凭大权重断言其原始50ms片段异常。SE仍然给128个学习特征通道门控，与这里100个时间patch的权重不同。

为暴露真实内部softmax，V2显式实现attention，不调用不返回权重的融合路径。QK、softmax、value积累和最终池化用FP32，投影等沿用CUDA BF16。原有attention/value分支仍应用attention dropout；池化使用pre-dropout系数，最终eval关闭dropout。保持V1的参数形状、创建顺序和克隆层初值行为，但数值kernel及dropout随机抽样与V1不同，不能称逐位一致的单因素实验。实现按[PyTorch v2.8.0的pre-LN encoder残差和FFN顺序](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/transformer.py)组织。

### 独立文件、训练协议和输出

| 文件 | 用途 |
|---|---|
| `patch25_transformer_v2.py` | V2独立模型；不导入V1/baseline |
| `train_patch25_transformer_v2.py` | V2唯一训练主程序；正式训练、验证选模型及同一次held-out推理保存预测和patch权重 |
| `train_patch25_transformer_v2.slurm` | V2真实GPU提交脚本，使用既有Mosaic |
| `logs/patch25_v2_training_job_id.txt` | V2当前作业号 |
| `logs/job_<V2作业号>.log` | 合并stdout/stderr；包含命令、环境、源文件SHA、作业号、时间、epoch和错误/退出状态 |
| `results/patch25_v2_seed42/` | V2唯一结果目录，与V1完全分离 |

数据、患者划分及训练超参与上文V1一致：train14204/validation1787/test1798，fold1–8/9/10；seed42、batch64、AdamW lr3e-4、weight_decay0.01、unweighted CE、最多100epoch、patience12、min_delta0.0001、workers0、threads8、CUDA BF16。按最高validation Macro-F1选模型，冻结后做最终test；不新增类别加权、focal loss或重采样。资源仍是MCB25081、gpu-a100-small、1节点/1任务/8CPU、2小时。正式训练本身验证GPU路径，不运行独立检查或测试作业。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
sbatch train_patch25_transformer_v2.slurm
```

提交脚本明确完整命令：

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python -u \
  /work/11260/jiafeng24/ML.course/transformer.EEG/models/train_patch25_transformer_v2.py \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v2_seed42 \
  --device cuda --precision bf16 --batch-size 64 --epochs 100 --lr 0.0003 \
  --weight-decay 0.01 --patience 12 --min-delta 0.0001 --seed 42 \
  --workers 0 --threads 8 --bootstrap 1000
```

最终文件沿用best.pt/last.pt、history.csv、config.json、selection.json、metrics.json、预测和混淆矩阵、training_curves.png、confusion_matrix.png。用户要求的patch权重通过以下文件交付，不保存每个epoch的attention：

- `test_patch_weights.csv`：1798条测试ECG，每条记录的100个权重（`patch_000`到`patch_099`）、真实/预测类别和最高权重patch的位置/权重。所有100个patch参与池化，不进行top-k截断。
- `patch_attention.png`：固定取每个真实类别在测试集顺序中的第一条记录，显示全部100个权重与最高5个位置。选择不依赖预测正确性或权重集中程度。
- 既有`heldout_evaluation.npz`扩展保存`patch_weights[N,100]`、`cls_attention[N,4,101]`和记录/患者ID，与预测及冻结模型SHA一起原子保存；无额外attention缓存文件。

patch编号从0开始：第j个patch对应采样点`[25*j,25*(j+1))`，即秒区间`[0.05*j,0.05*(j+1))`。CSV存0–1系数，图用百分比。

这些权重与最终预测在**同一次正式test forward**中收集。中断后若完整缓存已存在，从缓存恢复报告，不为取attention重新运行test。只有旧作业已终止、同配置且结果未完成时才使用`sbatch train_patch25_transformer_v2.slurm --resume`。完成仍需Slurm COMPLETED/0:0且metrics.json的complete=true。

### V2实际完成结果

正常训练于第32轮因patience早停；按validation Macro-F1选中第20轮，最佳validation Macro-F1为0.4546978051。模型参数1,252,117。以下数值直接摘自正式训练产生的metrics.json，未重新运行评估：

| 划分 | Macro-F1 | Accuracy | Balanced Accuracy | Macro-AUROC |
|---|---:|---:|---:|---:|
| Train（best checkpoint，eval模式） | 0.565122 | 0.723740 | 0.547612 | 0.893271 |
| Validation | 0.454698 | 0.645215 | 0.440935 | 0.785676 |
| Test | **0.446153** | **0.645717** | **0.433881** | **0.796731** |

Test为1798条ECG、1604位患者。正式训练流程内1000次患者簇bootstrap的95%区间：Macro-F1 `[0.415449, 0.473319]`、Accuracy `[0.623431, 0.668158]`、Balanced Accuracy `[0.405270, 0.461383]`。Test各类F1为Normal 0.795885、CD 0.312292、STTC 0.400901、HYP 0.275534。正常类F1较高，少数异常类识别仍较弱，因此不能只凭64.57%的accuracy判断分类效果。

相较V1，V2 test Macro-F1从0.441083升至0.446153（约+0.005070，+0.51个百分点）；balanced accuracy从0.440206降至0.433881。单seed点估计不能证明attention pooling稳定优于平均池化，现有各自bootstrap区间也不是两模型差值的配对显著性检验。V1/V3仍是位置编码主对照，V2不替代该消融；V3已于2026-12-04 06:39:21 UTC完成，结果见V3章节。

仅执行一次正式held-out推理（attempts=1、completed_passes=1），同一前向同时保存预测和真实attention系数。`test_patch_weights.csv`已保存全部1798条记录×100patch权重及每条记录的最高权重位置；`patch_attention.png`按预先规定的每个真实类第一条记录展示，不依据正确性或显著程度挑选。系数表示加权池化分支中的权重，不等同于异常概率或最终分类的因果贡献。

权重图中四条固定示例的最高权重如下，直接读取正式CSV的已有top字段（编号从0开始）：

| 记录 | 真实类别 | 预测类别 | 最高权重patch | 时间区间（秒） | 池化系数 |
|---|---|---|---:|---|---:|
| ptbxl/9 | Normal | Normal | 74 | 3.70–3.75 | 35.74% |
| ptbxl/172 | CD | CD | 41 | 2.05–2.10 | 58.19% |
| ptbxl/128 | STTC | Normal | 46 | 2.30–2.35 | 32.38% |
| ptbxl/40 | HYP | Normal | 52 | 2.60–2.65 | 49.66% |

均匀池化时每个patch系数为1%；这些固定示例的权重集中在部分patch，但不能据此断言该片段医学异常，也不能推广为全部测试记录均有相同程度的集中。示例包含错误分类，保留原始选择规则。

最佳模型`results/patch25_v2_seed42/best.pt` SHA256：`d385c58df3a1dac9f90ec5e031d7c43b15c1a4486e99c63f823cf9220678010d`。运行fingerprint：`edd5f574c9cefa119411ff83b9400b6a135db4fbdcca62fc51cbc8f663511bf0`。最终指标完成时间2026-12-04 05:49:01.615900 UTC；Slurm正常退出记录位于`logs/job_3642321.log`。

单一交付包为本地`outputs/ptbxl_patch25_v2.zip`：包含V2三份独立源码、打包时README、真实作业日志/编号、best/last权重、config/selection/history、最终指标/预测缓存、两张评估PNG，以及实际patch权重CSV和权重PNG。不复制输入NPZ或其他版本成果，不运行额外推理或诊断。

### V2源码版本

- `patch25_transformer_v2.py` SHA256：`1049281e82d5fa4cde4945a1a131294986885f1f346942a9c481cded604f7f8d`
- `train_patch25_transformer_v2.py` SHA256：`245165adeb1a07b432aaf176b5902ea65b1f63879ccda09b59ccbbda7e7176b4`
- `train_patch25_transformer_v2.slurm` SHA256：`5a656b0caf42b3ba3157f4617e4bbe7b30cac98d8a6aaa0ac528305bec7ca30d`

静态阅读已核对维度、权重来源和缓存/报告流程；未运行模型测试、合成batch或额外GPU检查。真实训练状态及性能以当前作业日志和最终metrics.json为准。


## 研究主线：时间位置编码的受控比较

用户进一步强调，希望把temporal positional embedding的作用作为研究主线。已对照课程原文第6节Required ablation：在其他设置固定时，重新训练去掉positional encoding的Transformer，检验显式时间顺序信息对内部和外部分类性能的贡献。第7节指定Macro-F1为主要评价指标，报告患者级bootstrap置信区间。课程整体研究问题还包括与CNN/ResNet1D和BiLSTM的跨机构泛化比较。

目前V1与V2均使用相同的正弦位置编码加可学习scale，因此两者不能构成位置编码消融；V2考察attention pooling，是额外架构比较。后续位置编码主对照应在同一模型版本上比较PE开启和关闭，固定25点patch、卷积/SE、encoder、pooling、数据划分及训练设置，分别从头训练，并各自按相同validation Macro-F1规则选择checkpoint。不能只在已训练模型推理时关掉位置编码，也不能将改pooling与去掉PE放在同一对照差异中。

解释分析另有课程要求：Integrated Gradients；当前attention权重图仅作补充，不能替代该分析。课程原文中未发现注意力稀疏性要求；用户口述目标中的“细数性”具体含义仍待澄清，暂不据此新增稀疏性指标或改变实验。

用户随后明确指定：无PE版本命名V3，以V1为基础并保留平均池化。主位置编码对照现固定为V1与V3，不按后续测试集优劣更换模型。V1/V2已提交源码、作业及结果目录保持原样；V3的实现及提交记录见下节。

课程原文出处：本地已有提取文件 `/Users/s441944/Documents/Codex/2026-12-03/submission-feedback-overall-feedback-overall-feedback/work/project_instructions.txt`，段061、063、067；无需另生成课程报告。


## V3：基于V1去掉位置编码，保留CLS＋平均池化

用户明确选择 **V1作为V3基础**；V2的attention pooling不参与此次位置编码对照。V3真实GPU作业 **3642337** 于2026-12-04 05:20:24 UTC（2026-12-03 23:20:24 America/Chicago）提交，现已成功完成：Slurm COMPLETED、ExitCode=0:0，metrics.json complete=true。实际运行时间2026-12-04 00:28:23—00:39:21 America/Chicago（06:28:23—06:39:21 UTC），用时10分58秒。作业号保存在`logs/patch25_v3_training_job_id.txt`，合并训练日志为`logs/job_3642337.log`，完整结果位于`results/patch25_v3_seed42/`。V1/V2既有结果和交付包保持不变。

| 模型 | 显式位置编码 | 分类前汇总 | 实验角色 |
|---|---|---|---|
| V1 | 正弦位置表＋可学习scale | CLS＋100个patch的平均值 | 有PE对照 |
| V2 | 正弦位置表＋可学习scale | CLS＋内部attention加权池化 | 额外池化实验 |
| V3 | 无 | CLS＋100个patch的平均值 | 与V1配对的无PE消融 |

### 唯一模型改动

V3从冻结的V1源码独立复制，仅移除正弦位置编码类、位置表buffer、对应scale参数及forward中的位置相加。输入tokens拼接learned CLS之后，直接送入原标准`TransformerEncoder`。保留100个25点不重叠patch、Conv12→64 k25/s25、Conv64→128 k1、BN/GELU、SE、CLS、D128/4heads/2layers/FFN2048、pre-LN、dropout0.30及CLS+mean分类头；不引入V2的显式attention实现。

PE构造仅使用zeros/arange/exp/sin/cos及常数scale，不消耗随机数；删除后其余参数随机初始化的调用顺序不变。同seed42从头训练，不加载或微调V1/V2的权重。参数数量仅因去掉`posenc.scale`减少1；另移除固定`[1,101,128]`位置buffer。这是移除PE本身导致的差异，没有改变其余层容量。无PE指不再显式注入patch间的时间位置；卷积仍保留每个patch内部25个采样点的顺序和导联身份，不能称抹去全部时间信息。

训练器沿用V1原流程，仅更改独立模型导入、日志名称和结果目录。数据划分、预处理、优化器、loss、全部参数、早停、验证集选择和最终held-out评估逻辑相同：fold1–8/9/10，14204/1787/1798，Normal/CD/STTC/HYP，seed42，batch64，AdamW lr3e-4/wd0.01，unweighted CE，最多100epoch，patience12/min_delta0.0001，workers0/threads8，CUDA BF16，患者bootstrap1000。两模型各自按同一规则选择最高validation Macro-F1的checkpoint，实际最佳epoch可不同。

### 文件和真实运行

| 文件 | 用途 |
|---|---|
| `patch25_transformer_v3.py` | 独立无PE模型，不导入V1/V2/baseline文件 |
| `train_patch25_transformer_v3.py` | V3唯一训练主程序，行为沿用V1 |
| `train_patch25_transformer_v3.slurm` | Bash真实GPU提交脚本，资源/环境/数据/全部参数明确 |
| `logs/patch25_v3_training_job_id.txt` | V3当前作业号 |
| `logs/job_<V3作业号>.log` | stdout/stderr合并；命令、环境、源码SHA、进度、错误与退出状态 |
| `results/patch25_v3_seed42/` | V3唯一结果目录，best/last.pt、config、selection、history.csv、最终预测/指标和两张PNG |

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
sbatch train_patch25_transformer_v3.slurm
```

完整训练命令：

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python -u \
  /work/11260/jiafeng24/ML.course/transformer.EEG/models/train_patch25_transformer_v3.py \
  --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v3_seed42 \
  --device cuda --precision bf16 --batch-size 64 --epochs 100 --lr 0.0003 \
  --weight-decay 0.01 --patience 12 --min-delta 0.0001 --seed 42 \
  --workers 0 --threads 8 --bootstrap 1000
```

资源与V1一致：MCB25081，gpu-a100-small，1节点1任务8CPU，2小时，现有Mosaic环境。V3直接真实训练，不新增诊断或环境安装作业。不为V3另行生成attention报告。仅在旧V3作业已终止、配置相同且结果未完成时使用`sbatch train_patch25_transformer_v3.slurm --resume`，保留失败日志及后继作业号。完整预测缓存存在时恢复报告而不重复test推理。

完成条件：Slurm COMPLETED/0:0且对应metrics.json complete=true。完成后对照V1与V3的test Macro-F1及既有95%患者bootstrap区间、balanced accuracy和各类指标；不预设PE必然改善结果。当前训练仅覆盖PTB-XL内部测试，不代表课程要求的外部泛化结论。源代码和真实结果最终收集为单一V3实验包，已有baseline/V1/V2文件不覆盖。

### V3实际完成结果与位置编码对照

以下结果直接摘自作业3642337的正式metrics.json、selection.json和训练日志，未重跑模型、预测或独立评估。训练在第26轮因patience12早停，最佳checkpoint为第14轮，validation Macro-F1为0.4367045109；参数量1,252,116。Train为最佳checkpoint关闭dropout后的评估值，history.csv保留每轮在线训练和验证指标。

| 数据划分 | Macro-F1 | Accuracy | Balanced Accuracy | Macro-AUROC |
|---|---:|---:|---:|---:|
| Train（best checkpoint，eval模式） | 0.541599 | 0.698747 | 0.538150 | 0.862360 |
| Validation | 0.436705 | 0.620034 | 0.430640 | 0.776569 |
| Test | **0.423012** | **0.626808** | **0.424188** | **0.794465** |

Test为1798条记录、1604位患者。正式流程内1000次患者簇bootstrap的95%区间：Macro-F1 `[0.395051, 0.449837]`、Accuracy `[0.604246, 0.648502]`、Balanced Accuracy `[0.397330, 0.451570]`。各类test F1为Normal 0.788211、CD 0.269231、STTC 0.424850、HYP 0.209756。仅一次正式held-out推理（attempts=1、completed_passes=1），报告使用保存的同一预测缓存。

| 主对照 | Test Macro-F1 | 95%患者bootstrap区间 | Balanced Accuracy |
|---|---:|---|---:|
| V1：有位置编码，CLS＋平均池化 | 0.441083 | [0.413417, 0.466604] | 0.440206 |
| V3：无位置编码，CLS＋平均池化 | 0.423012 | [0.395051, 0.449837] | 0.424188 |

本次固定内部测试集和seed42下，有PE的V1比无PE的V3 Macro-F1高0.018071，约1.81个百分点。这是本次点估计结果；各自的患者bootstrap区间不等同于模型差值的配对检验，不据此声称统计显著性、跨seed稳定优势或外部泛化改善。V3保留patch内采样顺序，比较针对显式patch间位置编码。

- Slurm运行时间：2026-12-04 06:28:23—06:39:21 UTC（America/Chicago为00:28:23—00:39:21），总wall time10分58秒，含数据读取、训练和正式评估/报告。
- 最佳模型：`results/patch25_v3_seed42/best.pt`；SHA256 `54cea84edf605f846d5f90e479ad0f6f9852e781a7d4ca4d2434a408beba5123`。
- Run fingerprint：`4a0f00390b8a9f40e6a767f1b744f2e01f37fbb1d8c944ee9463c38cb886af12`。
- 正式指标：`results/patch25_v3_seed42/metrics.json`，`complete=true`，完成记录时间2026-12-04 06:39:09.812352 UTC。
- 训练证据及性能图：`history.csv`、`training_curves.png`、`confusion_matrix.png`；完整真实日志为`logs/job_3642337.log`。
- 单一交付包：本地`outputs/ptbxl_patch25_v3.zip`，包含V3三份独立源码、打包时README、真实日志/作业号、best/last权重、config/selection/history、正式指标/预测缓存及两张PNG。仅收集正式文件，不生成临时报告或重复训练/评估结果。

### V3源码版本

- `patch25_transformer_v3.py` SHA256：`cd715e7e2d08ec674919c83336f094cc3a3ae8e47faaf0c9b4b8030273bdbec5`
- `train_patch25_transformer_v3.py` SHA256：`1d0a9e687d84e1ba7a31bf789d01cbf5ed1a14eeaa7493c8bded37ab88e48d24`
- `train_patch25_transformer_v3.slurm` SHA256：`7a20db2d03def81cebcf65ddc6d3aaa5e5f5a4e020f00dbb101def47bf60a772`

仅静态阅读diff及文件校验，未运行模型测试或额外计算。正式训练日志将记录真实CUDA执行、环境、数据及退出状态。


## 48小时A100 Small交互节点（idev，手动运行任务）

用户选择申请可重新连接的idev交互节点，在获得资源后手动运行多个任务。已于2026-12-03 23:38:27 America/Chicago（2026-12-04 05:38:27 UTC）提交作业 **3642365**，名称`ecg_idev_48h`；提交后核对状态为PENDING (Priority)。MCB25081 / gpu-a100-small / 1节点 / 1任务 / 8CPU，申请时长 **48小时**；排队时间不计入运行时长。此申请与V1/V2/V3既有训练作业独立，不自动运行训练，不重复执行已完成实验。

当日集群`qlimits`显示该分区MaxWall为`2-00:00:00`，实际`scontrol show job 3642365`确认TimeLimit同为`2-00:00:00`。分区层面的MaxTime=UNLIMITED不代表可突破QoS的48小时上限。[TACC Lonestar6队列说明](https://docs.tacc.utexas.edu/hpc/lonestar6/)及[idev说明](https://docs.tacc.utexas.edu/software/idev/)为官方参考。

Slurm已确认`MailUser=Jiafeng.Liao@UTSouthwestern.edu`、`MailType=BEGIN`：获得资源、开始运行时由Slurm触发邮件通知；这不等同于提交成功通知，也未验证邮件已送达。当前实际分配的节点及截止时间以启动邮件和`scontrol show job 3642365`为准；排队时预估StartTime可能变化。

### 重新连接已经提交的会话

在自己的终端执行以下两行，**不要再运行申请脚本重复提交**：

```bash
ssh jiafeng24@login2.ls6.tacc.utexas.edu
tmux attach -t eeg_a100_48h
```

会话保存在login2上的tmux中，排队期间会显示等待信息；获得资源后idev会进入计算节点shell。在计算节点提示符出现后，激活已有环境：

```bash
source /work/11260/jiafeng24/miniconda3/etc/profile.d/conda.sh
conda activate /work/11260/jiafeng24/miniconda3/envs/mosaic
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
```

之后在该shell中直接运行所需Python训练命令；同一allocation内可以顺序完成多个任务，无需为每个任务再次sbatch排队。已有V1/V2/V3的输出目录和作业保留，不因获得新节点而重复运行或覆盖它们。按Ctrl-b再按d可离开tmux而保留会话；下次用相同attach命令回来。全部工作完成后，在计算节点shell输入`exit`结束idev并释放资源。

### 提交脚本和记录

唯一申请脚本：`/work/11260/jiafeng24/ML.course/transformer.EEG/models/request_a100_idev.sh`。脚本具备终端/登录节点约束及同名排队或运行作业重复提交保护；不安装依赖、不启动测试或训练。实际调用为：

```bash
idev -A MCB25081 -p gpu-a100-small -N 1 -n 1 -t 48:00:00 -r none \
  -e Jiafeng.Liao@UTSouthwestern.edu \
  -- --job-name=ecg_idev_48h --cpus-per-task=8
```

`-e`为集群已安装idev提供的启动邮件选项；上面的命令是复现记录，当前申请已提交。持久会话的终端输出由tmux追加保存到`/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/idev_a100_48h.log`，包含实际申请命令、资源、脚本校验和、时间、作业号及会话内容，脚本结束时记录退出状态。作业号文件为`logs/idev_a100_48h_job_id.txt`。idev自身还管理必要的Slurm脚本与日志`/home1/11260/jiafeng24/.slurm/myjob_jiafeng24.371071`和`/home1/11260/jiafeng24/.slurm/idv71071.o3642365`，不能删除正在使用的这些文件。

申请脚本SHA256：`149bdbaa57e49e420ab1f7b5c65d05dbee662b730dba8dc2a557806e35be3b9b`。当前使用已有Mosaic（既有真实训练记录PyTorch 2.8.0+cu126）；本次未进行环境检查、独立GPU检查或新增诊断任务。操作命令与提交状态已追加到本地既有`outputs/benchmark_execution.log`。


## 三模型结果对比：原benchmark、V1与V2

2026-12-04直接读取三份已交付实验包中的正式metrics.json和config.json进行汇总，未运行模型、重算预测指标或新增测试。三者使用相同归一化NPZ及数据文件哈希、相同患者划分（fold1–8/9/10；14204/1787/1798条），相同seed42、batch64、AdamW lr3e-4/wd0.01、unweighted CE、验证集Macro-F1选模型和早停协议。下面均为各自选定checkpoint的内部测试集结果。

| 模型 | Test Macro-F1 | 95%患者bootstrap区间 | Accuracy | Balanced Accuracy | Macro-AUROC | 参数量 |
|---|---:|---|---:|---:|---:|---:|
| 原CNN＋Transformer benchmark | 0.4677 | [0.4383, 0.4933] | 0.6424 | 0.4643 | 0.8068 | 3,882,585 |
| V1：CLS＋平均池化 | 0.4411 | [0.4134, 0.4666] | 0.6201 | 0.4402 | 0.7618 | 1,252,117 |
| V2：CLS＋attention pooling | 0.4462 | [0.4154, 0.4733] | 0.6457 | 0.4339 | 0.7967 | 1,252,117 |

各类test F1：

| 类别 | 原benchmark | V1 | V2 |
|---|---:|---:|---:|
| Normal | 0.8009 | 0.7807 | 0.7959 |
| CD | 0.3371 | 0.3433 | 0.3123 |
| STTC | 0.4194 | 0.3837 | 0.4009 |
| HYP | 0.3136 | 0.2565 | 0.2755 |

原benchmark的Macro-F1点估计最高：比V1高0.026653（2.67个百分点），比V2高0.021583（2.16个百分点）。V2比V1高0.005070（0.51个百分点）。原benchmark在Normal/STTC/HYP的F1最高，V1在CD的F1略高。V2的accuracy最高，但balanced accuracy最低，不能只凭accuracy称其总体更好。
原benchmark约388万参数，V1/V2约125万，参数量减少约67.7%。Baseline使用12→80→160的重叠卷积embedding和4层/5头/D160；V1使用25点无重叠patch、64/128通道和2层/4头/D128；两者均为CLS＋平均池化。该对比同时改变了patch感受野、模型宽度和深度，无法把差异归因于某一个设计。V2保留V1规模，改用内部CLS attention加权池化；获取权重时也改变了attention数值实现和dropout抽样，不是逐位完全隔离的单因素对照。
三个版本均有位置编码，不能用此表回答去掉位置编码的效果；该问题的主对照仍为V1与V3。当前每模型仅一个seed，置信区间是各自患者bootstrap区间，不是模型差值的配对检验；结果不能证明稳定优势、统计显著性或外部泛化性能。
来源：`outputs/ptbxl_transformer_reproduction.zip`、`outputs/ptbxl_patch25_transformer.zip`、`outputs/ptbxl_patch25_v2.zip`。本次只更新现有说明，不修改baseline文件或重打包既有实验包。


## V4：基于V2将token特征维度提高到160

用户要求在V2基础上将每个token的特征维度调整为原benchmark的160。为保留已完成实验，V4拥有独立的模型、训练程序和提交脚本，放在同一个models目录；不导入或修改V1/V2/V3及baseline。提交状态以本节后面的实际作业记录及`logs/patch25_v4_training_job_id.txt`为准。

V4真实GPU作业 **3642425**（`ecg_patch25_v4`）已成功完成：Slurm COMPLETED、ExitCode=0:0，`metrics.json`中`complete=true`。2026-12-04 00:13:23 America/Chicago（06:13:23 UTC）提交，实际运行时间为同日01:01:11—01:13:26 America/Chicago（07:01:11—07:13:26 UTC），用时12分15秒。正式日志为`/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/job_3642425.log`，作业号已保存至`logs/patch25_v4_training_job_id.txt`。上传文件SHA与本地一致，源码自提交后冻结；没有运行测试或额外诊断。用户随后确认只询问原benchmark的encoder层数、不新增改层数实验，因此baseline保持4层，V1/V2/V3和此V4均保持2层；本次确认不改变已经提交的V4。

| 项目 | V2 | V4 |
|---|---|---|
| 原始窗口/步长 | 25/25，100个不重叠patch | 相同 |
| 两层卷积通道 | 12→64→128 | 12→64→160 |
| token宽度 | 128 | 160 |
| SE（reduction=8） | 128→16→128 | 160→20→160 |
| 加CLS后的矩阵 | 101×128 | 101×160 |
| Encoder层数 / heads | 2 / 4 | 2 / 4 |
| 每head维度 | 32 | 40 |
| FFN绝对隐藏宽度 | 2048 | 2048 |
| 分类前汇总 | CLS＋内部CLS-attention加权池化 | 相同 |
| 分类头宽度 | 256→128→4 | 320→160→4 |

V4保留V2的正弦位置编码及learned scale、BN/GELU、SE、dropout0.3、pre-LN，以及显式FP32 QK/softmax/value积累/池化实现。这里仅对齐token宽度及其关联尺寸；第一层卷积仍为64通道，head数仍为4，FFN保留2048。因此FFN与D的比值变为12.8，而非将FFN同时扩大为原benchmark的2560。宽度变化必然改变参数数量与随机数消耗，虽然仍从seed42重新初始化，但不声称共享参数初值或dropout抽样与V2逐位相同；不加载V2权重。

数据和训练设置沿用V2：已归一化500Hz/5秒/12导联NPZ，fold1–8/9/10，14204/1787/1798条，Normal/CD/STTC/HYP；seed42，batch64，AdamW lr3e-4、weight_decay0.01、unweighted CE，max100epochs、patience12、min_delta0.0001，workers0、threads8、CUDA BF16，患者bootstrap1000。按validation Macro-F1选择best checkpoint，再进行一次正式held-out评估并同步收集实际patch权重。输出与V2同类，包含两张评估PNG、patch_attention.png和test_patch_weights.csv；只生成真实训练成果，不增加测试或诊断作业。

### V4文件与运行

- 独立模型：`patch25_transformer_v4.py`。
- 唯一训练主程序：`train_patch25_transformer_v4.py`。
- Bash提交脚本：`train_patch25_transformer_v4.slurm`。
- 结果目录：`/work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v4_seed42/`。
- 作业号：`logs/patch25_v4_training_job_id.txt`；正式日志：`logs/job_<V4作业号>.log`，stdout/stderr合并。
- 资源：MCB25081 / gpu-a100-small / 1节点 / 1任务 / 8CPU / 2小时；使用现有Mosaic。不占用用户手动idev会话，不创建新环境。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
sbatch train_patch25_transformer_v4.slurm
```

脚本运行`train_patch25_transformer_v4.py`，显式传入上面的数据路径、独立结果目录和全部训练参数；源码SHA与环境信息记录在正式日志，模型/训练SHA同时进入fingerprint。实际提交后不可重复提交等待、运行或完成作业。仅在旧V4已终止且结果未完成时同配置`sbatch train_patch25_transformer_v4.slurm --resume`；已有完整held-out缓存时恢复报告，不重复推理。完成要求Slurm COMPLETED/0:0和metrics.json complete=true，交付到单一`outputs/ptbxl_patch25_v4.zip`。

### V4实际完成结果与V2宽度对照

共训练26个epoch，达到patience=12后早停；最高validation Macro-F1对应epoch14，值为0.4537872266。最终test只进行一次前向，同时保存预测和真实attention池化系数；没有追加独立推理或指标复核。模型共有1,611,769个参数。

| 指标 | V2：D128 / 2层 | V4：D160 / 2层 |
|---|---:|---:|
| Test Macro-F1（主指标） | 0.446153 | 0.426905 |
| Macro-F1 95%患者bootstrap CI | [0.415449, 0.473319] | [0.399924, 0.451736] |
| Accuracy | 0.645717 | 0.629588 |
| Balanced accuracy | 0.433881 | 0.425863 |
| Macro AUROC | 0.796731 | 0.791194 |
| 参数量 | 1,252,117 | 1,611,769 |

V4的Macro-F1点估计比V2低0.019248（约**1.92个百分点**）。在本次seed42、固定2层和FFN绝对宽度2048的内部测试中，将token维度从128增至160没有提高Macro-F1。这个结论仅描述本次宽度实验；每个模型的区间是各自的患者bootstrap区间，未进行两模型差值的配对显著性分析，不能据此断言较宽模型普遍更差或外部泛化更差。

V4 test包含1,798条记录、1,604名患者；以患者为单位重抽样1,000次得到上述95%区间。各类F1为：

| 类别 | V4 Test F1 |
|---|---:|
| Normal | 0.789474 |
| CD | 0.325153 |
| STTC | 0.402516 |
| HYP | 0.190476 |

完整结果位于`results/patch25_v4_seed42/`：保留`best.pt`、`last.pt`、`history.csv`、`config.json`、`selection.json`、真实评估指标和预测缓存、`training_curves.png`、`confusion_matrix.png`，以及全部1,798条记录各100个patch的`test_patch_weights.csv`和`patch_attention.png`。这些权重是实际池化系数，不是异常概率或最终预测的因果贡献。

选中checkpoint SHA256：`17f91ff8879b37182b55db49075c811f4625c490573d8f06a0a5d677af300239`。运行fingerprint：`b666d9900b03dbb1d885df3c96458c51c732f9ddf6e17b5399c9423b2dd648f1`。完成状态和指标直接读取正式Slurm记录、日志及`metrics.json`。本地最终交付包`outputs/ptbxl_patch25_v4.zip`已完成：21项正式文件、35,713,033字节，SHA256 `53b26f34eb92780f5fd64b291949dc44cde2be31cb144989add6fe072c5e2c48`。包内README是记录完整结果、尚未回填包摘要的快照；执行日志保留打包命令、成员清单和摘要。V4不再训练、推理或重复打包；既有V1/V2/V3成果不变。

### 为什么原benchmark使用16点步长

已直接阅读冻结的reference/transformer.py。第一层参数为kernel_size=32、stride=16、padding=16，第二层为kernel_size=7、stride=1、padding=3。**16是第一层滑动步长，不是一个patch只覆盖16个时间点。** 第一层每次用32点，相邻窗口起点相差16点，窗口重叠16点。500Hz下窗口为64ms、移动间隔为32ms；边界处使用padding。长度2500时第一层输出157个位置，第二层保持157，加入CLS后158tokens。

仅计算两层卷积的局部感受野：`32 + (7-1)×16 = 128`个原始采样点，即256ms，后续SE/BN/attention还会共享更广上下文。滑动步长较小会增加token数量和后续attention开销，也让相邻窗口更密集；这种设计属于重叠程度与计算量之间的折中。源码把32/16作为可配置超参，并未提供16最优的证明或解释作者唯一选择动机。用户的25点窗口/25点步长约束继续保留，V4仍是100个不重叠原始窗口。

### V4源码版本

- `patch25_transformer_v4.py` SHA256：`0e6876ccbfaedd4425439cd23405429bae9882ee90fc09e8e771cb01edbf42f3`。
- `train_patch25_transformer_v4.py` SHA256：`c3ffa297860d97244b5c8d9e679eea6d76e487ac04d23a286a582e4d0bb031b1`。
- `train_patch25_transformer_v4.slurm` SHA256：`f1e7c6dcd11b15d4df3f25dcb1b69921e6734a234c2a52e247eeec8aeb75722b`。

只做静态源码差异及维度阅读，没有运行模型测试、额外GPU检查或独立指标复核。真实训练本身负责执行和记录结果。


## V5：基于V2仅将encoder从2层增加到4层

用户最新明确要求以V2为基础增至4层encoder，其余先不改变。此实验独立命名V5；V2已完成源码/训练代码/结果保持原样，V3无PE实验和V4宽度实验也不修改。独立代码仍保存在`/work/11260/jiafeng24/ML.course/transformer.EEG/models`，不导入其他版本或baseline。

真实GPU作业 **3642428**（`ecg_patch25_v5`）已成功完成：Slurm COMPLETED、ExitCode=0:0，`metrics.json`中`complete=true`。2026-12-04 00:17:03 America/Chicago（06:17:03 UTC）提交，实际运行时间为同日01:07:14—01:19:36 America/Chicago（07:07:14—07:19:36 UTC），用时12分22秒。ID保存于`logs/patch25_v5_training_job_id.txt`；正式日志为`/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/job_3642428.log`。远端上传文件SHA与本地一致，提交后源码冻结；未运行额外测试或诊断作业。

| 版本 | 基础 | token维度 | Encoder层数 | Pooling | 比较用途 |
|---|---|---:|---:|---|---|
| V2 | 原attention pooling实验 | 128 | 2 | CLS＋内部attention加权池化 | 基准 |
| V4 | V2 | 160 | 2 | 同V2 | 宽度变化 |
| V5 | V2 | 128 | 4 | 同V2 | 深度变化 |

V5唯一计算架构改动是`TransformerEncoder(layer, num_layers=2)`改为`num_layers=4`。输入12×2500、Conv12→64 k25/s25/p0及Conv64→128 k1/s1/p0、BN/GELU、SE128→16→128、100个不重叠25点patch、learned CLS后101tokens、D128、4heads、FFN2048、dropout0.3、正弦位置编码+learned scale、pre-LN、分类头256→128→4均与V2相同。

显式FP32 attention与池化算法不变：仍从最后一层CLS query取得pre-dropout概率，平均4heads、去掉CLS key后归一化100个patch，再加权最终encoder输出并与CLS拼接。增加深度后“最后一层”自然是第4层；不固定读取旧第2层。权重导出仍为patch_weights[B,100]与cls_attention[B,4,101]，不等于异常概率或因果贡献。

初始化遵循V2的PyTorch原方式：四个encoder层各自拥有独立可训练参数，最初是同一个layer的克隆，初值相同；不额外重初始化各层。从seed42重新训练，不加载V2权重。增加的两层带来额外参数、运算和dropout调用，不承诺两次训练具有相同随机轨迹，也不预设4层一定优于2层。

### 数据、训练与文件

仍使用`/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz`的同一归一化NPZ：fold1–8/9/10，14204/1787/1798条，Normal/CD/STTC/HYP，500Hz、5秒。seed42、batch64、AdamW lr3e-4/wd0.01、unweighted CE、max100epochs、patience12、min_delta0.0001、workers0、threads8、CUDA BF16和患者bootstrap1000全部不变。最高validation Macro-F1选best后执行一次正式held-out评估，同时缓存预测和attention；完整缓存存在时恢复报告，不重复test推理。

- 模型：`patch25_transformer_v5.py`。
- 唯一训练主程序：`train_patch25_transformer_v5.py`。
- Bash提交脚本：`train_patch25_transformer_v5.slurm`。
- 唯一结果目录：`results/patch25_v5_seed42/`。
- 当前作业号文件：`logs/patch25_v5_training_job_id.txt`。
- 正式训练日志：`logs/job_<V5作业号>.log`，合并stdout/stderr，记录命令、参数、源码SHA、环境、开始结束时间、进度和错误状态。
- 资源：MCB25081 / gpu-a100-small / 1节点 / 1任务 / 8CPU / 2小时，现有Mosaic；不占用用户手动idev会话。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
sbatch train_patch25_transformer_v5.slurm
```

提交脚本显式传入上面全部参数，训练与模型SHA均进入fingerprint。已有等待/运行/完成V5时不得再次提交。仅在旧V5作业终止且结果未完成时，按相同配置执行`sbatch train_patch25_transformer_v5.slurm --resume`并保留失败日志/后继作业号。完成要求Slurm COMPLETED/0:0和metrics.json complete=true。

结果文件沿用V2的正式成果：best/last、config/selection、history.csv、最终指标/预测及缓存、两张评估PNG、test_patch_weights.csv和patch_attention.png。最终集中交付`outputs/ptbxl_patch25_v5.zip`，不新增诊断、临时报告或平行目录。V2↔V5用于考察encoder深度，V2↔V4用于考察宽度；V1↔V3仍是课程时间位置编码主对照。

### V5实际完成结果与V2深度对照

训练在第26个epoch因patience停止；最高validation Macro-F1为0.4556438925，选中第14个epoch。参数量2,438,165。最终test只有一次完整前向，同时保存预测和attention；完成时间为2026-12-04 07:19:24 UTC，Slurm脚本于07:19:36 UTC正常退出。以下数值直接读取正式`metrics.json`，未另跑推理或独立指标复核。

| 指标 | V2：D128 / 2层 | V5：D128 / 4层 |
|---|---:|---:|
| Test Macro-F1 | 0.4461531188 | 0.4376577430 |
| Macro-F1 95%患者bootstrap CI | [0.4154486714, 0.4733186375] | [0.4083767851, 0.4639323119] |
| Accuracy / Micro-F1 | 0.6457174638 | 0.6329254727 |
| Balanced accuracy / Macro recall | 0.4338805101 | 0.4276400137 |
| Macro AUROC | 0.7967309450 | 0.8008067088 |
| 最佳epoch / 总训练epochs | 20 / 32 | 14 / 26 |

V5的Macro-F1点估计比V2低0.008495（约**0.85个百分点**）。本次seed42内部测试中，仅把encoder从2层增加到4层没有提高主要指标Macro-F1，macro AUROC略高。这只是此次深度实验的观察；各自患者bootstrap区间不等于两模型差值的配对显著性分析，不能据此断言4层普遍更差或推断外部泛化。当前V5只评估PTB-XL内部test，未新增外部推理。

V5 test包含1,798条记录、1,604名患者，以患者为簇重抽样1,000次。Accuracy的95%CI为[0.6102674468, 0.6554437379]；balanced accuracy的95%CI为[0.3995555595, 0.4538025353]。各类正式结果如下：

| 类别 | Precision | Recall | F1 | AUROC | Test记录数 |
|---|---:|---:|---:|---:|---:|
| Normal | 0.757819 | 0.829675 | 0.792121 | 0.802858 | 1139 |
| CD | 0.342657 | 0.278409 | 0.307210 | 0.788781 | 176 |
| STTC | 0.401015 | 0.349558 | 0.373522 | 0.852184 | 226 |
| HYP | 0.308057 | 0.252918 | 0.277778 | 0.759404 | 257 |

`training_curves.png`保存逐epoch训练/验证loss及Macro-F1并标记所选checkpoint；`confusion_matrix.png`保存最终混淆矩阵。`test_patch_weights.csv`包含全部1,798条记录的100个patch权重；`patch_attention.png`按每个真实类别首条test记录展示，未按正确性或权重集中程度挑例。这些权重是实际池化系数，不是异常概率、最终预测的因果贡献或原始12导联重要性。

选中checkpoint SHA256：`a9b0c5e95b5cb8ed4197c68a738c7b49e2421803383aa2a22e70901495060dcd`。运行fingerprint：`e11a70b2dab59c2466d1153cdbc07c0bcbd460d38250cceea82f91d0329dc3b6`。本地完整交付包`outputs/ptbxl_patch25_v5.zip`已完成：21项正式文件、50,804,447字节，SHA256 `1f419965691aeca3591fd304e3ea88f53898a00ee478d4eb29873a003cd42b28`，包含3份独立源码、本文、正式日志/作业号和15个结果文件。包内README是记录完整结果、尚未回填包摘要的快照；既有执行日志保存打包命令、成员清单和摘要。V5不再训练、推理或重复打包，既有V1–V4及原baseline成果保持不动。

### V5源码版本

- `patch25_transformer_v5.py` SHA256：`94834bbeadf32bae179b9b265ba01d2f6a01dafeb2e56413275368523e4ca7d9`。
- `train_patch25_transformer_v5.py` SHA256：`ac3fd436d619a62cca354fdeb07256b36c3ecccb5c02f9183f7023699a16a235`。
- `train_patch25_transformer_v5.slurm` SHA256：`bc98056c01dc436d42a5147abd0744bfc95dc927fca9f1b76a46a4d097ac7afd`。

只进行静态diff和源码阅读，没有执行模型测试、编译检查、独立GPU检查或独立指标复核；真实训练本身记录运行结果。


## 2026-12-04：原CNN Transformer移除显式位置编码的配对实验

用户新授权：在已完成的原CNN Transformer上仅删除positional encoding，从头训练；数据、验证选模、内部与两个外部测试集以及全部指标/图表与现行三测试集benchmark统一。此实验命名 `cnn_transformer_nope`，不是Patch25 V3，也不替代V4/V5。

### 唯一计算架构改动与训练控制

独立模型 `cnn_transformer_nope.py` 直接由冻结 `reference/transformer.py` 派生，只删除 `SinusoidalPositionalEncoding` 类、构造和forward调用。原文件SHA256为 `c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9`；noPE模型SHA256为 `7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29`。参考为NicholasKanos/PTBXL-Dataset-Thesiswork commit `ee7a3998d145ef1dea868a408517bb30ec6638d5`，README声明MIT，未核实独立LICENSE文本，保留作者与出处。

保持Conv12→80（k32/s16/p16）、Conv80→160（k7/s1/p3）、BN/GELU、SE160→20→160、157个重叠patch与learned CLS（总158 tokens）、D160/5heads/4layers/FFN2560/dropout0.3、pre-LN标准TransformerEncoder、CLS+mean分类头不变。仅移除固定位置表和一个learned scale，预期参数3,882,584（原3,882,585）；位置表构造不使用随机数，其余随机初始化顺序不变。局部卷积仍编码patch内顺序和边界信息，所以本实验检验的是“显式位置编码”的增益。

保持原CNN Transformer训练协议：seed42、batch64、AdamW固定lr3e-4/wd.01、CUDA BF16、无scheduler、最多100epochs、patience12/min_delta.0001、workers0/threads8、无权重CE、无增强/重采样、drop_last=False。最高validation Macro-F1保存best，严格更高才替换，min_delta仅控制早停耐心计数。不会换成ResNet/BiLSTM的50epoch/OneCycle/batch128/FP32；统一评估协议不意味着改变原消融的训练条件。

### 三测试集与原PE对照

用户在2026-12-04将原有模型明确命名为 **V0.CNN-transformer (overlapped patch+pos)**。V0就是作业3639381的原CNN Transformer及其已保存best checkpoint，保留重叠patch和位置编码；它不是新训练的`cnn_transformer_nope`。用户要求补齐V0在Shaoxing和Georgia的性能，已经包含在上述持久顺序队列的原PE控制组评估中：只读加载同一个冻结best，为每个外部数据集各生成一次预测。V0的新增正式结果存于`models/results/cnn_transformer_nope_seed42/pe_control/`，原benchmark目录保持只读。当前外部结果尚未生成，不能当作已有数值交付；不因名称变化再提交重复作业或重复推理。最终表中with_pe对应V0，without_pe对应独立的CNN-noPE消融组。

沿用现有PTBXL 12×2500、500Hz、5秒NPZ及原归一化，fold1–8/9/10为14204/1787/1798条；只有PTBXL验证集选模。新noPE最佳权重冻结后，对PTBXL test、Chapman-Shaoxing、Georgia各一次正式前向。外部记录顺序、BenchMD固定CSV/标签映射、原始全零标签排除及敏感性分析、500Hz/前5秒输入均与正在运行的ResNet/BiLSTM一致；不新增数据划分或手工标签映射。

为判断PE增益，原有PE对照复用作业3639381已训练best（epoch20、validation Macro-F1 .4667898541691401；checkpoint SHA256 `80e40325685ca0fe50e8f7880fd9860f5a2111490bc5e08b6e7791dd169bd146`）。原PTBXL test从 `heldout_evaluation.npz` 和同序 `test_predictions.csv` 读取，核对标签/记录/患者ID，不重新推理；只补原PE模型尚无的两个外部测试集预测，推理同为BF16。其新增缓存和图表仅写新实验的 `pe_control/`，原baseline不变、原模型不重训。

主指标Macro-F1；同时给accuracy/Micro-F1、balanced accuracy、macro及各类precision/recall/F1、各类及macro AUROC、AUPRC（非插值AP）、15等宽bin top-label ECE。全性能指标给1000次共享患者簇bootstrap的95%区间（2.5/97.5分位），另给无PE减有PE的配对Macro-F1差值和区间；support为计数，不给性能CI。区间反映固定模型的测试患者抽样不确定性，不包含训练seed变化。AUROC/AP缺正/负类时报告未定义及有效次数，不补0。

PTBXL使用真实patient_id；Shaoxing按官方一记录一患者。Georgia真实患者映射仍缺，使用相同记录级抽样并明确标注，不能宣称已满足Georgia patient-level CI。单seed差值不能直接推广到所有机构；性能由真实结果决定，不预设位置编码必然提高。

### 代码、执行与最少交付

- 模型：`models/cnn_transformer_nope.py`。
- 唯一主程序：`models/train_cnn_transformer_nope.py`，负责新训练、恢复、三测试集评估、原PE对照评估和同一正式作业内的最终统计。
- Bash入口：`models/train_cnn_transformer_nope.slurm`，资源MCB25081/gpu-a100-small/1node1task8CPU/4h，使用已有Mosaic；支持在已分配3642365中等待现有训练step3642365.0结束后顺序启动，不释放父分配、不重复训练。
- 唯一实验结果：`models/results/cnn_transformer_nope_seed42/`，原PE新增评估在其 `pe_control/` 子目录；根目录保存一张完整 `performance_table.csv`、`macro_f1_comparison.png`、`external_confusion_matrices.png`、`calibration.png`。两模型各有训练曲线和每集合评估图，原PE训练历史只读复用。
- 保留正式history.csv、best/last.pt、新config/selection、metrics/evaluation、三个概率缓存及必要cohort纳入依据；无独立检查文件、临时报告、额外环境快照或测试作业。
- 单一正式日志：`models/logs/cnn_transformer_nope_job_3642365.log`（同分配内），包含等待、命令、SHA、参数、环境、stepID、进度、真实错误和退出状态。父allocation号不是训练完成状态，按实际step结束码与完整结果判断。
- 最终交付一个 `outputs/ptbxl_cnn_transformer_nope.zip`，包含新实验代码、真实训练log、指标表、最终图、必要权重/缓存和本文。完成后再交付，不把已排队称作训练完成。

源文件实现与独立静态审阅已完成并冻结；未运行单元测试、smoke test、编译、模型试跑或额外GPU检查。模型对照差异、训练RNG/AdamW/早停、原PE缓存衔接、共享bootstrap及报告恢复已逐段阅读。已于2026-12-04 07:12:47 UTC（01:12:47 America/Chicago）进入login2持久tmux会话 `eeg_a100_48h:cnn_nope`。父分配3642365在v330-007运行；07:12:48 UTC正式日志确认正在等待ResNet/BiLSTM步骤3642365.0（RUNNING），尚未开始本实验的GPU训练。ID文件 `logs/cnn_transformer_nope_training_job_id.txt` 保存父分配号3642365；新Slurm step ID将在启动时写入同一正式日志。队列会在前置步骤终止后顺序启动，不需再次提交。

冻结源码 SHA256：

- `cnn_transformer_nope.py`：`7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29`。
- `train_cnn_transformer_nope.py`：`c08beb5141345134f15c40f89b011004b76000a53063c3eb34a01b3d433d1cbb`。
- `train_cnn_transformer_nope.slurm`：`eacf1dfddb3c3ad1c1db5490a21da4aa047c152a5aee80be57689779470b1ad7`。

最终统计复用已有 `3_benchmarking/finalize_benchmark.py`（SHA256 `ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690`）的全指标计算模块，只读导入且不改写；没有再拆分一个统计主程序。新增experiment主程序已包含原PE对照和最终统计入口。

本次实际执行入口（已执行，不要重复排队）：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash train_cnn_transformer_nope.slurm --on-allocation 3642365 --after-step 3642365.0
```

启动器自身创建唯一 `cnn_nope` 窗口；已存在窗口、活跃同名step或已有实验config时拒绝重复启动。无须另建tmux包装或提交新GPU分配。等待阶段每30秒读取已有作业状态，只记录状态变化；查询失败不启动新训练。当前ResNet训练保持运行，07:12:58 UTC已到epoch29/50。截至07:12:58 UTC，V4和V5各自在原作业内RUNNING（v330-013、v330-021），未迁入此节点；V4随后于07:13:26 UTC成功完成、V5于07:19:36 UTC成功完成，结果分别见V4/V5章节。

完整实验完成标准：新训练step COMPLETED/0:0、正式日志 `COMPLETE_NOPE_COMPARISON` 及 `END_UTC ... EXIT_CODE=0`、noPE和pe_control两份metrics complete=true，以及performance_table.csv的complete报告记录和三张最终比较PNG齐全。单独noPE metrics完成不等于配对实验完成。若真实错误或超时，先确认旧step终止，再按原配置 `--resume` 恢复，保留正式日志、错误和新step ID；已有完整预测缓存不重新推理。共同统计模块SHA保持冻结，报告未完成时不得将部分指标CI说成全部完成。

## Task 2：V1.CNN-transformer（no overlap patch＋pos）的外部评估

用户于2026-12-04明确授权：复用已训练V1的最佳checkpoint，补齐Shaoxing和Georgia评估。V1是原作业3642294的Patch25模型：Conv12→64 k25/s25、Conv64→128 k1/s1、SE、100个不重叠原始patch、learned CLS、正弦位置编码及learned scale、D128/4heads/2layers/FFN2048、CLS+mean。它不是V2的attention pooling模型，也不是原重叠patch的V0。

冻结来源为 `models/results/patch25_seed42/best.pt`，只由PTB-XL validation Macro-F1选出：best epoch30，validation Macro-F1 0.4582202117，原训练42epochs；checkpoint SHA256 `f801fa7a02a18e205527a94ab73e046f514f53e76c8fc4f9df93de2559c1f3fe`，训练fingerprint `dbdb92c3f1d4d99d1617be1e132d4817636199b21f96d70e2567e04d6d3a3060`。原模型源码SHA `f44b9bfb01430bae49d285616c54040cc57b0b72e77942a5d84e94d48eee1540`，原训练器SHA `1831819fbd8fdc724c0177607241d5b2d1ff7721125987e36746ab0965bc5f78`。源代码、权重、原指标、训练历史和已交付V1 ZIP全部保持不变。

本任务不再训练或选模型；PTB-XL test直接读取原 `heldout_evaluation.npz` 及同序 `test_predictions.csv`，对齐标签、record_id和patient_id，不产生新的内部测试前向。Shaoxing和Georgia各做一次正式BF16前向，使用同一12×2500、500Hz、前5秒输入、既有训练统计归一化、BenchMD固定CSV和标签映射、相同外部纳入与Georgia全零指标排除规则；同一预测缓存同时支持完整CSV敏感性结果。外部数据不用于调参、选模或拟合校准。

唯一新增主程序 `models/evaluate_patch25_transformer.py`；可复现Bash入口 `models/evaluate_patch25_transformer.slurm`。主程序只读复用冻结的 `train_cnn_transformer_nope.py` 数据/推理工具以及 `3_benchmarking/finalize_benchmark.py` 全指标统计工具，不调用其训练入口，不修改依赖模块。真实评估在现有Mosaic、CUDA BF16、batch64、workers0、threads8下运行。资源MCB25081/gpu-a100-small/1node/1task/8CPU/4h，复用父分配3642365；持久窗口 `eeg_a100_48h:v1_external` 等待已有baseline步骤及 `cnn_nope` 窗口结束后顺序启动，不释放父分配。

新增结果仅位于已有V1结果目录的 `models/results/patch25_seed42/external_evaluation/` 子目录，不覆盖原训练结果。保留新评估config/selection、cohort纳入依据、evaluation日志索引、metrics、三个概率缓存以及以下四个最终汇总文件：

- `performance_table.csv`：PTB-XL test、Chapman-Shaoxing、Georgia全部指标与95%CI长表，含主分析及完整CSV敏感性结果。
- `macro_f1_comparison.png`：V1在三个测试集上的Macro-F1及95%CI。
- `external_confusion_matrices.png`：两个外部集的按真实类别归一化混淆矩阵。
- `calibration.png`：三个测试集的可靠性曲线及ECE。

指标沿用主Macro-F1，以及Accuracy/Micro-F1、balanced accuracy、macro及每类precision/recall/F1、AUROC、AUPRC（非插值AP）和15等宽bin top-label ECE。全部性能指标给1000次bootstrap的2.5/97.5百分位区间及有效重复次数；support仅作描述性计数。PTB-XL按真实患者簇抽样；Shaoxing按官方一记录一患者；Georgia仍缺真实患者对应表，只能标记记录级CI，`patient_level_ci_requirement_complete=false`，不得冒称患者级。区间描述固定模型的测试抽样不确定性，不包括训练seed变化。

原 `history.csv`、`training_curves.png` 继续作为训练证据，只读引用，不再生成一份训练历史或重跑训练曲线。正式stdout/stderr合并日志为 `models/logs/v1_external_job_3642365.log`；ID文件 `models/logs/patch25_external_evaluation_job_id.txt` 保存父分配号，实际step ID由启动日志记录。完成要求实际评估step COMPLETED/0:0、完整metrics及CSV报告完成标记、三张最终PNG，以及 `COMPLETE_V1_EXTERNAL` 和结束码0。恢复仅在旧评估step终止后同配置 `--resume`；已有完整预测缓存不重新推理。

最终仅交付一个新增包 `outputs/ptbxl_patch25_v1_external.zip`，含本次评估源码/依赖出处、正式日志、指标表/图/缓存，以及原V1训练证据和冻结checkpoint的只读归档。原 `outputs/ptbxl_patch25_transformer.zip` 不重新打包。

评估入口已完成独立静态审阅、上传并核对SHA，于2026-12-04 07:31:59 UTC（01:31:59 America/Chicago）实际加入持久队列。正式日志确认前置步骤3642365.0仍RUNNING、cnn_nope窗口仍活跃；本次V1外部GPU评估尚未开始，将在这些任务结束后自动顺序执行。父分配3642365在v330-007运行，不能用父分配完成状态代替实际评估step的完成状态。

冻结评估源码SHA256：

- `evaluate_patch25_transformer.py`：`c472e448ac2db2e02693992832d1ce27a3a9c4dd739838ab4253744c106de18a`。
- `evaluate_patch25_transformer.slurm`：`75076c6c3346402970333012c5061d8bd1e9815730c56b767be6e8e50fbf25db`。

已实际执行的入口（不要重复排队）：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/models
bash evaluate_patch25_transformer.slurm --on-allocation 3642365 --after-step 3642365.0 --after-window cnn_nope
```

启动器已创建 `eeg_a100_48h:v1_external`，等待阶段仅记录前置状态变化；查询错误或未知状态不启动任务。没有运行测试、编译、模型试跑或独立GPU检查。若前置任务失败后本任务已开始，恢复任何其他GPU任务前须先确认当前活跃step，保持顺序执行，不能并发重复占用同一GPU。

## Task 3：V6.CNN-transformer＋patch fuse＋positional embedding（设计计划，未提交）

> 历史计划快照：本节保留最初仅授权设计时的状态。用户已于2026-12-04明确授权实现与执行；当前状态、范围和路径以上方“V6 三数据集评估与 V1 配对报告已完成”节为准。

2026-12-04用户要求先给plan。本节仅记录方案；V6模型、训练器和提交脚本尚未创建，没有新增训练或评估任务，现有队列保持原样。已静态对照V1模型与原V0参考源码，并经独立静态审阅，未运行模型、编译、测试或诊断作业。

### 研究问题与唯一架构改动

主对照为V1与V6：在保留位置编码和其他模型设置时，在Transformer之前增加CNN局部patch融合是否改善内部与外部分类。V1/V2仅原始25点切片不重叠，不能描述成整个模型内patch互相独立：SE通过全局均值共享上下文，训练态BatchNorm使用共享统计，后续self-attention也跨patch交互。V6新增的是第二层卷积中显式、按相对邻居位置学习的局部融合。

| 模块 | V1 | V6计划 |
|---|---|---|
| 输入 | 12×2500，500Hz | 相同 |
| 第一层卷积 | 12→64，kernel25/stride25/padding0 | 相同，仍产生100个原始不重叠patch特征 |
| 第一层后处理 | BatchNorm/GELU | 相同 |
| 第二层卷积 | 64→128，kernel1/stride1/padding0 | **64→128，kernel7/stride1/padding3** |
| 第二层后处理 | BatchNorm/GELU、SE128→16→128 | 相同 |
| Token及位置 | 100×128，learned CLS后101；正弦位置编码＋learned scale | 相同，在CNN融合与SE之后加CLS和位置编码 |
| Encoder及分类 | D128/4heads/2layers/FFN2048/dropout0.3、CLS＋mean | 相同 |

第二层kernel7沿第一层输出的patch序列滑动；第j个输出融合j−3到j+3共7个位置，同时学习通道混合，不是固定平均。stride1、左右各补3个零维持100个输出，边界位置实际可见的真实邻居较少。第一层原始切片仍各25点、50ms；第二层后内部位置的CNN局部感受野为25+(7−1)×25=175采样点，即350ms。相邻融合token的局部输入支持重叠150采样点，即300ms；SE/训练态BN的全局依赖不包含在这个“局部卷积感受野”数字中。

沿用的是V0第二层kernel7的融合机制，并未复制整个V0 stem。V0第一层kernel32/stride16，局部卷积感受野为32+(7−1)×16=128采样点，即256ms，且输出157个patch token；V6保留V1的100token，因此二者感受野和步距不同。课程中“原始patch切分不重叠”仍成立，但送入encoder的特征已融合且感受野重叠，V6应明确标为patch-fusion扩展，不能标为各token仅来源于自身独立25点窗口。

静态参数变化为64×128×(7−1)=49,152，预计总参数从V1的1,252,117增至1,301,269；该数字来自源码形状算术，尚无模型运行。参数与计算量随kernel扩大自然增加，结果不能宣称为完全排除容量影响的证明。保持seed42和相同初始化规则；kernel形状改变会改变随机数消耗，不能声称其他参数初值与已完成V1逐位相同。

### 训练与三个测试集

拟从头训练V6，不加载V1已训练权重。保持V1训练协议：同一已归一化PTBXL 12×2500数据、官方fold1–8/9/10、Normal/CD/STTC/HYP、seed42/batch64/AdamW lr3e−4/wd0.01、默认betas、无scheduler、unweighted CE、CUDA BF16、workers0/threads8、max100epochs、patience12/min_delta0.0001；不增加增强、重采样或类别权重。最高PTBXL validation Macro-F1选best；min_delta只控制早停。保留每epoch训练/验证loss及Macro-F1和标明best/停止轮次的曲线。

冻结best后在PTBXL test、Chapman-Shaoxing、Georgia各做一次正式推理，使用与现有基线及V1外部任务一致的归一化、BenchMD固定标签CSV、四类映射、外部纳入顺序和Georgia主分析排除及全CSV敏感性规则。外部集只测试，不用于选模型/调参/拟合校准。复用已完成预测缓存，不新增独立评估复核。

报告Macro-F1主指标，及accuracy/Micro-F1、balanced accuracy、macro和各类precision/recall/F1、AUROC、AUPRC(AP)、15bin top-label ECE和全部性能指标95%CI。采用1000次患者簇bootstrap；与V1做同测试记录、同一患者抽样的配对Macro-F1差值V6−V1及95%CI，V1复用已保存内部及新外部预测，不重训/重推理。Georgia真实患者对应表缺失时明确记录级CI与未满足患者级要求的标记，不猜患者关系。单seed只反映本次训练结果，bootstrap不包含训练随机性的变化。

V1与V6都保留PE，该对照回答CNN局部融合的作用，不能单独证明PE带来提升。既有V1/V3和V0/无PE实验继续回答各自架构下的PE作用；本计划不自动增加V6无PE或其他新实验。也不把本次性能评估称为完成课程IG/子组分析。

### 拟用代码位置与最少正式输出

全部位于 `/work/11260/jiafeng24/ML.course/transformer.EEG/models/`，不改V0或V1–V5源码、训练脚本、权重、结果和原ZIP。

- 模型定义拟为 `patch25_transformer_v6.py`。
- 唯一训练/评估/最终统计主程序拟为 `train_patch25_transformer_v6.py`，复用已冻结的数据与统计模块；不增加单独检查或临时汇总脚本。
- Bash入口拟为 `train_patch25_transformer_v6.slurm`，现有Mosaic，MCB25081/gpu-a100-small/1node1task8CPU/4h；执行阶段先读取活跃作业再接入现有资源顺序队列，避免重复运行。本计划阶段不提交。
- 唯一正式结果目录拟为 `results/patch25_v6_seed42/`。保留best/last.pt、config/selection、history.csv、metrics/evaluation、三个预测缓存及必要cohort依据。
- 用户主要结果为 `performance_table.csv`（全部点估计/CI及V6−V1差值）、`training_curves.png`（loss与Macro-F1）、`macro_f1_comparison.png`（V1/V6×三个测试集及CI）、`external_confusion_matrices.png`（两模型两个外部集规范化CM）、`calibration.png`。
- 一个合并正式日志 `logs/v6_job_<实际作业或分配ID>.log` 和对应ID记录，保存命令、资源/环境、代码SHA、参数、stepID、进度、错误、开始结束和退出状态；失败与恢复保留同一记录链。
- 完成后更新本README和已有本地对应说明，只交付一个 `outputs/ptbxl_patch25_v6.zip`，不创建临时报告、check文件、PDF、平行目录或重复环境快照。

完成判据拟为实际训练/评估step成功退出0、metrics完整、最终CSV/PNG齐全及日志完成标记。必要恢复仅在旧step终止且任务未完成后同配置--resume，已有正式预测缓存复用。此处所有V6路径均为计划路径，不代表文件或结果已生成。

## Task 4：课程V1.5文档中non-overlapping patches的解释

2026-12-04只读核对用户提供的 `TransformerProject_Proj2_MLCourse_V1.5.docx`，原文件位于 `/Users/s441944/Documents/2026course/machine learning/group project/GroupProjects_2026_v1.2/TransformerProject_Proj2_MLCourse_V1.5.docx`。本任务仅解释要求，不修改DOCX、模型、训练器或现有任务，也不据此自动实施新实验。

第5节Input representation原文："Form a 12 x 2,500 tensor from each 5-second ECG and divide the time axis into fixed-length, non-overlapping patches." 下一条Token embedding原文："Linearly project each multi-lead temporal patch into an embedding vector; add positional encoding and a learned class token or use mean pooling." 后续另列Transformer encoder及multi-head self-attention。

解释结论：non-overlap明确修饰原始时间窗口；与紧接着的逐patch线性投影要求合读，最直接、严格贴合原文的实现是每个初始token由自身多导联patch经共享线性投影产生，再加位置编码，之后由encoder进行跨patch交互。这不是仅训练数据预处理的约束，也不要求整个模型中的token始终互不交流；相同输入表示用于训练、验证和测试。“独立投影”指没有读取相邻patch的样本，不是统计独立，也不意味着每片使用不同权重。文档没有明文逐项禁止所有额外卷积/SE扩展，因此不能将该解释冒称教师对所有扩展的最终判定，但不能仅凭第一步切片不重叠就宣称满足整条Token embedding要求。

原V0第一层kernel32/stride16已重叠，第二层kernel7又融合邻近位置，且包含非线性与SE，不是第5节逐patch线性投影的直接实现。第4节把该仓库称为tensor shapes/training organization参考，并明确do not submit an unchanged implementation；因此引用V0不意味着其完整stem是课程规定模型。V1第一层25/25且第二层kernel1满足原始不重叠及卷积不跨patch混合，但BN/GELU和SE使整个embedding不是纯线性独立投影；SE权重依赖全序列。计划V6进一步增加第二层kernel7，融合后的embedding具有重叠局部支持，应作为明确说明的CNN融合扩展，不能称为严格逐patch线性投影模型。

若需逐字贴合第5节，以25点为一片时可将每片12×25展平为300维，再用同一Linear(300,128)生成100×128；随后加位置编码/CLS、进入Transformer。等价线性实现可以使用Conv1d(12,128,kernel_size=25,stride=25,padding=0)作为投影，不在此投影中加入跨patch卷积或SE。这里仅给出解释示例，不新建或提交该模型。既有V0/V1/V6角色及偏离应在报告中诚实标注；本次解释不撤销已授权的既有训练/评估，也不授权执行仍为计划的V6。

## 2026-12-06 新增48小时 A100 Small 交互分配

用户明确授权申请新的完整48小时交互资源。12月6日19:23 America/Chicago核查时，已有3646472/v330-001还剩约23小时，因此保留原分配，另于 **2026-12-06 19:24:54 America/Chicago** 提交 **3648681 / ecg_idev_48h_dec06**。19:25核验为 **PENDING (Resources)**；TimeLimit=2-00:00:00，尚未分配节点，排队中的StartTime/EndTime只是估计。资源：MCB25081、gpu-a100-small、1节点、1task、8CPU、48小时；不指定物理节点，不自动训练，不发送邮件。数据划分不适用，本次仅申请资源。

复用并参数化既有 `models/request_a100_idev.sh`，原远程版本备份为 `models/logs/request_a100_idev_before_20261206.sh`。新脚本SHA256为 `daad5b0c546b067e169eb4886bc8547957271fc3de658b622edabbeb54e86ba8`；本地/远程 `bash -n` 通过、SHA一致。远程环境记录Bash4.4.20、Slurm23.11.11、tmux2.7；已有Mosaic环境保持不变。申请前qlimits核实上限48h、每用户最多3个该队列作业。

已经提交，请使用下面的命令连接，不重复申请：

```bash
ssh -t jiafeng24@login1.ls6.tacc.utexas.edu tmux attach -t eeg_a100_48h_dec06
```

Ctrl-b再按d可脱离会话并保留申请。获得计算节点提示符后再运行训练；在计算节点shell里exit会释放分配。查询状态：`squeue -j 3648681`。申请会话的完整输出持续保存到远程 `models/logs/idev_a100_48h_20261206.log`，包含命令、环境、校验和、作业号、进度与最终退出状态。申请命令为：

```bash
idev -A MCB25081 -p gpu-a100-small -N 1 -n 1 -t 48:00:00 -r none -- --job-name=ecg_idev_48h_dec06 --cpus-per-task=8 --mail-type=NONE
```

本地操作日志位于 `2_transformer_implementation/logs/gpu_request_48h_*_2026-12-06.log`。首次SSH因本地沙盒socket/DNS访问失败（255），经授权网络重试成功；失败日志保留。tmux初始shell出现既有VSCode prompt hook报错，但申请脚本正常运行、Slurm验证通过，成功生成3648681。启动器退出0表示会话建立完成，不代表48小时作业已结束。


## 2026-12-06：主模型 attention 计算及张量形状说明

本节为用户追问的源码解释，未改实现、未训练或推理。主模型身份依据本README最新状态、最终评估evaluation_plan.json和evaluate_patch25_v10_w2_selected.py中build_model(2)确认：D256/W2、4heads、每头64维、2层串联encoder。

输入[B,12,2500]经CNN+SE得到[B,100,256]，加CLS和位置编码后为[B,101,256]。每层在attention前LayerNorm，Q/K/V可学习线性投影并分头后各为[B,4,101,64]；query与key的64维点积除以8，加固定窗口mask后沿key维softmax。每层完整权重的数学形状为[B,4,101,101]，行query/列key；实际forward不返回权重，优化算子不一定显式存储整张矩阵。

W2使用固定组(1,2),(3,4),...,(99,100)，两层相同、无移窗。每个patch query每头只有2个允许key（自己和同组另一个patch），有效patch-patch部分为50个2×2块。CLS query允许读取全部101key；patch query不允许读取CLS。比如第1个patch的两个分数来自q1·k1/8与q1·k2/8，softmax为a11/a12，再以a11*v1+a12*v2得到该头64维输出；四头拼接、输出投影、残差和FFN后保留256维。推理时/attention dropout前每行权重和为1，训练dropout后不一定。

两层最终输出[B,101,256]，patch部分[B,100,256]。CLS向量[B,256]和patch维max得到的[B,256]拼成[B,512]，分类头给[B,4] logits。Attention权重和输出特征的尺寸不是同一件事。

若要每patch一个可视化分数，一种明确的定义是最后一层CLS→100patch的权重[B,4,100]，沿head平均为[B,100]；这是另行定义的可视化，当前模型没有直接导出，也不是实际CLS+Max分类贡献的完整分解。patch局部权重为每头2个，并非每patch天然一个scalar。CNN已融合相邻时间信息，SE使用全局统计，因此W2只限定Transformer直接连接，并不意味着整个模型只使用两个原始ECG块。

核对源码：patch25_transformer_v10.py:54–67、70–83、113–162；独立审读一致。说明遵循当前用户偏好，以普通文字、形状和示例解释，不再生成公式图片。日志沿用models/logs/v10_attention_windows_2026-12-05.log。


### W2窗口形状的明确核验（2026-12-06）

用户要求实际检查后，核对当前模型源码、正式评估build_model(2)、冻结source_snapshot及已有GPU检查记录。源码SHA256三方一致；AST读取PATCH_COUNT=100、nhead=4、num_layers=2、正式window=2。固定mask按patch索引整除2分组，故每条ECG每层patch局部权重可整理为[50,4,2,2]，不含CLS。完整逻辑权重含CLS为[4,101,101]，代码并未直接构建或返回[50,4,2,2]。已有相同源码GPU基准检查cross_window_max_abs_error=0，patch输出[2,100,256]、encoder输出[2,101,256]（batch=2）。本次为静态配置/代码身份检查并复用已有GPU证据，没有新前向、训练或修改模型。详情见logs/v10_attention_windows_2026-12-05.log末尾EXPLICIT W2 SHAPE VERIFICATION。
