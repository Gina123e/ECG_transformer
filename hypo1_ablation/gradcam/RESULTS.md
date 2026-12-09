# CNN 与 Transformer Grad-CAM：通道矩阵与已完成的一维归因结果

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../../provenance/REPRODUCIBILITY.md)。

## 当前要求：256×100通道矩阵

用户要求保留每层的 **256个特征通道 × 100个patch**。之前展示的100位置热图已经对256个通道求和，不能替代通道矩阵。新增矩阵输出已完成，使用原固定的24条示例（每测试集8条），直接读取已保存激活、梯度和alpha，不重新推理、不重选示例。输出目录为`channel_features/`；CPU步骤3649318.16正常退出，生成24张PNG、3份多页PDF和3个数值文件，38文件运行清单校验通过。三测试集各检查一张完整图片，坐标、矩阵、色条和脚注均可见。

每格保存“Grad-CAM通道权重alpha × 该位置的激活值”，即**通道求和前的有符号加权特征项**。不逐格ReLU；先按通道求和再ReLU，可还原标准一维Grad-CAM。这不是逐元素gradient × activation，也不是未加权的原始激活，更不是精确因果贡献或贡献百分比。

显示时每个完整矩阵除以自身最大绝对值，使用正负色图；不逐行归一化，原始值另存。两层通道未经语义对齐，相同的行号不保证同一种特征，颜色也不能用于比较两层绝对贡献。最终Transformer图仍只包含patch/max-pooling路径；CNN图的梯度包含下游CLS与max两条路径。

新增产物入口：

- 通道矩阵说明与图像索引（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/README.md`）、摘要（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/summary.json`）、逐记录索引（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/index.csv`）。
- 数值矩阵（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/results`）：每条示例、每层的256×100原始加权项及必要来源字段。
- 图片目录（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/figures`）：逐示例PNG，以及三个测试集各一份PDF。
- 独立矩阵复核（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/channel_result_audit.json`）：48张256×100矩阵（共1,228,800个数值）、24条记录与目标、38文件校验和均通过；与冻结alpha×激活重建的最大差4.19e-9，对通道求和再ReLU与原CAM最大差1.86e-8。3份PDF均为8页，记录顺序正确。

**以下19,079条记录的相关性、置信区间和前10位置重合率仅针对通道汇总后的100位置向量；它们不是256×100矩阵相似性的统计证据。** 当前完整通道矩阵重绘范围仅为24条已保存示例。

## 已完成的全测试集一维归因

已使用完整 best V2（seed44、epoch11）完成全部 **19,079** 条测试记录的类别相关归因。目标类别固定为原评估缓存的预测类别；模型参数没有更新。成功作业步骤 **3649318.14**，2026-12-08 05:24:10–05:25:35 UTC，退出状态0。

## 已有100位置汇总图（补充）

- PTB-XL：ECG + CNN/Transformer 热图（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_test.png`） · 矢量PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_test.pdf`）
- Chapman：ECG + CNN/Transformer 热图（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.png`） · 矢量PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.pdf`）
- Georgia：ECG + CNN/Transformer 热图（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_georgia.png`） · 矢量PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_georgia.pdf`）
- 三个测试集按预测类别汇总的位置分布（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/mean_location_by_target_class.png`） · 矢量PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/mean_location_by_target_class.pdf`）

以上链接指向`gradcam/figures/`展示版：只缩短Lead II纵轴标题，全部数值仍来自同一冻结运行的保存数组。CPU重绘步骤3649318.15已完成（退出状态0），三组示例图均通过布局检查。原运行33文件及其原图、manifest均保持不变；输入校验和、绘图源码及输出来源见render_manifest.json（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/render_manifest.json`）。

每条ECG下方的三条热图依次为：CNN fusion完整输出、Transformer最终patch输出、最后一个Transformer编码层输入（补充）。同一条记录使用同一个目标类别。每张图独立除以其最大正值，颜色仅表示该图内部的相对强度。24条示例按真实类别×正确/错误分层，通过记录ID哈希固定选择，没有按热图相似程度筛选。

## 100位置汇总向量的相似性结果

下表先在每条ECG内计算两条100位置Grad-CAM向量的Spearman相关系数，再对有效记录求均值；**不是先平均全部ECG的热图再求相关**。常量图的相关性未定义，明确排除并报告数量。95% CI为1000次cluster bootstrap，PTB/Chapman按患者，Georgia按记录，仅反映本次固定checkpoint的抽样不确定性。

| 测试集 | 总记录 | 有效Spearman记录 | CNN vs Transformer最终输出：均值 [95% CI] | 前10位置重合率（有效记录数） |
|---|---:|---:|---|---|
| PTB-XL fold10 | 1798 | 1769 | 0.439 [0.428, 0.450] | 31.7% (1575) |
| Chapman | 8795 | 8700 | 0.423 [0.417, 0.428] | 30.8% (7784) |
| Georgia | 8486 | 8318 | 0.392 [0.386, 0.397] | 30.0% (6942) |

前10重合率只对两图各至少有10个正值且非常量的记录计算；平分位置采用固定索引顺序。因此它与Spearman的有效样本数不同。归一化不改变非恒定图的排名。

结果显示位置有部分重合，但不支持“所有位置一样”。按固定预测类别分层，Normal/HYP的平均相关性约0.49–0.54，CD约0.43–0.49，STTC约0.19–0.20；完整分层CI见summary.json。**这不是模块等效性或冗余的证明。**

补充的CNN vs 最后编码层输入相关性：
- PTB-XL: 0.481 [0.469, 0.492]；有效记录 1771。
- Chapman: 0.460 [0.455, 0.465]；有效记录 8706。
- Georgia: 0.429 [0.423, 0.433]；有效记录 8331。

## 必须保留的解释范围

最终Transformer的patch输出只通过max-pooling分支进入分类头；CNN输出的梯度包含后续CLS和max两条路径。因此主图不是两种独立模块完整贡献的公平比较。CLS的256维激活、梯度及signed activation×gradient内积单独保存；该内积不冒称空间Grad-CAM，也不转为模块贡献百分比。补充输入层包含最后一层patch→CLS路径，但不是最终输出。

卷积k7和SE已混合局部与全局信息。图上每个50ms显示槽对应输出位置，不意味着原始25采样点的独立因果贡献。标准Grad-CAM的ReLU隐藏负向证据，因此同时保存signed CAM。全零CAM不意味着模块无用。

## 验证与执行记录

- 原复现包270文件与20个冻结数据/标签文件SHA256全部通过。
- 三测试集BF16预测重放与原缓存逐值一致：最大概率差均为0，类别变化均为0。
- FP32相对原BF16预测发生变化的记录数：PTB 1、Chapman 11、Georgia 21；归因目标仍固定原缓存类别，没有随层或精度改变。
- 解析可解CAM公式、批次/单样本一致性、六项目标激活有限差分、普通forward一致性均通过；同一批次重复logits与三类CAM逐位相同。
- 普通forward与归因forward的最大logit差为 0.0；有限差分最大绝对误差 3.51e-05。
- 每批均验证Transformer最终patch梯度只在max-pool获胜位置出现。
- 独立保存结果复核（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/independent_result_audit.json`）通过：33文件SHA256全部匹配；19079条记录的ID、标签、分组、主分析索引、缓存概率和固定目标逐值一致；24例×3个节点从保存激活/梯度重建CAM通过。最大差：alpha 2.33e-9、signed/ReLU 9.31e-9、归一化CAM 3.87e-7。三个测试集的Spearman均值独立重算一致。审计日志（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/independent_result_audit.log`）保留实际命令、环境、源码及校验结论；此复核不重复bootstrap CI或远端原始波形读取。
- 首次Slurm资源参数被拒绝，未启动计算；随后3649318.13因快速推理与梯度路径的数值差异未通过预检。修正为确定性、统一FP32数学后端后，3649318.14成功。失败目录、源代码快照及日志均保留。

## 文件和复现入口

- [运行说明、源码与命令](README.md)；成功运行索引（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/README.md`）。
- 逐记录结果CSV（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/per_record.csv`）；完整汇总及CI（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/summary.json`）。
- 数值数组（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/results`）：每条记录的100位置CAM、signed CAM、归一化CAM、256个alpha、CLS向量、logit、固定目标类别和记录ID。
- 24例原始激活/梯度与ECG（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/examples`）；这些是绘图所需的已归一化12导联波形。
- 梯度校验（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/gradient_validation.json`）、运行日志（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/run.log`）、SHA256清单（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic/manifest.json`）。
- Slurm最终状态（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/slurm_completion.txt`）；完整提交命令和失败日志在logs/。

在`hypo1_ablation/`下设置环境后，可从保存结果重绘，无需重新推理：

```bash
# 当前要求：256×100通道矩阵，24条固定示例。
bash gradcam/run.slurm channels \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/channel_features_new"

# 保留的补充展示：通道汇总后的100位置图。
bash gradcam/run.slurm figures \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/replot_new"
```

两条命令的`--figure-output`目录均必须不存在。`channels`创建矩阵、图片、记录索引与来源校验；`figures`创建原一维展示图及绘图来源清单。环境设置与完整训练/归因复现入口见[README](README.md)。

原训练和消融结果未更改。本新增分析使用独立的运行manifest；整个gradcam目录的交付清单另见delivery_manifest.json。
