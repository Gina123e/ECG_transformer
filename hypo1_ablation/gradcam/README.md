# CNN 与 Transformer 的类别相关 Grad-CAM

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../../provenance/REPRODUCIBILITY.md)。

本目录是原 `hypo1_ablation` 冻结复现包的新增分析。原270文件清单、训练代码、checkpoint、消融统计均不改写；本分析使用自己的 run manifest 和源码快照。唯一计算入口是 `gradcam.py`，通过 `run.slurm` 保存完整命令和执行日志；`plotting.py` 只是绘图模块。

## 当前展示要求：保留256个通道，而非只显示100位置向量

用户需要的是CNN和Transformer各自的 **256个通道 × 100个patch** 特征矩阵。之前的一维图已沿通道求和，只保留100个位置，不能替代这一要求。新增输出目录为`channel_features/`，复用三个测试集各8条、合计24条既有固定示例的激活、梯度和alpha，不重新推理，也不重新选择示例。矩阵重绘的完成状态以该目录生成并校验的输出清单为准；原成功归因运行的完成状态不代表新增矩阵图已经完成。

矩阵每个元素等于“该通道的Grad-CAM权重alpha × 该patch的激活值”，即 **Grad-CAM逐通道加权特征图（通道求和前）**。alpha仍由目标logit对该通道的梯度沿100位置平均得到。它不是原始激活图，也不是逐元素gradient × activation；保持此前约定的Grad-CAM方法。

- 保留每格的正负号，不逐格ReLU；对256个通道求和后再ReLU，才得到原标准100位置Grad-CAM。逐格ReLU会破坏正负抵消。
- 正负项是Grad-CAM近似分解中的加权特征项，不是精确因果贡献、概率变化或贡献百分比。
- 每个完整矩阵仅为显示除以自身最大绝对值，保留通道间的相对尺度，不逐行归一化；原始未归一化值另存。颜色不能用于比较两层的绝对贡献大小。
- CNN与Transformer的通道未作语义对齐，第k行不保证代表相同特征。保持原始通道顺序，不把两张矩阵的逐行相似当作特征等价。
- 最终Transformer矩阵仍仅描述patch/max-pooling路径，CLS单独保存；CNN矩阵则包含下游CLS与max两条路径。原有解释范围继续适用。

新增产物约定为`channel_features/README.md`、`summary.json`、`index.csv`、`results/*.npz`、`figures/`下的逐示例PNG及三个测试集PDF。**原19,079条记录的相关性和CI仅针对沿通道汇总后的100位置向量，不是256×100矩阵的相似性结果。** 目前保存完整激活/梯度的范围是24条示例，不能将矩阵展示宣称为全部19,079条记录的通道分析。

## 固定方法

- 使用原 seed44、epoch11 的完整 best V2 checkpoint，SHA256 `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`。不训练、不更新参数。
- 三测试集沿用原记录/标签/归一化/首2500采样点规则：PTB fold10 1798，Chapman 8795，Georgia主分析8486（排除原58条all-zero记录），合计19079条，每条5秒、12导联、500Hz。
- 目标类别固定为原BF16预测缓存的argmax，平分取第一个类别；CNN和Transformer始终用同一目标logit。模型eval，FP32且开启autograd，额外重放BF16预测并记录数值差异。FP32预测变化不会静默更换归因目标。
- 归因使用确定性算法、CuBLAS固定workspace、SDPA数学后端并关闭MHA快速推理路径，保证普通FP32 forward与带梯度forward走一致路径；重放BF16时临时恢复默认attention后端。Georgia重放采用主分析8486条的batch，历史缓存batch包含8544条，数值差异还可能来自batch边界。首个实际计算步骤3649318.13因快速推理路径和梯度路径相差约0.0003未通过严格forward校验，失败目录及源码快照保留；没有放宽校验容差。
- CNN目标是完整 `cnn_fusion` 输出：Conv k7、BN、GELU、SE之后。
- Transformer主目标是 `transformer_encoder` 最终输出的100个patch；从空间平均中排除CLS。
- 补充目标是最后一层 `TransformerEncoderLayer` 的输入，明确标作 `transformer_input`；它保留最后一层patch→CLS的梯度路径，不冒充最终输出。
- 标准一维Grad-CAM：每通道梯度沿100位置平均，得到256个alpha；对激活按alpha加权并沿通道求和，再ReLU。保存signed、ReLU、按每样本最大值归一化的CAM和alpha。alpha是样本/类别相关系数，不是训练得到的CNN卷积核参数。
- CLS激活、梯度及两者内积单独保存；内积是activation×gradient，不标作100位置Grad-CAM。它不与CAM值做模块贡献百分比比较。

## 解释范围

最终Transformer patch CAM只沿max-pooling分支反映分类头读取patch的方式；CNN CAM则包含下游CLS及max两条路径。两图位置相似性只是描述，不能证明模块贡献相等或冗余。补充的最后编码层输入图能显示最后attention的patch→CLS路径，但也不是独立平行模块对照。

100个横轴位置是输出patch索引（每个显示槽50ms）。卷积和全局SE已混合原始位置，叠图不表示对对应25个原始采样点的独立因果归因。ReLU隐藏负向证据，因此另存signed CAM。归一化只比较位置，不能比较绝对重要性。

Spearman对任一常量图记为未定义；top10重合率仅在两图各至少有10个正值且非常量时计算，边界平分按位置索引稳定排序。报告无效数与全零CAM数，不能把全零图解释为相同。95%区间为固定模型上的1000次cluster bootstrap：PTB/Chapman按患者、Georgia按记录；不含训练seed不确定性。

示例图每测试集按真实类别×预测正确/错误分层，以SHA256(seed:record_id)最小者确定，最多8条；选择不查看热图。保留所有记录的数值，避免靠挑选相似图片支持假设。

## 可复现运行

需要原训练环境（见父目录requirements.lock）以及SciPy、Matplotlib；参考环境Python3.11、Torch2.8.0+cu126、NumPy2.2.5、SciPy1.15.3、Matplotlib3.11.2。波形仍使用外部冻结数据，恢复方法见 `../data/README.md`。

```bash
cd /absolute/path/to/hypo1_ablation
export HYPO1_PROJECT_ROOT="$PWD"
export HYPO1_PYTHON=/absolute/path/to/python

# 已有GPU节点内运行；输出目录必须不存在。
bash gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class"

# 或提交新作业；账户、分区按实际集群指定。
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --chdir="$PWD" gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_new"

bash gradcam/run.slurm verify --output "$PWD/gradcam/runs/main_v2_predicted_class"

# 从已保存数组重绘；figure-output必须不存在，不重新运行模型。
bash gradcam/run.slurm figures \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/replot_new"

# 按当前要求保留256×100通道矩阵；使用24条已保存示例，不重新推理。
bash gradcam/run.slurm channels \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_20261208_deterministic" \
  --figure-output "$PWD/gradcam/channel_features_new"
```

`figures`会创建`gradcam/replot_new/figures/`及其绘图来源清单；使用已保存的CAM和示例波形，无需原始波形数据或新的模型推理。重复重绘请换用新的`--figure-output`目录。

`channels`创建256×100加权特征矩阵及其图像、记录索引、数值数组和校验来源；`--figure-output`同样必须指向不存在的新目录。默认交付目录名为`gradcam/channel_features/`，以上命令使用`channel_features_new/`以便独立复现而不覆盖交付结果。新增产物索引见channel_features/README.md（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/README.md`），数值与方法摘要见summary.json（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/summary.json`），逐记录文件对应见index.csv（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/channel_features/index.csv`）；是否已生成、完成应以实际输出清单和校验结果为准。

每次run校验原复现包270个文件、全部冻结数据/标签SHA256、checkpoint和预测缓存记录对应。内部验证包括解析可解的CAM公式、单样本/批次一致性、CNN/Transformer目标激活的中心有限差分、普通forward一致性，以及每批Transformer最终patch梯度只在max-pool获胜位置非零。

结果包含 `plan.json`、`status.json`、`run.log`、`source_snapshot/`、`gradient_validation.json`、输入校验、`results/*.npz`、`examples/*.npz`、`per_record.csv`、`summary.json`、PNG/PDF、`README.md` 和逐文件SHA256 `manifest.json`。失败运行也保留，并以新目录重试。

## 已完成的一维归因数值结果与独立复核

[结果说明](RESULTS.md)对应成功运行`runs/main_v2_predicted_class_20261208_deterministic/`。该运行原有33文件及其manifest保持不变。独立复核JSON（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/independent_result_audit.json`）及执行命令与完整审计源码日志（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/logs/independent_result_audit.log`）记录了：33文件校验通过；19079条记录的ID、标签、分组、固定目标和缓存概率逐值匹配；24例×3个节点从激活与梯度重建alpha、signed、ReLU和归一化CAM通过。最大重建差为alpha 2.33e-9、signed/ReLU 9.31e-9、归一化CAM 3.87e-7。三个测试集的Spearman均值也独立重算并匹配；此复核未重新计算bootstrap CI，也未在本地重新读取远端原始波形。

已有一维展示版图片写入`gradcam/figures/`：只缩短Lead II纵轴标题，使用同一组已保存数组，不覆盖冻结运行内的原图。这些是沿256个通道汇总后的100位置图，作为补充保留；不替代`channel_features/`中的256×100矩阵。展示版渲染完成状态、输入数组校验和、绘图源码及输出来源以绘图来源清单（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/render_manifest.json`）为准。

- PTB-XL示例（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_test.png`） · PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_test.pdf`）
- Chapman示例（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.png`） · PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_chapman_shaoxing.pdf`）
- Georgia示例（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_georgia.png`） · PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/examples_georgia.pdf`）
- 按预测类别汇总的位置分布（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/mean_location_by_target_class.png`） · PDF（外部 artifact，未随 Git 发布：`hypo1_ablation/gradcam/figures/mean_location_by_target_class.pdf`）

参考：Selvaraju等，[Grad-CAM](https://arxiv.org/abs/1610.02391)。本实现把空间轴改为100个一维时间位置；Transformer使用上述明确节点和CLS处理规则。
