# 任务1：输入 IG 与双向交叉遮挡

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../../provenance/REPRODUCIBILITY.md)。

完成日期：2026-12-08。主计算作业 `3649318.20`、报告复核作业 `3649318.21` 均以 exit 0 结束。

**结论：这两个重训练模型存在部分可迁移的输入敏感性；当前结果不足以证明 CNN fusion 与 Transformer fusion 功能重复。** 两者的绝对归因位置有相关性。在插值遮挡、真实类别概率下降这一主分析中，四类平均交叉遮挡效果高于随机遮挡，但低于各模型自身排名，未显示超越简单信号幅值排名的优势；按类别和其他扰动/分数定义观察时存在差异。高幅值区域及共同输入形态仍是重要解释。

## 比较对象与分析范围

- C：`main_v2_no_transformer_fusion`，删除整个 Transformer encoder 后从头训练的 seed44 checkpoint（best epoch 6）。
- T：`main_v2_no_cnn_fusion`，删除 Conv/BN/GELU/SE fusion 后从头训练的 seed44 checkpoint（best epoch 11）。
- 两者都保留卷积 patch encoder。因此本报告中的 C/T 是 fusion 简称，不能将 T 称为“完全没有 CNN”。这次分析没有重新训练模型。
- PTB-XL fold10、Chapman–Shaoxing、Georgia 各选每个真实类别128条，共512条/队列、1,536条 ECG；按照固定哈希抽样，包含错误预测。原主要分析集分别有1,798、8,795、8,486条；Georgia延续原58条排除规则。
- IG始终解释同一条原始ECG、同一个真实类别的 log odds。主基线为原记录各导联的时间均值，零基线作为敏感性分析；原始有符号 `12×2500` IG 和聚合后的 `12×100` 数组均已保存。
- 遮挡按有符号支持证据排名，在全部12导联上删除相同时间patch；比例0%、5%、10%、20%、30%、40%。主替换方式为局部插值，另保存均值替换。每例有10个随机排序，另有自身、交叉、幅值及低绝对IG排序。

所有汇总均为所选记录中四个真实类别均值的等权平均，**不是原队列患病率加权平均，也不是患者等权平均**。95%区间来自1,000次配对bootstrap：PTB按486个患者簇、Chapman按512个患者簇，Georgia按512条记录。区间条件于这两个已训练checkpoint和固定所选样本，不包含训练seed或抽样选择的不确定性，亦未进行多重比较校正。

## 归因相似度

主基线、同一ECG的C/T比较；方括号为95%区间。Top10%重合率定义为交集大小除以top集合大小；有符号cosine是在先对导联求和后的100个时间patch上计算，不能与绝对图Spearman当成同一指标。

| 队列 | 绝对IG Spearman：12×100 | Top10%导联–patch重合率 | 有符号时间patch cosine |
|---|---:|---:|---:|
| PTB-XL | 0.6174 [0.6099, 0.6241] | 0.4451 [0.4366, 0.4532] | 0.2231 [0.2062, 0.2403] |
| Chapman–Shaoxing | 0.5476 [0.5389, 0.5560] | 0.4046 [0.3959, 0.4134] | 0.2368 [0.2215, 0.2525] |
| Georgia | 0.6056 [0.5977, 0.6138] | 0.4433 [0.4345, 0.4519] | 0.2207 [0.2047, 0.2362] |

两者关注位置存在重叠，但有符号证据的一致程度有限。同类错配ECG提供描述性参照：same-minus-mismatched Spearman分别为0.5932、0.5120、0.5909；因为错配关系同时连接源患者和目标患者，不给该对照不适当的单端bootstrap区间。

## 双向交叉遮挡

下表为真实类别概率下降的AOPC：将0–40%遮挡区间的下降曲线积分，再除以0.4。值为概率单位，例如0.060表示该区间平均下降约6个百分点。Recipient C表示把T的排名转移给C；recipient T表示把C的排名转移给T。负下降保留，不做截断或按原始分数归一化。

| 队列 | 被测试模型 | 自身排名 | 对方排名 | 随机排名 | 幅值排名 |
|---|---|---:|---:|---:|---:|
| PTB-XL | C | 0.1073 | 0.0596 | 0.0134 | 0.0775 |
| PTB-XL | T | 0.1094 | 0.0678 | 0.0171 | 0.0944 |
| Chapman–Shaoxing | C | 0.0983 | 0.0604 | 0.0156 | 0.0691 |
| Chapman–Shaoxing | T | 0.1128 | 0.0811 | 0.0196 | 0.0771 |
| Georgia | C | 0.0919 | 0.0602 | 0.0124 | 0.0630 |
| Georgia | T | 0.1080 | 0.0591 | 0.0136 | 0.0622 |

六个队列×方向的cross AOPC均为正；cross−random均为正且名义95%区间不含0，范围0.0448–0.0614。与此同时，cross−own均为负且区间不含0，范围−0.0489至−0.0317。**对方排名能找到部分敏感区域，但不能等同于自身排名。**

六个方向中没有一个显示cross显著优于幅值对照。PTB两方向反而更弱：C的cross−amplitude为−0.0179 [−0.0260, −0.0093]，T为−0.0265 [−0.0397, −0.0137]。这限制了“学到了相同判别规则”的解释；不能只展示高于随机的曲线而省略幅值对照。完整点估计、配对区间、按类结果、log-odds分数和另一种替换方式见机器生成的完整报告（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/RESULTS.md`）、summary.json（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/summary.json`）和curves.csv（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/curves.csv`）。

双向交叉遮挡（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/reciprocal_occlusion.png`）

## 类别反例和敏感性分析

不能将四类平均结果推广到每个类别。下表为主分析各真实类别的cross概率AOPC；负值表示遮挡后该类概率平均上升。

| 队列 | 被测试模型 | Normal | CD | STTC | HYP |
|---|---|---:|---:|---:|---:|
| PTB-XL | C | 0.1031 | −0.0124 | 0.1386 | 0.0090 |
| PTB-XL | T | 0.0838 | −0.0105 | 0.1815 | 0.0165 |
| Chapman–Shaoxing | C | 0.1217 | −0.0161 | 0.1475 | −0.0116 |
| Chapman–Shaoxing | T | 0.0999 | −0.0141 | 0.2272 | 0.0113 |
| Georgia | C | 0.1053 | 0.0009 | 0.1283 | 0.0064 |
| Georgia | T | 0.0709 | −0.0019 | 0.1523 | 0.0151 |

Normal/STTC在六个方向都有正向下降，支撑了总体结果。CD在PTB和Chapman双方向的cross均为负，名义95%区间均不含0；例如Chapman C为−0.0161 [−0.0240, −0.0089]。Georgia CD区间跨0。Chapman HYP还出现方向差异：C为−0.0116 [−0.0184, −0.0047]，T为0.0113 [0.0025, 0.0201]。因此不能声称四类都共享同样的支持性判别证据。cross−random为正也不必然意味着cross本身造成下降。

“未优于幅值对照”需要限定在上述主分析：改用log-odds下降时，Chapman双方向的插值cross−amplitude为正且区间不含0；改用均值替换的概率下降时，Chapman C和Georgia C也出现正优势。不同分数尺度或扰动方式下的幅值对照结论不完全一致，应一并报告，而不是挑选最有利于“冗余”假设的设置。

## 归因可靠性与解释边界

- 主运行6,144组IG中6,142组达到 `abs(sumIG−scoreDelta) ≤ 0.01+0.01abs(scoreDelta)`。PTB失败位于零基线/C/STTC/`ptbxl/2293`；Chapman失败位于均值基线/T/CD/`ecg-arrhythmia/10/105/JS09935`。两条均保留并标记。逐项剔除相关失败后，已复核的主要相似度和交叉遮挡均值变化很小，方向不变。
- 固定审核子集每队列64项加倍积分步数检查，原始有符号IG的相对L1误差中位数约0.0075–0.0079、95分位约0.0135–0.0160。梯度重复性、batch独立性、普通/梯度前向一致性和方向有限差分诊断均保存于 `audit.json`。12项独立数值单元测试通过。
- 每队列、每模型16条固定记录的参数随机化检查：随机参数与训练后模型的**绝对图Spearman仍有0.50–0.83**，而有符号导联–patch cosine接近0。这说明绝对热图可能保留大量由输入及架构诱导的位置结构，不能将其全部归为学习到的类别证据。这里只检查一次随机初始化，结果是诊断而非普遍定论。
- 均值/零基线的绝对图Spearman为0.84–0.89；换用4条固定训练ECG并平均有符号IG后，审核子集与均值基线的相关仅约0.41–0.52。有符号cosine约0.39–0.54，提示参考选择仍影响解释。四条参考并不代表完整生理分布。
- 遮挡对照匹配了patch数量，未匹配连续区间几何或移除的信号幅度；替换也可能产生分布外波形。因此这些是给定扰动下的模型响应，不是临床因果证据。
- 本分析比较两个独立重训练的模型，不能据此断言完整CNN→Transformer模型内的两个模块冗余。仅一个训练seed，且三个测试队列此前已用于开发观察，属于探索性结果。

## 结果与复现

- [方法与运行命令](README.md)、[唯一分析主程序](analyze.py)、[Bash/Slurm入口](run.slurm)。主运行使用 `--max-steps 1024`；复现计算请使用新run ID。
- 完整运行目录（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1`）：抽样记录、原始IG、输入、遮挡数组、完整指标/区间、checkpoint/数据/源码哈希、环境、状态和日志。
- 结果manifest（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/manifest.json`）绑定结果字节。报告修订记录（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/report_revisions/20261208T063136201003Z/provenance.json`）保存旧报告/旧manifest和报告生成源码；报告重算不改变任何推理数组。
- 独立审计（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/independent_main_audit.json`）通过：62个manifest文件、33个报告重算前后不变的推理/源码/诊断文件、1,140个指标点估计、主要配对区间、原始IG聚合及endpoint completeness均已独立重建。五张PNG已逐一查看布局、标签、图例和色标。
- 独立科学复核（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/scientific_review.md`）列出全部类别反例、四种评分/替换组合和幅值对照敏感性。审计简版（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/independent_main_audit_summary.json`）便于快速复核；完整审计的类别样本数元数据更正及原副本保留于 `logs/`，所有均值和区间不变。
- IG相似度分布（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/attribution_similarity.png`）；固定哈希选择的四类示例：PTB（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_test.png`）、Chapman（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_chapman_shaoxing.png`）、Georgia（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/ig_overlap_v1/figures/input_ig_examples_georgia.png`）。示例包括错误预测，不按图像相似程度挑选；各图另有PDF版。
- `logs/`保留开发、两次pilot、失败/重试、主作业、报告修订、同步及独立审计记录。原270文件冻结实验包通过校验，原checkpoint和训练结果未变。
