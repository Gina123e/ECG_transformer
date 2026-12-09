# 四类、12 导联的跨数据集信号分布

本任务沿用 `/work/11260/jiafeng24/ML.course/transformer.EEG/` 的数据和既有四类分类口径。主程序为 `1_data_check/4_plot_signal_distributions.py`，可复现 Bash/Slurm 入口为 `1_data_check/4_plot_signal_distributions.slurm`。本地代码副本位于当前目录。

## 要回答的问题

比较三个来源中，同一类别、同一导联的标准化幅值边际分布，即 `P(z_lead | class, dataset)`。这不是随机展示若干波形，也不是把没有心拍对齐的记录逐时间点直接平均。

主图每行一个导联，每列一个类别；蓝色 PTB-XL、橙色 Chapman-Shaoxing、绿色 Georgia。另提供每类 12 导联放大图。横轴是复用 PTB-XL 训练统计量后的 z-score（不是 mV）；纵轴是概率密度，不是病例数。曲线高低不能直接解释为某数据集患病率更高。类别比例另用独立图展示。

## 输入与纳入范围

原始输入只读：`data_normalized_500hz/{ptbxl_train,ptbxl_validation,ptbxl_test,external1_ecg_arrhythmia,external2_georgia}/signals.npy`，通过 offsets 逐记录读取。所有数组已经使用同一组 PTB-XL train（fold 1–8）的逐导联均值/标准差，不重新拟合、不逐数据集重复标准化、不额外滤波或重采样。

固定统计量指纹：`3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`。

四类为项目已经使用的 `Normal / CD / STTC / HYP`，对应冻结 BenchMD 标签 0/1/3/6。不要用本图重新解释或修改这些单标签的定义；共病记录沿用项目已保存的单标签选择，不重新分配。

| 来源 | 四类记录数 | 选择依据 |
| --- | ---: | --- |
| PTB-XL | 17,789 | 现有 train/validation/test.npz 的标签、record_id 和 original_index，只读取 NPZ 元数据，波形仍从原始完整标准化 NPY 读取 |
| Chapman-Shaoxing | 8,795 | 复用 `3_benchmarking/resnet/results/seed42/chapman_shaoxing_cohort.json` 中已验证的四类成员 |
| Georgia | 8,486 | 复用 `georgia_cohort.json` 的主分析成员，排除原先已明确的58条七类指示全零记录 |
| 总计 | 35,070 | 不进行波形或记录抽样 |

PTB-XL 合并 train/validation/test 只用于本次全体分布描述，不改动原划分、不训练或选模。另提供只以 PTB-XL train 为参照的图和分集合统计。

`external1_ecg_arrhythmia` 内有45,055条可用记录，是比 Chapman-Shaoxing 标签参考集更大的合集。没有冻结参考标签的34,808条记录不擅自赋类，其余类外记录也不纳入；这些记录不能全部声称是本图的Chapman cohort。Georgia以及其他所有排除均保留原始数据，`external_exclusions.csv` 记录现有筛选原因。此前103条 quarantine 记录没有可用标准化波形，不在本次输入之内。

## 统计方法

对每条入选记录、每个导联，使用其所有已保存的有效时间点建立直方图。先除以该记录的时间点数，再在同一个数据集/类别内平均，最后除以 bin 宽度得到密度。

这对应先等概率选择一条记录，再在该记录内等概率选择一个时间点。因此每条记录权重相同，较长记录不会额外放大贡献。**不是每位患者等权**：PTB-XL 中一个患者可能有多条记录。没有独立抽取波形点，也没有生成额外测试作业。

- 完整直方图区间：`[-24,24)`，bin 宽度0.05，另有两端溢出桶保存所有区间外质量。
- 图中显示 `[-6,6]`，不按可见范围重新归一化；图外概率、极值和溢出概率保存在CSV中。
- 连线为直方图bin中心的密度连接，不进行KDE或平滑。
- 精确记录等权与时间点等权均值、标准差，以及极值和图外概率均在同一次读取中计算。完整直方图计数保存在NPZ，可重画全范围。
- 同一次读取计算前2500个点（5秒）的敏感性结果，便于对照当前模型实际输入。主分析仍使用完整已保存记录。
- 保存每条记录的逐导联 mean/std/RMS，不导出原始波形副本。
- `amplitude_shift_descriptive.csv` 是固定bin定义下的直方图total variation，仅为描述性距离，不是显著性检验或因果判断。

幅值分布会丢失时间顺序及导联间依赖。同样的幅值分布可以对应不同节律/形态；分布差异也可能来自病例组成、设备、噪声或标签口径等因素。此图不能单独证明是哪种因素造成外部模型性能下降。

## 输出

远端结果位置：`1_data_check/signal_distributions_500hz/run_<job_id>/`。

| 文件 | 内容 |
| --- | --- |
| `overview_full_duration.png` | 12导联×4类别、三个数据集的总图 |
| `class_Normal.png`、`class_CD.png`、`class_STTC.png`、`class_HYP.png` | 每个类别的12导联放大图 |
| `class_proportions.png` | 三个入选cohort的类别比例及记录数 |
| `overview_first_5s.png` | 前5秒敏感性对照 |
| `overview_full_duration_train_reference.png` | 只以PTB-XL train为参照 |
| `ecg_signal_distributions.pdf` | 以上8页矢量图 |
| `distribution_summary.csv`、`class_counts.csv` | 全导联、全类别统计及数量 |
| `distributions.npz` | 两种时长、六种集合口径的完整直方图和统计量 |
| `record_features.npz` | 全记录逐导联统计量；不含原始波形 |
| `included_records.csv`、`external_exclusions.csv`、`cohort_audit.json` | 纳入和排除依据 |
| `provenance.json`、`run_status.json`、`execution.log` | 输入来源、代码/结果校验和、环境、进度和完成状态 |

## 运行与复现

单节点、单任务、4个请求CPU，无GPU，最长45分钟；数值库线程固定1。使用现有 `mosaic` Python环境，不安装或修改环境。每个作业输出到独立job目录，已有聚合结果不被重新计算覆盖。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
sbatch 1_data_check/4_plot_signal_distributions.slurm
```

只从保存的统计量重新画图，不重新读原始波形：

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
  1_data_check/4_plot_signal_distributions.py \
  --project-root /work/11260/jiafeng24/ML.course/transformer.EEG \
  --output-dir 1_data_check/signal_distributions_500hz/run_3646354 \
  --render-only
```

首次提交作业号：`3646354`。Slurm日志：`1_data_check/normalization_input_audit/distributions_3646354.log`、`.err`。程序在计算节点运行，没有使用或中断已有GPU训练分配。

## 验证策略

复用已完成标准化及已保存cohort；不重复遍历全波形求SHA256，不另做完整有限值扫描。实际用于统计的记录在正常读取时检查有限值、记录ID/索引和长度；检查标签顺序、共同stats_id及导联顺序。统计结束验证每个lead的直方图质量、全时间点计数、等记录权重和、前5秒点数、PTB三个split与合并数量一致，外部四类数量与既有主分析一致。随后检查Slurm终态、程序完成标记、实际图片及PDF页面。

本地初始访问和失败重试日志：`logs/distribution_plot_session_2026-12-05.log`。包括远端路径不能本地读取、错误SSH别名、沙箱网络限制和macOS pycache路径错误及相应恢复；生产计算错误和重试也须保留。

## 已完成结果与验收（2026-12-05）

作业3646354：COMPLETED，退出0:0，耗时00:03:02，节点c304-006；程序UTC开始22:48:26、结束22:51:26。共35070条记录：PTB-XL合并train/validation/test 17789条，Chapman 8795条，Georgia 8486条；没有随机抽样。所有运行内计数、直方图质量、权重及cohort一致性检查通过。

| 数据集 | Normal | CD | STTC | HYP |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL | 11518 | 1732 | 2080 | 2459 |
| Chapman | 5616 | 1145 | 1239 | 795 |
| Georgia | 3641 | 1137 | 2225 | 1483 |

已下载到本地 `results/signal_distributions_500hz/run_3646354/`，逐个验证run_status.json所列16个产物SHA256全部相符。PDF共8页，全部渲染并目视检查，坐标、图例、页边距正常。远端Slurm输出及空错误日志已保存到本地logs目录。

描述性观察：CD类别V4/V5的Chapman分布中心峰较低、附近分布更宽；Georgia的Normal占比42.9%，PTB-XL为64.7%、Chapman为63.9%。前者是按类别条件化的幅值分布差异，后者是当前入选cohort类别比例差异。仅凭这些图不能归因于设备或人群，也不能评价节律、时间形态或模型性能。全部类别图和对照图见8页PDF。
