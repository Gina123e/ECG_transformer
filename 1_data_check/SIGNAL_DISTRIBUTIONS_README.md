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

## 合并长图修订（2026-12-05）

用户要求每行合并并拉长。采用每导联一个连续横轴、叠加四类（线型）及三数据集（颜色），图尺寸30×24英寸，12行。幅值显示范围扩展至[-24,24]，仍是幅值概率密度而非时间波形。新增线性纵轴和对数纵轴两版；对数版显示1e-8～10，零密度留空。超出横轴范围的点保存在原overflow统计；没有宣称显示极端值的确切位置。所有统计复用原distributions.npz，原8页PDF和总图保持不变。

复现提交（已提交作业3646368）：
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --merged-only
```

新输出：merged_12leads_wide.png、merged_12leads_wide_log.png、ecg_distributions_merged_wide.pdf（2页）、merged_render_status.json。本地最初尝试因沙箱不支持进程替换、运行环境缺少matplotlib而失败，日志保存在logs/merged_render.log；未安装新依赖，改用已有远端mosaic环境。原生产代码快照另存4_plot_signal_distributions_original.py。

修订验收：作业3646368绘图结束UTC 22:56:35，退出0，约7秒。3个新产物下载SHA256全部一致；2页PDF已渲染目视检查。各数据集×类别×导联中，范围外等记录权重概率最大约0.04857%；该值不等于截断删除比例，原统计仍保留这些值。

## 用户纠正：横轴应为时间，前10秒条带（2026-12-05）

之前两版幅值分布图不是用户所需。本次按用户确认从记录起点展示10秒，不做R峰/心跳对齐；每类别一张12行长图，三数据集按颜色叠加。每个时间点跨所有记录求10%、50%、90%分位数，线为中位数，阴影为10%～90%范围（非置信区间）。复用原35070条cohort，不抽样，500Hz前5000点（时间0～9.998秒，轴至10秒），不平滑、不重新归一化。若记录短于10秒，只纳入其已有时间点，末尾不补零、不插值；每个时间点有效记录数保存在NPZ，短记录数量保存CSV。未对齐心跳，所以汇总中位数可能平坦；不能将其当作单个患者的典型ECG。

仍使用一个主程序及已有Slurm资源配置；作业3646375：
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --time-bands
```

输出time_bands_10s_{Normal,CD,STTC,HYP}.png、4页ecg_time_bands_10s.pdf、time_bands_10s.npz、time_bands_10s_counts.csv、time_bands_10s_status.json；日志normalization_input_audit/distributions_3646375.{log,err}。读取原记录时验证ID、导联顺序、采样率、stats_id和有限值，统计检查各时间点有效人数大于0和分位数单调性。

时间条带验收：作业3646375 COMPLETED，exit0:0，耗时00:04:06，结束UTC 2026-12-05T23:05:12。全部35070条纳入；Georgia短于10秒49条（Normal24、CD2、STTC12、HYP11），末采样点有效35021条。下载7个产物SHA256一致；分位数数组形状(3,4,3,5000,12)、有限值、时间端点和人数检查通过；4页PDF全部渲染目视检查通过。

## 最明显单图选择

按用户要求从已有时间条带选择一个类别/导联。对4类×12导联×3数据集配对共144种组合，计算10%、50%、90%分位数在5000个时间点的绝对差平均值（原z-score单位，所有时间点及三分位数等权）；取最大者。该指标是条带差异的描述性排序，不代表完整信号分布距离或统计显著性。

最大为CD/V4，Chapman–Georgia，平均差约0.43083；保留三个数据集同时显示，阴影及中位数定义不变。复用time_bands_10s.npz，不重新读原始波形。输出largest_time_band_difference.png/.pdf、time_band_difference_ranking.csv、focus_bands_status.json。

作业3646388复现：
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --focus-bands
```

执行补充：3646388因资源持续排队，先缩短TimeLimit为2分钟仍未运行，随后取消本次排队作业；最终用1线程、无GPU的render_focus_band.sh从已保存统计文件绘制，退出0，用时约2秒。复现：bash 1_data_check/render_focus_band.sh。日志normalization_input_audit/focus_render_direct.log。两个图片/PDF校验和均通过，PDF渲染目视检查通过。CD/V4平均条带宽度：PTB-XL 1.45、Chapman 2.33、Georgia 1.10，单位z-score。

高清简洁版：按用户要求标题为lead V4 — CD (conduction disturbance)，轴为time (seconds)、normalized ECG，仅保留数据集名称图例；移除副标题、样本数、条带宽度和全部脚注。输出lead_V4_CD_high_resolution.png（10200×3900，600dpi）及同名矢量PDF；复用render_focus_band.sh，退出0，原统计及原图片不变。2个产物SHA256检查通过，PDF渲染目视检查通过。
