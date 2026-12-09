# Conference-paper figure titles and captions

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../provenance/REPRODUCIBILITY.md)。

Prepared 2026-12-08 from the frozen analysis tables, `REPORT.md`, and `PLAN.md`. These captions accompany the `_paper` PNG/PDF files. Figure titles and explanatory notes belong outside the image; panel headings, axis labels, legends, and sample counts remain inside it. English text can be pasted directly into a manuscript; the Chinese text provides the corresponding explanation.

All figures describe the fixed V2 seed44, epoch11 ECG classifier with four frozen evaluation labels (Normal, CD, STTC, and HYP). No predictions, labels, subgroup estimates, or confidence intervals were changed for this presentation revision. Figures use the primary cohorts: PTB-XL fold10 (1,798 records), Chapman/Shaoxing (8,795 records), and Georgia (8,486 records). The separate Georgia sensitivity cohort is not shown. The captions are written to stand alone, so repeated methodological details are intentional. Numbering can be changed to match the manuscript.

## 01 Cohort confusion

**Title:** Class-wise prediction errors across internal and external ECG cohorts

**Caption:** Confusion matrices for the fixed four-class ECG classifier on the (1) PTB-XL internal test cohort (1,798 records), (2) Chapman/Shaoxing external cohort (8,795 records), and (3) Georgia primary external cohort (8,486 records). Rows indicate frozen reference labels and columns indicate predicted labels. Each cell reports the record count and the percentage within its reference-label row; color represents the same row percentage on a common 0–100% scale. Rows with no reference-label support, if present, are marked NA. The Normal→STTC and HYP→STTC error directions recur across all three cohorts. “Normal” denotes the frozen evaluation label and does not establish clinical normality when the original record has additional positive diagnosis indicators. Cross-cohort differences are descriptive and may reflect case mix and label distributions.

**中文标题：** 内部与外部 ECG 队列的逐类预测错误

**中文说明：** 从左到右为固定四分类模型在 PTB-XL 内部测试集（1,798 条）、Chapman/Shaoxing 外部测试集（8,795 条）和 Georgia 主分析外部测试集（8,486 条）的混淆矩阵。行表示冻结参考标签，列表示预测标签。每格同时显示记录数和该真实类别内的行百分比，颜色使用统一的 0–100% 标度；没有真实类别支持的行标为 NA。三个队列中均反复出现 Normal→STTC 和 HYP→STTC。Normal 是冻结评估标签；原始记录可能同时存在其他阳性诊断，不能据此视为临床正常。队列差异可能涉及病例构成和标签分布，属于描述性比较。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/01_cohort_confusion_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/01_cohort_confusion_paper.pdf`）

## 02 Age error rate

**Title:** Classification error rates across age groups

**Caption:** Age-stratified error rates of the fixed four-class ECG classifier in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Subgroup labels give the number of records. Points show the fraction of incorrect frozen-label predictions; horizontal bars show 95% percentile confidence intervals from 1,000 bootstrap resamples of the complete eligible cohort, with subgroup membership applied after resampling. PTB-XL resampling uses patient clusters; external-cohort resampling uses records. Hollow points indicate fewer than 50 records. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are omitted; a displayed group with n=0 has no point estimate. The PTB-XL privacy-coded ages representing >89 years are included in the ≥80 group. Georgia's 58 records with missing age remain in a separate group. Overall error increases across the observed age groups, but differences in class composition preclude a causal interpretation of age.

**中文标题：** 不同年龄组的分类错误率

**中文说明：** 从左到右为固定四分类模型在 PTB-XL、Chapman/Shaoxing 和 Georgia 主队列中的年龄分组错误率，组名旁标出记录数。点表示相对于冻结标签的错误比例，横线表示 1,000 次 bootstrap 的 95% 百分位置信区间。每次先对完整合格队列重采样，再应用分组；PTB 按患者整簇抽样，外部队列按记录抽样。N<50 用空心点；未定义的估计，以及有效重复不足 95% 的区间不显示；N=0 的组没有估计点。PTB 中表示 >89 岁的隐私年龄编码归入 ≥80 组，Georgia 的 58 条年龄缺失记录单列。总体错误率随年龄组上升，但各组类别构成不同，不能将差异直接归因于年龄。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/02_age_error_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/02_age_error_paper.pdf`）

## 03 Age-specific recall

**Title:** Class-specific recall across age groups

**Caption:** Recall for the Normal, CD, STTC, and HYP frozen reference classes across age groups in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Each point is the correctly classified fraction among records of the corresponding reference class within an age group; subgroup labels report total records, not class-specific support. Horizontal bars are 95% percentile confidence intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB-XL and records for the external cohorts. Hollow points indicate fewer than 50 subgroup records or fewer than 20 records of the corresponding reference class. Recall with zero class support is undefined and omitted, as are intervals with fewer than 95% valid bootstrap replicates. Empty groups have no estimates. PTB-XL privacy-coded ages representing >89 years enter the ≥80 group; missing ages are reported separately. These unadjusted comparisons describe class-specific associations with age group.

**中文标题：** 不同年龄组的逐类召回率

**中文说明：** 从左到右展示 PTB-XL、Chapman/Shaoxing 和 Georgia 主队列中 Normal、CD、STTC、HYP 的年龄分组召回率。每个点的分母为该年龄组中对应真实类别的记录数，组名旁的 N 则为整组记录数。横线为 1,000 次完整队列 bootstrap 的 95% 百分位区间；PTB 按患者整簇抽样，外部按记录抽样。整组 N<50 或对应类别支持数<20 时用空心点。类别支持为零时召回率未定义、不绘点；有效重复不足 95% 的区间不显示；空组没有估计。PTB 中表示 >89 岁的隐私年龄编码归入 ≥80 组，缺失年龄单列。本图为未经混杂因素调整的分组关联。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/03_age_recall_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/03_age_recall_paper.pdf`）

## 04 Recorded-sex error rate

**Title:** Classification error rates by recorded sex

**Caption:** Error rates of the fixed four-class ECG classifier by recorded sex in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Subgroup labels report record counts; points show the fraction of predictions that disagree with the frozen reference label. Horizontal bars represent 95% percentile confidence intervals from 1,000 bootstrap resamples of each complete cohort, using patient clusters for PTB-XL and records for the external cohorts. Hollow points denote groups with fewer than 50 records. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are omitted. Recorded sex is complete in these cohorts; categories labeled Unknown have n=0 and no estimate. These are unadjusted comparisons across recorded metadata categories, and differences in case mix may contribute to the observed error rates. The direction of the female–male difference is not consistent across all three cohorts.

**中文标题：** 按记录性别分组的分类错误率

**中文说明：** 从左到右展示固定四分类模型在 PTB-XL、Chapman/Shaoxing 和 Georgia 主队列中的性别分组错误率。组名旁为记录数，点表示预测与冻结参考标签不一致的比例，横线为 1,000 次完整队列 bootstrap 的 95% 百分位置信区间；PTB 按患者整簇抽样，外部按记录抽样。N<50 用空心点，未定义估计及有效重复不足 95% 的区间不显示。三个队列的记录性别完整，Unknown（未知/缺失）类别的 N=0、没有估计点。本图未经病例构成等因素调整，女性与男性错误率差的方向在三个队列中并不完全一致。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/04_sex_error_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/04_sex_error_paper.pdf`）

## 05 Recorded-sex recall

**Title:** Class-specific recall by recorded sex

**Caption:** Recall of the fixed four-class ECG classifier by recorded sex in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. Colors identify the frozen reference classes Normal, CD, STTC, and HYP. Each point uses the corresponding true-class count as its denominator, whereas subgroup labels show the total number of records. Bars show 95% percentile confidence intervals from 1,000 complete-cohort bootstrap resamples with patient clusters for PTB-XL and records for the external cohorts. Hollow points indicate fewer than 50 subgroup records or fewer than 20 records of the corresponding reference class. Zero-support recall and intervals with fewer than 95% valid bootstrap replicates are omitted. Recorded sex is complete; categories labeled Unknown have n=0 and no estimates. The comparisons describe class-specific performance within recorded sex categories without adjustment for other patient or acquisition characteristics.

**中文标题：** 按记录性别分组的逐类召回率

**中文说明：** 从左到右展示固定四分类模型在 PTB-XL、Chapman/Shaoxing 和 Georgia 主队列中的性别分组召回率，颜色分别表示 Normal、CD、STTC、HYP。每个点以组内对应真实类别的记录数为分母，组名旁的 N 为整组记录数。横线为 1,000 次完整队列 bootstrap 的 95% 百分位区间；PTB 按患者整簇、外部按记录抽样。整组 N<50 或类别支持数<20 用空心点。类别支持为零的召回率及有效重复不足 95% 的区间不显示。记录性别完整，因此 Unknown（未知/缺失）为 N=0、没有估计。本图未对其他人口学或采集因素进行调整。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/05_sex_recall_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/05_sex_recall_paper.pdf`）

## 06 Artifact annotations

**Title:** Classification performance by record-level artifact annotation in PTB-XL

**Caption:** Performance of the fixed four-class ECG classifier in the PTB-XL internal test cohort, comparing records without artifact annotations (n=1,393) with artifact-annotated records (n=405). The four panels, arranged from left to right, show (1) overall error rate, (2) class-specific recall, (3) the confusion matrix without artifact annotation, and (4) the confusion matrix with artifact annotation. A record is artifact-annotated when at least one of the baseline-drift, static-noise, burst-noise, or electrode-problem fields is nonempty. Points show estimates and bars show 95% percentile intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow points indicate fewer than 50 subgroup records or fewer than 20 corresponding true-class records. Undefined estimates and intervals with fewer than 95% valid replicates are omitted. Confusion-matrix cells show counts and percentages within each frozen reference-label row. Absence of an annotation does not establish a clean signal, and record-level artifacts may lie outside the model's first-five-second input. These descriptive comparisons do not isolate an effect of signal quality.

**中文标题：** PTB-XL 中按记录级伪迹标注分组的分类表现

**中文说明：** 比较固定四分类模型在 PTB-XL 内部测试集中无伪迹标注的 1,393 条记录和有标注的 405 条记录上的表现。四个面板从左到右依次为：（1）总体错误率，（2）逐类召回率，（3）无伪迹标注组混淆矩阵，（4）有伪迹标注组混淆矩阵。基线漂移、静态噪声、突发噪声或电极问题任一字段非空，即归为有标注。点为估计，横线为对完整队列进行 1,000 次患者整簇 bootstrap 所得的 95% 百分位区间。整组 N<50 或对应真实类别支持数<20 用空心点；未定义估计及有效重复不足 95% 的区间不显示。混淆矩阵每格给出计数及冻结真实类别内的行百分比。无标注不代表信号干净，记录级伪迹也可能位于模型使用的前 5 秒之外，因此本图不能单独识别信号质量的因果作用。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/06_quality_annotations_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/06_quality_annotations_paper.pdf`）

## 07 Site codes

**Title:** Classification performance across PTB-XL acquisition-site codes

**Caption:** Overall error rate (1) and class-specific recall (2) of the fixed four-class ECG classifier for PTB-XL test-set site codes with at least 100 records. Raw site codes are retained and ordered by descending sample size, with code as a tie-breaker; labels report record counts. Points show estimates and bars show 95% percentile confidence intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow recall markers denote fewer than 20 records of the corresponding reference class; zero-support recall and intervals with fewer than 95% valid replicates are omitted. The dashed line is the overall PTB-XL test error rate (41.21%), which includes each displayed subgroup as well as smaller and missing-site groups. Smaller groups remain in the result tables. Site codes are pseudonymous identifiers, and observed differences may reflect class composition and other patient or acquisition characteristics rather than an isolated site effect.

**中文标题：** PTB-XL 不同采集站点代码的分类表现

**中文说明：** 面板（1）为总体错误率，面板（2）为逐类召回率，仅展示 PTB-XL 测试集中 N≥100 的站点组。保留原始站点代码，按记录数从多到少排列，数量相同时按代码排序；组名旁标出 N。点为估计，横线为对完整测试队列进行 1,000 次患者整簇 bootstrap 得到的 95% 百分位区间。对应真实类别支持数<20 的召回率用空心点，支持数为零的召回率和有效重复不足 95% 的区间不显示。虚线为 PTB 总体错误率 41.21%，总体同时包含各展示组、小组及站点缺失记录。小组结果保留在统计表中。站点代码为伪匿名标识，观察差异可能与类别构成、人口学或其他采集因素有关，不能单独归因于站点。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/07_site_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/07_site_paper.pdf`）

## 08 Device codes

**Title:** Classification performance across PTB-XL acquisition-device codes

**Caption:** Overall error rate (1) and class-specific recall (2) of the fixed four-class ECG classifier for PTB-XL test-set device codes with at least 100 records. Device categories retain their original metadata codes and are ordered by descending record count, with code as a tie-breaker. Points denote estimates; bars are 95% percentile confidence intervals from 1,000 whole-cohort patient-cluster bootstrap resamples. Hollow recall markers indicate fewer than 20 corresponding true-class records. Recall with zero class support and intervals with fewer than 95% valid replicates are omitted. The dashed line indicates the overall PTB-XL test error rate (41.21%), including each displayed subgroup and the smaller device groups retained in the tables. The categories are metadata codes and are not consolidated into inferred hardware families. Error differences are unadjusted associations that may reflect class composition and other patient or acquisition characteristics; they do not establish that a device causes poorer performance.

**中文标题：** PTB-XL 不同采集设备代码的分类表现

**中文说明：** 面板（1）为总体错误率，面板（2）为逐类召回率，仅展示 PTB-XL 测试集中 N≥100 的设备组。保留元数据原始设备代码，按记录数从多到少排列，数量相同时按代码排序。点为估计，横线为对完整队列进行 1,000 次患者整簇 bootstrap 所得的 95% 百分位区间。对应真实类别支持数<20 的召回率用空心点；支持数为零的召回率及有效重复不足 95% 的区间不显示。虚线为 PTB 总体错误率 41.21%，包含每个展示组及保留在表格中的小设备组。没有将设备代码合并成推测的硬件类别。观察差异未经混杂调整，可能与类别构成、人口学或其他采集因素有关，不能认定设备导致性能下降。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/08_device_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/08_device_paper.pdf`）

## 09 Target-label multiplicity

**Title:** Classification error rates by original target-label multiplicity

**Caption:** Error rates of the fixed four-class ECG classifier stratified by the number of positive original target indicators in (1) PTB-XL, (2) Chapman/Shaoxing, and (3) the Georgia primary cohort. “One target” denotes exactly one positive indicator among Normal, CD, STTC, and HYP; “≥2 targets” denotes at least two among these four, not among all seven original diagnosis indicators. Frozen single-label evaluation and predictions remain unchanged. Points show error rates; bars are 95% percentile confidence intervals from 1,000 whole-cohort bootstrap resamples, using patient clusters for PTB-XL and records for the external cohorts. Hollow points denote fewer than 50 subgroup records. Undefined estimates and intervals with fewer than 95% valid replicates are omitted; zero-record groups have no estimate. Higher errors in multi-target records are compatible with ambiguity introduced by single-label compression and differences in case mix. They do not prove annotation error or justify counting alternative-positive predictions as correct.

**中文标题：** 按原始目标标签数量分组的分类错误率

**中文说明：** 从左到右展示 PTB-XL、Chapman/Shaoxing 和 Georgia 主队列中按原始阳性目标数量分组的错误率。“单目标”指 Normal、CD、STTC、HYP 四个目标中恰好一个阳性，“多目标”指这四个目标中至少两个阳性，并非原始七类中的任意两个。冻结单标签评估和预测保持不变。点为错误率，横线为 1,000 次完整队列 bootstrap 的 95% 百分位区间；PTB 按患者整簇抽样，外部按记录抽样。N<50 用空心点；未定义估计及有效重复不足 95% 的区间不显示；空组没有估计点。多目标记录的较高错误率可能涉及单标签压缩及病例构成差异，不能据此认定标注错误，也不能将预测另一阳性目标的记录直接改判正确。本图只展示错误率，不展示 Macro-F1。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/09_label_multiplicity_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/09_label_multiplicity_paper.pdf`）

## 10 Failure-mode evidence

**Title:** Recurring classification errors, label overlap, and class-distribution differences

**Caption:** Results for the fixed V2 model (seed 44, epoch 11). (1) Normal→STTC and HYP→STTC errors as percentages of their respective frozen true classes in PTB-XL (n=1,798), Chapman–Shaoxing (n=8,795), and Georgia (primary cohort, n=8,486). Error bars show existing 95% percentile intervals from 1,000 bootstrap resamples, using patients for PTB-XL and records for the external cohorts. (2) Within each directed error group, the percentage of records whose original target indicators also include STTC; in-bar annotations give the positive count divided by the number of errors in that direction. These are descriptive proportions without newly estimated intervals. (3) Frozen single-label class proportions in the PTB-XL training set (n=14,204) and three test cohorts. Normal denotes the benchmark label and does not necessarily establish clinical normality. Label overlap and class-distribution differences provide context for the errors; their causal contributions are not established.

**中文标题：** 重复分类错误、标签重叠与类别分布差异

**中文说明：** 三个面板横向排列：（1）Normal→STTC和HYP→STTC在三个测试集中的定向错误率，分母为各自冻结真实类别的记录数，误差线直接复用已有95% bootstrap区间；（2）这些错误中，STTC本来也是原始阳性目标的比例，条内标注为“原本STTC阳性的错误数/该方向错误数”，仅作描述性计数、不新增置信区间；（3）PTB训练集及三个测试集的四分类占比。前两面板的两种颜色表示两种错误方向，第三面板另用四种颜色表示类别。图支持讨论单标签压缩和类别分布变化，不能据此确定因果原因；Normal为基准标签，不代表已确认临床正常。

**Image files:** PNG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/10_failure_modes_evidence_paper.png`） · PDF（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/10_failure_modes_evidence_paper.pdf`） · SVG（外部 artifact，未随 Git 发布：`subgroup_analysis/figures/10_failure_modes_evidence_paper.svg`）

## Removed in-image notes: reusable wording

**English:** Points indicate subgroup estimates, and bars indicate 95% percentile confidence intervals from 1,000 bootstrap resamples. PTB-XL resampling is performed at the patient-cluster level; external-cohort resampling is performed at the record level. Hollow markers indicate subgroup N<50 or, for class-specific recall, true-class support<20. Undefined estimates and intervals with fewer than 95% valid bootstrap replicates are not displayed. Empty groups have no estimates. PTB-XL privacy-coded ages representing >89 years are included in the ≥80 group. Intervals describe sampling uncertainty for the fixed model; these exploratory comparisons are not adjusted for multiple comparisons.

**中文：** 点表示分组估计，横线表示 1,000 次 bootstrap 的 95% 百分位置信区间；PTB-XL 按患者整簇抽样，外部队列按记录抽样。空心点表示整组 N<50，或逐类召回率的真实类别支持数<20。未定义的估计及有效 bootstrap 重复不足 95% 的区间不显示，空组不绘估计点。PTB-XL 中表示 >89 岁的隐私年龄编码归入 ≥80 组。区间描述固定模型的抽样不确定性，这些探索性比较未作多重比较校正。

The figure-specific captions above include the relevant qualifications. This final paragraph is a reusable note, not an additional image footer.
