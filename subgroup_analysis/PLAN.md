# Required error and subgroup analysis：实施计划

日期：2026-12-08。状态：**分组方案已确认；按用户要求集中于 `subgroup_analysis/`，尚未执行分组性能计算**。

将四个维度组织为三个工作包：人口学（age group + sex）、信号质量（signal quality）、采集来源（site + device）。本计划复用已完成的元数据审计、固定模型和预测缓存，先回答“在哪些组、哪些类别上容易出错”，再解释反复出现的错误。既有总体测试结果已经存在；本文件是分组分析前的方法约定，不宣称前瞻性预注册。

## 固定分析对象与准备步骤

- 主模型：当前 `model/configs/best_hyperpara.selection.json` 指定的 V2 seed44；来源 run 为 `model/runs/main_v2/main_v2_valf1_earlystop_seed44`，checkpoint SHA256 为 `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`。本计划不增加 baseline 模型比较。
- 预测输入：该 run 的 `evaluations/frozen_test/predictions/{test,chapman_shaoxing,georgia}_predictions.npz`。保留现有 y、概率、record_id、groups、primary 和模型身份。
- 固定数据：PTB-XL folds1–8 训练、fold9 验证、fold10 内部测试；外部 Chapman/Shaoxing 和 Georgia。分组统计用 fold10 和两个外部测试集，按数据集分别报告。训练集仅用于描述类分布及元数据覆盖，不参与测试指标。
- 主队列：PTB 1,798、Chapman 8,795、Georgia 8,486。Georgia 全部8,544条仅作另列敏感性分析；不能改写58条标签排除的 primary mask。
- 四分类顺序固定 Normal / CD / STTC / HYP，预测为原概率 argmax，不设新阈值、不重新选模型、不修改冻结单标签。
- 用唯一 record_id 连接元数据；核验零未匹配、无一对多扩增、所有ID/标签/主队列掩码保持不变。连接结果一条记录一行，至少包括 dataset、record_id、patient/group ID、y_true、y_pred、probabilities、error、age_raw、age_group、sex、各质量注释、site、device、primary。
- 先输出 subgroup×class 样本量与缺失率，再计算错误。分组边界和稀疏规则只依据本计划及元数据支持量，不能根据哪个组表现最差修改。
- 审计依据：`data/README.md` 的 2026-12-08 元数据审计、`subgroup_analysis/results/subgroup_metadata_audit_20261208.json`。本次不重新读取波形或训练模型。

## 所有工作包共用的指标与不确定性

每个 dataset×subgroup 报告：记录数、独立重采样单位数、四类真实 support、缺失/未知数、错误数及错误率（错误数/N）、四类 precision/recall/F1、固定四类 Macro-F1，以及计数和按真实类别行归一化的4×4混淆矩阵。主解释优先使用**错误率和逐类 recall**；Macro-F1 为补充，不单独用 accuracy 描述少数类表现。

组间类比例不同会影响总体错误率和 F1。因此同一数据集内先比较逐类 recall，并在四类都有支持时报告 balanced accuracy（四类 recall 的均值），再解释总体差异。不同数据集不合并成一个人口学误差表，不把年龄/性别组间差异当作因果效应或模型歧视的充分证据。年龄与性别交叉组不是本次主分析，只有支持量足够时才作为单独标记的探索分析。

95% CI 采用1,000次 bootstrap，随机种子42，复用已有 benchmark 的指标定义和抽样思想。PTB 按真实 patient_id 对整个测试队列抽样、保留患者的全部记录，再应用各 subgroup mask；因此患者不同记录属于不同子组时仍保留相关性。外部数据的当前可核验单位是 record；Chapman 的缓存group每条记录唯一，不把 BenchMD `patient` 列宣称为真实跨记录患者ID。Georgia 同样按 record 抽样，并注明无法控制未知患者重复。

同一数据集每次抽样使用相同权重计算全部子组及预先规定的组间差值；直接对差值分布取区间，不能用两个独立CI是否重叠代替差值分析。CI描述固定模型的测试抽样不确定性，不描述训练随机种子不确定性。默认只报告估计和区间，不做大量显著性检验或以显著性排序。

稀疏支持规则（描述性阈值，不是统计功效保证）：

- 全表保留所有组；N<50标记 `sparse`，不作为可靠的组排名或主结论。组间无法支持精确比较时明确写“证据不足”。
- 某类真实support<20时，标记该类recall/F1解释受限；support=0时recall为NA，混淆矩阵该行不做除零填值。预测该类的数量也要保留，不能隐藏假阳性。
- 保留与现有 benchmark 一致的固定四类F1计算约定（zero_division=0），同时记录 `all_four_classes_present`；缺类组的Macro-F1只能作为带警告的描述值，不用于跨组排名。不能静默改为“只平均出现的类别”。
- 对相应指标分母为零、组为空或不满足其四类覆盖条件的bootstrap重复标记无效；分别记录有效重复数。有效重复少于总数95%的CI标记不稳定，不填造数值。
- 缺失年龄、未知性别和缺失site单列；不插补，不把它们归入参考组。总体队列指标仍包含这些记录。

## Plan 1：人口学（age group + sex）

**问题：** 同一数据集内，年龄段或性别组的错误率和逐类识别能力是否不同？差异是否主要与某些类别支持量或外部分布变化相关？

| 变量 | 预定分组 | 适用范围 | 特殊处理 |
|---|---|---|---|
| Age | <40、40–59、60–79、≥80；另列 Unknown | 三个测试队列分别分析 | 包括儿童的<40组只称年龄段，不称“成年年轻组”；300范围隐私年龄归入≥80且保留censored标记 |
| Sex | Male、Female；另列 Unknown | 三个测试队列分别分析 | PTB 0=Male、1=Female；外部按头文件值映射，不推断其他身份信息 |

已知PTB和Chapman测试年龄/性别完整；Georgia主队列缺失58个年龄，性别完整。PTB测试有22条隐私年龄编码，表示>89岁，不估算其精确年龄。年龄组边界在计算性能前固定；如某组稀疏，按共用规则保留并标记，不按错误率临时合并。

实施顺序：

1. 三个队列分别输出age/sex×class计数及比例。
2. 计算每组错误率、各类recall和Macro-F1及CI，重点检查同一类在各年龄/性别组之间的变化。
3. 描述性差值预先指定：年龄各组相对40–59，性别Female减Male；参考组只为一致展示，不代表临床“最佳”人群。参考组缺失或过稀疏则不强行给出差值结论。
4. 在相同年龄/性别组内比较内部与外部的逐类表现，支持distribution shift讨论；同时展示类别构成，不能将跨队列差异全部归因于人口学。

交付：人口学support表、分组指标表、年龄错误率/recall点区间图（三队列分面）、性别对比图；完整混淆矩阵放附表，正文解释有重复错误支持的模式。

## Plan 2：信号质量（signal quality）

**问题：** 有质量问题标注的记录是否更易出错？哪些类别、哪些混淆更明显？

主分析只用PTB fold10。字段为 `baseline_drift`、`static_noise`、`burst_noise`、`electrodes_problems`。

- 主分组：任一字段非空 → `artifact_annotated`（405条）；四项均无非空标注 → `no_artifact_annotation`（1,393条）。后者不能写成已验证的“clean”或“high-quality”。
- 次分析：分别展示四种标注的有/无组；标注可重叠，不能将各类数量相加当作独立样本。电极问题只有2条，只列案例/计数，不作可靠性能推断；burst noise只有27条，按稀疏规则处理。
- `extra_beats`、`pacemaker` 不自动作为低质量；标准化 `quality_report.json` 也不作为逐记录质量等级。
- 记录级标注针对原始记录，模型实际输入前5秒；标注不一定定位在该5秒内。因此解释为“带记录级质量标注的样本”，不能断言模型输入窗口一定出现了该伪迹。

比较带标注与无标注组的错误率差值、各类recall差值和混淆方向，并展示两组类构成。需要波形示例时，后续在既定组中按固定规则选择正确/错误样本，标注模型实际5秒输入，避免只挑视觉最差的错误案例。

外部两个队列在主报告中写“逐记录人工质量元数据不可用”。如后来需要跨数据集质量分析，另列扩展：定义可解释的波形质量代理（例如平线/异常幅值/基线漂移指标），阈值只用训练集确定；先验证其测量和归一化影响，再统一应用。该扩展不是当前三个plan完成的前提，也不能将代理称为临床验证SQI。

交付：二组质量指标表及CI图、质量组混淆矩阵、次分析计数/稀疏说明；必要时另附少量可复核波形示例。

## Plan 3：采集来源（site + device）

**问题：** PTB不同站点或设备代码下表现是否不同？这种差异是否伴随训练覆盖、类别构成或质量标注分布变化？

site和device分别分析，不将其拼成大量稀疏的site×device主分组。PTB test有35个非缺失site代码（1条site缺失），11个原始device代码（无缺失）。

1. 保留原始站点/设备值，另生成去除首尾空白的展示值；不把伪匿名site猜测成实际医院，不未经依据合并设备型号或软件版本。
2. 首先输出全部site/device的N、四类支持、年龄/性别构成和质量标注比例。
3. 主图展示N≥100的站点/设备；完整表保留所有原始组，N<100的条目作为小组附表。阈值仅为展示与稳定性取舍，不保证CI狭窄；仍执行共同的逐类支持规则。
4. 不把所有小站点/设备合并成一个可解释的“other device”性能组，也不将小组从总体测试指标删除。
5. 以同数据集总体为展示基准，组与总体的差值在同一bootstrap抽样中计算；它是包含该组的参考基准，不宣称独立对照。图表按代码或N排序，不按错误率挑选“最差设备”。
6. 如需解释shift，将官方元数据与冻结四分类训练记录精确连接，检查各site/device在训练集中的支持量。区分“训练中未出现”和“训练中很少”，不从测试结果倒推来源。

两个外部队列的来源可做PTB/Chapman/Georgia之间的dataset比较，但只能称source/domain shift。现存元数据不支持外部医院/设备级结论，路径g1、01/010不作为医院ID。

交付：site和device各一张支持量/指标表及CI图、训练覆盖附表；报告涉及类别构成、年龄和质量的混杂，不将观察差异直接认定为设备造成。

## 从分组结果形成至少两类 recurring failure modes

先输出三个队列的逐类recall、计数与行归一化混淆矩阵，查看在多个样本中反复出现的具体“真类→预测类”。每种模式必须报告错误数、对应真实类别分母、发生的队列/子组及不确定性；不能以一个错误例子认定模式。

优先检验以下解释，最后只报告实际有证据支持者：

1. **类别不平衡/分布变化：** 某少数类反复被判为Normal或另一异常类；结合冻结训练类计数、测试类比例及跨队列逐类recall说明。类先验变化本身不证明条件分布变化或因果机制。
2. **标签定义差异：** 对同一固定错误集合，检查预测类是否为BenchMD原始七类指示中的另一positive类，比较单positive与多positive记录的错误率。使用正式列映射Normal/CD/STTC/HYP；不重新生成标签，也不把所有这类错误都叫“标签错误”。零positive病例只放Georgia既有敏感性分析。
3. **质量相关错误：** 某种混淆在artifact_annotated组重复增加，结合逐类对照、支持量及必要波形示例描述关联。质量标注窗口和样本选择限制须同时写明。

前两项或其他候选若未获支持，不强行写成结论；根据计数和混淆矩阵找出其他可复核模式，必要时注明证据不足。最终每种模式采用“观察到的错判 → 重复证据 → 可能解释 → 替代解释/限制”的顺序。

## 后续实施、输出与验收

按用户指定，所有本任务代码、结果、图和日志统一放在项目根目录的 `subgroup_analysis/`。正式分析实施时保持一个主程序 `subgroup_analysis/analyze.py`，复用 `baseline_bench/benchmark.py` 指标代码，并由一个 `subgroup_analysis/run_analysis.slurm` Bash入口提交。现有 `audit_subgroup_metadata.sh` 负责已完成的元数据可用性审计；正式分析脚本尚未创建。使用现有NumPy环境；元数据与缓存统计仅需CPU，不需要GPU。建议单任务1CPU、4GB内存、30分钟上限；若bootstrap实际超时则保留失败日志后调整资源重试。

统计结果统一写入 `subgroup_analysis/results/`，包括 `subgroup_support.csv`、`subgroup_metrics.csv`、`subgroup_differences.csv`、`confusion_matrices.json` 和 `manifest.json`；图写入 `subgroup_analysis/figures/`；综合报告为 `subgroup_analysis/REPORT.md`。一条记录一行的连接表可留在results供审计，避免重复复制波形。`subgroup_analysis/logs/` 保留命令、参数、源码/输入/模型hash、环境版本、job ID、进度、起止时间、错误与退出状态。

建议实施顺序：固定输入与连接 → 仅支持量检查 → Plan1 → Plan2 → Plan3 → failure modes → 综合报告。验收要求：每个互斥分组的计数加未知组回到队列总数；混淆矩阵总和等于组N；总体结果与原冻结预测重算结果一致；错误数与accuracy互补；标签/primary不变；CI记录重采样单位和有效次数；缺字段、稀疏组及年龄隐私编码均明确披露。

本次仅保存计划，不提交计算、不计算分组指标、不据此改动模型或数据。
