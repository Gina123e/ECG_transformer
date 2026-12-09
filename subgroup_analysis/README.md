# Subgroup analysis

<!-- FAILURE_MODE_REVIEW_20261208 -->
## 已有分析与失败原因证据复核（2026-12-08）

本次按用户要求复核已有分析，不重新训练、推理、bootstrap或改标签。固定V2 seed44、epoch11；PTB-XL fold10（1,798条）、Chapman（8,795条）、Georgia primary（8,486条）。已完成三个队列的逐类、年龄与性别比较，PTB的记录级质量标注、site/device比较，以及训练覆盖、标签多重性和Georgia全量敏感性分析。共94组、1,880行指标，采用1,000次bootstrap；PTB按患者、外部按记录重采样。多模型3×3混淆矩阵属于baseline_bench的补充比较，本目录的完整subgroup分析只针对该固定V2。

已逐记录核对下表分母、定向错误数及另一阳性标签计数；原30个正式输出和4份源码hash均通过。原始报告及统计保持冻结。

| 已确定的重复模式 | PTB-XL | Chapman | Georgia | 标签解释的直接证据 |
|---|---:|---:|---:|---|
| 冻结Normal → STTC | 158/1,139（13.87%） | 885/5,616（15.76%） | 823/3,641（22.60%） | 此类错误中STTC原本也是阳性目标：90/158、404/885、314/823（56.96%、45.65%、38.15%） |
| 冻结HYP → STTC | 69/257（26.85%） | 288/795（36.23%） | 451/1,483（30.41%） | 此类错误中STTC原本也是阳性目标：50/69、175/288、250/451（72.46%、60.76%、55.43%） |

**证据最具体的解释是多阳性标签到单标签评估的压缩。** 全部错误中，预测另一原始阳性目标的比例为68.42%、41.17%、38.01%。多目标组错误率为62.82%、63.21%、64.30%，单目标组为15.84%、28.66%、38.50%。这说明部分单标签错误与原始阳性目标相容，但不证明临床标注错误，不自动改判正确；病例构成差异也会影响这些错误率。Normal是冻结benchmark类名，不能将所有此类样本解释为临床完全正常。

**分布变化有直接描述证据，具体机制尚未被分离。** 训练集Normal/STTC比例为65.12%/11.48%，Georgia为42.91%/26.22%；Georgia的Normal→STTC也高于内部测试。可以讨论类别先验变化与来源相关的泛化差异，不能据此断言波形、医院、设备或标注标准中的某一因素造成了变化。训练集HYP有1,942条，超过CD的1,383条和STTC的1,630条，且既有训练已使用Normal/CD/STTC/HYP权重[1,2,5,2]；没有受控重训练证据将HYP低recall归因于类别不平衡。

其他分组用于解释边界：三个队列较高年龄组总体错误率均更高，Normal类内部recall也下降，故不能只用总类别比例解释年龄关联；病例及标签组成仍未被控制。性别差异方向跨队列不一致。PTB有质量标注减无标注错误率差为−3.16个百分点，95%CI[−8.36,2.56]，不支持将噪声写成已确定原因，也不证明噪声无影响。所有非缺失测试site/device均在训练中出现；现有未调整的比较不能分离设备效应，外部无可用逐设备元数据。

证据路径：`REPORT.md`的“两种可重复的错误模式及标签解释”、`results/confusion_rates.csv`、`label_difference_summary.csv`、`class_distribution.csv`、`subgroup_metrics.csv`与`training_metadata_coverage.csv`。本次复核日志含完整可复现Python命令、环境、代码hash、起止与退出状态：`logs/failure_mode_review_20261208T190346.log`；逐项计数及输入hash：`logs/failure_mode_review_20261208T190346.json`。本次是本地1CPU只读审查，未提交Slurm作业；退出0。
<!-- END_FAILURE_MODE_REVIEW_20261208 -->

<!-- FAILURE_MODES_FIGURE_20261208 -->
## 失败模式及解释证据图（Figure 10）

[600 dpi PNG](figures/10_failure_modes_evidence_paper.png) · [矢量PDF](figures/10_failure_modes_evidence_paper.pdf) · [矢量SVG](figures/10_failure_modes_evidence_paper.svg) · [独立英文标题与图注](figures/10_failure_modes_evidence_paper.txt)。浏览页 [PAPER_FIGURES.html](PAPER_FIGURES.html) 已加入本图，完整图注见 [FIGURE_CAPTIONS.md](FIGURE_CAPTIONS.md) 第10节。

一行三个面板依次展示：（1）Normal→STTC和HYP→STTC的定向错误率及已有95%CI，分母为对应冻结真实类别数；（2）每个方向的错误中原始STTC指标也为阳性的比例，条内显示阳性数/错误数，仅作描述性计数；（3）训练及三测试队列的四类比例。仅使用Georgia primary的8,486条。图为7.2×3.05英寸，整体标题和解释性脚注在图外；标签重叠及类别分布变化提供解释线索，不表达因果关系。

复用现有主绘图程序 `render_paper_figures.py` 和Bash入口，新增 `--failure-modes` 模式，只读取已有 `confusion_rates.csv`、`joined_records.csv`、`class_distribution.csv`，不重新训练、推理或bootstrap：

```bash
PYTHON_BIN=/private/tmp/ecg-attention-venv/bin/python \
  bash subgroup_analysis/run_paper_figures.sh --failure-modes
```

资源：1CPU、无GPU，建议4GB内存/10分钟；Python3、NumPy、Matplotlib。绘图数据及计数分母保存在 `results/failure_modes_figure_data.json`；输入/源码/输出hash及验证在 `figures/failure_modes_plot_manifest.json`。核对6个错误率及CI、6个原始阳性比例、16个类别比例，28个条形宽度均与数据一致；原30项正式输出与27个原论文图文件保持一致。命令、环境、源码hash、进度和退出状态保存在 `logs/paper_figures_20261209T011305Z_35968.log` 与 `logs/paper_render_20261209T011305Z_35983.log`（UTC命名，对应Chicago 2026-12-08）。首次正式运行退出0；改动前文件归档为 `logs/failure_modes_figure_before_20261208T191110.tar.gz`。
<!-- END_FAILURE_MODES_FIGURE_20261208 -->

本目录按用户要求集中保存本任务的代码、结果、图和日志。

<!-- FAILURE_CAUSE_REASSESSMENT_20261208 -->
## 按三种原因定义重新查证（2026-12-08）

最新结论及英文证据表见 [FAILURE_CAUSES.md](FAILURE_CAUSES.md)，逐记录匹配及校验见 `results/failure_cause_reassessment.json`。本次严格将 **label differences 定义为跨数据集诊断到类别的映射差异**；下方历史复核与Figure 10的“原始标签重叠”是另一个问题，不能用来证明这种跨数据集差异。

| 原因类别 | 对应错误模式 | 已有证据及结论 |
|---|---|---|
| Distribution shift | Chapman CD→STTC，集中于SVT诊断亚型 | SVT占冻结CD的比例从PTB训练集8/1,383（0.58%）升至Chapman的508/1,145（44.37%）；其中284/508（55.91%）预测为STTC，占Chapman全部CD→STTC错误的56.8%。同一代码在三个来源均映射CD；支持诊断亚型组成变化与错误关联，未建立因果效应。 |
| Label differences | Georgia非CD→CD，以及部分外部非STTC→STTC | 固定BenchMD代码将IVCD在PTB映射CD、在Georgia映射Other；prolonged QT在PTB映射STTC、在外部映射Other。重建全部17,281条外部primary记录的7个指标，与冻结标签零差异；73条错判满足“预测类在PTB规则下阳性、在外部规则下阴性”。Georgia原始CD阴性组中，有IVCD映射冲突的24/68（35.29%）预测CD，对照627/6,351（9.87%）；各真实类别内方向相同。规则差异已核实，但仅解释一小部分错误的标签相容性。 |
| Class imbalance | 三队列HYP→Normal | 错误率分别25.29%、32.33%、20.16%。训练Normal占65.12%，但模型总体未过度预测Normal，且已使用[1,2,5,2]权重；缺少可比较的无权重/重采样逐类结果，因此不平衡原因尚未证实。 |

固定模型、划分与原始30项输出保持不变：V2 seed44 epoch11，PTB fold10=1,798、Chapman=8,795、Georgia primary=8,486。诊断子组是探索性计数，未新增置信区间；没有重训、重推理或改标签。主程序复核输入hash并从记录/原始Dx独立重算核心计数；完整原始审查命令保存在对应audit日志中。

```bash
PYTHON_BIN=python3 bash subgroup_analysis/run_failure_causes.sh
```

入口 `run_failure_causes.sh` 调用 `reassess_failure_causes.py`；Python≥3.9标准库，1CPU、无GPU，建议4GB内存/10分钟。输入为既有预测连接表、PTB元数据、原始外部header元数据及归档审查JSON；PTB CSV优先本地data/manifests副本，服务器自动复用既有data/1.data目录中的同hash原件。报告和结果写入本目录。最终成功日志：`logs/failure_cause_reassessment_20261209T021026Z_44796.log`（UTC命名；Chicago 2026-12-08），包括执行命令、环境、源码hash、起止时间、PID和退出0。分布/标签/不平衡三项审查的成功、失败及重试日志均保留在 `logs/`。冻结30项输出及17,281条外部记录重算通过；3份当前分析源码与冻结hash一致，另1份历史提交脚本从原始源码归档验证（工作副本另有Slurm路径修复，本次保留且不调用）。独立复核及失败重试说明见 `logs/failure_cause_qa_20261208.json`；服务器交付校验凭据见 `logs/failure_cause_remote_receipt_20261208.json`。
<!-- END_FAILURE_CAUSE_REASSESSMENT_20261208 -->

当前状态：**正式分析已完成，退出码0。** 已生成三队列逐类、年龄、性别分析，PTB质量/site/device分析，1,000次bootstrap及组间差值，Georgia敏感性分析和两类重复错误模式。阅读 [REPORT.md](REPORT.md)。

本次于2026-12-08 02:57:31–02:57:42 America/Chicago在本地单CPU进程完成（PID50127，Python3.12.14 / NumPy2.3.5 / matplotlib3.10.7），未提交Slurm作业、未申请GPU。**代码、结果、图和日志已按用户明确指令同步到 `/work/11260/jiafeng24/ML.course/transformer.EEG/subgroup_analysis/`。** 远端58个传输文件、30项正式输出及4份源码hash全部一致，9组PNG/PDF齐全。同步过程与校验凭据见 `logs/production_remote_sync_20261208.log`、`logs/remote_completion_validation_20261208.json` 和 `logs/remote_sync_status_20261208.json`；此前上传审批被拒的记录保留在日志中。`PLAN.md`保留执行前冻结版本，文件中的计划阶段状态是历史记录；当前分析状态以本README和results/manifest.json为准。

| 位置 | 用途与当前内容 |
|---|---|
| [PLAN.md](PLAN.md) | 人口学（age+sex）、信号质量、site/device三个工作包；指标、分组、缺失与稀疏处理、失败模式及验收规则 |
| [analyze.py](analyze.py)、[run_analysis.slurm](run_analysis.slurm) | 正式分析主程序与Bash/Slurm入口，含验证、统计、图表和报告生成，复用现有benchmark指标实现 |
| [audit_subgroup_metadata.sh](audit_subgroup_metadata.sh) | 已实现的元数据审计代码与可复现Bash入口；单CPU进程，无GPU |
| `results/` | 元数据审计、连接表、分组计数、1,880行指标、组间差值、混淆矩阵、训练覆盖及manifest |
| `figures/` | 9组科学图，每组提供PNG和PDF，含图清单 |
| `logs/` | 审计成功/失败/重试日志、规划日志、迁移记录和原审计源码归档；后续计算日志亦放这里 |

综合报告为 [REPORT.md](REPORT.md)。全部输出校验和见 `results/manifest.json`；重复执行需要指定新的输出根目录，以保留当前完成结果。

## 图表与可下载表格

会议论文版使用 [PAPER_FIGURES.html](PAPER_FIGURES.html) 浏览，并从 [FIGURE_CAPTIONS.md](FIGURE_CAPTIONS.md) 复制每张图独立的英文标题、英文图注和中文说明。图片为 `figures/*_paper.png`（600 dpi）及同名矢量PDF，每张另附同名TXT图注。下载 [论文图完整包](results/subgroup_paper_figures.zip)。论文版图内保留面板编号、坐标轴、图例和样本数，整体标题及解释性脚注移至图外；信号质量图的四个面板按(1)错误率、(2)逐类Recall、(3)无标注混淆矩阵、(4)有标注混淆矩阵横向排列。

论文版由 `render_paper_figures.py` 复用既有 `analyze.py` 的Matplotlib图对象，仅调整布局、尺寸、字体及标题位置；原始统计、置信区间、代码和9组原图保持冻结。数据图元修改前后的一致性与输出hash记录于 `figures/paper_plot_manifest.json`，打包清单位于 `results/paper_figure_manifest.json`。标题和图注是独立可编辑的源文件；使用下面的入口可重新生成全部论文图、图注TXT、浏览页与ZIP：

```bash
PYTHON_BIN=/path/to/python-with-numpy-and-matplotlib \
  bash subgroup_analysis/run_paper_figures.sh
```

本次环境为 `/private/tmp/ecg-attention-venv/bin/python`，单CPU、无GPU；日志位于 `logs/paper_figures_*.log`。所有版式修改复用已有结果，不重跑bootstrap或模型。原图的600dpi论文导出与旧版PNG/PDF分别保存在同一figures目录，通过`_paper`后缀区分。

论文版验证：9张PNG均已视觉检查，图内总标题与底部脚注均为0；606条数据/置信区间/参考线及80个矩阵单元格注释在排版前后完全一致。质量图四面板横排，保留类别图例；年龄图缺失组简写为Unknown。验证记录保存在 `logs/paper_renderer_visual_qa_20261208.json`，每次正式入口还会校验原30项输出、图注完整性、打包清单及ZIP内容。服务器同步凭据保存于 `logs/paper_remote_receipt_20261208.json`。

面向阅读和报告使用的交付文件：

- [图表浏览页](FIGURES_AND_TABLES.html)：9张既有科学图、对应数值表、解释限制及PNG/PDF链接。与figures目录一同保留，浏览器打开即可阅读。
- [Excel表格](results/subgroup_tables.xlsx)：总体与类别、年龄性别、质量站点设备、错误与标签四部分；保留数值型样本数、指标及95%CI。
- [图表完整包](results/subgroup_figures_and_tables.zip)：解压后打开FIGURES_AND_TABLES.html；同时提供Excel、9组PNG/PDF、聚合统计CSV、报告和导出源码。

本次仅导出已经完成的固定模型统计，复用原9组图，不重新推理或bootstrap。原始统计与图的hash仍由results/manifest.json记录；新交付清单为results/presentation_manifest.json。主图表按既定规则展示PTB的N≥100站点/设备，全部小组仍保留在原始CSV中。缺失结果不填0，探索性组间比较不解释为因果。

交付验证：4个工作表共17张统计表、1,227个单元格（681个数值）已独立对照原CSV逐项一致，百分比保留0–1数值、差值使用百分点，site原始标识和device空格均保留。4表主要区域视觉检查通过；HTML的9张图与36个链接通过检查，电脑和手机宽度下无页面溢出。验证记录见logs/table_export_validation.json、logs/table_values_review_20261208.json和logs/html_preview_validation_20261208.json。正式Bash运行退出0；浏览器首次受沙箱限制的失败与重试日志均保留。

导出入口为run_export.sh（单CPU，无GPU，建议4GB内存、10分钟），依赖Node.js、@oai/artifact-tool及Python3标准库：

```bash
NODE_BIN=/path/to/node \
ARTIFACT_MODULE_PATH=/path/to/artifact-tool-import-entry.mjs \
PYTHON_BIN=python3 bash subgroup_analysis/run_export.sh
```

ARTIFACT_MODULE_PATH应指向已安装包的可导入入口；本次实际依赖路径、完整命令、环境、源码hash、导出检查与退出状态保存于logs/export_*.log。该命令刷新展示文件和打包文件，不修改原始统计、图、分析报告或生产manifest。所有展示文件保存在同一subgroup_analysis目录，不依赖服务器安装Node即可阅读下载产物。

## 输入与已验证内容

复用项目已有输入，不复制波形或预测：

- 当前指定V2 seed44：`../model/configs/best_hyperpara.selection.json`。
- 预测缓存：`../model/runs/main_v2/main_v2_valf1_earlystop_seed44/evaluations/frozen_test/predictions/`。
- 本地PTB元数据：`../data/manifests/ptbxl_database.csv`。
- 本地外部元数据：`../data/manifests/original/data_normalized_500hz/{external1_ecg_arrhythmia,external2_georgia}/records.jsonl`。
- 完整方法和固定队列见 [PLAN.md](PLAN.md) 与 [数据审计说明](../data/README.md#agesexqualitysite-metadata-audit-2026-12-08)。

已有审计连接全部记录成功：PTB测试1,798条，Chapman8,795条，Georgia primary8,486条。年龄和性别可用；Georgia主队列58条年龄缺失。PTB测试22条年龄是>89岁的隐私编码，质量/site/device字段的限制详见计划。上述元数据审计仅说明字段可用性；正式分组性能见本次生成的REPORT.md。

## 复现已完成的元数据审计

从项目根目录执行，Python需有NumPy：

```bash
PYTHON_BIN=/path/to/python-with-numpy bash subgroup_analysis/audit_subgroup_metadata.sh
```

既有本地环境为 `/private/tmp/ecg-attention-venv/bin/python`（Python3.12.14、NumPy2.3.5）。新审计结果和日志自动使用时间戳和进程号，不覆盖已归档审计结果。可通过 `ECG_AUDIT_OUTPUT` 显式指定结果路径。

若在原TACC项目执行，使用已有远端元数据路径：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
PYTHON_BIN=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
PTBXL_METADATA_CSV="$PWD/data/1.data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv" \
ECG_METADATA_ROOT="$PWD/data_normalized_500hz" \
bash subgroup_analysis/audit_subgroup_metadata.sh
```

上述审计不读波形、不训练、不重新推理。正式bootstrap计算的资源、命令和执行状态见下文及正式日志。

## 迁移与复核

原计划位于 `baseline_bench/protocols/subgroup_error_analysis_plan.md`，原审计入口位于 `data/audit_subgroup_metadata.sh`；现统一迁入本目录，不保留平行的活动实现。原审计JSON、成功/失败日志逐文件SHA256验证后迁移，文件内容保持不变。

历史JSON与日志中出现旧路径属于原始执行证据，不改写。`logs/reorganization_20261208.json` 记录旧→新路径及迁移时hash；`logs/metadata_audit_source_before_move_20261208.zip` 保存原源码（SHA256 `9c404f6f0a11e4152e7146a69b196dc5aa4b349cc58b4a71e55118196cc0dfe8`）。迁移后只调整审计入口的复现说明、默认结果路径和日志路径，未改动统计逻辑。

## 正式结果与验证（2026-12-08）

- 总体错误率：PTB41.21%、Chapman41.79%、Georgia49.14%，与原冻结评估一致。
- 三队列总体错误率均随四个年龄组上升；类别构成也随年龄变化，不能解释为年龄的因果效应。
- Female−Male错误率差：PTB +3.41个百分点（CI跨0）、Chapman −3.06、Georgia −4.28；方向并非跨来源一致，不据此宣称因果或公平性结论。
- PTB有质量问题标注组38.77%，无相关标注组41.92%；差值−3.16个百分点，95% CI [−8.36,2.56]，不支持简单的“标注噪声组错误更多”结论。
- Normal→STTC和HYP→STTC在三个队列反复出现。全部错误中，预测另一个原始阳性目标类的比例为68.42%、41.17%、38.01%，提示单标签压缩值得讨论；主标签及指标均未修改。

独立复核了94个组、1,880行指标、1,504行混淆率、1,320行差值和8行标签解释统计。75行缺类recall、160行空组指标均正确为NA。所有输出及源码hash通过；9张PNG通过视觉检查，无重叠/裁切。PDF由同一matplotlib图对象导出。`ci_status=stable`仅表示有效bootstrap重复达到阈值，不代表小样本充分；小组及零/全成功导致的退化区间仍需谨慎解释。

复核证据：`logs/delivery_validation_20261208.json`、`statistical_code_review_20261208.log`、`final_results_review_20261208.json` 和 `figure_qa_20261208.json`。正式命令、环境、进度、字体警告、起止及退出码0保存在 `logs/analysis_20261208T085731Z_50127.log`。预检日志为 `analysis_20261208T085523Z_49852.log`；源码、冻结计划和复用的benchmark代码归档为 `logs/source_snapshot_20261208T085731Z.tar.gz`。

## 复现正式分析

从项目根目录执行；Python需NumPy、matplotlib。为保护当前完成结果，下例写入本任务目录内新的位置：

```bash
PYTHON_BIN=/path/to/python bash subgroup_analysis/run_analysis.slurm \
  --bootstrap-repetitions 1000 --bootstrap-seed 42 \
  --output-root "$PWD/subgroup_analysis/reproductions/replay_01"
```

首次实际执行命令使用 `/private/tmp/ecg-attention-venv/bin/python`，未带 `--output-root`，默认输出本目录。已有生产manifest时入口拒绝覆盖；数据、代码或参数改变也应使用新的复现目录。

在TACC提交明确的新复算时，account/partition按实际CPU资源设置：

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
export PYTHON_BIN=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export ECG_PROJECT_ROOT="$PWD"
sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION \
  --output="$PWD/subgroup_analysis/logs/slurm_%j.out" \
  --error="$PWD/subgroup_analysis/logs/slurm_%j.err" \
  subgroup_analysis/run_analysis.slurm \
  --ptbxl-csv "$PWD/data/1.data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv" \
  --metadata-root "$PWD/data_normalized_500hz" \
  --label-root "$PWD/1_data_check/normalization_input_audit/benchmd_labels" \
  --output-root "$PWD/subgroup_analysis/reproductions/tacc_replay_01"
```

提交入口请求1CPU、4GB、30分钟，不使用GPU。提交前设置ECG_PROJECT_ROOT，避免Slurm复制脚本到spool目录后错误推导项目位置。原始标签/记录/预测hash严格验证，不接受不同数据作为同一复现。本次没有额外提交上述示例复算。

<!-- HYPERPARAMETER_TABLES_20261208 -->
## 当前43次V2训练的超参数与性能两表

按用户于2026-12-08确认的范围，汇总当前43次V2训练。`subgroup_analysis`本身执行固定模型的分组分析；搜索原始证据位于同级`hypersearch_bench/campaigns/main_v2_valf1_43_runs/`。本次两表放在本目录，复用该归档，不重新训练、推理或修改原始实验。

- [Excel两表](results/hyperparameter_tables.xlsx)：表1为模型编号及validation macro-F1；表2为同一编号的模型变化与完整超参数组合。
- [完整Markdown两表与方法](HYPERPARAMETER_TABLES.md)。
- [表1 CSV](results/table1_model_macro_f1.csv)、[表2 CSV](results/table2_model_hyperparameters.csv)：保留原始数值精度，便于后续分析。
- 生成代码为`export_hyperparameter_tables.mjs`，Bash入口为`run_hyperparameter_tables.sh`；输出和输入校验和保存在`results/hyperparameter_tables_manifest.json`。

模型编号沿用归档`run_001`至`run_043`，不是性能排名。43次训练包括42次新HPO和1次先前兼容重训练，共37组不同超参数/类别权重组合；seed作为候选参数单独记录，不计算seed均值。表1的macro-F1均为四类Normal/CD/STTC/HYP的单次训练最佳PTB-XL fold9验证成绩（argmax，zero_division=0）。训练使用folds1–8共14,204条，验证使用fold9共1,787条；fold10损失曾逐epoch观察，但不参与超参、seed、checkpoint或停止选择。

当前指定模型为`run_043`（先前兼容重训练，seed44），验证macro-F1为0.4954673944381526；42次新搜索的冻结最佳为`run_033`（seed42），0.4876561625628975。分组分析使用前者。两者的来源和选定记录保持区分。

所有运行均为V2 patch25/W2、256维、2层、4头骨架；表2的“变化”指学习率、weight decay、dropout、FFN宽度、类别损失权重及seed变化。为了逐行比较，差异统一相对`run_004`展示，这是报告基准，不是实际搜索父模型关系。实际阶段通过冻结stage plan中的`new_task_keys`映射：R1优化器9次，R2 dropout6次，R3 FFN4次，超参seed扩展4次，类别权重网格17次，权重seed扩展2次，先前重训练1次。

共同训练设置为AdamW、batch64、BF16、最多100epoch、patience12；仅严格更高的全局validation macro-F1重置patience并更新最佳checkpoint，同分保留更早epoch，结束后恢复最佳checkpoint。完整固定配置和原始作业号保留在上游归档及导出manifest。

从项目根目录复现两表（一个CPU进程，建议4GB内存、10分钟，无GPU）：

```bash
NODE_BIN=/path/to/node \
ARTIFACT_MODULE_PATH=/path/to/artifact-tool-import-entry.mjs \
PYTHON_BIN=python3 bash subgroup_analysis/run_hyperparameter_tables.sh
```

环境需要Node.js与`@oai/artifact-tool`、Python3.9+标准库；生成文件在本目录`results/`，每次命令、环境版本、源码hash、起止时间、退出状态和失败重试保留在`logs/`。服务器读取Excel、Markdown和CSV不需要安装导出依赖。

源数据验证：远端索引、排行榜、当前最佳登记与本地SHA256一致；远端原有归档验证程序通过1,153项元数据文件检查和43份训练历史检查。独立核对43次运行、890epoch的配置、F1、最佳/停止epoch和patience状态，1,492项断言全部通过。此次检查不重新读取checkpoint权重实体。证据见`logs/hyperparameter_tables_remote_audit_20261208.log`及`logs/hyperparameter_tables_independent_source_audit_20261208.json`。
导出验证：两张表各43行，重新读取Excel并独立检查XLSX XML，817个数据单元格（559个数值）与CSV/原始索引一致；两张表视觉检查通过，原30项子组结果hash保持不变。最终成功运行日志为`logs/hyperparameter_tables_run_20261208T094925Z_60820.log`，XML与版式证据为`logs/hyperparameter_tables_xml_audit_20261208.json`和`logs/hyperparameter_tables_visual_qa_20261208.json`。同步后的逐文件SHA256凭据保存于`logs/hyperparameter_tables_remote_receipt_20261208.json`。

<!-- END_HYPERPARAMETER_TABLES_20261208 -->

<!-- HYPERPARAMETER_PAPER_TABLES_20261208 -->
## 超参数两表的会议论文图片

两张图均保留43次训练，用白底、衬线字体、横线和数字对齐排版，标题与说明置于图外：

- [表1 PNG](figures/table1_model_macro_f1_paper.png) / [矢量PDF](figures/table1_model_macro_f1_paper.pdf)：模型编号、validation macro-F1、seed；三组按列阅读，15/14/14行。run_033和run_043加粗，分别为本轮42次搜索最佳和包含先前兼容重训的43次集合最佳。
- [表2 PNG](figures/table2_model_hyperparameters_paper.png) / [矢量PDF](figures/table2_model_hyperparameters_paper.pdf)：43行完整参数、搜索阶段与相对run_004变化字段。Changed中的lr/wd/p/f/w/s分别指学习率、weight decay、dropout、FFN宽度、权重向量和seed；具体变化数值加粗。
- [独立英文标题、图注与中文说明](HYPERPARAMETER_TABLE_CAPTIONS.md)：包括阶段缩写、权重精度、数据划分和选择规则，可直接用于论文。

两图宽度均为7.2英寸，正文8.5pt。表1尺寸4320×1872像素，表2为4320×4632像素，均600dpi；PDF保留矢量文字并嵌入Times New Roman的普通/粗体字体。建议按双栏通栏宽度插入，避免缩至单栏造成字号过小。F1和非整数权重显示6位小数，原始CSV精度保持不变；Normal权重固定为1。表2的统一比较基准仅用于展示，不代表真实搜索父子关系。

渲染只读取已有审计CSV，未训练或重新计算指标。生成入口（1CPU、建议4GB/10分钟、无GPU）：

```bash
PYTHON_BIN=/private/tmp/ecg-attention-venv/bin/python   bash subgroup_analysis/run_hyperparameter_paper_tables.sh
```

依赖Python3.9+、Matplotlib及Times New Roman字体；本次使用Python3.12.14/Matplotlib3.10.7。若其他主机没有该字体，可显式设置`HPO_TABLE_FONT_FAMILY='DejaVu Serif'`使用Matplotlib自带衬线字体；替代字体会改变版式与输出hash，需要重新做布局检查。每次运行记录命令、资源、环境、代码与字体hash、起止时间和退出码，保留初次及重试日志。

主程序`render_hyperparameter_tables.py`生成两图、图外图注和`results/hyperparameter_paper_tables_manifest.json`；清单记录645个绘制数据单元格、输入/输出hash与字体信息。独立数值审计见`logs/hyperparameter_paper_tables_independent_audit_20261208.json`，实际PDF页面经Poppler渲染和视觉检查，字体/尺寸/43行编号验证见`logs/hyperparameter_paper_tables_pdf_qa_20261208.json`。原4项超参表输出和30项子组结果均保持原hash。同步结果见`logs/hyperparameter_paper_tables_remote_receipt_20261208.json`。
<!-- END_HYPERPARAMETER_PAPER_TABLES_20261208 -->
