# ECG normalization：方法、运行入口与产物

项目：`/work/11260/jiafeng24/ML.course/transformer.EEG`

Data check 两个职责的总览见项目 `1_data_check/README.md`：`1_extract_ptbxl.py` 导出按 fold 划分的未标准化 NPZ，`2_normalize_ecg.py` 是本标准化程序的编号入口（符号链接，复用同一份代码）。已完成的本次标准化直接读取原始 WFDB，并没有读取后来补齐的 NPZ。

独立输出目录：`/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/`

**当前状态：已完成并通过验收。最终全量作业 `3636120` 为 `COMPLETED`，退出码 `0:0`，耗时 9 分 21 秒；五个集合共 77,192 条可用记录已经标准化，另 103 条按用户批准的方案列入 quarantine，原始文件保留。计算节点上的读取验收作业 `3636126` 也已通过。**

只有根目录 `manifest.json` 的 `complete` 为 `true`，且最终作业与结果复核通过，才可认定本次五个集合全部完成。各集合自己的 `manifest.json` 记录完成状态、样本数和文件校验值。

## 数据范围与 quarantine 决定

| 输出子目录 | 用途 | 原始记录数 | 标准化可用记录数 | Quarantine 记录数 |
| --- | --- | ---: | ---: | ---: |
| `ptbxl_train/` | PTB-XL fold 1–8，训练 | 17,418 | 17,418 | 0 |
| `ptbxl_validation/` | PTB-XL fold 9，验证 | 2,183 | 2,183 | 0 |
| `ptbxl_test/` | PTB-XL fold 10，内部测试 | 2,198 | 2,198 | 0 |
| `external1_ecg_arrhythmia/` | ECG-arrhythmia v1.0.0，外部测试 1 | 45,152 | 45,055 | 97 |
| `external2_georgia/` | Challenge 2021 Georgia / G12EC，外部测试 2 | 10,344 | 10,338 | 6 |
| **合计** | | **77,295** | **77,192** | **103** |

这 103 条记录含数字值 `-32768`，即 WFDB 缺失样本编码。采用用户批准的**整条记录 quarantine**：不插值、不填补、不用部分片段替代，也不把缺失编码当作真实电压参与标准化。PTB-XL 三个集合没有排除记录，训练统计量不受该决定影响。

Quarantine 将这些记录从可用标准化数组中排除；原始波形及头文件仍保留在原来的 `data/` 路径，不移动、不删除。输出 `quarantine/` 中的 `plan.json` 保存明确批准的清单和审计依据，`records.jsonl` 保留原始 ID、来源、标签、元数据、排除原因、缺失样本数及源文件校验和，`manifest.json` 保存清单指纹和数量。该目录不含标准化波形。每个集合及总计均需满足 `原始数 = 可用数 + 排除数`。

没有显式传入 `--quarantine-plan` 时，程序仍对缺失编码报错；训练记录或未证实存在该缺失编码的外部记录不能被排除。

## 后续训练读取方式

每个可用集合子目录包含：

- `signals.npy`：已标准化 float32 波形，形状为 `[所有记录的时间点总数, 12]`。
- `offsets.npy`：int64 边界数组，长度为 `样本数 + 1`。第 i 条记录为 `signals[offsets[i]:offsets[i+1]]`。
- `records.jsonl`：与数组顺序一一对应的 ID、来源、原始标签和元数据。
- `manifest.json`：布局、统计量指纹、文件 SHA256、完成状态；受 quarantine 影响的集合另记录数量变化。

记录保留有效长度，不裁剪、不补零、不做随机增强；通过 memory mapping 读取。根目录 `metadata/` 保存标签代码说明和来源审计依据，`licenses/` 保存来源许可证。

```python
from load_normalized import NormalizedECGDataset

root = "/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz"
train = NormalizedECGDataset(root, "ptbxl_train")
validation = NormalizedECGDataset(
    root, "ptbxl_validation", expected_stats_id=train.stats_id
)
signal, metadata = train[0]  # signal.shape == (12, timepoints)
```

把输出目录或项目 `scripts/normalization/` 加入 Python 搜索路径即可导入。波形是只读视图；训练增强前可 `signal.copy()`。不同长度记录组 batch 时，在训练代码中自行裁剪或 padding 并保留 mask。原始诊断标签尚未转换成特定分类任务的目标向量。

训练及完整集合读取应在 Slurm 计算节点运行。外部测试集 1 的数组约 10.8 GB；memory mapping 不会一次加载全部波形到物理内存，但需要足够的虚拟地址空间。登录节点的地址空间额度曾使读取检查报 `Errno 12`，同一份数据和读取代码在计算节点重试后通过。

**这些波形已经做过 normalization，后续训练和测试不要重复标准化。**

## 统计方法与固定参数

每个 lead 独立采用 `z = (x - train_mean) / train_std`。统计量仅从 PTB-XL train（fold 1–8）的全部有效时间点估计；五个集合复用同一组 12 个均值和标准差。

| 参数 | 本次设置 |
| --- | --- |
| 统计聚合 | 跨训练记录和时间，保留 lead 维度；每个有效时间点权重相同 |
| 统计精度 / 标准差 | float64 累计，总体标准差 `ddof=0` |
| 输入物理单位 | 按头文件 gain、baseline 和单位转换到 mV |
| 采样率 | 500 Hz；PTB-XL 使用原生 `records500` |
| 其他采样率转换 | `scipy.signal.resample_poly` 默认设置 |
| 导联顺序 | `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6` |
| 额外处理 | 无额外滤波、裁剪、padding、随机增强或缺失值填补 |
| 方差保护 | `epsilon=1e-8`；零或近零训练标准差会报错 |
| 保存精度 | float32 |
| 外部测试 2 | 用户指定 Georgia；不混入 PTB-XL、Chapman-Shaoxing 或 Ningbo |

已保存并继续复用的训练统计量在 `normalization_stats.json` 中，其 `stats_id` 为：

```text
3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5
```

五个集合必须引用同一 `stats_id`。PTB-XL 患者划分检查不重叠；保存后的 train 每个 lead 均值约 0、标准差约 1。验证和测试分布不要求满足这两个数值，也不会用它们重新拟合统计量。不支持的格式、缺失 lead、NaN/Inf 或未被批准处理的缺失编码会报错。

参考：[PTB-XL 官方划分](https://physionet.org/content/ptb-xl/1.0.3/)、[ECG-arrhythmia](https://physionet.org/content/ecg-arrhythmia/1.0.0/)、[Challenge 2021 数据来源](https://physionet.org/content/challenge-2021/1.0.3/)、[WFDB 头文件格式](https://wfdb.io/spec/header-files.html)。

## 任务结构与唯一生产入口

本任务沿用现有目录：实现放在项目 `scripts/normalization/`，审计和日志放在 `1_data_check/normalization_input_audit/`，结果放在 `data_normalized_500hz/`。后续修改或重跑前，先检查已有目录、完成状态、参数和日志，再继续使用现有入口。

生产流程保持**一个主要程序 `normalize_ecg.py`，一个 Bash 提交脚本 `run_normalization.slurm`**。Bash 文件带有 Slurm 指令，负责固定路径和参数、检查或复用来源审计、调用主程序及整理复现材料。PI 或后续 AI 从本 README 和该 Bash 入口开始查看即可。

以下辅助文件来自前期来源修复、读取接口和验证工作，保留用于说明出处和复现，不是额外生产提交入口：

| 已有文件 | 作用 |
| --- | --- |
| `prepare_sources.py` | 官方 SHA256 审计、缺失下载及损坏文件修复；由生产 Bash 在需要时调用 |
| `audit_waveform_values.py` | 前期一次性扫描外部波形缺失值，产生 `waveform_quality_audit.json` 和批准隔离清单的依据 |
| `load_normalized.py` | 后续训练的数据读取接口，无 PyTorch 依赖 |
| `test_normalize_ecg.py` | 人工合成数据回归测试；标准化验收时 15 项通过，覆盖统计隔离、校准、header 修复、quarantine、标签和缓存；后来增加的 4 项 NPZ 提取检查见 `1_data_check/README.md` |

环境使用服务器现有 Python 3.9.7、NumPy 1.21.2、SciPy 1.6.1；读取已生成数组只需要 NumPy。实际依赖版本、采样率及预处理参数记录在 `normalization_stats.json` 和 `manifest.json` 的 `configuration` 中。15 项人工数据测试的日志保存在 `scripts/normalization/synthetic_tests.log`。

在项目根目录提交：

```bash
sbatch scripts/normalization/run_normalization.slurm
```

本次来源已经完成全量校验，生产 Bash 默认复用已验证且采样率、来源选择一致的审计报告，并显式传入批准的 quarantine 清单；主程序读取可用波形时仍检查官方 SHA256。需要重新进行来源审计时，可用 `sbatch --export=ALL,ECG_REUSE_VERIFIED_AUDIT=0 scripts/normalization/run_normalization.slurm`。

新集合先写临时目录，检查通过后才成为正式输出。重跑只复用输入和统计量指纹一致、通过完整性检查的已有结果，不覆盖不兼容数据。本次 quarantine 继续复用已完成的三个 PTB-XL 集合及固定训练统计量。

## PI / AI 复现日志与来源处理记录

日志完整路径前缀：

`/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/`

| 作业 | 日志文件（相对上述目录） | 已知结果 |
| --- | --- | --- |
| `3635999` | `normalization_3635999.log`、`normalization_3635999.err` | 154,598 个来源文件全量 SHA256 审计通过；后续旧 header parser 停止，不能认定标准化完成 |
| `3636020` | `normalization_3636020.log`、`normalization_3636020.err` | header 修复后三个 PTB-XL 集合完成；外部缺失编码阻止继续完成 |
| `3636104` | `waveform_quality_3636104.log`、`waveform_quality_3636104.err` | 波形质量审计完成，发现 103 条外部异常记录；返回码 1 表示发现异常，扫描报告本身已完成 |
| **最终全量作业 `3636120`** | `normalization_3636120.log`、`normalization_3636120.err` | **COMPLETED，退出码 0:0，耗时 00:09:21**；节点 `c304-005`，脚本于 2026-12-03 10:53:28 UTC 开始、11:02:47 UTC 结束 |
| 读取验收 `3636126` | `delivery_verification_3636120.log` | 五个集合各抽查首、中、末记录，全部可读、float32、12 导联且只读；日志同时保留此前登录节点地址空间不足的失败记录 |

生产 Bash 日志记录作业编号、开始/结束 UTC 时间、节点与资源、完整 shell 命令、代码和参数文件 SHA256、Python/依赖环境，并保留主程序进度和错误。来源审计 `report.json`、官方校验清单、header 修复依据和 quarantine 清单保留在同一审计目录。批准的 quarantine 文件为该目录下的 `quarantine_plan.json`，按逐记录源文件指纹匹配。

Slurm 记账显示最终作业分配 1 个节点、128 个 CPU；Bash 请求单任务 4 CPU，数值库线程数固定为 1。Slurm 分配起点为 10:53:26 UTC，比脚本首行日志早 2 秒。最终日志、读取验收日志和合成测试日志同时复制到输出的 `metadata/`，机器可读验收汇总为 `metadata/run_summary.json`。

作业 `3636120` 启动时记录的代码 SHA256：

| 文件 | SHA256 |
| --- | --- |
| `scripts/normalization/normalize_ecg.py` | `99916abf5886a415b19f68fe3a2b46108dc0e3f90860ec06afbcecdb501b81df` |
| `scripts/normalization/run_normalization.slurm` | `dbbb44fe636fed2687424c3a058a723e7e7792c1d19ba752fe822cd2a53363e0` |

本次实际代码、测试、配置和官方校验清单已归档至审计目录 `normalization_code_3636120.tar.gz`，SHA256 为 `e9b2cb51f6b041c98c62ea6149b65c3e86b93b7e3d3bcfcbfe5b94ceda55ae36`。后续修改生产代码时保留这个快照；它可恢复本次日志对应的实现。

ECG-arrhythmia 中两份头文件与官方校验和一致，但格式损坏。一份利用 Challenge 2021 同一条记录的完整官方头文件恢复技术字段，对应 `.mat` SHA256 完全相同；另一份只补上缺失换行，全部字段保持不变。修正仅对指定校验和生效，原始文件、ID 和诊断标签保留；依据位于审计目录 `header_repairs/`，并复制到输出 `metadata/header_repairs/`。重复来源仅用于核对格式，不加入 Georgia 外部测试集。

前期补齐的源文件必须校验通过；如损坏源文件被替换，替换前备份位于审计目录 `replaced_originals/`。输出 `metadata/source_integrity_report.json` 保存来源审计报告，`quarantine/` 说明缺失编码记录的明确处理决定。

结果验收同时查看根目录 `manifest.json`、`quality_report.json`、`normalization_stats.json` 和 `quarantine/manifest.json`：确认完成状态、上表数量、同一统计量指纹、所有可用值有限、train 逐 lead 统计及公式抽查通过。`complete` 的范围是“全部原始记录均有交代，可用记录已标准化，批准 quarantine 的记录保留原始文件”，不表示 103 条异常记录也生成了标准化波形。

已有完整数据的独立复核使用同一主程序和同样参数：

```bash
/opt/apps/intel19/python3/3.9.7/bin/python3 scripts/normalization/normalize_ecg.py \
  --project-root /work/11260/jiafeng24/ML.course/transformer.EEG \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --sampling-rate 500 --challenge-sources georgia \
  --source-manifest-dir /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/official_manifests \
  --header-repairs /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/header_repairs/header_repairs.json \
  --quarantine-plan /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/quarantine_plan.json \
  --verify
```

`--verify` 检查已有产物，不重新拟合或改写标准化数组；请在计算节点执行。

最终验收确认根目录和五个集合的完成标记、统计量指纹、记录数量与 quarantine 数量一致；所有已保存波形均为有限值。训练集 12 个 lead 中最大绝对均值为 `4.4214439701664206e-10`，标准差与 1 的最大偏差为 `1.4125647318508072e-09`，均低于 `1e-5` 容差。主程序完成 15 条原始波形到固定公式的精确比对，读取接口另完成 15 条记录抽查；15 项合成数据测试通过。详细汇总见输出 `metadata/run_summary.json`，执行与失败重试记录见审计目录 `delivery_verification_3636120.log`。

## 第三步：供四类模型训练使用的标准化 NPZ

本步骤将已完成的标准化 PTB-XL 数据转换为模型可直接读取的训练、验证、内部测试 NPZ。入口为 `1_data_check/3_export_training_npz.py`，Bash 提交脚本为 `1_data_check/3_export_training_npz.slurm`。读取现有标准化 NPY 与记录元数据，测试追加在既有 `scripts/normalization/test_normalize_ecg.py`。

输出位置（相对项目根目录）：

- `data_normalized_500hz/train.npz`
- `data_normalized_500hz/validation.npz`
- `data_normalized_500hz/test.npz`
- 各文件对应的 `{split}.npz.manifest.json`、汇总 `training_npz_manifest.json`，以及排除明细 `training_npz_exclusions.csv`。

每个 NPZ 的主要字段为 `X`：float32 `[N,12,2500]`，和 `y`：int64 `[N]`。输入固定为标准导联顺序的前 5 秒、500 Hz；不增加滤波、padding、重采样、随机增强或第二次标准化。元数据保留记录 ID、官方 ECG ID、真实患者 ID、fold、原集合中的索引、原 BenchMD label、类别名称和固定标准化统计量指纹。全部数组无需 pickle，可用 `np.load(..., allow_pickle=False)` 读取。

标签来自 BenchMD commit `2d1fe92290c65b685ad524b2f3c42306c704e212` 保存的 `ptbxl_splits.csv`，SHA256 为 `e48f07e91d6b2616707483bfff3863d4c3bd02866274ccf935d8363269713ba9`。原文件及来源记录保存在 `1_data_check/normalization_input_audit/benchmd_labels/`。以官方 `ecg_id` 匹配 `HR%05d`，核对原始 `filename_hr` 和 normalized metadata，不采用旧文件盘点清单作为纳入白名单。

沿用已确定的单标签四类任务：原 BenchMD label `0,1,3,6` 转换为 `y=0,1,2,3`，分别为 Normal、CD、STTC、HYP；其余 label `2,4,5` 不纳入本任务，逐条记录排除原因。不根据多标签诊断现场重新 argmax，也不重新定义优先级。BenchMD 自带的 train/val 列不用于本项目划分；使用官方 patient-stratified fold：1–8 train、9 validation、10 test，并检查真实患者 ID 和记录 ID 跨集合不交叉。

标准化统计量继续使用已有 `normalization_stats.json`，仅由完整 PTB-XL train 的 17,418 条、每条 5,000 点拟合，统计量指纹为 `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`。先前的统计量不因筛选四类或裁剪而重估；裁剪后的四类训练子集不要求每个导联严格均值 0、标准差 1。外部数据不参与拟合和此次训练文件导出。

在项目根目录复现：

```bash
sbatch 1_data_check/3_export_training_npz.slurm
```

提交脚本使用账户 MCB25081、development 分区、1 节点、1 任务、请求 4 CPU、无 GPU、最长 30 分钟；数值库线程设为 1，取消传播登录节点地址空间限制。运行环境为既有 Python 3.9.7、NumPy 1.21.2、SciPy 1.6.1。NPZ 默认不压缩，使用 ZIP64 流式写入 X；逐条流式核对输出 X，不将整个输出 X 载入内存；源 NPY 使用只读 mmap。设置 `TRAINING_NPZ_COMPRESSION=deflate` 可选择 level 1 压缩；不会覆盖与配置不兼容的已有文件。

只复核已有产物：

```bash
sbatch --export=ALL,TRAINING_NPZ_VERIFY=1 1_data_check/3_export_training_npz.slurm
```

运行前执行既有及新增合成数据测试；生产阶段校验来源文件 SHA256、标签来源 SHA256、所有记录的身份与 fold、患者独立性、NPZ 所有字段及 dtype、波形有限值、所有导出记录与源波形前 2500 点的逐条精确一致性。临时文件通过验证后才发布；已有兼容输出需要完整复核才能复用，不覆盖不兼容或损坏文件。完成以 `training_npz_manifest.json` 的完成标记、三个集合清单及成功的作业退出状态共同判定。

日志沿用 `1_data_check/normalization_input_audit/`，文件名为 `training_npz_<job_id>.log` / `.err`；代码、依赖模块、测试和标签来源归档为 `training_npz_code_<job_id>.tar.gz`。日志记录资源、环境、命令、参数、代码/输入校验和、作业号、开始/结束时间、进度和错误；失败及重试日志保留。

读取示例：

```python
import numpy as np

root = "/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz"
with np.load(root + "/train.npz", allow_pickle=False) as data:
    X = data["X"]  # float32 [N, 12, 2500]，已标准化
    y = data["y"]  # int64 [N]，取值 0..3
    patient_id = data["patient_id"]

# PyTorch: X_batch = torch.from_numpy(X[start:stop])
#          y_batch = torch.from_numpy(y[start:stop])
```

读取 NPZ 中整个 `X` 会将其载入内存；NPZ 不能像独立 NPY 一样直接 mmap。用于模型训练时，每个集合加载一次或使用已有 NPY loader 按需读取，不要每个 batch 重新解包整个 X。

### 训练 NPZ 本次生成结果（作业 3638952）

已完成。作业 `3638952` 为 `COMPLETED / 0:0`，2026-12-03 13:39:49 至 13:40:54 America/Chicago，耗时 65 秒。25 项测试全部通过，三个文件所有导出记录的波形与源标准化波形前 2500 点逐条精确一致，标签/元数据、有限值、来源和输出校验和均通过；官方患者划分无交叉。

| 文件 | X 形状 | Normal | CD | STTC | HYP | 字节数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `train.npz` | `[14204, 12, 2500]` | 9249 | 1383 | 1630 | 1942 | 1713178123 |
| `validation.npz` | `[1787, 12, 2500]` | 1130 | 173 | 224 | 260 | 215546087 |
| `test.npz` | `[1798, 12, 2500]` | 1139 | 176 | 226 | 257 | 216800919 |

共 17,789 条四类记录；原 PTB-XL 21,799 条中的 4,010 条因保存标签不属于四类而排除，明细在 `data_normalized_500hz/training_npz_exclusions.csv`。该排除与外部异常波形 quarantine 是不同原因。BenchMD 标签表另有 38 条记录不在当前 PTB-XL 1.0.3 的标准化记录中，不凭标签表补造波形。

本次未覆盖原始 NPZ、原标准化 NPY、标准化统计量或数据划分，也未进行模型训练。三份 NPZ 共 2,145,525,129 字节，约 2.15 GB；仅训练集约 1.71 GB。后续训练不要再次标准化。

作业日志：`1_data_check/normalization_input_audit/training_npz_3638952.log` 和 `.err`；独立程序日志、代码快照、提交和跟踪日志均保存在同一审计目录。完整训练数据清单为 `data_normalized_500hz/training_npz_manifest.json`，交付记录为 `data_normalized_500hz/metadata/training_npz_run_summary.json`。

## Four-class Transformer benchmark

The verified training NPZs are used by `../3_benchmarking/transformer/run_transformer_benchmark.py`. See [the benchmark README](../3_benchmarking/transformer/README.md) for the pinned reference architecture, course protocol, Slurm submission, validation policy, output paths and completion criteria. The original jobs 3639023/3639051 and CPU check 3639180 were cancelled. The user explicitly authorized updating the existing mosaic environment for GPU on 2026-12-03: current setup job 3639287, followed by direct real GPU training job 3639381. The user requested no separate diagnostic tests; old GPU job 3639265 was cancelled before execution. Current status and successor jobs are recorded in the benchmark README and logs. No additional normalization is applied.
