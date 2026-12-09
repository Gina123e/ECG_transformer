# Data check：PTB-XL 划分提取与 ECG 标准化

项目根目录：`/work/11260/jiafeng24/ML.course/transformer.EEG`

本目录提供两个按职责编号的程序入口：

| 步骤 | Python 入口 | Bash 提交入口 | 作用 |
| --- | --- | --- | --- |
| 1 | `1_data_check/1_extract_ptbxl.py` | `1_data_check/1_extract_ptbxl.slurm` | 从原始 PTB-XL 的 500 Hz 波形按官方 fold 导出三份未标准化 NPZ |
| 2 | `1_data_check/2_normalize_ecg.py` | `1_data_check/2_normalize_ecg.slurm` | 仅用 PTB-XL train 估计逐导联均值、标准差，并标准化训练、验证、内部测试及两个外部测试集 |

第二步的两个编号入口是指向现有 `scripts/normalization/normalize_ecg.py` 和 `scripts/normalization/run_normalization.slurm` 的符号链接，同一份实际代码，不复制一份平行实现。第一步复用该模块的 WFDB 校准、导联排序和校验工具；没有增加新的通用模块。

## 第一步：未标准化 PTB-XL NPZ

当前导出状态：**已完成并通过验收**。作业 `3636131` 为 `COMPLETED`，退出码 `0:0`，耗时 `00:02:36`；3 份 NPZ 共 21,799 条记录。4 项人工数据测试通过，根目录及三个集合的 manifest 均标记完成。

原始输入：`data/1.data/physionet.org/files/ptb-xl/1.0.3/` 中的 `ptbxl_database.csv`、`records500/` 和来源审计中的官方 SHA256 清单。

| NPZ 路径（相对项目根目录） | `strat_fold` | 记录数 | `X` 形状 |
| --- | --- | ---: | --- |
| `1_data_check/ptbxl_splits_500hz/train.npz` | 1–8 | 17,418 | `[17418, 12, 5000]` |
| `1_data_check/ptbxl_splits_500hz/validation.npz` | 9 | 2,183 | `[2183, 12, 5000]` |
| `1_data_check/ptbxl_splits_500hz/test.npz` | 10 | 2,198 | `[2198, 12, 5000]` |

`X` 是按头文件 gain、baseline、单位换算后的物理电压，单位 mV，float64；不做 z-score、滤波、裁剪或 padding。保留 float64 是为了与标准化程序从原始波形读出的数值一致。导联顺序为 `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`。

NPZ 同时保存 `ecg_id`、`patient_id`、`strat_fold`、`scp_codes`、`metadata_json`、`lead_names`、`sampling_rate`、`physical_unit`、`normalization_applied`、`split` 和 `folds`。`scp_codes` 保留原始诊断代码字符串，`metadata_json` 保留原始 CSV 行；没有替用户定义具体分类任务的数值标签 `y`。所有字段均为数值、布尔或 Unicode 数组，读取不需要 pickle。

在项目根目录提交：

```bash
sbatch 1_data_check/1_extract_ptbxl.slurm
```

使用服务器 Python 3.9.7、NumPy 1.21.2、SciPy 1.6.1；CPU 分区 `development`，1 个节点、1 个任务、每任务 4 CPU，最长 2 小时，数值库线程数固定为 1。只复核已生成文件时，提交 `sbatch --export=ALL,PTBXL_EXTRACT_VERIFY=1 1_data_check/1_extract_ptbxl.slurm`；主程序的 `--verify` 不改写 NPZ。设置 `PTBXL_EXTRACT_COMPRESSION=deflate` 可选择 level 1 压缩，新配置不会覆盖不兼容的已有产物。

在计算节点读取，例如：

```python
import numpy as np

path = "/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/ptbxl_splits_500hz/train.npz"
with np.load(path, allow_pickle=False) as data:
    X = data["X"]  # float64, [record, lead, time]，未标准化 mV
    folds = data["strat_fold"]
    original_labels = data["scp_codes"]
```

NPZ 中读取整个 `X` 会把这个数组载入内存，训练集 `X` 约 8.36 GB；应在计算节点操作。后续直接训练应优先使用已经生成的 `data_normalized_500hz/` 及其 memory mapping 读取接口。

默认使用未压缩 ZIP64 NPZ，逐条写入波形，避免导出阶段一次堆叠全部数据。校验阶段按集合依次读取；检查官方源文件哈希、ID/患者划分无交集、数组维度和有限值、标签顺序及每个集合首/中/末三条记录与原始波形精确一致。存在的产物只有在输入指纹、输出校验和和完整验证都一致时才能复用，不覆盖不兼容文件。

## 第二步：训练统计量标准化

这一步已经由作业 `3636120` 完成并通过验收。输出位于：

`/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/`

该目录有 `ptbxl_train/`、`ptbxl_validation/`、`ptbxl_test/`、`external1_ecg_arrhythmia/`、`external2_georgia/` 五个集合，共 77,192 条标准化记录；另 103 条外部异常记录保存于 quarantine 清单，原始文件保留。训练统计量只从 PTB-XL fold 1–8 估计，所有集合使用同一组 12 个均值和总体标准差。

每个标准化集合保存 `signals.npy + offsets.npy + records.jsonl`，读取接口返回单条 `[12, T]` 波形。第二步使用 NPY 和长度索引，以支持外部记录的不同长度，并供训练按需 memory mapping 读取。

需要复现时，在项目根目录提交：

```bash
sbatch 1_data_check/2_normalize_ecg.slurm
```

**来源说明：已完成的 normalization 直接读取原始 WFDB 波形，并按同样的官方 fold 划分；它没有读取本次后补导出的 NPZ。当前重跑第二份代码也仍读取原始 WFDB，不会自动读取这些 NPZ。** 两个程序各自完成一个职责，新增 NPZ 提供显式、可检查的原始划分产物；本次不重算已经验收的标准化结果。第二步的完整方法、固定统计量指纹、异常处理、读取代码和复现命令见项目 `scripts/normalization/README.md` 或输出 `data_normalized_500hz/README.md`。

## 运行记录与复现

继续使用已有日志目录 `1_data_check/normalization_input_audit/`，不另建平行日志目录。第一步日志名称为 `ptbxl_extract_<job_id>.log` 和 `.err`；第二步为 `normalization_<job_id>.log` 和 `.err`。Bash 记录执行命令、资源、环境、参数、源代码校验和、作业号、开始/结束时间、进度和退出状态。已有失败与重试日志保留。

第一步本次作业号为 `3636131`，提交日志为 `ptbxl_extract_submission_20261203T111242Z.log`；本次代码、Bash、复用的读取模块和测试已归档为 `ptbxl_extract_code_3636131.tar.gz`。新增 4 项测试复用 `scripts/normalization/test_normalize_ecg.py` 的 `PTBXLExtractionTests`，覆盖值与元数据保持、缓存复用、患者交叉拒绝、源波形及 NPZ 篡改拒绝；日志为 `ptbxl_extraction_synthetic_tests_20261203T111139Z.log`。以上日志和归档都位于既有审计目录。

第一步运行于节点 `c304-005`，Slurm 分配开始时间为 2026-12-03 11:12:44 UTC，脚本于 11:12:45 UTC 开始、11:15:20 UTC 正常退出；实际分配 1 个节点、128 CPU。生产 stderr 为空。程序完成所有波形有限值检查、完整元数据顺序检查，以及每个集合 3 条记录的原始物理值精确比对；最终又逐条核对全部 21,799 条记录与已有标准化 PTB-XL 集合的 ID、fold、患者、标签及顺序，全部一致。患者划分无交集，ID 唯一。

详细机器可读结果为 `1_data_check/ptbxl_splits_500hz/run_summary.json`，完成与文件校验和为该目录的 `manifest.json` 及 `train.manifest.json`、`validation.manifest.json`、`test.manifest.json`；最终交付检查日志为审计目录的 `ptbxl_extract_delivery_3636131.log`。三个 NPZ 实际大小分别为 8,444,336,945 / 1,057,607,799 / 1,064,813,326 字节（包含元数据）。

| 复现文件 | SHA256 |
| --- | --- |
| `1_extract_ptbxl.py` | `7081e5d6b95fc6e0d9af64d08179ad36761890fc92f9a5c76deaaee880d96bba` |
| `1_extract_ptbxl.slurm` | `2d9f4307e7308351625c90afbe29292511dff1142c1293b263b2cd75f7fb6619` |
| `ptbxl_extract_code_3636131.tar.gz` | `129a0cba5ed718890d2d273e1ea51c122db4678c199200661dca8ba26a3d5f99` |

第二步记录已完成，详见其 README 和 `data_normalized_500hz/metadata/run_summary.json`。本次补齐 NPZ 没有改写已有标准化波形、统计量或数据划分。
