# 数据检查、标准化与训练输入导出

Git checkout 包含四个步骤的源码、原 Bash/Slurm 入口及方法说明；原始 ECG、标准化数组、标签逐记录表、历史日志和统计图不随 Git 发布。先按 [数据说明](../data/README.md) 恢复相应输入，再运行所选步骤。历史“已完成”记录描述原 TACC 运行，不表示新 checkout 已有这些产物。

| 步骤 | Python / Bash 入口 | 输入与输出 |
|---|---|---|
| 原始 PTB-XL 划分 | `1_extract_ptbxl.py` / `1_extract_ptbxl.slurm` | 官方 CSV、500 Hz WFDB、来源 SHA256 清单 → `ptbxl_splits_500hz/{train,validation,test}.npz` |
| 训练统计量标准化 | `2_normalize_ecg.py` / `2_normalize_ecg.slurm` | 原始 WFDB、冻结 quarantine 方案 → `data_normalized_500hz/` 的 NPY、索引、元数据与 manifest |
| 四类训练输入 | `3_export_training_npz.py` / `3_export_training_npz.slurm` | 已标准化数据、冻结 BenchMD 标签 → `data_normalized_500hz/{train,validation,test}.npz` |
| 分布检查 | `4_plot_signal_distributions.py` / `4_plot_signal_distributions.slurm` | 标准化波形、标签与 manifest → 新的 `signal_distributions_500hz/` 运行目录 |

第二步是指向 `../scripts/normalization/` 的相对符号链接；第一步和第三步也复用该目录的读取模块和测试。因此需要完整仓库，不能单独复制本目录。标准化直接读取原始 WFDB，不读取第一步导出的 NPZ。

## 固定数据规则

PTB-XL 官方 folds 1–8 用于训练、fold 9 用于选择、fold 10 用于内部测试。标准化只从完整训练集 17,418 条、每条 5,000 点估计逐导联均值和总体标准差，随后统一应用于各集合；不因筛选四类或截取五秒重新拟合。

四类训练导出保留 Normal/CD/STTC/HYP，将原 BenchMD 标签 `0,1,3,6` 映射为 `0,1,2,3`。输入为标准导联顺序的前 2,500 点（500 Hz、五秒），float32 `[N,12,2500]`；不新增滤波、重采样、padding 或增强。固定四类数量为训练 14,204、验证 1,787、内部测试 1,798；患者与记录跨划分不交叉。外部主分析为 Chapman 8,795、Georgia 8,486，Georgia 排除原定 58 条全零目标记录。

## 运行前提与入口

在仓库根目录查看参数，不读取完整波形：

```bash
python 1_data_check/1_extract_ptbxl.py --help
python 1_data_check/2_normalize_ecg.py --help
python 1_data_check/3_export_training_npz.py --help
python 1_data_check/4_plot_signal_distributions.py --help
```

现有 `.slurm` 和 `render_focus_band.sh` 保留原 TACC 根目录、账户、分区及 Python 路径。**迁移主机时必须先适配这些设置和日志目录；仅覆盖 `sbatch --chdir` 不会改掉脚本内部的绝对路径。** 原环境恢复完毕或完成适配后，通过对应 Bash/Slurm 入口提交，以保存资源、命令、环境、源码哈希、作业号和退出状态。提取/导出/分布检查为 CPU 任务，无 GPU；具体资源见各脚本头部。

恢复输入包括原始数据及官方校验清单、`normalization_input_audit/benchmd_labels/`、原 quarantine 方案和标准化目录的 manifest。第三步需要标准化 NPY 和记录元数据；`--verify` 检查已恢复的产物，并不下载缺失文件。`--render-only`、`--focus-bands` 同样需要对应的已保存统计数组。43 次 HPO Release 不包含这些波形或准备阶段归档。

程序按来源指纹与内容哈希验证已有产物，拒绝复用不兼容结果。训练 NPZ 的 `X` 不能直接 mmap，读取整个数组需要相应内存。方法细节见 [标准化说明](../scripts/normalization/README.md) 与 [分布检查说明](SIGNAL_DISTRIBUTIONS_README.md)；其中历史输出路径是外部恢复位置。
