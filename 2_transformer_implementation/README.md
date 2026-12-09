# 逐 token 多尺度 ECG Transformer

此目录对应服务器已有的 `/work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/`。用户于 2026-12-05 要求生成模型、训练和测试代码；全部放在一个主程序 `token_scale_transformer.py` 中，由一个 Bash/Slurm 入口 `run_token_scale_transformer.slurm` 调用。随后用户明确授权在已有 A100 Small 分配运行训练，并另申请 48 小时交互式分配；执行记录如下。

## 2026-12-05：位置编码 + CLS 汇总变体（已完成）

用户授权在已有模型上加入位置编码和 CLS 并重复训练、三测试集比较。核查原实现后确认：**原模型已给 500 个 patch 添加固定正弦位置编码**，因此本实验保留该位置编码，不重复叠加。新增一个整条 ECG 共用的可学习 CLS token，以 4-head cross-attention 关注多尺度融合后的全部 500 个 token；用 `LayerNorm(CLS + Dropout(attention_output))` 经原分类头预测，替换原来的时间平均池化。CLS 作为全局查询，不为每个 patch 单独创建，也不插入局部窗口的分组序列。

三个局部分支仍各只有一个 encoder，窗口仍为 5/10/20，逐 token 尺度权重仍为 `[B,3,500]`。额外 readout 只有一次 cross-attention 和一个 LayerNorm，无新增 encoder 或 FFN。参数实测由 418,951 增至 485,383。该实验准确名称为“已有位置编码 + CLS attention pooling”，不是“原模型从无位置编码改为有位置编码”。

沿用单一主程序，增加 `--readout mean|cls`，默认 `mean`；新实验使用 `--readout cls --output-dir .../results/token_scale_cls_seed42`。原模型源码已保存在 `results/token_scale_seed42/source_snapshot.py`，SHA256 为 `6074b60f2bf39db502fbb8187cecefe814fb7ac931f943cbcd2e666bbe2d33f3`。由于新主程序扩展后 SHA256 改变，如需重跑原冻结模型的测试，应执行其原始源码快照并指定原结果目录；原检查点和历史结果不覆盖。

训练从 seed 42 重新初始化；数据、fold 划分、AdamW、学习率 3e-4、batch 64、无类别权重、最多 100 轮、patience 12 等均保持原默认设置，仍仅以 fold 9 Macro-F1 选择最佳检查点。之后固定配置，在 PTB-XL fold 10、Chapman-Shaoxing、Georgia 主分析集上评估，并与原 mean-pooling Transformer、BiLSTM、ResNet 的已有预测做逐条配对比较。原测试结果此前已查看，本次记录为后续探索性结构实验，不能声称重复使用的测试集是新近未见验证集。

日志入口为 `logs/cls_experiment_2026-12-05.log`；新结果目录为 `results/token_scale_cls_seed42/`，比较输出使用 `../3_benchmarking/token_scale_cls_macro_f1.*`。

GPU 功能验收 **3642365.20** 于 18:28:10–18:28:39 America/Chicago 完成，实测 485,383 参数；CLS 梯度、四头全序列注意力、首尾 token 影响、窗口/样本隔离、显式融合/readout、checkpoint 和训练数据接口均通过。报告为 `results/check_cls_3642365/check.json`。

正式训练 **3642365.21** 于 18:28:58–18:32:39 完成（3分41秒），第 **27 轮早停**，第 **15 轮**最佳，fold 9 Macro-F1 **0.43508379265131397**。最佳模型 SHA256：`09ae886a56e668abb6e985e2973db5a25689a58df0820c3e64b724572efc31ae`；配置指纹 `82a205d8d13cae87a43c6e6c3a5ae9adaabbe479c6ace7f7e5d9857ff3f3eb49`。代码 SHA256 `28786535538a73ec33428db973e0b1cf7fcf01afb5ba86fca2b66a644e039030`，提交入口 `48d759a7497f2c50bfb269fdfa3a4001f90b8fdde807bc0b75fd4cb906c29e4c`。

测试 **3642365.22** 于 18:33:09–18:34:04 完成，评估目录为 `results/token_scale_cls_seed42/evaluations/20261206T003327122084Z_649875/`；PTB-XL、Chapman、Georgia Macro-F1 分别为 **0.4326288707098101、0.41179205144174014、0.40228149894982707**。四模型配对统计 **3642365.23** 于 18:34:36–18:34:40 完成。上述步骤均为 **COMPLETED / 0:0**，节点 v330-007。全部时间为 2026-12-05 America/Chicago。

新版三个测试点估计均高于原版 mean，其中 PTB-XL 与 Georgia 的配对差值 95% 区间高于 0；相对 BiLSTM、ResNet 的六项差值区间均包含 0。完整 CSV/图/CI/限制见 `../3_benchmarking/README.md`。训练配置与旧版的优化、数据及训练细节逐项匹配；最佳 epoch、配置/代码/权重校验和通过，本地已保存全部新评估文件、最佳权重和运行记录。原版历史结果在以下章节保留。

```bash
# 本次已执行；不重复覆盖既有输出。
cd /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation
bash run_token_scale_transformer.slurm --on-allocation 3642365 check --readout cls --device cuda --check-data \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/check_cls_3642365
bash run_token_scale_transformer.slurm --on-allocation 3642365 train --readout cls \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_cls_seed42
bash run_token_scale_transformer.slurm --on-allocation 3642365 test --readout cls \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/token_scale_cls_seed42 \
  --cohorts test chapman_shaoxing georgia --bootstrap 1000
```


## 2026-12-05：已有分配训练与新增交互式分配

默认配置训练已在已有分配 **3642365** 的 **v330-007** 节点完成，步骤号 **3642365.17**，Slurm 状态 **COMPLETED，退出码 0:0**。步骤起止为 **2026-12-05 18:09:06–18:16:37 America/Chicago**（UTC 为 2026-12-06 00:09:06–00:16:37），耗时 **00:07:31**，其中 Python 主程序约 374.37 秒。沿用已验证的 Python 源码和本文默认参数；未执行额外调参网格或内部/外部测试。结果目录为 `results/token_scale_seed42/`，训练步骤日志为 `logs/token_scale_train_3642365.log`，持久启动器日志为 `logs/allocation_3642365.log`。启动前确认 GPU 为 NVIDIA A100-PCIE-40GB、0 MiB 使用量、没有计算进程或其他数字步骤，原分配剩余约 6.5 小时。

训练使用 14,204 条 train 和 1,787 条 validation 记录，第 **47 轮**触发早停；最佳检查点来自第 **35 轮**，fold 9 验证集 **Macro-F1 = 0.42999804407476794**。这是验证集选模结果，不能作为独立测试表现。`selection.json` 已冻结本次默认配置，`test_and_external_evaluated=false`。复核 `history.csv` 的 47 条 epoch 记录、最高验证分数与最佳 epoch 一致，检查点和配置校验和均匹配。`best.pt` SHA256 为 `46739a875a1f2279044c44c5690c256e40b2121e47c937ce9f64079fe23a6c89`；配置指纹为 `96c7542dafd9decd426d97337e16f65a2dd77333676680170fe34188b8e0c7b1`。本地同名目录已保存最佳检查点、配置、训练历史、标签统计、选择记录和执行日志；远端同时保留 `last.pt` 和源码快照。

固定随机种子与环境已记录；当前 PyTorch CUDA attention backward 提示所用 memory-efficient kernel 存在非确定性，`warn_only=True` 保留运行，不承诺 GPU 重训逐位一致。该提示和完整日志保留，训练中途未更改后端或模型代码。

新申请 **3646472 / ecg_idev_extra48h** 已于 **2026-12-05 18:08:36 America/Chicago** 提交：MCB25081、gpu-a100-small、1 节点、1 task、8 CPU、48 小时。截至 **2026-12-05 18:18:33 America/Chicago**，状态仍为 `PENDING (Resources)`，尚未分配可用节点。会话保留在 **login1** 的 tmux **`eeg_a100_extra_48h`**，已确认 idev 正常等待，排队结束后会进入分配节点。申请日志为 `logs/interactive_extra_48h_2026-12-05.log`，状态追踪见 `logs/extra_allocation_monitor_2026-12-05.log` 与 `logs/gpu_final_verification_2026-12-05.log`。原有 login2 的 `eeg_a100_48h` 会话和分配不释放；最后核对时原分配仍为 RUNNING。

```bash
# 已实际执行的入口，避免重复提交。
cd /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation
bash run_token_scale_transformer.slurm --on-allocation 3642365 train
bash run_token_scale_transformer.slurm --request-interactive

# 从本地重新连接新交互会话（TACC 指向 login1）。
ssh TACC
tmux attach -t eeg_a100_extra_48h
# 离开画面但保留会话：Ctrl-b，然后 d。
```

`--on-allocation` 创建登录节点上的持久 tmux 启动器，再用 srun 在指定分配中运行；不在登录节点计算，不使用 `--overlap`。compute 入口校验当前主机确属分配节点。首次 srun 因 TACC 要求即使指定 jobid 仍显式提供 partition 而在创建步骤前退出；补齐 `--partition=gpu-a100-small --account=MCB25081` 后成功启动，失败和重试均保留在日志。当前启动器 SHA256 为 `dd2789de8dc6b4d13d0900d3b7a8d58c5f80d37574752e950ad7f15738c3089c`；Python 主程序 SHA256 仍为 `6074b60f2bf39db502fbb8187cecefe814fb7ac931f943cbcd2e666bbe2d33f3`。

## 2026-12-05：三测试集正式评估已完成

用户随后授权与已有 BiLSTM、ResNet 在全部测试数据集上比较 Macro-F1。冻结的第 35 轮最佳检查点于 **2026-12-05 18:20:39–18:22:21 America/Chicago** 在同一 A100 节点 `v330-007` 完成正式测试，步骤 **3642365.18**，**COMPLETED / 0:0**，耗时 **00:01:42**。训练代码、检查点、归一化和测试名单均未修改；不再调参或训练。程序本体耗时约 84.59 秒。

| 测试集 | 记录数 | Transformer Macro-F1 |
| --- | ---: | ---: |
| PTB-XL fold 10 | 1,798 | 0.4020022448043815 |
| Chapman-Shaoxing | 8,795 | 0.4066052740645775 |
| Georgia 主分析 | 8,486 | 0.38333450941743996 |

正式输出为 `results/token_scale_seed42/evaluations/20261206T002057483868Z_649570/`，`metrics.json` 的 `complete=true`。保存全部逐条预测、指标、评估配置和每个数据集前 8 条记录的 `[3,500]` 尺度权重；日志为 `logs/token_scale_test_3642365.log`。本地同名目录已镜像上述文件。训练选择文件保持冻结时的历史内容（其中 `test_and_external_evaluated=false` 描述冻结时点），当前测试完成状态由独立 evaluation 目录的 `metrics.json` 记录。

```bash
# 已执行，不必重复运行模型前向。
cd /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation
bash run_token_scale_transformer.slurm --on-allocation 3642365 test \
  --cohorts test chapman_shaoxing georgia --bootstrap 1000
```

三模型的统一比较复用上述预测和基准缓存，见 `../3_benchmarking/README.md`。Georgia 与基准的主分析一致，排除 58 条全零指示记录；其置信区间只能按记录重抽样。所有模型均为 seed 42 的单次训练结果。

## 固定模型

输入为已归一化的 12 导联、500 Hz、前 5 秒 ECG，即 `[B,12,2500]`。一个 `Conv1d(12,128,kernel_size=5,stride=5)` 将每 5 个采样点转换为一个 token，得到 500 个 128 维 token。该卷积之后没有额外卷积、激活或池化；加固定正弦位置编码。

三个独立并行分支的窗口分别为 5、10、20 tokens，**每个分支只有一个 encoder block**。每个 block 使用 4 heads、FFN 256、GELU、dropout 0.1、pre-LayerNorm 和残差，分支末端使用 LayerNorm。窗口分组后独立计算 attention，再恢复原始时间顺序；不建立整个 500×500 的 attention 矩阵。没有移位窗口或附加全局层。

三个分支均输出 `[B,500,128]`。同一时间位置拼接得到 384 维，所有位置共享 `Linear(384,32) → GELU → Linear(32,3)`。softmax 沿三个尺度计算，三个权重之和为 1。返回和保存的权重形状为 **`[B,3,500]`**，顺序为小、中、大尺度。每个权重乘对应分支的整个 128 维 token；融合后沿时间 mean pooling，再经 dropout 和 `Linear(128,4)` 输出 logits。分类损失之前不手动 softmax。

参数量预计 418,951，验证时以实例化模型计数为准。5 个点为 10 ms，三个窗口覆盖 50/100/200 ms。固定嵌套窗口不能在最大 20-token 窗口边界之间交换 token 信息；末端平均汇总不同窗口的特征。尺度权重用于分析模型偏好，不等同于因果重要性或 Integrated Gradients。

## 数据与划分

用户已确认数据集已经划分好；本程序直接复用现有训练、验证、测试文件和外部测试名单，不重新划分。三个数据来源的既有预测目标为四类：`Normal=0, CD=1, STTC=2, HYP=3`。延续已有冻结的标签映射，不重新处理多诊断标签。

| 数据集 | 用途 | 记录数 | Normal / CD / STTC / HYP |
| --- | --- | ---: | --- |
| PTB-XL folds 1–8 | 训练 | 14,204 | 9,249 / 1,383 / 1,630 / 1,942 |
| PTB-XL fold 9 | 调参、早停、选最佳 checkpoint | 1,787 | 1,130 / 173 / 224 / 260 |
| PTB-XL fold 10 | 冻结后的内部测试 | 1,798 | 1,139 / 176 / 226 / 257 |
| Chapman-Shaoxing | 冻结后的外部测试 | 8,795 | 5,616 / 1,145 / 1,239 / 795 |
| Georgia | 冻结后的外部测试 | 8,486 | 3,641 / 1,137 / 2,225 / 1,483 |

PTB-XL 读取 `data_normalized_500hz/{train,validation,test}.npz`，不使用 `1_data_check/ptbxl_splits_500hz/` 中较早的未归一化 NPZ。输入为 `X: float32[N,12,2500]`、`y: int64[N]`。检查患者隔离、fold、类别顺序和完成状态；训练前仅检查 test 的标识与划分，不读取 test 波形和标签参与选模。

外部数据复用 `3_benchmarking/resnet/results/seed42/{chapman_shaoxing,georgia}_cohort.json` 中冻结的纳入记录和标签，去掉 `all_indicators_zero` 的记录后读取对应的标准化波形前 2500 点。`external1_ecg_arrhythmia/` 的所有 45,055 条记录不等于 Chapman 子集。Georgia 主分析沿用排除 58 条全零 indicator 记录的口径。

所有数据已使用 PTB-XL 训练集统计量归一化，代码不再次标准化、不重新拟合测试数据统计量。固定 `stats_id` 为 `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`。保存元数据/代码指纹，沿用已有波形校验记录，不再次全量扫描或哈希大型 ECG 文件。

## 训练、调参与独立测试

默认 seed 42、batch 64、AdamW 学习率 3e-4、weight decay 0.01、betas=(0.9,0.999)、eps=1e-8、FP32、梯度范数上限 1.0、最多 100 epochs、patience 12、min_delta 1e-4。默认普通交叉熵；`--class-weights balanced` 使用训练标签计算 `N_train / (4 × n_class)`，不同时过采样。启用后训练和验证 loss 都使用这组训练权重，选模 Macro-F1 的计算口径不变。最高 fold 9 Macro-F1 对应 `best.pt`；早停的 min_delta 不改变最佳 checkpoint 的选择标准。`last.pt` 用于显式恢复中断训练。

建议预先限定调参范围为学习率 `{1e-4, 3e-4}` 和 class weighting `{none, balanced}`，其余结构固定。每个候选使用不同输出目录，仅按 fold 9 Macro-F1 比较；完成选择并冻结后，才对选定候选执行 test。无需执行所有四个候选才能使用单一默认配置，但应记录实际尝试的全部设置，不能用内部或外部 test 选择候选。

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation

# 验证实现与数据接口；不对真实数据拟合，也不运行 held-out 测试。
sbatch -p development -t 00:10:00 run_token_scale_transformer.slurm check --check-data

# 默认配置训练；不会自动读取测试波形或运行测试。
sbatch run_token_scale_transformer.slurm train

# 如果预先决定比较另一候选，使用独立目录，仅以 fold 9 选模。
sbatch run_token_scale_transformer.slurm train --lr 1e-4 --class-weights balanced \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/results/lr1e4_balanced_seed42

# 训练完成并确定全部选择后，独立执行内部和外部测试。
sbatch run_token_scale_transformer.slurm test
```

同一提交脚本把附加参数传给主程序。更改学习率、类别权重或随机种子时，同时指定新的 `--output-dir`；test 使用与所选训练相同的 `--output-dir`。不覆盖已完成实验，不自动创建新的模型版本。若训练中断，使用相同训练参数及输出目录并加 `--resume`。

Slurm 默认资源为 MCB25081、gpu-a100-small、1 节点、1 task、8 CPU、4 小时；使用已有 Mosaic 环境 `/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python`，已核对 Python 3.11.18、PyTorch 2.8.0+cu126、NumPy 2.2.5、scikit-learn 1.9.1。check 使用上述 development/10 分钟覆盖和 CPU，无安装步骤。提交前 `logs/` 已由部署创建。提交脚本要求在 Slurm 分配中执行，不在登录节点训练。

训练输出默认位于 `results/token_scale_seed42/`：`config.json`、`source_snapshot.py`、`training_labels.json`、`history.csv`、`best.pt`、`last.pt`、`selection.json` 和 `execution.log`。`last.pt` 原子保存模型、优化器、随机状态、历史和最佳模型副本；若在保存过程中中断，恢复时从最近完整的 `last.pt` 重建 `best.pt`。尚未完成首个 epoch 时没有可恢复 checkpoint，应保留失败日志并使用新目录重试。同一输出目录有进程锁，避免并发写入。测试输出单独放在该训练目录的 `evaluations/<时间戳>/`，保存每个记录的真实类别、概率、预测、混淆矩阵、每类指标以及总体 Macro-F1、Micro-F1、accuracy 等；默认前 8 条记录额外保存 `[N,3,500]` 门控权重（`--save-gates` 控制数量，0 表示不另存）。Macro-F1 为选模主指标，四类单标签任务中的 Micro-F1 等于 accuracy。`--cohorts test chapman_shaoxing georgia` 是默认测试范围，`--bootstrap 1000` 是默认重复数。

bootstrap 描述固定模型在测试记录抽样上的不确定性，不包含重新训练波动。PTB-XL 使用真实患者 ID；Chapman 沿用一人一条记录的来源依据；Georgia 无可靠患者映射，只能报告记录级区间，不能宣称患者级区间。

## 复核记录

已读取远端 AGENTS.md、现有目录、归一化 README/manifest、既有模型与数据 loader、冻结外部 cohort 和计算环境。远端 `2_transformer_implementation/` 在本次开始时为空。连接失败及重试记录保留在本地 `transformer_eeg_normalization/logs/model_setup_*_2026-12-05.log`；本任务后续部署和验证记录保存在本目录 `logs/`，每次作业保留独立日志。

实现验证已完成：CPU development 作业 **3646440** 为 **COMPLETED，退出码 0:0，耗时 00:02:02**；节点 `c310-005`，提交入口从 2026-12-05 23:50:06 UTC 运行至 23:52:07 UTC。命令为上面的 `check --check-data`。Python 主程序执行约 40.78 秒；作业其余时间包含环境加载与启动/结束开销。

验证报告 `results/check_3646440/check.json` 的 `passed=true`：实际参数量 **418,951**，logits `[4,4]`、门控 `[4,3,500]`，每 token 三尺度权重之和为 1；CNN、三个分支、门控网络均获得有限非零梯度；样本间和窗口间隔离、显式三项加权融合、合成不均衡标签下的训练/验证、指标计算、随机初始化复现、checkpoint 保存/读取均通过。训练/验证元数据及其患者隔离通过；加载 14,204 条已有归一化训练记录，仅对其中第一条做前向接口检查，输出 `[1,4]` 和 `[1,3,500]`。未对真实数据拟合，未读取内部/外部测试波形运行评估。

完整 CPU 验证作业日志为 `logs/token_scale_3646440.log`，程序日志为 `results/check_3646440/execution.log`；本地镜像已保存这两个日志与 check.json。独立静态复核确认数据选择与尺度形状；已修复中断时 best/last checkpoint 不一致的恢复问题。随后完成的 A100 训练、fold 9 验证及正式内部/外部测试结果见文首。

验证对应源码 SHA256：`token_scale_transformer.py = 6074b60f2bf39db502fbb8187cecefe814fb7ac931f943cbcd2e666bbe2d33f3`；提交入口 SHA256：`run_token_scale_transformer.slurm = b807dc88cd0e2f4546a76327803cbe9d372f0203f1766b5582f7bd15f4f9e321`。

API 核对依据：[PyTorch 2.8 Conv1d](https://docs.pytorch.org/docs/2.8/generated/torch.nn.Conv1d.html)、[TransformerEncoderLayer](https://docs.pytorch.org/docs/2.8/generated/torch.nn.TransformerEncoderLayer.html)。
