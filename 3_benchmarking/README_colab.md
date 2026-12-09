# ECG 四分类：Colab benchmark 运行说明

状态（2026-12-03）：已读取 TACC 项目说明、生成代码和标签元信息；已完成三个模型的本地 CPU 合成数据验证。**尚未在 Colab 执行、尚未传输完整波形、没有训练成绩。** Colab 浏览器自动控制当前不可用，用户需要打开 notebook 运行；不需要先把波形下载到 laptop。

## 范围与复用

用户指定的是两套框架，采用三个起步模型覆盖它们：BenchMD 原始 Transformer encoder、PTB-XL ResNet Wang、PTB-XL 单向 LSTM。均从头监督训练。此运行包是对用户现有四分类任务的适配，不是完整 BenchMD 自监督预训练与迁移实验，也不能将结果直接称为论文原始任务的复现成绩。

唯一新主程序是 `3_benchmarking/run_colab_benchmarks.py`，Bash 入口是同目录 `run_colab_benchmarks.sh`。复用 TACC 已有 `3_benchmarking/transformer/run_transformer_benchmark.py` 的数据校验、种子和检查点工具；原文件以 SHA256 `3a36bba6323758ce1d1aca87a0083fc045867cfcb6d20d0c7167089f57a5afeb` 固定。已有 TACC Transformer 实验使用另一参考架构，其任务、环境和结果未被本任务修改。

| 上游 | 固定 commit | 复用内容 |
|---|---|---|
| [BenchMD](https://github.com/rajpurkarlab/BenchMD) | `2d1fe92290c65b685ad524b2f3c42306c704e212` | 原模型、patch embedding、模型与监督训练配置、冻结标签 CSV、外部验证分区 |
| [PTB-XL benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking) | `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa` | 原 ResNet/LSTM、初始化、基线配置、随机/固定裁剪、记录级最大聚合、官方 macro-AUC evaluator |

上游克隆保留原样，关键源文件在运行时核对 SHA256。PTB-XL 的四个旧 fastai 辅助接口（Flatten、Lambda、bn_drop_lin、listify）采用明确记录的局部兼容实现；架构文件不重写。保留 fastai 1.0.61 的 Apache-2.0 许可证和两仓库许可证于 `licenses/`。

## 已核实的数据合同

来源：`/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz`。路径虽然含 EEG，真实数据是 ECG。

| 文件 | shape | 官方 fold | Normal | CD | STTC | HYP |
|---|---|---|---:|---:|---:|---:|
| train.npz | `[14204,12,2500]` | 1–8 | 9249 | 1383 | 1630 | 1942 |
| validation.npz | `[1787,12,2500]` | 9 | 1130 | 173 | 224 | 260 |
| test.npz | `[1798,12,2500]` | 10 | 1139 | 176 | 226 | 257 |

`X` 为 float32，`y` 为 int64 单标签，`0/1/2/3 = Normal/CD/STTC/HYP`。12 个标准导联，500 Hz，每条取前 5 秒。标签使用已有导出映射：冻结 BenchMD label `0/1/3/6` 对应这四个 ID，其余不纳入。训练程序不会重新选择诊断、扩充类别、重排标签或重新划分患者。

已有标准化是逐导联 z-score；参数只在完整 PTB-XL train 的 17,418 条、每条 5,000 点上拟合。随后筛选四类并裁剪，**不再次标准化、不重新拟合统计量**。统计量 ID 为 `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`。原导出作业 `3638952` 的清单记录了逐条波形/标签校验与患者独立性；本任务读取了该证据，尚未自行读取完整 NPZ。Colab 会再核对字节数、SHA256、数据类型、shape、有限值、类别顺序及患者/记录无交叉。

三份 NPZ 合计 2,145,525,129 bytes（2.15 GB）。默认外部验证还需要原标准化 signals/offsets/records，总传输量约 15.5 GB。它们直接放在 Colab 临时磁盘，不占用 Drive 的同等数据容量；Drive 保存代码运行记录和模型。Colab 运行时释放后，临时数据需要重新传输；同一运行时内中断可续传 `.partial`，完成后校验完整 SHA256。

## 数据到 Colab 的路线

`TACC → Colab /content/ecg_benchmarks/data_normalized_500hz`，结果写入 `Google Drive/MyDrive/ecg_benchmarks/colab_reference`。

Notebook 内嵌代码和小型清单，不含波形、密码、令牌或 SSH 私钥。传输阶段用 Paramiko SFTP 连接 `login2.ls6.tacc.utexas.edu`，用户名 `jiafeng24`。主机公钥固定为本机已信任 SSH 配置中的 ed25519 key；不自动接受未知/变化的主机密钥。按 Colab 的隐藏输入提示输入 TACC 密码和 MFA，凭证只用于当前连接，不保存到 notebook 或日志。Laptop 上的已登录会话不能直接替代 Colab VM 的登录认证。

SFTP 只读取已有文件，不在 TACC 登录节点运行模型、压缩或校验计算。Colab 上校验下载数据。若机构网络限制导致 Colab 无法连 TACC，保留日志再选择 TACC→Drive 等替代路线；不自动公开数据或建立端口暴露。

## 模型与训练协议

| 项目 | BenchMD | PTB-XL ResNet Wang | PTB-XL LSTM |
|---|---|---|---|
| 参数量 | 9,599,364 | 473,220 | 903,556 |
| 输入 | 5 秒全段 | 原 2.5 秒裁剪 | 原 2.5 秒裁剪 |
| 模型 | 原 12 层、dim256、8 heads、dim_head64、MLP512、patch25 | 原 ResNet Wang + 128 维分类头 | 原两层单向 LSTM、hidden256 + 128 维分类头 |
| 损失 | 单标签交叉熵 | 四列 one-hot BCE | 四列 one-hot BCE |
| epochs | 100 | 50 | 50 |
| batch / workers | 128 / 0 | 128 / 0 | 128 / 0 |
| optimizer | AdamW，lr=1e-4，wd=1e-4 | AdamW，max lr=.01，wd=.01，beta2=.99 | AdamW，max lr=.001，wd=.01，beta2=.99 |
| schedule | 无 | 原 fastai1 OneCycle 公式 | 同左，梯度裁剪 .25 |
| 精度 | CUDA FP16 AMP | FP32 | FP32 |
| checkpoint | 最高源验证 macro-AUC，平分取更早 | 最后 epoch，原默认 | 最后 epoch，原默认 |

共同 seed=0，训练 `drop_last=True`，无额外 class weights、重采样、增强或 early stopping。每个 epoch 110 个训练 batch。BenchMD 的 5 秒输入形成 100 个 patch，加 CLS 共 101 token；分类走原 `prehead=True` 后接 `Linear(256,4)`。保留原投影头的 128 输出配置，不误用投影头当分类器。

PTB-XL 使用原 `TimeseriesDatasetCrops`：训练随机取 1,250 点，评估用间隔 625 点的三个完整窗口；每类 sigmoid 分数按原函数取记录级最大值。保留原训练裁剪末尾起点规则。OneCycle 使用原阶段索引，beta1 从 .95→.85→.95；未用现代 OneCycleLR 的不同索引替代。原 LR finder 仅作诊断，本适配省略其运行，因此随机数消耗不等同旧 Learner。旧框架训练调度迁移为 PyTorch，依赖版本、数值实现和 GPU 不承诺历史逐位相同。

为了保留用户已有处理，本任务不调用上游不兼容的标签任务选择器或再次应用上游标准化。BenchMD 原全记录 range normalization、10 秒和 CSV train/val，以及 PTB-XL 原默认 100 Hz、单一全局标量标准化、多标签任务，都与本数据不同；这些是有记录的任务适配，不能隐去。

## 外部评估与限制

默认 `--external val`，沿用冻结 BenchMD 外部 `val` 分区，再保留现有四类。两个框架使用相同外部记录与标签；外部数据不用于拟合、早停或选择 checkpoint。

| 外部集合 | 可用标准化记录 | 冻结 CSV 覆盖 | 默认 val 四类 | 可选 all 四类 |
|---|---:|---:|---:|---:|
| ECG-arrhythmia | 45,055 | 10,247 | 1,784 | 8,795 |
| Georgia | 10,338 | 10,338 | 1,720 | 8,544 |

ECG-arrhythmia 的 34,808 条没有冻结 Chapman 标签对应项，明确不评分，不现场推测标签。所有排除原因和分母保存为 `external_cohorts/<val或all>/*_{selected,excluded,audit}.json`。

Georgia 默认集合有 13 条上游七个指示列均为零、但冻结 CSV 已分配标签的记录。主结果保留原标签，另提供排除这 13 条的敏感性结果；不把它们误称为没有原始诊断，也不静默重标。默认集合另含 15 条仅 2,500 点的记录，本 5 秒任务纳入；这是相对 BenchMD 原严格 5,000 点长度筛选的记录范围变化。完整审计位于 `validation/external_label_audit.md`。

AUROC 使用与原代码一致的 sigmoid 类别分数；PTB-XL 调用官方 evaluator，并与逐列二元 AUC 校验。分数不要求四列之和为 1，不再 softmax。另报告 argmax 单标签 accuracy、macro-F1、每类 precision/recall/F1、混淆矩阵。若一个集合缺少某类正例或负例，AUC 明确为 null，不偷偷平均掉该类。

## 运行与恢复

在 Colab 打开 `ECG_four_class_benchmarks.ipynb`，选择 GPU，依次执行：挂载 Drive → 展开内嵌运行包 → 补充依赖与固定仓库 → GPU 合成数据自测 → TACC SFTP 取数据 → 正式训练。保留 Colab 现有 PyTorch/torchvision，安装额外依赖时固定这两个现有版本；完整 pip freeze 保存到每次执行的环境文件。

等价 Bash 入口（由 notebook 提供实际绝对路径）：

```bash
bash 3_benchmarking/run_colab_benchmarks.sh setup
bash 3_benchmarking/run_colab_benchmarks.sh selftest --device cuda --batch-size 128 --output /持久目录/selftest
bash 3_benchmarking/run_colab_benchmarks.sh train --device cuda --batch-size 128 \
  --external val --models benchmd resnet lstm --output /持久目录/colab_reference
```

传输在 notebook 的 Python 单元中调用同一主程序的 `stage`，以便 `getpass` 显示隐藏输入；不要用不能交互输入的后台 shell 完成 MFA。

中断后重新执行相同训练命令。每 epoch 原子保存 optimizer、scaler、全局/loader RNG、global_step、history 和选中 checkpoint 引用；只恢复已提交 epoch，未完成 epoch 从头重跑。程序和训练配置、数据身份、Python/PyTorch/NumPy/CUDA/GPU 不一致时拒绝覆盖，使用新结果目录。

`--external none` 可先完成内部测试；之后用相同输出目录加 `--external val` 或 `all` 补外部评估，复用已完成训练与冻结 checkpoint。评估结果按 `evaluation_none/val/all` 分开，训练身份不因外部分区改变。不要根据外部成绩重新选择模型。

显存不足时使用新结果目录并降低 `--batch-size`，同时把 selftest 的 batch 改为相同值。这是训练 batch 及更新次数的配置变化，不宣称与 batch128 完全同一实验。不要将缺失 GPU 自动当作 CPU 正式训练。

## 结果、日志与完成判据

每次执行保存独立时间戳日志、状态与环境清单，包含命令、资源、版本、代码 hash、作业/运行 ID、起止时间、进度、错误和退出状态。Bash console log 的目录由 `COLAB_LOG_DIR` 指定；notebook 将它指向 Drive。失败与重试文件保留。

每个 `<output>/<benchmd或resnet或lstm>/seed0/` 保存 `config.json`、`history.json`、`last.pt`、按 epoch 命名的 selected checkpoint、`selection.json`、内部测试预测；`evaluation_val/` 等保存各集合预测与指标。选择 checkpoint 的 hash 在读取 held-out 波形之前固定。恢复优先复用匹配 checkpoint、ID 和标签的预测缓存。

某模型只有在相应 `evaluation_<protocol>/metrics.json` 存在且 `complete: true`、该次进程退出码为 0 时才算完成。三个模型都达到此标准才能报告本起步比较全部完成。自测成功不等于真实训练完成。

## 已执行的验证

本机隔离环境：Python3.9.6、torch2.7.1、torchvision0.22.1、NumPy2.0.2、timm1.0.22，2 CPU 线程。人工合成数据验证三个原架构的导入、forward/backward、官方裁剪数和数值、最大聚合、官方 AUC、不同初始化对象的 checkpoint 恢复，以及 optimizer/RNG/loader 状态恢复后的下一步更新。三个模型恢复后的最大参数差均为 0。未读取真实测试波形，没有运行生产数据训练。

`validation/selftest.json` 与相关日志记录实际验证版本和 hash；CPU 未验证 CUDA、FP16 或完整 batch128 的显存。Notebook 在下载大数据前使用真实 GPU 和目标 batch 再执行自测；GPU 结果由当次运行生成。TACC 上已有导出作业的验证证据与本任务新增验证保持区分。
