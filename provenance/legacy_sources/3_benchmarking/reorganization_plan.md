# ECG benchmark 整理目标与待确认事项

日期：2026-12-06（America/Chicago）。状态：**供用户审阅的计划，尚未迁移、改训练代码或补实验**。

本计划依据现有目录、源代码、冻结配置、预测缓存、结果汇总和日志制定。用户要求路径变化及补实验先确认；本次仅新增计划和审计记录。目标中的 `model/` 是项目根目录下的相对路径，不是操作系统 `/model`。

## 1. 目标及目录职责

- `hypersearch_bench/`：完整超参数搜索记录、搜索编排、去重、验证集选模与报告。
- `baseline_bench/`：BiLSTM、ResNet、冻结主模型的统一评价与公平比较；保留历史比较的原条件标识。
- `model/`：主模型、所有已有备选设计与基线定义；独立的统一 `train.py`、`train.slurm`；训练与单模型评估产物。
- 训练产物只存一份。两个 benchmark 通过 `run_id` 引用 `model/runs/`，不复制一套主模型训练、checkpoint 或预测。
- 当前历史主模型明确为 **D256/W2、单尺度、100 patches、4 heads、2 layers、CLS+Max**，选定类别权重 `[1,5,2,9249/1942]`，保留三个 seed。新 D256 多尺度设计登记为待实现，不将其冒称为已有模型。

```text
<project-root>/
├── README.md                         # 安装、数据、复现路线、结果入口
├── AGENTS.md                         # 老师的 AI 可直接遵循的运行约定
├── pyproject.toml                    # 可安装项目、依赖与模块入口
├── requirements.lock                # 按真实运行环境核验后锁定版本
├── .gitignore                       # 原始数据、大权重、临时缓存不直接入 Git
├── .github/workflows/validate.yml    # 配置/清单/小型接口验证，不自动启动训练
├── configs/
│   └── runtime.example.yaml         # 数据根、输出根、设备、Slurm 资源与环境
├── data/
│   ├── README.md                    # 获取/准备已有数据的步骤；不重复标准化
│   └── manifests/                   # 固定 folds、标签、归一化、cohort 与校验和
│
├── model/
│   ├── README.md                    # 模型清单、训练/评估命令、完成状态
│   ├── registry.yaml                # model_id → 模型类、配置、实现/完成状态
│   ├── train.py                     # 唯一单模型入口：train / evaluate
│   ├── train.slurm                  # Bash 提交入口，透传配置/seed/资源
│   ├── architectures/               # 主模型、历史设计、多尺度、BiLSTM/ResNet
│   ├── common/                      # 共用数据、训练、评价、溯源模块
│   ├── configs/
│   │   ├── main_d256_w2.yaml
│   │   ├── alternatives/            # 各已有设计；同族差异用配置表达
│   │   ├── baselines/               # bilstm.yaml、resnet.yaml
│   │   └── training_profiles/       # 原始协议与待批准的统一协议分开
│   ├── runs/
│   │   ├── index.csv                # 全部实际训练的唯一索引
│   │   └── <model_id>/<run_id>/      # 每次训练及对应评估的唯一存储位置
│   └── reports/                     # 主模型及所有设计的汇总、状态/条件对照
│
├── hypersearch_bench/
│   ├── README.md
│   ├── benchmark.py                 # 搜索编排/重建报告；调用同一训练核心
│   ├── benchmark.slurm              # 根据模式明确 CPU 或 GPU 资源
│   ├── protocol.yaml                # 搜索空间、顺序、晋级、停止与选择规则
│   ├── run_index.csv                # config/seed/stage → run_id；保留复用关系
│   ├── campaigns/<campaign_id>/     # 搜索计划、决策、原始共享日志与失败重试
│   └── reports/                     # configs/runs 排行榜、CSV/JSON/MD/XLSX
│
├── baseline_bench/
│   ├── README.md
│   ├── benchmark.py                 # 数据对齐、指标/CI、比较；引用训练 run
│   ├── benchmark.slurm              # 缓存统计为 CPU；新训练须单独批准
│   ├── protocols/
│   │   ├── historical.yaml          # 现有同数据、不同训练条件的历史比较
│   │   └── matched.yaml             # 待确认的同训练条件比较
│   └── comparisons/<comparison_id>/
│       ├── run_refs.json            # 明确使用哪个模型、seed、checkpoint
│       ├── cohort_alignment.json    # IDs、标签、分组、primary mask 对齐
│       ├── protocol.resolved.yaml
│       ├── logs/                    # 比较作业命令、统计进度与退出状态
│       └── reports/                 # 主指标、全部指标、逐类结果、图与说明
│
└── provenance/
    ├── migration_map.csv            # 原路径→新路径→SHA256→run_id
    ├── artifact_manifest.json       # 本地/远端存放、获取方式、校验和、大小
    └── legacy_sources/              # 冻结历史源码/提交入口，保持原字节
```

这里的公共模块与 architecture 文件不等于多套独立训练脚本。主模型训练单独归 `model/train.py` 与 `model/train.slurm`；benchmark 只承担搜索编排或比较职责。同一 run 在多个报告中被引用时不重复计数、不重复存储。

## 2. 训练、评估及日志的对应规则

```text
model/runs/<model_id>/<run_id>/
├── manifest.json                    # 实验身份与全部产物引用
├── config.resolved.yaml             # 完整生效参数，不依赖未记录默认值
├── command.sh                       # 可重放的精确命令
├── environment.json                # Python/库/CUDA/GPU/精度/资源信息
├── source_snapshot/                # 该次运行实际使用的源代码
├── history.csv                      # epoch、train/validation、耗时
├── selection.json                   # 仅 validation 的 checkpoint 选择依据
├── checkpoints/                    # best/last；远端文件通过 manifest 获取
├── evaluations/<evaluation_id>/
│   ├── manifest.json                # checkpoint/data/protocol 身份
│   ├── predictions/                 # 每条记录概率、标签、ID、分组、mask
│   ├── metrics/                     # 每队列/每类指标与 CI
│   └── logs/
└── logs/
    ├── attempt_001/                 # 命令、stdout/stderr、job/step、退出码
    ├── attempt_002/                 # 失败重试不覆盖旧日志
    └── legacy_log_refs.json          # 历史共享日志：原文件、行段/时间段
```

每个 manifest 必须关联 `run_id, model_id, config_id/hash, protocol_id/hash, seed, data/split/stats_id, source hash/git revision, job_id, step_id, started_at, ended_at, status, exit_code`，以及 checkpoint、预测、指标、日志的路径和校验和。评估有自己的 evaluation_id，并引用训练 run_id 和 checkpoint SHA256。

历史搜索的一份日志往往覆盖多个 trial：保留完整原始日志，在索引中记录 trial 的开始/结束位置和对应 job/step。不得拆掉唯一原日志，也不得伪造当时并不存在的逐 trial 独立日志。历史路径、日期和源码哈希不回写；新整理位置通过迁移清单解释。失败步骤 3646472.4/.5 及诊断源代码保留。

## 3. 已有结果的可复用范围

### 超参数搜索

已有两轮正式搜索共 **36 个唯一完整配置、42 次实际训练、1,195 epochs**。模型/优化器搜索 23 次训练；类别权重搜索新增 19 次。原始 45 条记录中的 3 条是已训练基准的复用引用，不算新训练。所有配置、seed、阶段、复用来源与 validation 排名都保留。

所有 42 个 run 的 config/history/initialization/selection 在本地。仅 6 个 best checkpoint 在本地（两阶段胜者各三个 seed）；其余 best/last 的远端留存由历史完成审计记录，本次未在线重新核验。正式执行日志含失败和重试，在本地按搜索集中保存。新目录应补 run→共享日志行段索引。

超参选择继续仅使用 fold9 validation Macro-F1；不能把 test/external 分数加入搜索排行榜。已有搜索为顺序搜索，不能描述为全部超参数的联合全网格。单 seed 初筛与三个 seed 最终排名分开。

### 基线和主模型统计

- 已有 BiLSTM/ResNet 的 `performance_table.csv` 包含主分析 Macro-F1、macro-AUROC、异常类别 CD/STTC/HYP recall 及其 95% CI，并有其他指标。
- 主模型 seed42/43/44 × 三测试队列的 9 份概率缓存已在本地。其现报告主要包含 Macro-F1/accuracy/balanced accuracy/per-class F1/confusion，缺少的 AUC、recall、CI 可直接从缓存补算，不需重新训练或模型前向。
- 本地缺少正式基线原始 checkpoint、预测、训练日志及部分训练源码；已有文档指向远端原产物。先取回并核验，不因为本地缺文件而重训历史实验。CSV 可展示已有值，但单靠 CSV 不能重建全部统计。
- 所有比较必须逐 record_id 核验标签、分组和 primary mask；不能只核对样本数。PTB-XL fold10 为 1,798 条，Chapman 为 8,795 条，Georgia 主分析为 8,486 条；Georgia 原 8,544 条中 58 条全零标签指示记录继续按冻结规则排除。

## 4. 公平性差异与需要批准的补实验

| 条件 | 当前最佳 D256/W2 | 现有 ResNet / BiLSTM |
|---|---|---|
| seed | 42、43、44 | 只有 42 |
| batch | 64 | 128 |
| 训练上限/停止 | max100，patience12，min_delta1e-4 | 固定50，无早停 |
| 损失 | 加权CE `[1,5,2,9249/1942]` | 不加权CE |
| LR | 固定3e-4 | OneCycle：ResNet最大.01，BiLSTM最大.001 |
| AdamW betas | .9/.999 | beta1由.95→.85→.95；beta2=.99 |
| 精度 | BF16 | FP32 |
| drop_last | False | True |
| 梯度裁剪 | 无 | ResNet无；BiLSTM=.25 |
| 调参预算 | 36配置、42次训练 | 原固定参考配置 |

共同条件已有证据包括数据划分/归一化、weight_decay=.01、8线程/0workers、无增强、按fold9最高普通四类Macro-F1选checkpoint。当前历史表只能称“相同测试数据上的历史结果比较”，不能声称所有训练条件公平一致。

**方案 A：统一训练条件（建议的受控比较）**

先冻结一个共同训练协议，并复用当前主模型的三个运行（前提是协议与新入口实现完全一致）。若统一到当前主模型协议，则 BiLSTM 和 ResNet 必须各重新训练 seed42/43/44，**共6次新训练**；旧seed42也因协议不同不能并入新表。精度兼容性需要验证：若BiLSTM不能遵循统一BF16协议，不得静默单独改FP32；如决定三者共同FP32，则主模型也需重训，变为**共9次新训练**，另行确认。

这比较的是同一个冻结训练协议下的模型表现，不是各模型拥有相同超参搜索预算后的最优性能。共同协议采用主模型已选参数的来源必须披露，不能称每种架构都经过同等调优。

**方案 B：各模型等预算调参后比较**

须另行确定共同预算、允许的架构专属搜索空间、相同seed和validation选模规则。先提交具体候选数/训练次数/资源计划再批准，不能把已有36配置只搜索主模型的结果冒称为等预算比较。

**方案 C：先只整理已有结果与补统计**

不补训练，保留历史条件表和公平性限制；不将该表标成“同其他条件公平比较”。

## 5. 指标与置信区间协议（拟定）

主表建议报告四类等权 Macro-F1、四类 one-vs-rest macro-ROC-AUC，各自95% CI；CD、STTC、HYP 三类分别报告 recall及95% CI。异常 recall 不混成一个未定义的数；可另列“任意异常 vs Normal”作为补充，须写清二分类定义。分类预测沿用 argmax，不根据测试集另选阈值；AUC使用预测概率。

保留现有其他指标：accuracy、balanced accuracy、micro-F1、macro precision/recall、逐类 precision/F1/AUC/AP、macro AUPRC/AP、ECE、混淆矩阵和样本数。已有有效指标不因主表精简而丢弃；所有定义、zero-division与缺失类别规则写入协议。

置信区间复用既有1000次bootstrap策略并保存随机种子与有效重采样数：PTB-XL按1,604个患者簇抽样；Chapman按患者（现为一人一记录）；Georgia缺真实患者映射，明确标注record-level，不能写成patient-level。模型间使用相同重采样索引进行配对比较，可给主要差值的CI。

每个seed单独保存指标与CI。若主表以三个seed的指标均值为点估计，建议每次共同测试集重采样后分别计算三个固定checkpoint的指标，再取均值，得到**条件于这三个固定模型的测试集抽样CI**；同时另报三个seed的样本SD。它不包含完整训练随机性，不是三个概率平均后的ensemble，也不是平均CI上下限。原“均值±SD”不改标签冒充95%CI。

## 6. 主模型与全部备选设计登记

| 模型/设计 | 整理时状态 |
|---|---|
| V0 原参考 CNN Transformer、有PE；CNN noPE | 本地有源码/结果，需确认完整训练原件与日志 |
| V1 非重叠patch25、D128、CLS+mean | 本地有定义；训练器与结果待从原远端核验/取回 |
| V2 CLS attention pooling；V3去PE；V4 D160；V5四层 | README记录远端完成，本地缺相应完整产物 |
| V6第二卷积k7 | README记录完成，本地待恢复 |
| V7重叠CNN、D128、CLS+Max | 本地已具备源码与结果 |
| V7 Gaussian噪声.05 | 远端完成记录，本地待恢复 |
| V8 P20/P15；V9 P30/P40/P50 | 远端完成记录，本地待恢复 |
| V10 D256 W1/W2/W5/W10/global、W2类别加权及两轮搜索 | 本地已具备，部分checkpoint仅远端 |
| V11 D128/W2、类别权重cap5 | 本地已具备 |
| 500-token D128 5/10/20并行多尺度，mean/CLS读出 | 本地已具备，两种读出保持独立run身份 |
| 新D256多尺度 | 待实现；本计划不自动开发或训练 |

不同历史训练条件下的备选设计保留为“探索性设计比较”；只有相同协议的版本才称为受控消融。整理所有历史版本不代表要重训全部版本。新增设计或为公平性重训，必须先列具体run清单并批准。

## 7. 路径迁移与可复现验收

| 现位置 | 拟目标 | 需要同步处理 |
|---|---|---|
| `models/` 的模型/训练器 | `model/architectures/`、统一入口和配置 | imports、文件名、路径检查、统一训练行为 |
| `2_transformer_implementation/` | `model/` 中多尺度家族与对应run | 保留mean旧源码快照及CLS新版身份 |
| `models/results/*search/` | 训练run归`model/runs/`；搜索计划/日志归`hypersearch_bench/` | 旧路径、复用别名、checkpoint及共享日志引用 |
| `3_benchmarking/` 的超参汇总 | `hypersearch_bench/reports/`及入口 | 原脚本硬编码路径与输入来源 |
| 基线比较/原始模型结果 | `baseline_bench/`报告与`model/runs/`原产物 | 同cohort概率缓存、基线源码/日志取回 |
| TACC绝对路径和环境 | `configs/runtime.example.yaml`+运行时参数 | Slurm chdir/output/error、环境、账户/分区 |

不是直接重命名文件夹：现脚本使用相邻文件导入、固定源码SHA256、输出位置断言、旧训练文件完整哈希和绝对data路径。必须保留旧源码快照和历史元数据，新的统一入口产生新的版本/运行身份，并记录与历史run的关系，不能改旧哈希使其“通过”。新入口应保留数据、训练、损失归约、停止、选模语义，经必要一致性验证后再运行。

迁移建议分阶段：先取回缺失原件并校验、生成映射；建立新入口和目录；从缓存重建历史表；验证冻结checkpoint重评估；最后按批准的run清单补实验。旧目录在新入口/报告核验完成前保留；删除旧目录不包含在此次路径确认中。

GitHub保存代码、配置、清单、报告、必要日志与小型测试；大型数据、权重和预测使用有访问说明及SHA256的artifact存储，数据根由配置指定。老师不能依赖本机`/Users/...`或某个TACC用户的Conda绝对路径。本地当前缺原始归一化数据目录，必须提供数据获取/准备过程和固定manifests。

环境按实际记录核验锁定；现根requirements仅有5个未锁版本的报表依赖，不能作为训练复现环境。历史运行记录为Python3.11.18、PyTorch2.8.0+cu126、NumPy2.2.5、scikit-learn1.9.1、CUDA12.6、cuDNN91002、A100；包可获取性及新环境安装仍待验证，不在本计划中宣称已经完成。

最终验收分别报告三个层级：①仅凭缓存和清单重建表格；②加载冻结checkpoint重评估；③新环境从头训练并执行选模/评估。结果漂移与GPU非确定性如实记录，不承诺跨硬件逐位一致。没有实际通过的层级不可标为已复现。

## 8. 当前需要用户确认

1. **路径/入口方案**：是否批准按上述结构，建立统一`model/train.py`与`model/train.slurm`、迁移ECG相关文件并修正路径引用？冻结历史源码/结果/日志保留，旧目录先保留，不删除无关课程文件。
2. **公平比较方案**：A统一当前主模型训练协议（拟6次新基线训练，精度无法统一时另问）、B等预算调参（另拟预算后批准）、C仅整理已有历史结果。当前不提交任何新实验。

上述确认来自用户“涉及train代码或其它路径变化，或条件不一致需补实验时先问”的明确要求，不是额外审批流程。

## 审计来源

- `3_benchmarking/README.md`、`performance_table.csv`、`token_scale_cls_macro_f1.json`。
- `3_benchmarking/d256_w2_hyperparameter_benchmark.{md,json}`、`summarize_hyperparameter_search.py`。
- `models/README.md`、两轮search的config/selection/completion_validation及执行日志。
- `models/results/patch25_v10_w2_selected_test/`及正式评估源码。
- `2_transformer_implementation/README.md`与`token_scale_transformer.py`。
- 三项并行只读审计：基线公平性、模型及路径清单、超参复现与日志。未执行训练/推理、联网恢复或路径迁移。
