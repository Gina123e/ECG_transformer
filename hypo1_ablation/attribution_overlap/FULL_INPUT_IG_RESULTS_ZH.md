# 完整 main_v2：输入 Integrated Gradients 计算结果

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../../provenance/REPRODUCIBILITY.md)。

2026-12-08。用户授权先计算，保留导联、时间段、类别和最终展示方式的选择空间。本记录对应完整 main_v2 模型，结果目录为 main_v2_input_ig_v1（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/main_v2_input_ig_v1`）。本阶段保存可复用归因与数值检查；跨机构稳定性统计、临床判读与最终图版尚未实施。

## 计算对象与解释

使用冻结的 seed44、验证集 Macro-F1 选择的 epoch11 checkpoint；没有重新训练。Checkpoint SHA256：`6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`。PTB folds1–8训练、fold9选模型；本次从既有 PTB fold10、Chapman–Shaoxing、Georgia primary 测试记录抽样，这些测试集此前已被查看。

IG 对模型标准化 ECG 输入计算，位于 patch convolution 之前，梯度经过完整网络，包括 CNN/SE、Transformer 和分类头。每条记录保存 12 导联 × 2500 时间点；采样率500 Hz，覆盖输入的前5秒。导联顺序为 I、II、III、aVR、aVL、aVF、V1–V6。

每个目标类别固定为一个 class log-odds 分数：`s_c(x) = z_c(x) - logsumexp(z_other(x))`。类别顺序为 Normal、CD、STTC、HYP。正归因表示沿既定基线到输入的路径，对该目标分数的正向贡献；负归因表示负向贡献。全体归因之和近似等于 `s_c(x)-s_c(baseline)`。归因不是概率百分比，也不直接给出删除某段 ECG 后的因果效果。

两种参考输入分别为：每条原始输入各导联的时间均值（主分析，沿路径固定）、标准化空间的全零输入（敏感性分析）。全零不等于原始电压全零；两者都不是生理正常 ECG 的替代品。解释时必须同时注明目标类别与基线。

## 抽样与计算覆盖

每个机构按真实类别 × 原缓存预测正确/错误分为8层，每层以固定 SHA256 排序选50条，seed20261208；每机构400条，共1200条定量样本。它是分层分析样本，不能直接作为原机构患病率或总体准确率的估计。记录抽样不保证同一患者只出现一次，后续置信区间应考虑已保存的患者分组。

另复用在查看本次 IG 之前已固定的24个展示候选：3机构 × 4真实类别 × 正确/错误各1条。它们与定量样本重合3条，因此总计1221条独立记录；额外21条标为 `showcase`，不混入定量统计。

| 机构 | 定量样本 | 展示候选 | 额外展示记录 | 总记录 | 已计算归因图（含两种基线） | 主完整性检查失败 |
|---|---:|---:|---:|---:|---:|---:|
| PTB-XL fold10 | 400 | 8 | 6 | 406 | 1260 | 0 |
| Chapman–Shaoxing | 400 | 8 | 7 | 407 | 1262 | 0 |
| Georgia primary | 400 | 8 | 8 | 408 | 1264 | 0 |
| 合计 | 1200 | 24 | 21 | 1221 | 3786 | 0 |

所有定量样本计算真实类别和原缓存预测类别，正确预测时合并同一目标。24个展示候选额外计算全部4类别。共1893个记录×目标组合，乘两种基线为3786张12×2500归因图。未请求的类别保留 NaN 和显式 mask；不能当作零贡献。24个候选允许以后自由切换4类别、12导联和任意时间段，无需重算 IG；其余记录若要解释尚未计算的类别，需要补算。

## 数值检查与保留的限制

FP32、eval、冻结权重、确定性梯度；关闭 TF32 和 MHA fastpath，使用 math SDPA。积分采用 Gauss–Legendre，`alpha=t^3` 并计入 Jacobian；从128点开始，对完整性失败者依次加密到256/512/1024点。判据为：

`abs(sum(IG) - endpoint_score_delta) <= 0.01 + 0.01 * abs(endpoint_score_delta)`。

3786张主归因图均有限且通过此判据。24个展示候选的全部192张图另做积分点加倍检查，保留单独的加密数组；其中5张加密结果未通过完整性阈值（Chapman2、Georgia3），不能表述为所有数值检查均通过。积分点增加时残差不保证单调下降。加密前后空间分布变化很小：最小有符号 cosine0.999879、最小绝对 patch Spearman0.999908、最小 top10% patch 重合0.983333；最大有符号相对 L1 变化1.334%。这些是积分分辨率检查，不是跨机构稳定性证据。失败列表与具体误差见独立审计及各机构 `audit.json`。

FP32 与原 BF16 缓存比较发现1条预测类别变化：`georgia/g10/E09770`，真实 STTC，缓存预测 HYP，FP32预测 Normal；两次均分类错误。该记录属于定量样本、不属于24个展示候选。为保持预先定义的抽样和目标，原预测目标仍固定 HYP，保留 `prediction_precision_changed=True`；Normal 目标未计算。后续“预测类别归因”展示应排除这一条或明确写出精度和固定目标。24个展示候选的预测类别均无变化。原缓存没有 logits，因此对应数组明确缺失，没有从概率伪造 logits。

这些数值检查不证明模型学到了临床机制，也不证明不同机构的归因稳定。后续需要在同一目标类别下比较机构与正确/错误分组，并结合 ECG 波形与临床特征判读；不能只从颜色相似得出结论。

## 文件与读取约定

所有路径以下述 主运行目录（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/runs/main_v2_input_ig_v1`） 为根：

| 文件 | 内容 |
|---|---|
| `summary.json`、`plan.json` | 完成状态、数量、模型、方法、参数、环境、源代码校验和 |
| `per_target_qc.csv` | 每张已计算图的目标、预测、样本用途、完整性残差、步数与精度变化标记 |
| `per_lead_summary.csv` | 每导联正、负、有符号与绝对归因汇总，可供后续选择展示导联 |
| `normalization_stats.json` | 训练折拟合的均值/标准差；可还原 mV 波形 |
| `cohorts/{cohort}/selected_records.csv` | 数组记录索引、原始索引、ID、患者组、真实/预测类别、quantitative/showcase 标记 |
| `cohorts/{cohort}/candidate_pool.csv` | 各层候选及固定 hash 抽样依据 |
| `cohorts/{cohort}/selected_inputs.npz` | 标准化 ECG、ID、标签、导联与采样率 |
| `cohorts/{cohort}/input_ig.npy` | FP32逐时间点有符号 IG，轴为 `[2基线,4目标,N记录,12导联,2500时间点]`，建议 `mmap_mode="r"` 读取 |
| `cohorts/{cohort}/numerical.npz` | target_requested、target_valid、finite、converged、完整性误差；每25点/50 ms patch 与每导联汇总 |
| `cohorts/{cohort}/predictions.npz` | 原缓存概率、FP32 logits/概率、两基线输出、精度差异 |
| `cohorts/{cohort}/showcase_doubled_nodes/` | 24个展示候选的加密积分结果 |
| `manifest.json`、`source_snapshot/` | 封存结果校验和与运行源代码快照 |

机构目录名为 `test`、`chapman_shaoxing`、`georgia`。基线轴依次 `mean, zero`；目标轴依次 `Normal, CD, STTC, HYP`。`target_requested` 为 `[4,N]`，其余有效性/收敛 mask 为 `[2,4,N]`。使用归因前同时检查请求、有限、收敛状态。positive/negative/absolute 均先逐时间点处理再求和；negative 保留负号，避免正负抵消掩盖总归因强度。

后续展示建议先保留12导联×完整5秒的总览，再展示有明确规则选出的导联/窗口，避免先截掉不符合预期的区域。热图符号表示目标分数的正负贡献；绝对值图表示强度，会丢失方向。这只是展示设计建议，本阶段未据此挑选最终图片。

## 运行与复现

复用单一主程序 [analyze.py](analyze.py) 的 `full-ig` 模式，以及 [run.slurm](run.slurm)。可复现提交入口为 submit_full_ig_20261208.sh（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/submit_full_ig_20261208.sh`），明确1张 A100、8 CPU、环境、输入、输出、积分和抽样参数。复算使用新 tag，脚本拒绝覆盖既有结果：

```bash
# 从 hypo1_ablation 目录执行；必要时通过脚本内列出的变量覆盖 SSH、allocation、环境及数据路径。
bash attribution_overlap/logs/submit_full_ig_20261208.sh test
bash attribution_overlap/logs/submit_full_ig_20261208.sh pilot NEW_TAG
# 检查 pilot 后执行：
bash attribution_overlap/logs/submit_full_ig_20261208.sh main NEW_TAG
```

实际执行节点 v330-008，NVIDIA A100-PCIE-40GB；Python3.11.18、PyTorch2.8.0+cu126、NumPy2.2.5、SciPy1.15.3。Slurm步骤3649318.22（18项测试）、3649318.23（24例pilot）、3649318.24（主计算）均 COMPLETED/0:0。主步骤从2026-12-08 09:07:01至09:12:58 UTC（Chicago03:07:01至03:12:58），包含输入校验，耗时5分57秒。

主程序 SHA256：`f1a7c5e754a4fb6d2856814f1f7900656330b54c3b1b8345bf75cfdb58c63600`。运行中封存的 README 是提交时协议；本完成说明位于封存运行目录外。原始失败、重试与网络连接记录均保留于 `logs/`。

- 主运行完整日志（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/full_ig_main_20261208T090700Z_51891.log`）、最终 Slurm 状态（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/full_ig_final_slurm_status_20261208.log`）、本地同步日志（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/full_ig_main_sync_20261208.log`）。
- Pilot 独立审计（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/full_input_ig_pilot_v1_independent_audit.json`）、主结果独立审计（外部 artifact，未随 Git 发布：`hypo1_ablation/attribution_overlap/logs/full_input_ig_main_v1_independent_audit.json`）；审计执行正文、环境、异常及重试保存在同名 `.log`。

独立审计已完成，exit0：242个 manifest 文件两次校验通过；1221条记录、分层 hash 选样、24个展示候选与目标类别均核对一致。3786张归因全部有限且主完整性通过；5982个未请求的基线×目标×记录单元逐一确认全 NaN，mask、步数和汇总正确。原始归因到4种 patch/lead 聚合逐位一致；3786行QC及45432行导联摘要无重复。端点分数差重建最大差4.96e-6，残差重建最大差2.63e-6。24个展示候选与 pilot 的原始归因最大绝对差1.79e-7，加密192图逐位相同；前述5项加密完整性失败如实保留。
