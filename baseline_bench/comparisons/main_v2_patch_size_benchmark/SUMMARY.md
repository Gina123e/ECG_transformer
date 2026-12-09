# V2 patch5与patch25单seed探索性比较

统计完成2026-12-07 05:04:47 America/Chicago；说明核验时间 2026-12-07T05:13:18.840598-06:00。

patch大小25点/50ms改5点/10ms，使每2500点序列从100变500个独立256维token。attention仍固定W2、fusion仍k7（均以token计），其名义原始时间跨度同时由100→20ms、350→70ms缩小。首层参数量也变更；相同seed不保证形状变化后共享层初始化相同。本次为看过原测试结果后的探索性比较，不是保持物理感受野的纯patch因果对照，不以此测试更新原best指针。

每模型仅一个固定训练seed44，不比较seed、不作ensemble。最佳V2参数+seed从本次44个fresh已审计HPO结果中按单run最高fold9 validation Macro-F1选择（同分按task_key字典序）；原HPO三seed均值selection保留历史。赢家trial_640073218b9217635774，validation Macro-F1=0.4954673944381526。测试未用于改选此参数、seed或checkpoint。

共同训练：AdamW/lr0.0003/weight_decay0.001，Normal/CD/STTC/HYP weighted-CE=[1,2,5,2]，batch64/BF16/8threads；无scheduler、augmentation、gradient clipping。V2为256维、2层、4heads、FFN2048、dropout0.3。patch5保留patch25其余模型超参数（包括dropout0.3），全部共同training/data字段相同。停止规则为epoch train loss严格低于此前全局最低值才清零bad_epochs，连续12epoch不降低或100epoch停止，无min_delta/delta_loss；checkpoint按最高fold9 validation Macro-F1，同分留更早epoch。Validation不重置早停。

数据：12导联500Hz前2500时间点，PTB官方fold1–8训练、fold9验证、fold10测试，train-only逐导联z-score。PTB测试1798records/1604patients，Chapman8795records/patients，Georgia primary8486records（完整8544排58）。沿用BenchMD官方CSV标签与已记录四类适配，未重建映射；读取/窗口/归一化/筛选是经记录验证的适配，不能称原样BenchMD loader/config。

95%CI：1000次paired percentile bootstrap，PTB/Chapman按patient，Georgia因无patient ID按record；模型和差值共享draws。base RNG42仅是统计随机数seed，不是训练seed比较。四类OvR Macro-AUROC使用连续概率；F1/Recall使用固定argmax。CI仅反映固定checkpoint的测试抽样不确定性，不含训练随机性；未作多重比较校正。区间含0不代表等效。patch5沿用既有V2参数，未额外调参；这些测试集此前已检查，不是新的盲测集。

## 结果

数值范围0–1，方括号为95%CI。

| 测试集 | 模型/对比 | Macro-F1 [95% CI] | Macro-AUROC [95% CI] | Macro-Recall [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | V2 patch5 | 0.4439 [0.4176, 0.4673] | 0.7685 [0.7520, 0.7856] | 0.4643 [0.4355, 0.4901] |
| PTB-XL fold10 | V2 patch25 | 0.4532 [0.4265, 0.4764] | 0.7930 [0.7768, 0.8083] | 0.4906 [0.4615, 0.5181] |
| Chapman-Shaoxing | V2 patch5 | 0.3839 [0.3734, 0.3945] | 0.7028 [0.6942, 0.7114] | 0.4133 [0.4017, 0.4253] |
| Chapman-Shaoxing | V2 patch25 | 0.4122 [0.4012, 0.4231] | 0.7313 [0.7228, 0.7399] | 0.4431 [0.4322, 0.4546] |
| Georgia primary | V2 patch5 | 0.4394 [0.4284, 0.4510] | 0.7136 [0.7058, 0.7214] | 0.4377 [0.4261, 0.4493] |
| Georgia primary | V2 patch25 | 0.4629 [0.4524, 0.4733] | 0.7376 [0.7303, 0.7446] | 0.4855 [0.4746, 0.4960] |

patch5未提高本次宏指标：AUROC三个集合均低于patch25，差值95%CI均低于0；F1和Macro-Recall在Chapman与Georgia差值CI低于0，PTB区间含0。不能说所有类别下降：patch5的HYP Recall三集分别增加14.79、11.70、11.73个百分点，95%CI分别[9.28,20.30]、[8.95,14.95]、[9.36,14.11]。完整类别取舍、Precision、Accuracy、AUPRC/AP均保留，没有只挑有利指标。

差值单位为百分点，方向为前者减后者。

| 测试集 | 模型/对比 | Macro-F1 [95% CI] | Macro-AUROC [95% CI] | Macro-Recall [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | V2 patch5 − V2 patch25 | -0.93 [-3.46, +1.74] | -2.45 [-3.88, -1.07] | -2.63 [-5.54, +0.33] |
| Chapman-Shaoxing | V2 patch5 − V2 patch25 | -2.83 [-3.89, -1.74] | -2.85 [-3.49, -2.23] | -2.98 [-4.21, -1.73] |
| Georgia primary | V2 patch5 − V2 patch25 | -2.35 [-3.38, -1.22] | -2.40 [-2.99, -1.83] | -4.78 [-5.86, -3.63] |

## 完成与独立验证

patch5实际A100 batch64 BF16 preflight通过；训练100epochs，strict-global train-loss计数与history一致（最长bad4、最后bad0），best epoch18 / valMacroF1=.47407059889184583。训练05:00:44CST结束，测试05:02:37CST结束。Slurm3648681.22 COMPLETED0:0，attempt_20261207T105031Z_2608755 exit0、evalmanifest completed、metrics.complete=true。best.pt SHA256为52f96d2297f6cc201b710cc109b900396c2d4e93f0f6b9c5a8819ca5ca997833。patch25复用原选中epoch11 checkpoint。

[独立审计](independent_audit.json)通过681原始身份/历史/缓存/指标检查和39报告交叉检查；独立混淆矩阵F1/Accuracy、tie-aware秩和AUROC与报告一致。1798/8795/8486记录ID/labels/groups/primary完全对齐。[有限CPU结构测试](../../../model/reports/validation/main_v2_patch_size_2026-12-07.json)6项通过。GPU attention backend非确定性提示保留，不承诺同seed逐位重放。

[patch5配置](../../../model/configs/main_v2_patch5.yaml)、[冻结请求及来源哈希](../../protocols/main_v2_patch_size_benchmark.request.json)、[原三模型报告](../matched_main_v2_trainloss_best/SUMMARY.md)、[完整执行日志](../../logs/main_v2_patch_size_benchmark_2026-12-07.log)。

## 文件与复现

[完整指标](reports/README.md)、[全部指标CSV](reports/metrics.csv)、[配对差值CSV](reports/paired_differences.csv)、[冻结manifest](manifest.json)。
report_fingerprint=aae873da63c81bd28fa47ca885116009fa517cde9ced63cfd19a39dc91af64c5；manifest SHA256=2fee249dcd07002d3db8f833de275c21e1c939cd43753ace7e911f7df586cd81。
全部22输入和5输出SHA通过；execution_status=completed、comparison_status=complete、missing_runs=[]；6组model×cohort齐全。

项目根目录运行以下已执行命令可复现缓存统计（1CPU，无训练/推理；现有完成输出先核对指纹复用）：

    PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/run_main_v2_patch_size_benchmark.sh report
