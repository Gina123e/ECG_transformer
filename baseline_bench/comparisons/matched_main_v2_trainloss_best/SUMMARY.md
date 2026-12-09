# V2、BiLSTM、ResNet 单seed三测试集最终比较

统计完成2026-12-07 05:06:22 America/Chicago；说明核验时间 2026-12-07T05:13:18.840598-06:00。

每模型仅一个固定训练seed44，不比较seed、不作ensemble。最佳V2参数+seed从本次44个fresh已审计HPO结果中按单run最高fold9 validation Macro-F1选择（同分按task_key字典序）；原HPO三seed均值selection保留历史。赢家trial_640073218b9217635774，validation Macro-F1=0.4954673944381526。测试未用于改选此参数、seed或checkpoint。

共同训练：AdamW/lr0.0003/weight_decay0.001，Normal/CD/STTC/HYP weighted-CE=[1,2,5,2]，batch64/BF16/8threads；无scheduler、augmentation、gradient clipping。V2为256维、2层、4heads、FFN2048、dropout0.3。两个baseline保留原结构及head dropout0.25/0.5，只复制全部共同training/data字段。停止规则为epoch train loss严格低于此前全局最低值才清零bad_epochs，连续12epoch不降低或100epoch停止，无min_delta/delta_loss；checkpoint按最高fold9 validation Macro-F1，同分留更早epoch。Validation不重置早停。

数据：12导联500Hz前2500时间点，PTB官方fold1–8训练、fold9验证、fold10测试，train-only逐导联z-score。PTB测试1798records/1604patients，Chapman8795records/patients，Georgia primary8486records（完整8544排58）。沿用BenchMD官方CSV标签与已记录四类适配，未重建映射；读取/窗口/归一化/筛选是经记录验证的适配，不能称原样BenchMD loader/config。

95%CI：1000次paired percentile bootstrap，PTB/Chapman按patient，Georgia因无patient ID按record；模型和差值共享draws。base RNG42仅是统计随机数seed，不是训练seed比较。四类OvR Macro-AUROC使用连续概率；F1/Recall使用固定argmax。CI仅反映固定checkpoint的测试抽样不确定性，不含训练随机性；未作多重比较校正。区间含0不代表等效。共同超参数在V2上搜索，未对baseline独立调参；这些测试集此前已检查，不是新的盲测集。

## 结果

数值范围0–1，方括号为95%CI。

| 测试集 | 模型/对比 | Macro-F1 [95% CI] | Macro-AUROC [95% CI] | Macro-Recall [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | V2 patch25 | 0.4532 [0.4265, 0.4764] | 0.7930 [0.7768, 0.8083] | 0.4906 [0.4615, 0.5181] |
| PTB-XL fold10 | BiLSTM | 0.4562 [0.4273, 0.4802] | 0.7821 [0.7650, 0.7992] | 0.4816 [0.4502, 0.5087] |
| PTB-XL fold10 | ResNet | 0.4588 [0.4326, 0.4853] | 0.8082 [0.7932, 0.8231] | 0.4986 [0.4725, 0.5259] |
| Chapman-Shaoxing | V2 patch25 | 0.4122 [0.4012, 0.4231] | 0.7313 [0.7228, 0.7399] | 0.4431 [0.4322, 0.4546] |
| Chapman-Shaoxing | BiLSTM | 0.4214 [0.4097, 0.4332] | 0.7492 [0.7407, 0.7575] | 0.4482 [0.4361, 0.4603] |
| Chapman-Shaoxing | ResNet | 0.4028 [0.3913, 0.4144] | 0.7517 [0.7435, 0.7594] | 0.4403 [0.4303, 0.4502] |
| Georgia primary | V2 patch25 | 0.4629 [0.4524, 0.4733] | 0.7376 [0.7303, 0.7446] | 0.4855 [0.4746, 0.4960] |
| Georgia primary | BiLSTM | 0.4570 [0.4464, 0.4684] | 0.7423 [0.7350, 0.7500] | 0.4708 [0.4600, 0.4820] |
| Georgia primary | ResNet | 0.4543 [0.4435, 0.4653] | 0.7436 [0.7360, 0.7509] | 0.4689 [0.4587, 0.4799] |

Macro-F1点估计最高者：PTB为ResNet、Chapman为BiLSTM、Georgia为V2。V2对任一baseline在各集的F1差值CI均含0，不能断言其F1更高或更低。ResNet相对V2的AUROC三个集合均更高，名义配对CI均不含0。V2在Georgia的Macro-Recall高于两baseline；对ResNet差值+1.66个百分点[+0.53,+2.73]。Chapman的BiLSTM F1高于ResNet，配对CI不含0。

差值单位为百分点，方向为前者减后者。

| 测试集 | 模型/对比 | Macro-F1 [95% CI] | Macro-AUROC [95% CI] | Macro-Recall [95% CI] |
| --- | --- | --- | --- | --- |
| PTB-XL fold10 | V2 patch25 − BiLSTM | -0.30 [-3.22, +2.70] | +1.09 [-0.41, +2.59] | +0.90 [-2.25, +4.28] |
| PTB-XL fold10 | V2 patch25 − ResNet | -0.56 [-3.48, +2.16] | -1.51 [-2.71, -0.27] | -0.80 [-3.81, +2.14] |
| PTB-XL fold10 | BiLSTM − ResNet | -0.26 [-2.98, +2.32] | -2.60 [-3.84, -1.41] | -1.70 [-4.60, +0.95] |
| Chapman-Shaoxing | V2 patch25 − BiLSTM | -0.92 [-2.04, +0.26] | -1.79 [-2.60, -0.97] | -0.52 [-1.72, +0.69] |
| Chapman-Shaoxing | V2 patch25 − ResNet | +0.94 [-0.11, +2.09] | -2.05 [-2.74, -1.41] | +0.27 [-0.77, +1.37] |
| Chapman-Shaoxing | BiLSTM − ResNet | +1.86 [+0.72, +2.90] | -0.25 [-0.83, +0.37] | +0.79 [-0.32, +1.81] |
| Georgia primary | V2 patch25 − BiLSTM | +0.60 [-0.61, +1.69] | -0.47 [-1.10, +0.16] | +1.47 [+0.22, +2.64] |
| Georgia primary | V2 patch25 − ResNet | +0.86 [-0.27, +1.91] | -0.60 [-1.18, -0.06] | +1.66 [+0.53, +2.73] |
| Georgia primary | BiLSTM − ResNet | +0.27 [-0.77, +1.29] | -0.13 [-0.65, +0.34] | +0.19 [-0.83, +1.24] |

## 训练与来源验证

三个run均100epochs，均未在更早epoch达到连续12次trainloss不改善。验证最佳checkpoint：V2 epoch11 / valF1=.4954673944381526，BiLSTM epoch40 / .4911180638690305，ResNet epoch28 / .4870267794731745。实际steps3649318.4、3646472.23、3648681.19均COMPLETED0:0，当前attempt exit0、evalmanifest completed、metrics.complete=true。父allocation仍可RUNNING，与step成功不矛盾。

实际checkpoint字节、config/source/selection/fingerprints、预测NPZ哈希和record_id/y/groups/primary精确对齐全部通过。独立混淆矩阵F1/Accuracy和tie-aware rank-sum四类AUROC复算一致。V2/ResNet此前审计沿用；新增[BiLSTM审计](bilstm_independent_audit.json)、[报告独立审计](report_independent_audit.json)。完整命令/代码/时间/失败/退出均保存在[followup日志](../../logs/main_v2_trainloss_best_followup_2026-12-07.log)。

实际BiLSTM/ResNet训练使用冻结原生PyTorch移植，来源分别为官方fastai_lstm_bidir（双向，不是单向fastai_lstm）和resnet1d_wang；不能改称直接由官方fastai源码训练。固定官方commit cdbf4e66d7e57d9b6a2657b6024716212b8d0afa源码/config/license已vendor。直接官方定义在有限CPU FP32初始化、前向、梯度、BN与一次AdamW更新测试中与移植逐位一致（6项通过、maxabs0），不外推为A100 BF16长期轨迹证明。见[官方来源验证](../../../model/reports/validation/ptbxl_official_equivalence_2026-12-07.json)、[方法与数据适配](../../README.md)和[固定官方仓库](https://github.com/helme/ecg_ptbxl_benchmarking/tree/cdbf4e66d7e57d9b6a2657b6024716212b8d0afa)。

[最佳配置](../../../model/configs/main_v2_trainloss_best.yaml)和[单run选择指针](../../../model/configs/main_v2_trainloss_best.selection.json)；[patch-size比较](../main_v2_patch_size_benchmark/SUMMARY.md)独立保留；interim_v2_resnet子目录为历史先行报告，不代表当前缺少BiLSTM。

## 文件与复现

[完整指标](reports/README.md)、[全部指标CSV](reports/metrics.csv)、[配对差值CSV](reports/paired_differences.csv)、[冻结manifest](manifest.json)。
report_fingerprint=7746d046c6bfbff20edf7414eaa4aefe24aa80c7d66141daa1fa85e96bf154d7；manifest SHA256=527dfee34305ddc2ad7f94f7f94ac22a873754928a77c52e7432224cf8f72d4d。
全部32输入和5输出SHA通过；execution_status=completed、comparison_status=complete、missing_runs=[]；9组model×cohort齐全。

项目根目录运行以下已执行命令可复现缓存统计（1CPU，无训练/推理；现有完成输出先核对指纹复用）：

    PYTHON_BIN=/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 bash baseline_bench/benchmark.slurm --protocol baseline_bench/protocols/matched_main_v2_trainloss_best.yaml --runs baseline_bench/protocols/matched_main_v2_trainloss_best_runs.json --output baseline_bench/comparisons/matched_main_v2_trainloss_best --bootstrap-repetitions 1000 --skip-secondary-georgia
