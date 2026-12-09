# D256/W2 超参数搜索统一比较

汇总两轮已完成搜索：模型/优化器分轮搜索，以及随后固定最佳设置的类别损失权重搜索。只按 PTB-XL fold9 validation Macro-F1 选择，训练为 folds1–8。

**去重后：36组完整参数，42次独立配置×seed训练，1,195个训练epochs。** 原始45条记录中3条为原基准seed42/43/44的只读重复引用。19组模型超参 + 18组权重 − 1组共同基准 = 36组。

## 最终选择与三seed排名

| 排名 | 配置 | lr / WD / dropout / FFN | 权重 Normal / CD / STTC / HYP | seed42 | seed43 | seed44 | 均值 ± 样本SD |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | weights_5a508720514921fd | 0.0003 / 0.01 / 0.3 / 2048 | 1/5/2/4.76262 | 0.511622 | 0.469405 | 0.467758 | 0.482928 ± 0.024863 |
| 2 | cfg_8297a439ab5f4435 | 0.0003 / 0.01 / 0.3 / 2048 | 1/6.68764/5.67423/4.76262 | 0.491318 | 0.475778 | 0.472890 | 0.479996 ± 0.009912 |
| 3 | cfg_afff05395cea14c7 | 0.0003 / 0.05 / 0.4 / 512 | 1/6.68764/5.67423/4.76262 | 0.491822 | 0.470907 | 0.474413 | 0.479047 ± 0.011201 |

选择 **weights_5a508720514921fd**，保留三个seed检查点，不挑选单个最优seed。比原比例基准的均值高 **0.002932896（0.2933个百分点）**；但seed43/44均低于原基准、标准差更大，不能称为稳定或显著提升。

## 完整最终参数

| 参数 | 值 | 固定或搜索 |
|---|---|---|
| Learning rate | 0.0003 | Selected R1 |
| Weight decay | 0.01 | Selected R1 |
| Dropout | 0.3 | Selected R2 |
| FFN dimension | 2048 | Selected R3 |
| Normal loss weight | 1.0 | Fixed |
| CD loss weight | 5.0 | Selected loss search |
| STTC loss weight | 2.0 | Selected loss search |
| HYP loss weight | 4.762615859938208 | Selected loss search |
| Embedding dimension | 256 | Fixed |
| Patch tokens | 100 | Fixed |
| Window size (patches) | 2 | Fixed |
| Window grouping | 50 fixed non-overlapping pairs; no shift | Fixed |
| Encoder blocks | 2 | Fixed |
| Attention heads | 4 | Fixed |
| Pooling | Concatenate CLS and temporal Max | Fixed |
| Position encoding | Sinusoidal + learned global scale | Fixed |
| CNN stem | Conv k51/s25/p25:12→64; Conv k7/s1/p3:64→256; BN/GELU + SE | Fixed |
| Classifier | LayerNorm512 → Linear128 → GELU → Dropout → Linear4 | Fixed |
| Optimizer | AdamW; betas=(0.9,0.999) | Fixed |
| Batch size | 64 | Fixed |
| Precision | BF16 | Fixed |
| Maximum epochs | 100 | Fixed |
| Early stopping patience | 12 | Fixed |
| Early stopping min_delta | 0.0001 | Fixed |
| Train / validation | PTB-XL folds1–8 / fold9 | Fixed |
| Input | 12 leads × 2,500 samples; 5 s at 500 Hz | Fixed |
| Training loss | Weighted CE: sum(w[y] × NLL) / sum(w[y]) | Fixed formula |
| Seeds retained | 42, 43, 44; no best-seed selection | Fixed |
| Checkpoint selection | Highest fold9 Macro-F1; earlier epoch on ties | Fixed |
| Augmentation / scheduler / gradient clipping | None / None / None | Fixed |
| Sampling | Ordinary shuffled training; no balanced sampling | Fixed |

## 各轮搜索范围

| 阶段 | 比较候选数 | 新增配置 | 新训练 | 规则/内容 |
|---|---:|---:|---:|---|
| R1 | 9 | 9 | 9 | Learning rate × weight decay |
| R2 | 8 | 6 | 6 | Dropout on R1 top two |
| R3 | 6 | 4 | 4 | FFN on R2 top two |
| HP seed confirmation | 2 | 0 | 4 | Top two of all 19 HP configurations, add seeds43/44 |
| Loss weights | 18 | 17 | 17 | 18 weight vectors; original baseline reused |
| Weight seed confirmation | 2 | 0 | 2 | Top two; baseline seeds43/44 reused |

- R1: lr ∈ {1e-4, 3e-4, 1e-3}，WD ∈ {0.001, 0.01, 0.05}。
- R2: R1前两名 × dropout ∈ {0.1, 0.2, 0.3, 0.4}，复用两组已训练配置。
- R3: R2前两名 × FFN ∈ {512, 1024, 2048}，复用两组已训练配置。
- 权重轮: Normal=1；CD ∈ {2,5,9249/1383}；STTC ∈ {2,5,9249/1630}；HYP ∈ {2,9249/1942}。所有异常权重>1。
- 模型超参19组的seed42前二补43/44；其均值胜者固定后搜索权重。权重轮18组seed42前二与原基准的并集按三seed均值决定最终权重。

## 全部36组seed42筛选成绩

下面按seed42排序，仅用于展现筛选过程；最终排名见上方三seed均值表。缺少seed43/44的配置不补零、不按单次分数挑战三seed均值。

| seed42排名 | 配置 | 初次阶段 | lr | WD | dropout | FFN | CD | STTC | HYP | seed42 Macro-F1 | seeds数 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | weights_5a508720514921fd | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 2.000000 | 4.762616 | 0.511622 | 3 |
| 2 | cfg_afff05395cea14c7 | R3 | 0.0003 | 0.05 | 0.4 | 512 | 6.687636 | 5.674233 | 4.762616 | 0.491822 | 3 |
| 3 | cfg_8297a439ab5f4435 | R1 | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.491318 | 3 |
| 4 | weights_c688691138e03db3 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 2.000000 | 2.000000 | 0.490818 | 1 |
| 5 | weights_9b136c77ada30866 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 2.000000 | 4.762616 | 0.487598 | 1 |
| 6 | cfg_5d2f90f38f0205cb | R2 | 0.0003 | 0.05 | 0.4 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.487436 | 1 |
| 7 | cfg_a0f2128be4fbc2ee | R1 | 0.0003 | 0.05 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.486167 | 1 |
| 8 | cfg_1b7757e643a8da21 | R2 | 0.0003 | 0.01 | 0.1 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.486009 | 1 |
| 9 | cfg_c113a09539d6c0e3 | R2 | 0.0003 | 0.01 | 0.4 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.485593 | 1 |
| 10 | cfg_e090e0f2fa1d0874 | R1 | 0.0001 | 0.001 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.485516 | 1 |
| 11 | cfg_7d92c6e20a03a038 | R1 | 0.0003 | 0.001 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.484835 | 1 |
| 12 | cfg_6235ae681436d78b | R2 | 0.0003 | 0.01 | 0.2 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.483898 | 1 |
| 13 | weights_b536e371f600d218 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 5.674233 | 4.762616 | 0.483088 | 1 |
| 14 | cfg_90d228f2a98e462e | R2 | 0.0003 | 0.05 | 0.1 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.481589 | 1 |
| 15 | weights_e229d384ba748416 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 5.000000 | 4.762616 | 0.481227 | 1 |
| 16 | cfg_18ca73bdd1124d02 | R3 | 0.0003 | 0.01 | 0.3 | 512 | 6.687636 | 5.674233 | 4.762616 | 0.481025 | 1 |
| 17 | cfg_0001889c5faff33d | R1 | 0.001 | 0.001 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.480230 | 1 |
| 18 | weights_243f4e6fcd6fe10c | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 5.674233 | 4.762616 | 0.479702 | 1 |
| 19 | weights_ea93111845c8a35b | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 5.000000 | 4.762616 | 0.476835 | 1 |
| 20 | weights_9f63eaae9141743d | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 2.000000 | 2.000000 | 0.476649 | 1 |
| 21 | cfg_a5be217e74f4f281 | R1 | 0.0001 | 0.05 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.475771 | 1 |
| 22 | cfg_5d69aec3a5765897 | R1 | 0.0001 | 0.01 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.475735 | 1 |
| 23 | weights_7a2a15fe40507c28 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 5.000000 | 4.762616 | 0.475556 | 1 |
| 24 | weights_825d0237e53c6c14 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 2.000000 | 2.000000 | 0.474819 | 1 |
| 25 | weights_60f2a6a420be4352 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 5.000000 | 2.000000 | 0.472679 | 1 |
| 26 | weights_86851292e07192dd | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 2.000000 | 5.674233 | 2.000000 | 0.472468 | 1 |
| 27 | cfg_070397437a4852c6 | R3 | 0.0003 | 0.01 | 0.3 | 1024 | 6.687636 | 5.674233 | 4.762616 | 0.470981 | 1 |
| 28 | cfg_ded915165ac8c627 | R2 | 0.0003 | 0.05 | 0.2 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.470085 | 1 |
| 29 | weights_8a8372b4f118ac6e | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 5.674233 | 2.000000 | 0.468465 | 1 |
| 30 | weights_2a5332cd173b3587 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 5.674233 | 2.000000 | 0.468098 | 1 |
| 31 | weights_11cfeb7d1a36a092 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 2.000000 | 4.762616 | 0.467415 | 1 |
| 32 | cfg_f550bc21e54dbc56 | R3 | 0.0003 | 0.05 | 0.4 | 1024 | 6.687636 | 5.674233 | 4.762616 | 0.466710 | 1 |
| 33 | weights_fd163e581ca5f05d | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 6.687636 | 5.000000 | 2.000000 | 0.465928 | 1 |
| 34 | cfg_2ba4dec1c2cdb3bb | R1 | 0.001 | 0.01 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.465508 | 1 |
| 35 | cfg_46768416a352e011 | R1 | 0.001 | 0.05 | 0.3 | 2048 | 6.687636 | 5.674233 | 4.762616 | 0.464451 | 1 |
| 36 | weights_026d840bfb303811 | Loss weights | 0.0003 | 0.01 | 0.3 | 2048 | 5.000000 | 5.000000 | 2.000000 | 0.452190 | 1 |

## 解释边界

- Final ranking uses fold9 validation Macro-F1 mean over seeds42/43/44. SD is sample SD (ddof=1), not a confidence interval.
- All 36 configurations have seed42; only three have seeds43/44. Single-seed screening scores are not mixed into the final mean ranking.
- Sequential searches: loss weights varied only at the selected model/optimizer setting. This is not a full joint factorial search or a global optimum guarantee.
- The selected mean is higher by 0.2933 percentage points than the original-ratio baseline, but seeds43/44 are lower and variability is greater; no stable or significant improvement is established.
- No new training or test evaluation was performed. Historical architecture/test comparisons in the existing README are separate and do not enter this selection.

## 来源与复现

这是本地只读统计汇总，无新增GPU训练；原两作业均COMPLETED / 0:0。源身份、全部输入SHA256、去重记录、完整训练明细、选中三个checkpoint SHA256见同名前缀JSON。原训练时长分别35m51s与39m22s，总计75m13s；不代表当前汇总耗时。

```bash
bash hypersearch_bench/benchmark.slurm --project-dir "$PWD" --verify-checkpoints
```

默认生成JSON、36配置CSV、42训练CSV、此报告。历史Excel原件保存在 reports/historical，独立于无额外依赖的报告重建；当前报告不重新生成Excel。主程序不读取任何test预测或指标文件，不修改冻结搜索产物。
