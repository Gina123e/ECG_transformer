# 冻结最佳D256/W2参数：三个测试集评估

最佳配置由fold9 validation Macro-F1的三seed均值预先选定。评估全部seed42/43/44，不按测试结果选择参数、checkpoint或seed。

D256 / W2 / 2 encoders / 4 heads / FFN2048 / dropout0.3 / CLS+Max；训练AdamW lr3e-4、weight_decay0.01、batch64；训练损失权重Normal/CD/STTC/HYP=[1,5,2,9249/1942]。训练folds1–8，fold9选模，PTB-XL测试为fold10。

| 测试集 | 主分析记录数 | seed42 | seed43 | seed44 | 均值 ± 样本标准差 |
|---|---:|---:|---:|---:|---:|
| PTB-XL fold 10 | 1,798 | 0.475415 | 0.447798 | 0.466902 | 0.463372 ± 0.014143 |
| Chapman-Shaoxing | 8,795 | 0.445543 | 0.436196 | 0.444078 | 0.441939 ± 0.005027 |
| Georgia | 8,486 | 0.469334 | 0.454558 | 0.486780 | 0.470224 ± 0.016129 |

指标为四类等权Macro-F1，取argmax，zero_division=0；训练损失权重不用于加权测试指标。±是三个训练seed的样本标准差，不是置信区间，未进行模型集成。

数据沿用既有500 Hz、12×2500已归一化信号及既有标签。Chapman 8,795条；Georgia缓存8,544条，主分析按既有规则排除58条全零标签指示记录后为8,486条。PTB-XL 1,798条来自1,604患者，与训练/验证患者不重叠。三个seed使用相同记录顺序、标签与primary mask。

这些测试队列曾用于较早的模型结构探索，因此本报告不将它们描述为从未查看过的独立最终留出集。本次评估在冻结最佳配置后执行，未据本次测试修改模型。

复现：`bash models/evaluate_patch25_v10_w2_selected.slurm --on-allocation <active_job_id>`。完成结果直接读取；仅中断且原步骤已结束时可加`--resume`恢复相同计划。

审计：evaluation_plan.json记录输入、源码与checkpoint身份；source_snapshot保存复现代码；seed*/保存每个cohort的概率、标签、ID、primary mask、混淆矩阵和逐类F1；summary.json与两个CSV保存汇总。未复制或改写训练checkpoint。
