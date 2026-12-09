# 当前 V2 的三个模块消融

本次 Git 发布保留消融源码、配置、实验协议、测试、完整性清单和归因分析入口；**不是原始完整 270 文件复现包**。原包中的 checkpoint、预测缓存、数据元信息、历史日志、报告和部分冻结快照仍需从 TACC 外部归档恢复，目前没有随本次 HPO Release 发布。

精选结果集中在仓库顶层：[消融汇总](../baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md) 和 [统计报告](../baseline_bench/comparisons/main_v2_ablation_v1/reports/README.md)。Git 内不重复发布原包全部运行目录和图片；原方法文档中提到的运行路径属于外部 artifacts。

## 实验定义

参考模型为 `model/configs/best_hyperpara.yaml`，seed44，最佳 epoch11、停止 epoch23。三个消融均从头训练，参考完整模型复用既有运行：

| 模型 | 消融范围 | 参数量 |
|---|---|---:|
| Full V2 | 完整模型 | 3,250,853 |
| no_positional | 移除显式 sinusoidal 位置编码及其可学习缩放 | 3,250,852 |
| no_cnn_fusion | 移除完整 Conv1d / BN / GELU / SE fusion，保留独立 patch encoder | 2,774,917 |
| no_transformer_fusion | 移除两层 Transformer encoder，包括 attention 和 FFN | 620,709 |

最后一种保留 CLS+Max 头；CLS 是不随样本改变的可训练常量，ECG 信息来自 patch max pooling。去位置编码不消除 CNN 边界和 W2 分组隐含的位置结构。保留参数的初始化一致，后续随机训练轨迹不保证一致。

共同设置为 seed44、AdamW、lr0.0003、weight decay0.001、batch64、dropout0.3、FFN2048（存在时）、类别权重 `[1,2,5,2]`、BF16、8 CPU。fold9 Macro-F1 严格改善触发保存和 patience12 重置，最多100 epochs，结束恢复 best。数据固定为 PTB-XL folds1–8/9/10，以及 Chapman/Georgia 原主分析。

统计采用 1,000 次配对 cluster bootstrap。9 组 Macro-F1 差值 CI 均包含0，类别 Recall 有改善也有下降；不据此声称完整模型全面优于消融。CI 不包含训练 seed 差异，测试集此前已被查看。

## 完整包入口与 Git 的区别

`reproduce.py` 在 **verify、test、reports、figures、verify-data、train 每个子命令之前**，都核验 `provenance/bundle_manifest.json` 绑定的全部270文件及原始 request/report 指纹。Git 中只有清单和部分文件，因此直接执行 `bash reproduce.sh verify` 应报告缺失文件，不能视作已完成包验证。

原冻结清单还绑定原 README 等文档的字节。本发布说明与原包不同：应将原始完整包恢复到**独立目录**，保留其中全部原文件，再从该目录运行；仅补几个权重或删改 manifest 都不能复现原包验收。

```bash
# 仅用于已完整恢复、逐字节保留的原始 hypo1_ablation 包
cd /absolute/path/to/restored/hypo1_ablation
export HYPO1_PYTHON=/absolute/path/to/python
bash reproduce.sh verify
bash reproduce.sh test
bash reproduce.sh reports
bash reproduce.sh figures
```

`reports` 从12份预测缓存重算统计并核对原报告，`figures` 从原冻结 CSV 重绘；新产物进入 `reproduced/`，日志进入 `logs/`。重训还需约15.43GB冻结波形、原标签及 GPU，参考原包 `data/README.md` 和 `bash reproduce.sh train --help`。本次发布没有重新训练这些模型。

## 归因源码与输入

`attribution_overlap/analyze.py` / `run.slurm` 保存 IG overlap 和 full-input IG 的实现；`gradcam/gradcam.py` / `run.slurm` 保存 Grad-CAM，`plotting.py` 是绘图模块。数值测试可用纯合成数据，不要求 ECG：

```bash
# 从本 Git 仓库根目录执行，需相应 Python 数值依赖
HYPO1_PYTHON=/absolute/path/to/python \
  bash hypo1_ablation/attribution_overlap/run.slurm test --device cpu --threads 1
```

实际归因、报告重放或重绘需要原模型、波形或已保存数组及 manifest；部分入口也校验完整冻结包。相关 `runs/`、逐记录表、图、失败/重试日志都在外部归档。未发布的本地 `IG/`、attention 补充目录不属于此 Git 交付范围。
