# ECG 模型训练与评估

Git checkout 包含训练/评估主程序、模型实现、配置、选择记录和精选运行元数据。波形、预测缓存、完整历史运行与大部分权重不在 Git 中；元数据文件存在不代表模型已经可加载。数据恢复见 [data/README.md](../data/README.md)，环境安装见 [根目录说明](../README.md)。

`train.py` 是统一入口，`train.slurm` 保存命令、环境、输入/源码指纹、进度与退出状态。`architectures/` 保存 V2、消融及对照架构；来源和许可证见 [REFERENCE_LICENSES.txt](architectures/REFERENCE_LICENSES.txt)。

## 当前模型与数据协议

当前指定模型是 [best_hyperpara.yaml](configs/best_hyperpara.yaml) 对应的 V2 seed44，最佳 epoch 11、停止 epoch 23，fold9 Macro-F1 为 0.4954673944381526。结构为独立 25 点 patch 编码、256 维表示、位置编码、CNN fusion、两层四头 W2 Transformer 和 CLS+Max 分类头。

训练使用 AdamW、lr 0.0003、weight decay 0.001、batch 64、dropout 0.3、FFN 2048，类别权重为 `[1,2,5,2]`。fold9 Macro-F1 严格提升才保存 checkpoint 并重置 patience 12；平分保留更早 epoch，最多 100 epochs，结束恢复最佳权重。历史配置保留各自协议，不能混作同一实验。

输入为 12 导联、500 Hz、前五秒，固定 Normal/CD/STTC/HYP 四类。PTB-XL folds 1–8/9/10 分别用于训练/选择/测试；Chapman 与 Georgia 为外部测试。每 epoch 的 test loss 只作观察，不参与选择；测试集曾在开发中被查看，不能描述为未触及的最终盲测集。

## 入口与输出

从仓库根目录运行。合成 CPU 架构检查不需要真实 ECG：

```bash
export ECG_PROJECT_ROOT="$PWD"
export ECG_PYTHON=/absolute/path/to/python
bash model/train.slurm check --config model/configs/best_hyperpara.yaml --device cpu
```

恢复冻结波形和标签后，使用新的 run ID 进行训练；账户、分区和 GPU 请求按所在集群设置：

```bash
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  model/train.slurm train --config model/configs/best_hyperpara.yaml \
  --seed 44 --run-id reproduction_seed44 \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" --evaluate-after
```

原训练环境为 Linux/A100、Python 3.11、Torch 2.8.0+cu126；参考资源为一张 GPU、8 CPU。跨硬件重训练不保证逐位一致。新输出写入 `model/runs/<model>/<run_id>/`，wrapper 日志写入 `model/logs/`；不要使用原运行 ID 覆盖冻结结果。

`evaluate` 需要匹配的 config、checkpoint、原训练 selection、波形和标签。参数见 `python model/train.py --help`；`--run-dir` 与新的 `--evaluation-id` 控制评估输出。预测缓存绑定记录 ID、标签、主分析掩码和权重哈希，统计报告由 [baseline_bench](../baseline_bench/README.md) 统一计算。

## 权重与归档边界

完整 43 次 V2 归档使用 [v2-artifacts-20261208 Release](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208) 的 `main_v2_valf1_43_runs.tar.gz`，恢复到仓库相同相对路径，具体步骤见 [HPO 说明](../hypersearch_bench/README.md)。private 仓库附件需要有权限的浏览器登录或已认证 `gh release download`。其中 `run_043` 是本模型的原始兼容训练；该归档不包含其他 baseline/ablation 的全部评估缓存或原始 ECG。发布的 `model/hyper_best_checkpoint.pt` 等兼容别名使用同字节普通文件，身份仍由 [selection](configs/best_hyperpara.selection.json) 中的哈希确定，不能替代缺失的预测缓存和数据。

Git 中的原运行 manifest 和 selection 是身份记录；缺失 payload 时不要改写这些哈希。消融定义和汇总见 [hypo1_ablation](../hypo1_ablation/README.md)，匹配对照汇总见 [baseline_bench](../baseline_bench/README.md)。
