# CNN 与 Transformer 的类别相关 Grad-CAM

本目录是原 `hypo1_ablation` 冻结复现包的新增分析。原270文件清单、训练代码、checkpoint、消融统计均不改写；本分析使用自己的 run manifest 和源码快照。唯一计算入口是 `gradcam.py`，通过 `run.slurm` 保存完整命令和执行日志；`plotting.py` 只是绘图模块。

## 固定方法

- 使用原 seed44、epoch11 的完整 best V2 checkpoint，SHA256 `6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7`。不训练、不更新参数。
- 三测试集沿用原记录/标签/归一化/首2500采样点规则：PTB fold10 1798，Chapman 8795，Georgia主分析8486（排除原58条all-zero记录），合计19079条，每条5秒、12导联、500Hz。
- 目标类别固定为原BF16预测缓存的argmax，平分取第一个类别；CNN和Transformer始终用同一目标logit。模型eval，FP32且开启autograd，额外重放BF16预测并记录数值差异。FP32预测变化不会静默更换归因目标。
- 归因使用确定性算法、CuBLAS固定workspace、SDPA数学后端并关闭MHA快速推理路径，保证普通FP32 forward与带梯度forward走一致路径；重放BF16时临时恢复默认attention后端。Georgia重放采用主分析8486条的batch，历史缓存batch包含8544条，数值差异还可能来自batch边界。首个实际计算步骤3649318.13因快速推理路径和梯度路径相差约0.0003未通过严格forward校验，失败目录及源码快照保留；没有放宽校验容差。
- CNN目标是完整 `cnn_fusion` 输出：Conv k7、BN、GELU、SE之后。
- Transformer主目标是 `transformer_encoder` 最终输出的100个patch；从空间平均中排除CLS。
- 补充目标是最后一层 `TransformerEncoderLayer` 的输入，明确标作 `transformer_input`；它保留最后一层patch→CLS的梯度路径，不冒充最终输出。
- 标准一维Grad-CAM：每通道梯度沿100位置平均，得到256个alpha；对激活按alpha加权并沿通道求和，再ReLU。保存signed、ReLU、按每样本最大值归一化的CAM和alpha。alpha是样本/类别相关系数，不是训练得到的CNN卷积核参数。
- CLS激活、梯度及两者内积单独保存；内积是activation×gradient，不标作100位置Grad-CAM。它不与CAM值做模块贡献百分比比较。

## 解释范围

最终Transformer patch CAM只沿max-pooling分支反映分类头读取patch的方式；CNN CAM则包含下游CLS及max两条路径。两图位置相似性只是描述，不能证明模块贡献相等或冗余。补充的最后编码层输入图能显示最后attention的patch→CLS路径，但也不是独立平行模块对照。

100个横轴位置是输出patch索引（每个显示槽50ms）。卷积和全局SE已混合原始位置，叠图不表示对对应25个原始采样点的独立因果归因。ReLU隐藏负向证据，因此另存signed CAM。归一化只比较位置，不能比较绝对重要性。

Spearman对任一常量图记为未定义；top10重合率仅在两图各至少有10个正值且非常量时计算，边界平分按位置索引稳定排序。报告无效数与全零CAM数，不能把全零图解释为相同。95%区间为固定模型上的1000次cluster bootstrap：PTB/Chapman按患者、Georgia按记录；不含训练seed不确定性。

示例图每测试集按真实类别×预测正确/错误分层，以SHA256(seed:record_id)最小者确定，最多8条；选择不查看热图。保留所有记录的数值，避免靠挑选相似图片支持假设。

## 可复现运行

需要原训练环境（见父目录requirements.lock）以及SciPy、Matplotlib；参考环境Python3.11、Torch2.8.0+cu126、NumPy2.2.5、SciPy1.15.3、Matplotlib3.11.2。波形仍使用外部冻结数据，恢复方法见 `../data/README.md`。

```bash
cd /absolute/path/to/hypo1_ablation
export HYPO1_PROJECT_ROOT="$PWD"
export HYPO1_PYTHON=/absolute/path/to/python

# 已有GPU节点内运行；输出目录必须不存在。
bash gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class"

# 或提交新作业；账户、分区按实际集群指定。
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --chdir="$PWD" gradcam/run.slurm run \
  --data-dir /absolute/path/to/data_normalized_500hz \
  --output "$PWD/gradcam/runs/main_v2_predicted_class_new"

bash gradcam/run.slurm verify --output "$PWD/gradcam/runs/main_v2_predicted_class"
```

每次run校验原复现包270个文件、全部冻结数据/标签SHA256、checkpoint和预测缓存记录对应。内部验证包括解析可解的CAM公式、单样本/批次一致性、CNN/Transformer目标激活的中心有限差分、普通forward一致性，以及每批Transformer最终patch梯度只在max-pool获胜位置非零。

结果包含 `plan.json`、`status.json`、`run.log`、`source_snapshot/`、`gradient_validation.json`、输入校验、`results/*.npz`、`examples/*.npz`、`per_record.csv`、`summary.json`、PNG/PDF、`README.md` 和逐文件SHA256 `manifest.json`。失败运行也保留，并以新目录重试。

参考：Selvaraju等，[Grad-CAM](https://arxiv.org/abs/1610.02391)。本实现把空间轴改为100个一维时间位置；Transformer使用上述明确节点和CLS处理规则。
