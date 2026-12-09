# V2 超参数搜索与 43 次训练归档

Git checkout 保留搜索/归档程序、配置、协议、索引及精选结果；完整训练证据和 checkpoint 通过独立 Release 保存。主要入口是 `v2_training_archive.py` 与 `reproduce_v2_43.slurm`。旧 `search.py`、`sequential_search.py` 和 `benchmark.py` 保留原搜索流程，其历史 campaign 输入并未全部随 Git 发布。

本集合包含 **42 次新 HPO 训练 + 1 次先前兼容重训**，共 37 组超参数/类别权重配置、43 个配置/权重/seed 组合和 890 个 epochs；不是一次原始 43-trial 搜索。按单次训练的完整精度 fold9 Macro-F1 排名，不用 test 排名或 seed 平均。

指定最佳为 `run_043`（先前重训）：seed44、Macro-F1 0.4954673944381526、best11/stop23。原 42-run campaign 内最佳仍是 `run_033` 的 0.4876561625628975。查看 [汇总](campaigns/main_v2_valf1_43_runs/reports/SUMMARY.md)、[leaderboard CSV](campaigns/main_v2_valf1_43_runs/reports/leaderboard.csv) 与 [run index](campaigns/main_v2_valf1_43_runs/run_index.json)。冻结归档内文档描述完整集合；其中未随 Git 保留的历史链接需要恢复归档后查看。

## 恢复与验证

下载 [v2-artifacts-20261208 Release](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208) 中的 `main_v2_valf1_43_runs.tar.gz`，按 Release 校验说明检查文件，再恢复到仓库原相对路径。仓库为 private，需要有权限的 GitHub 登录会话；命令行可使用已认证的 `gh release download v2-artifacts-20261208 --repo Gina123e/ECG_transformer --pattern main_v2_valf1_43_runs.tar.gz`。未登录的直接下载链接不能证明附件可用。

```text
hypersearch_bench/campaigns/main_v2_valf1_43_runs/
```

恢复完成后从仓库根目录运行：

```bash
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm report --checkpoints none
```

`verify` 检查原始文件哈希与全部 43 次 history 的选择/停止规则；`report` 从已有记录生成 `reports/` 汇总，不训练或推理。这两种模式使用 Python 标准库、1 CPU、无 GPU。每次运行日志保存在 `hypersearch_bench/logs/`，记录命令、源码哈希、环境、作业号和起止/退出状态。

**精简 Git checkout 不等同于完整 metadata archive。** `--checkpoints none` 仅跳过权重，仍要求 manifest 中全部非权重文件；`available` 也不能跳过缺失的日志或源码快照。缺少归档时不能声称完整验证通过。不要删改 artifact manifest 来绕过缺失文件。

## 重放训练的边界

归档固定 PTB-XL folds 1–8 训练、fold9 选择，严格全局 validation Macro-F1 改善、patience12/max100、平分保留更早 epoch、恢复最佳权重。冻结运行配置和数据契约位于归档中。该 Release 不包含标准化 ECG 波形；重训还需按 [数据说明](../data/README.md) 恢复并校验输入，安装训练环境。

恢复完整归档后可先打印计划，不提交计算：

```bash
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm \
  plan --output-root /absolute/path/to/new_replay
```

实际 `replay` 为显式 GPU 计算，原重放布局为 3 节点、6 个任务，每任务 8 CPU，同节点两任务共享 GPU；资源与完整参数见 `bash hypersearch_bench/reproduce_v2_43.slurm --help` 及脚本头部。必须指定训练 Python、外部数据和新的输出目录；不会自动申请资源或覆盖归档。固定候选重放不等同于用新分数重新执行原适应性候选选择，也不保证跨 GPU/软件版本逐位一致。
