# Frozen three-ablation benchmark

> 发布说明：本文保留原实验的方法、数值和结论。标注为外部 artifact 的文件未随 Git 发布；历史“已完成”状态不表示新 checkout 已包含这些产物。运行或重绘前须恢复相应输入，见 [复现与恢复范围](../../provenance/REPRODUCIBILITY.md)。

Primary results and paired95%CI（外部 artifact，未随 Git 发布：`hypo1_ablation/baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md`） include the full V2 and all three ablations on PTB-XL fold10, Chapman and Georgia. `reports/metrics.csv` retains the original29 metrics; `reports/paired_differences.csv` contains all model-pair comparisons. Primary interpretation uses full V2 minus each ablation.

`benchmark.py` and `benchmark.slurm` are frozen originals. The protocol, four-run roster, source snapshots, launch receipts and independent completion/statistics audits are in `protocols/`. Original execution and audit logs remain in `logs/`.

To reproduce in a relocated folder, use `bash reproduce.sh reports` from the package root. It reads only bundled checkpoints, prediction caches and metadata, and writes a new result directory. The preserved `run_main_v2_ablation.sh` records the original campaign and its allocation IDs; it is not the portable training entry for a new run. Historical absolute paths in `command.sh`, manifests and logs remain provenance, not current machine settings.
