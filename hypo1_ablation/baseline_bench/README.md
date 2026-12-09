# Frozen three-ablation benchmark

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

Primary results and paired95%CI (external artifact, not included in the Git release: `hypo1_ablation/baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md`) include the full V2 and all three ablations on PTB-XL fold10, Chapman and Georgia. `reports/metrics.csv` retains the original29 metrics; `reports/paired_differences.csv` contains all model-pair comparisons. Primary interpretation uses full V2 minus each ablation.

`benchmark.py` and `benchmark.slurm` are frozen originals. The protocol, four-run roster, source snapshots, launch receipts and independent completion/statistics audits are in `protocols/`. Original execution and audit logs remain in `logs/`.

To reproduce in a relocated folder, use `bash reproduce.sh reports` from the package root. It reads only bundled checkpoints, prediction caches and metadata, and writes a new result directory. The preserved `run_main_v2_ablation.sh` records the original campaign and its allocation IDs; it is not the portable training entry for a new run. Historical absolute paths in `command.sh`, manifests and logs remain provenance, not current machine settings.
