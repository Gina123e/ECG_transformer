# V2 Hyperparameter Search and the 43-Run Training Archive

This Git checkout retains search and archival programs, configurations, protocols, indices, and selected results. Complete training evidence and checkpoints are stored in a separate Release. The main entry points are `v2_training_archive.py` and `reproduce_v2_43.slurm`. The older `search.py`, `sequential_search.py`, and `benchmark.py` retain the original search workflows, whose historical campaign inputs are not all included in Git.

This collection contains **42 new HPO training runs + 1 earlier compatible retraining run**, covering 37 hyperparameter/class-weight configurations, 43 configuration/weight/seed combinations, and 890 epochs. It is not a single original 43-trial search. Runs are ranked by their full-precision individual fold9 Macro-F1, not by test performance or averages across seeds.

The designated best run is `run_043` (the earlier retraining run): seed44, Macro-F1 0.4954673944381526, best11/stop23. Within the original 42-run campaign, the best remains `run_033` at 0.4876561625628975. See the [summary](campaigns/main_v2_valf1_43_runs/reports/SUMMARY.md), [leaderboard CSV](campaigns/main_v2_valf1_43_runs/reports/leaderboard.csv), and [run index](campaigns/main_v2_valf1_43_runs/run_index.json). Documents within the frozen archive describe the complete collection; historical links to files omitted from Git require restoring the archive before they can be followed.

## Restoration and verification

Download `main_v2_valf1_43_runs.tar.gz` from the [v2-artifacts-20261208 Release](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208), verify it using the Release checksum instructions, and restore it at its original relative path in the repository. The repository is private and requires an authorized GitHub login session. From the command line, use an authenticated `gh release download v2-artifacts-20261208 --repo Gina123e/ECG_transformer --pattern main_v2_valf1_43_runs.tar.gz`. An unauthenticated direct download link does not establish that the attachment is accessible.

```text
hypersearch_bench/campaigns/main_v2_valf1_43_runs/
```

After restoration, run from the repository root:

```bash
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm report --checkpoints none
```

`verify` checks original file hashes and the selection/stopping rules in all 43 run histories. `report` generates summaries in `reports/` from existing records without training or inference. Both modes use the Python standard library, 1 CPU, and no GPU. Each execution saves a log in `hypersearch_bench/logs/`, recording the command, source hash, environment, job ID, start/end times, and exit status.

**A minimal Git checkout is not a complete metadata archive.** `--checkpoints none` skips only weights; it still requires every non-weight file in the manifest. `available` likewise cannot skip missing logs or source snapshots. Complete verification cannot be claimed without the archive. Do not modify the artifact manifest to bypass missing files.

## Training replay scope

The archive fixes PTB-XL folds 1–8 for training and fold9 for selection, requires strict improvement in global validation Macro-F1, uses patience12/max100, retains the earlier epoch on ties, and restores the best weights. Frozen run configurations and data contracts are included in the archive. This Release does not contain normalized ECG waveforms. Retraining also requires restoring and verifying inputs using the [data instructions](../data/README.md), and installing the training environment.

Once the complete archive is restored, print the plan without submitting computation:

```bash
PYTHON_BIN=python3 bash hypersearch_bench/reproduce_v2_43.slurm \
  plan --output-root /absolute/path/to/new_replay
```

Actual `replay` explicitly runs GPU computation. The original replay layout uses 3 nodes and 6 tasks, with 8 CPUs per task and two tasks sharing a GPU on each node. See `bash hypersearch_bench/reproduce_v2_43.slurm --help` and the script header for resources and complete arguments. Specify the training Python, external data, and a new output directory; the program does not automatically request resources or overwrite the archive. Replaying fixed candidates is not the same as rerunning the original adaptive candidate selection using new scores, and does not guarantee bitwise agreement across GPUs or software versions.
