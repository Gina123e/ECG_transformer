# V2: 43 completed training runs

This portable collection contains **42 fresh strict validation-Macro-F1 HPO runs + 1 earlier compatible retraining**, not a 43-trial original search. There are **37 distinct hyperparameter/class-weight configurations, 43 unique configuration/weight/seed tuples and 890 recorded epochs**. Original campaigns and canonical runs remain unchanged. See [all 43 results](reports/SUMMARY.md), [CSV](reports/leaderboard.csv), [run index](run_index.json) and [file SHA256 manifest](artifact_manifest.json).

The user-designated best is the earlier compatible run: **fold9 Macro-F1 0.4954673944381526**, seed44, lr0.0003, weight_decay0.001, dropout0.3, FFN2048, class weights Normal/CD/STTC/HYP `[1,2,5,2]`, best epoch11, stopping epoch23. [Config](best/best_hyperpara.yaml), [complete checkpoint](best/hyper_best_checkpoint.pt), [original selection](best/training_selection.json), [portable pointer](best/selection.json). The fresh 42-run campaign retains its own frozen winner0.4876561625628975.

## Structure

```text
hypersearch_bench/
  reproduce_v2_43.slurm          # single Bash entry; default = verification
  v2_training_archive.py        # standard-library collection/report/replay manager
  campaigns/main_v2_valf1_43_runs/
    README.md
    run_index.json              # 43 portable paths, full-precision metrics/parameters
    protocol.json              # collection boundary and shared training semantics
    data_contract.json          # required data filenames and SHA256
    artifact_manifest.json     # hashes of all archived input evidence/payloads
    configs/                   # all 43 executable, original-byte configurations
    runs/<run_id>/             # histories, selection, manifest, environment,
                               # initialization, command, attempts/logs,
                               # frozen source_snapshot and checkpoints/best.pt
    runtime/model/             # shared frozen trainer/model + empty package markers
    environment/               # direct dependency lock and observed full package list
    data/                      # data manifests, normalization, label provenance/licenses
    provenance/                # original HPO plan/stages/receipts; earlier run request
    best/                      # user-designated best config and checkpoint copies
    reports/                   # reproducible Markdown/CSV and output checksums
```

Checkpoint/data binaries are excluded from Git by `.gitignore`. All 43 best checkpoints and the best alias are physically present in the TACC archive; they are artifact payloads, not committed Git objects. `artifact_manifest.json` binds their exact original hashes. Keep those payloads with this archive or restore them at the same relative paths before full verification. Do not replace them with newly trained weights. Last checkpoints, activity locks, waveform arrays and external-test predictions are deliberately excluded. A metadata-only local mirror may have fewer weight files; use the explicit `available`/`none` policy and read its count. No repository has been published to GitHub.

## Verify and regenerate results (one CPU, no model computation)

From the project root, Python3.9+ standard library (tested using Python3.12 locally and system Python on TACC):

```bash
bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
bash hypersearch_bench/reproduce_v2_43.slurm report --checkpoints none
# Metadata-only copy, when weight files were intentionally not downloaded:
bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints available
```

The Bash entry locates its project root independently of the working directory. `PYTHON_BIN`, `--project-dir ROOT`, and `--archive PATH` are supported. Verification and report generation read only the archive, with no fallback to original run paths. Absolute paths inside preserved original command/manifest files are historical evidence. Reports are ranked by full-precision single-run fold9 F1, then stable original task/run ID; no seed averaging, SD or ensemble. Report regeneration does not run inference. Every invocation logs exact commands, source hashes, environment, job/step, UTC/Chicago time and exit status under `hypersearch_bench/logs/`.

## Reproduce the 43 fixed training candidates (explicit opt-in)

The archived runtime is frozen and copied into each new worker's output directory. Inputs use unchanged original config bytes and explicit seed. This replays the **fixed 43 candidates**, not the adaptive stage-selection algorithm that originally produced 42 of them. A new output directory is required; existing or interrupted output is refused, with no automatic resume/retry. Preview the 43 assignments without submitting anything:

```bash
bash hypersearch_bench/reproduce_v2_43.slurm plan --output-root /absolute/new/replay
```

Install the reference direct dependencies in a dedicated Python3.11 environment; retain the observed complete package record. The lock documents the original environment; installation into a brand-new environment has not itself been tested:

```bash
/path/to/python3.11 -m pip install -r hypersearch_bench/campaigns/main_v2_valf1_43_runs/environment/requirements.lock
```

Provide `DATA_DIR` containing the unchanged `training_npz_manifest.json`, `train.npz`, `validation.npz`, `test.npz` listed in [data_contract.json](data_contract.json). Waveforms are not bundled; obtain them under their dataset licenses using the original documented pipeline. Label mappings are not regenerated by this entry. The data and source hashes are checked before training. On a Slurm cluster with three A100 nodes, two workers sharing each node's GPU, 8CPUs per worker, BF16 and batch64:

```bash
ECG_PYTHON=/absolute/path/to/training/python \
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --nodes=3 --ntasks-per-node=2 --cpus-per-task=8 --gpus-per-node=1 \
  --time=12:00:00 hypersearch_bench/reproduce_v2_43.slurm replay \
  --output-root /absolute/new/replay --data-dir /absolute/normalized-data
```

Account, partition and GPU flags are site-specific. Replay never submits itself, and cannot run on a login node. Six workers split the 43 rows exactly once, running each worker's rows sequentially. Each gets isolated runtime/logs/preflight and new run directories. No warm start, `--resume` or external evaluation is requested. The frozen trainer runs its real BF16/batch64 preflight before every fit. CUDA memory-efficient attention and `deterministic_algorithms(warn_only=True)` mean that equal seeds do **not** promise bit-identical retraining or identical scores. Reproduction preserves the method, inputs and configuration, while original checkpoint bytes are independently verifiable.

## Scientific protocol and provenance

Original V2 patch25: 2500 samples to100 tokens, 256dimensions, local W2, two layers/four heads. PTB-XL official folds1-8 train (14204 records), fold9 validation (1787), fold10 observational test (1798); patient counts12685/1632/1604. Existing BenchMD labels, four-class mapping, 500Hz first2500samples and train-only per-lead normalization are preserved documented adaptations, not newly generated mappings.

Strict global validation-Macro-F1 early stopping starts at best=-1. Only a strictly higher fold9 F1 updates the best full checkpoint and resets the counter. Ties/lower values add1; stop after12consecutive non-improvements or100epochs, then restore the recorded best. At a patience stop, stop_epoch-best_epoch=12; at the100epoch cap use the actual best epoch. No delta threshold. Every recorded counter, selected epoch, restore hash and all four loss columns are independently checked. Losses never drive early stopping or checkpoint selection.

`train_loss` is the online weighted training objective, which differs across class-weight settings. `train_eval_loss`, `validation_loss` and `test_loss` are end-of-epoch eval-mode unweighted CE and are comparable. Fold10 loss is observed each epoch but never used to rank, select, stop or tune this archived collection; it is not a newly blinded holdout. Original prior-run external evaluations are outside this training archive and do not enter ranking.

The original 42-run protocol/plan/stages/results, source snapshots, launch receipts and logs are preserved under `provenance/hpo42/`; prior retraining authorization/submission and best designation under `provenance/prior/`. Original `command.sh` files are evidence, not portable entry points. `build` is an archival operation against the original repository and refuses an existing destination; use `verify`/`report` for an already built archive. No new model training was performed to create this archive.
