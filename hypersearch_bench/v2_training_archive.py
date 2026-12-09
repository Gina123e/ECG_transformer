#!/usr/bin/env python3
"""Portable, standard-library archive/report and opt-in fixed-candidate replay.

The collection is 42 frozen HPO trials plus one earlier compatible retraining.
It is not a modification of either original experiment or adaptive search.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
from zoneinfo import ZoneInfo

COLLECTION = "main_v2_valf1_43_runs"
CAMPAIGN = "hypersearch_bench/campaigns/main_v2_valf1_earlystop_search"
PRIOR = "model/runs/main_v2/main_v2_valf1_earlystop_seed44"
PROMOTION = "model/configs/best_hyperpara.selection.json"
FROZEN_INDEX_SHA = "0f04d8a7f708b90b3a34a8597485e4b1fb77cd9c9e1be3a75f54897d6b7779e2"
FROZEN_PROMOTION_SHA = "11ca0c6ce287dcc87f6a04a5710c4d375eb3bbe546ef64fd924dcf1859375653"
RUN_FILES = ("config.resolved.yaml", "history.csv", "selection.json", "manifest.json",
             "progress.json", "environment.json", "initialization.json", "command.sh")
LOSSES = ("train_loss", "train_eval_loss", "validation_loss", "test_loss")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def timestamp():
    return dt.datetime.now(ZoneInfo("America/Chicago")).isoformat()


def safe(base, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts and str(relative) not in ("", "."),
            "Unsafe relative path: " + str(relative))
    root = Path(base).resolve()
    path = root / relative
    require(root in path.resolve().parents, "Path escapes archive: " + str(relative))
    for component in (path, *path.parents):
        if component == root:
            break
        require(not component.is_symlink(), "Symlinks are not archived: " + str(component))
    return path


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("xb") as f:
        f.write(content)
    os.replace(tmp, path)


def audit_run(directory):
    """Replay the recorded stopping state without importing model libraries."""
    directory = Path(directory)
    for name in RUN_FILES:
        require(safe(directory, name).is_file(), "Missing run evidence " + str(directory / name))
    config, selection, manifest, progress = [read(directory / n) for n in
        ("config.resolved.yaml", "selection.json", "manifest.json", "progress.json")]
    t = config["training"]
    monitor = {"mode": "max", "monitor": "validation_macro_f1"}
    require(t["early_stopping"] == monitor and t["checkpoint_monitor"] == monitor, "Wrong stopping rule")
    require(t["patience"] == 12 and t["epochs"] == 100, "Wrong patience/limit")
    require(not any(k in t or k in t["early_stopping"] for k in ("min_delta", "delta_loss")), "Unexpected delta")
    require((t["batch_size"], t["precision"], t["threads"], t["optimizer"]) == (64, "bf16", 8, "AdamW"), "Training contract differs")
    require(manifest["status"] in ("training_completed", "completed") and manifest["exit_code"] == 0, "Run incomplete")
    require(not (directory / "failure.json").exists(), "Run has failure record")
    require(sha(directory / "config.resolved.yaml") == manifest["config_sha256"], "Config SHA mismatch")
    identity = {"config": config, "sources": manifest["source_sha256"],
                "data": {k: v for k, v in manifest["data"].items() if k != "directory"}}
    computed_fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False,
                                                     separators=(",", ":")).encode()).hexdigest()
    require(computed_fingerprint == manifest["run_fingerprint"], "Recomputed run fingerprint mismatch")
    protocol_hash = hashlib.sha256(json.dumps({k: v for k, v in t.items() if k != "seed"},
                                              sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
    require(protocol_hash == manifest["protocol_sha256"], "Recomputed training protocol mismatch")
    require(selection["run_fingerprint"] == manifest["run_fingerprint"], "Fingerprint mismatch")
    require(selection["seed"] == manifest["seed"] == t["seed"], "Seed mismatch")
    diagnostic = selection["epoch_loss_diagnostics"]
    require(diagnostic["enabled"] and diagnostic["purpose"] == "observation_only" and
            not diagnostic["test_used_for_selection"] and not diagnostic["test_used_for_early_stopping"], "Test misuse")
    require(not selection["test_used_for_selection"] and not selection["test_used_for_early_stopping"], "Test selection prohibited")
    with (directory / "history.csv").open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    require(0 < len(history) <= 100, "Invalid epoch count")
    best, best_epoch, bad = -1.0, 0, 0
    for epoch, row in enumerate(history, 1):
        require(int(row["epoch"]) == epoch, "Epoch gap")
        require(all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in LOSSES), "Missing/nonfinite loss")
        value = float(row["validation_macro_f1"])
        require(math.isfinite(value) and 0 <= value <= 1, "Invalid F1")
        if value > best:
            best, best_epoch, bad = value, epoch, 0
        else:
            bad += 1
        require(int(row["best_epoch"]) == best_epoch and int(row["bad_epochs"]) == bad, "Counter mismatch")
        require(float(row["best_validation_macro_f1"]) == best and float(row["best_f1"]) == best, "Global best mismatch")
        require(epoch == len(history) or bad < 12, "Training continued after patience")
    require(bad == 12 or len(history) == 100, "Premature training end")
    if selection["stopping_reason"] == "patience":
        require(bad == 12 and len(history) - best_epoch == 12, "Patience stopping mismatch")
    else:
        require(len(history) == 100, "Non-patience stop before cap")
    require(selection["best_epoch"] == selection["restore_final_best_epoch"] == best_epoch, "Best/restore epoch mismatch")
    require(selection["epochs_completed"] == len(history), "Selection epoch count mismatch")
    require(selection["best_validation_macro_f1"] == selection["selected_validation_macro_f1"] == best, "Selected F1 mismatch")
    require(selection["final_model_restored_from_best"], "Best not restored")
    require(selection["best_checkpoint_sha256"] == selection["restore_final_best_checkpoint_sha256"] == manifest["checkpoint_sha256"], "Restored checkpoint identity mismatch")
    require(progress["status"] == "completed" and progress["epoch"] == len(history) and progress["bad_epochs"] == bad, "Progress mismatch")
    attempts = sorted(directory.glob("logs/*/attempt.json"))
    require(attempts, "Missing attempt evidence")
    attempt_records = [read(a) for a in attempts]
    require(any(a.get("mode") == "train" and a.get("status") == "completed" and a.get("exit_code") == 0
                and a.get("job_id") == manifest["job_id"] and a.get("step_id") == manifest["step_id"]
                for a in attempt_records), "No successful training attempt bound to the recorded job/step")
    require(any(directory.glob("logs/*/train.log")), "Missing training log")
    for name, expected in manifest["source_sha256"].items():
        require(sha(safe(directory / "source_snapshot", name)) == expected, "Frozen source mismatch: " + name)
    init = read(directory / "initialization.json")
    require(init["from_scratch"] and init["seed"] == t["seed"], "Initialization mismatch")
    return {
        "seed": t["seed"], "hyperparameters": {"lr": t["lr"], "weight_decay": t["weight_decay"],
            "dropout": config["architecture"]["kwargs"]["dropout"],
            "feedforward": config["architecture"]["kwargs"]["feedforward"]},
        "loss_weights": t["loss_weights"], "validation_macro_f1": best, "best_epoch": best_epoch,
        "stop_epoch": len(history), "stopping_reason": selection["stopping_reason"],
        "run_fingerprint": manifest["run_fingerprint"], "config_sha256": manifest["config_sha256"],
        "checkpoint_sha256": selection["best_checkpoint_sha256"], "selection_sha256": sha(directory / "selection.json"),
        "history_sha256": sha(directory / "history.csv"), "training_sources": manifest["source_sha256"],
        "job_id": manifest["job_id"], "step_id": manifest["step_id"],
        "attempts": [str(a.relative_to(directory)) for a in attempts],
    }


def counts(rows):
    require(len(rows) == 43, "Expected 43 runs")
    for key in ("run_id", "original_run_dir", "run_fingerprint"):
        require(len({r[key] for r in rows}) == 43, "Duplicate " + key)
    params = [json.dumps([r["hyperparameters"], r["loss_weights"]], sort_keys=True) for r in rows]
    require(len(set(params)) == 37, "Expected 37 parameter/weight configurations")
    require(len({(p, r["seed"]) for p, r in zip(params, rows)}) == 43, "Duplicate parameter/weight/seed tuple")
    require(sum(r["stop_epoch"] for r in rows) == 890, "Expected 890 recorded epochs")
    require(collections.Counter(r["origin_kind"] for r in rows) == {"fresh_hpo": 42, "prior_compatible_retraining": 1}, "Origin counts differ")
    require(collections.Counter(r["seed"] for r in rows) == {42: 36, 43: 3, 44: 4}, "Seed counts differ")
    return {"runs": 43, "parameter_weight_configurations": 37, "recorded_epochs": 890,
            "origins": {"fresh_hpo": 42, "prior_compatible_retraining": 1}, "seed_counts": {"42": 36, "43": 3, "44": 4}}


def readme():
    return '''# V2: 43 completed training runs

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
ECG_PYTHON=/absolute/path/to/training/python \\
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \\
  --nodes=3 --ntasks-per-node=2 --cpus-per-task=8 --gpus-per-node=1 \\
  --time=12:00:00 hypersearch_bench/reproduce_v2_43.slurm replay \\
  --output-root /absolute/new/replay --data-dir /absolute/normalized-data
```

Account, partition and GPU flags are site-specific. Replay never submits itself, and cannot run on a login node. Six workers split the 43 rows exactly once, running each worker's rows sequentially. Each gets isolated runtime/logs/preflight and new run directories. No warm start, `--resume` or external evaluation is requested. The frozen trainer runs its real BF16/batch64 preflight before every fit. CUDA memory-efficient attention and `deterministic_algorithms(warn_only=True)` mean that equal seeds do **not** promise bit-identical retraining or identical scores. Reproduction preserves the method, inputs and configuration, while original checkpoint bytes are independently verifiable.

## Scientific protocol and provenance

Original V2 patch25: 2500 samples to100 tokens, 256dimensions, local W2, two layers/four heads. PTB-XL official folds1-8 train (14204 records), fold9 validation (1787), fold10 observational test (1798); patient counts12685/1632/1604. Existing BenchMD labels, four-class mapping, 500Hz first2500samples and train-only per-lead normalization are preserved documented adaptations, not newly generated mappings.

Strict global validation-Macro-F1 early stopping starts at best=-1. Only a strictly higher fold9 F1 updates the best full checkpoint and resets the counter. Ties/lower values add1; stop after12consecutive non-improvements or100epochs, then restore the recorded best. At a patience stop, stop_epoch-best_epoch=12; at the100epoch cap use the actual best epoch. No delta threshold. Every recorded counter, selected epoch, restore hash and all four loss columns are independently checked. Losses never drive early stopping or checkpoint selection.

`train_loss` is the online weighted training objective, which differs across class-weight settings. `train_eval_loss`, `validation_loss` and `test_loss` are end-of-epoch eval-mode unweighted CE and are comparable. Fold10 loss is observed each epoch but never used to rank, select, stop or tune this archived collection; it is not a newly blinded holdout. Original prior-run external evaluations are outside this training archive and do not enter ranking.

The original 42-run protocol/plan/stages/results, source snapshots, launch receipts and logs are preserved under `provenance/hpo42/`; prior retraining authorization/submission and best designation under `provenance/prior/`. Original `command.sh` files are evidence, not portable entry points. `build` is an archival operation against the original repository and refuses an existing destination; use `verify`/`report` for an already built archive. No new model training was performed to create this archive.
'''


def build(project, archive, policy):
    require(not archive.exists(), "Archive already exists; use verify/report, never overwrite")
    require(sha(project / CAMPAIGN / "run_index.json") == FROZEN_INDEX_SHA, "Frozen 42-run index changed")
    require(sha(project / PROMOTION) == FROZEN_PROMOTION_SHA, "User best registration changed")
    original = read(project / CAMPAIGN / "run_index.json")["results"]
    require(len(original) == 42, "Original HPO must have 42 trials")
    promotion = read(project / PROMOTION)
    staging = archive.with_name(archive.name + ".building_" + str(os.getpid()))
    staging.mkdir(parents=True, exist_ok=False)
    artifacts, rows = {}, []

    def put(relative, content, origin=None, kind="metadata", expected=None):
        path = safe(staging, relative)
        digest = hashlib.sha256(content).hexdigest() if content is not None else expected
        require(digest is not None, "Missing artifact hash")
        if expected:
            require(digest == expected, "Input identity changed: " + str(origin))
        if content is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(content)
        artifacts[str(relative)] = {"sha256": digest, "kind": kind, "original_project_path": origin}

    def copy(source, relative, kind="metadata", expected=None):
        require(not source.is_symlink(), "Source symlink refused")
        origin = str(source.relative_to(project))
        if kind == "checkpoint" and (policy == "none" or not source.exists()):
            require(policy != "all", "Missing checkpoint " + origin)
            put(relative, None, origin, kind, expected)
            return
        require(source.is_file(), "Missing evidence " + origin)
        put(relative, source.read_bytes(), origin, kind, expected)

    origins = [(r["run_dir"], "fresh_hpo", r["task_key"], r) for r in sorted(original, key=lambda r: r["training_index"])]
    origins.append((PRIOR, "prior_compatible_retraining", None, None))
    shared_data, shared_sources, shared_env = None, None, None
    for number, (run_dir, origin, key, old) in enumerate(origins, 1):
        source = safe(project, run_dir)
        row = audit_run(source)
        if old:
            for field in ("config_sha256", "checkpoint_sha256", "selection_sha256", "history_sha256", "run_fingerprint",
                          "seed", "best_epoch", "validation_macro_f1", "hyperparameters", "loss_weights", "training_sources"):
                require(row[field] == old[field], "HPO row changed: " + field)
        else:
            require(row["checkpoint_sha256"] == promotion["checkpoint_sha256"] and row["config_sha256"] == promotion["config_sha256"], "Prior winner changed")
        run_id = f"run_{number:03d}"
        row.update(run_id=run_id, origin_kind=origin, original_run_dir=run_dir, original_task_key=key,
                   original_campaign=CAMPAIGN if old else None,
                   run_path=f"runs/{run_id}", config_path=f"configs/{run_id}.yaml",
                   checkpoint_path=f"runs/{run_id}/checkpoints/best.pt")
        rows.append(row)
        for path in sorted(source.rglob("*")):
            rel = path.relative_to(source)
            if not path.is_file() or any(p.startswith(".") for p in rel.parts) or path.name.endswith(".partial"):
                continue
            if rel.parts[0] in ("evaluations", "checkpoints"):
                continue
            copy(path, f"runs/{run_id}/{rel.as_posix()}")
        copy(source / "checkpoints/best.pt", row["checkpoint_path"], "checkpoint", row["checkpoint_sha256"])
        copy(source / "config.resolved.yaml", row["config_path"], expected=row["config_sha256"])
        manifest, env = read(source / "manifest.json"), read(source / "environment.json")
        data = {k: v for k, v in manifest["data"].items() if k != "directory"}
        environment = {k: env[k] for k in ("python", "torch", "numpy", "sklearn", "cuda_runtime", "cudnn", "gpu", "torch_threads")}
        if shared_data is None:
            shared_data, shared_sources, shared_env = data, row["training_sources"], environment
        require(data == shared_data and row["training_sources"] == shared_sources and environment == shared_env, "Runs are not compatible")
        for path in (project / "model/logs").glob(f"compute_{row['job_id']}_{row['step_id']}_*.log"):
            dest = "provenance/compute_logs/" + path.name
            if dest not in artifacts:
                copy(path, dest)
        print(f"ARCHIVED {run_id} {origin} val_f1={row['validation_macro_f1']!r}", flush=True)
    summary = counts(rows)
    winner = sorted(rows, key=lambda r: (-r["validation_macro_f1"], r["original_task_key"] or r["original_run_dir"]))[0]
    require(winner["origin_kind"] == "prior_compatible_retraining", "Designated best is not collection maximum")
    index = {"schema_version": 1, "collection_id": COLLECTION, "counts": summary,
             "best_run_id": winner["run_id"], "rows": rows}
    put("run_index.json", encoded(index))
    put("protocol.json", encoded({"collection_id": COLLECTION, "counts": summary,
        "scope": "42 new HPO trials plus 1 earlier compatible strict-F1 retraining; original experiments unchanged",
        "ranking": "single-run full-precision fold9 validation_macro_f1 descending; original task/run ID ascending on ties",
        "seed_is_candidate_parameter": True, "test_used_for_selection": False,
        "early_stopping": promotion["early_stopping"], "loss_columns": list(LOSSES),
        "shared_training_sources": shared_sources, "observed_reference_environment": shared_env,
        "fixed_candidate_replay_not_adaptive_search": True}))
    contract = {"data": shared_data, "required_files": {"training_npz_manifest.json": shared_data["manifest_sha256"],
                 **{k + ".npz": v for k, v in shared_data["split_hashes"].items()}}}
    put("data_contract.json", encoded(contract))
    for name, expected in shared_sources.items():
        copy(project / PRIOR / "source_snapshot" / name, "runtime/" + name, expected=expected)
    for name in ("model/__init__.py", "model/common/__init__.py", "model/architectures/__init__.py"):
        require((project / name).read_bytes() == b"", "Expected empty package marker")
        copy(project / name, "runtime/" + name)
    for name in ("requirements.lock", "pyproject.toml", "provenance/logs/remote_environment_packages.txt"):
        copy(project / name, "environment/" + Path(name).name)
    metadata = project / "data/manifests/original/data_normalized_500hz"
    names = ["training_npz_manifest.json", "manifest.json", "README.md", "normalization_stats.json",
             "training_npz_exclusions.csv", "train.npz.manifest.json", "validation.npz.manifest.json", "test.npz.manifest.json"]
    for name in names:
        copy(metadata / name, "data/normalized_metadata/" + name)
    for path in sorted((metadata / "licenses").glob("*")):
        if path.is_file():
            copy(path, "data/licenses/" + path.name)
    labels = project / "data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels"
    for name in ("provenance_manifest.json", "README.md", "ptbxl_splits.csv"):
        copy(labels / name, "data/benchmd_labels/" + name)
    for name in ("3_export_training_npz.py", "3_export_training_npz.slurm"):
        copy(project / "data/manifests/original/1_data_check" / name, "data/preprocessing_source/" + name)
    copy(project / "data/manifests/frozen_data_protocol.json", "data/frozen_data_protocol.json")
    for path in sorted((project / CAMPAIGN).rglob("*")):
        if path.is_file() and not any(p.startswith(".") for p in path.relative_to(project / CAMPAIGN).parts) and not path.name.endswith((".lock", ".partial", ".pt")):
            copy(path, "provenance/hpo42/" + str(path.relative_to(project / CAMPAIGN)))
    for name, expected in read(project / CAMPAIGN / "request.json")["source_sha256"].items():
        copy(safe(project, name), "provenance/hpo42_source/" + name, expected=expected)
    for name in ("main_v2_valf1_earlystop.request.json", "main_v2_valf1_earlystop.submission.json", "main_v2_valf1_earlystop.submission.outcome.json", "best_hyperpara.selection.json"):
        copy(project / "model/configs" / name, "provenance/prior/" + name)
    copy(project / "model/run_main_v2_valf1_earlystop.sh", "provenance/prior/run_main_v2_valf1_earlystop.sh")
    for name in ("hypersearch_bench/v2_training_archive.py", "hypersearch_bench/reproduce_v2_43.slurm"):
        copy(project / name, "provenance/archive_tooling/" + Path(name).name)
    copy(project / PRIOR / "config.resolved.yaml", "best/best_hyperpara.yaml", expected=winner["config_sha256"])
    copy(project / PRIOR / "checkpoints/best.pt", "best/hyper_best_checkpoint.pt", "checkpoint", winner["checkpoint_sha256"])
    copy(project / PRIOR / "selection.json", "best/training_selection.json", expected=winner["selection_sha256"])
    put("best/selection.json", encoded({**winner, "config_path": "best/best_hyperpara.yaml",
        "checkpoint_path": "best/hyper_best_checkpoint.pt", "training_selection_path": "best/training_selection.json",
        "role": "user-designated best and maximum across this curated collection"}))
    put("README.md", readme().encode("utf-8"))
    put(".gitignore", b"*.pt\n*.pth\n*.npz\n*.npy\n*.partial\n*.lock\n__pycache__/\nreplay_outputs/\n")
    atomic(staging / "artifact_manifest.json", encoded({"schema_version": 1, "collection_id": COLLECTION,
        "files": artifacts, "checkpoint_payloads": 44, "unique_training_checkpoints": 43}))
    verify(staging, policy, check_reports=False)
    report(staging, policy)
    os.rename(staging, archive)
    print("BUILD_COMPLETED", archive, flush=True)


def verify(archive, policy, check_reports=True):
    evidence = read(archive / "artifact_manifest.json")
    metadata_count, checkpoint_count, absent = 0, 0, []
    for relative, item in evidence["files"].items():
        path = safe(archive, relative)
        if item["kind"] == "checkpoint":
            if policy == "none":
                continue
            if not path.is_file():
                absent.append(relative)
                require(policy != "all", "Missing checkpoint: " + relative)
                continue
            checkpoint_count += 1
        else:
            metadata_count += 1
        require(path.is_file() and sha(path) == item["sha256"], "Artifact SHA mismatch: " + relative)
    index = read(archive / "run_index.json")
    require(counts(index["rows"]) == index["counts"], "Index counts mismatch")
    protocol = read(archive / "protocol.json")
    data_contract = read(archive / "data_contract.json")
    for row in index["rows"]:
        path = safe(archive, row["run_path"])
        actual = audit_run(path)
        require(all(row[k] == v for k, v in actual.items()), "Run index mismatch: " + row["run_id"])
        require(sha(safe(archive, row["config_path"])) == row["config_sha256"], "Config alias mismatch")
        require(evidence["files"][row["checkpoint_path"]]["sha256"] == row["checkpoint_sha256"], "Checkpoint map mismatch")
        require(actual["training_sources"] == protocol["shared_training_sources"], "Runtime/source divergence")
        data = read(path / "manifest.json")["data"]
        require({k:v for k,v in data.items() if k != "directory"} == data_contract["data"], "Data contract differs")
    for name, expected in protocol["shared_training_sources"].items():
        require(sha(safe(archive / "runtime", name)) == expected, "Runtime SHA mismatch")
    winner = sorted(index["rows"], key=lambda r: (-r["validation_macro_f1"], r["original_task_key"] or r["original_run_dir"]))[0]
    require(index["best_run_id"] == winner["run_id"], "Wrong collection winner")
    best = read(archive / "best/selection.json")
    require(best["run_fingerprint"] == winner["run_fingerprint"] and best["checkpoint_sha256"] == winner["checkpoint_sha256"], "Best pointer mismatch")
    if check_reports and (archive / "reports/report_manifest.json").exists():
        outputs = read(archive / "reports/report_manifest.json")
        require(outputs["input_index_sha256"] == sha(archive / "run_index.json"), "Report input changed")
        for relative, expected in outputs["outputs"].items():
            require(sha(safe(archive, relative)) == expected, "Report output changed: " + relative)
    checked_unique = sum((archive / r["checkpoint_path"]).is_file() for r in index["rows"]) if policy != "none" else 0
    result = {"status": "passed", "checkpoint_policy": policy, "metadata_artifacts_verified": metadata_count,
              "checkpoint_payloads_verified": checkpoint_count, "unique_training_checkpoints_verified": checked_unique,
              "missing_checkpoint_payloads": absent, "counts": index["counts"], "history_audits_passed": 43,
              "artifact_manifest_sha256": sha(archive / "artifact_manifest.json")}
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def report(archive, policy):
    verification = verify(archive, policy, check_reports=False)
    index = read(archive / "run_index.json")
    rows = sorted(index["rows"], key=lambda r: (-r["validation_macro_f1"], r["original_task_key"] or r["original_run_dir"]))
    fields = ["rank", "run_id", "origin_kind", "seed", "lr", "weight_decay", "dropout", "feedforward", "loss_weights",
              "validation_macro_f1", "best_epoch", "stop_epoch", "stopping_reason", "original_task_key", "original_run_dir",
              "config_path", "checkpoint_path", "checkpoint_sha256", "run_fingerprint"]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    lines = ["# All 43 V2 training results", "", "42 fresh HPO runs + 1 earlier compatible strict-F1 retraining; 37 parameter/weight configurations; 890 epochs.",
        "", "Single-run full-precision fold9 validation Macro-F1 ranking. Seed is a candidate parameter. No test ranking or seed averaging.",
        "", "Best: **run_043 / seed44 / F1 0.4954673944381526 / best11 / stop23**. This is the user-designated earlier retraining; the frozen 42-run HPO winner remains 0.4876561625628975.",
        "", "| Rank | Run / evidence | Origin | Seed | LR | WD | Dropout | FFN | Weights: N/CD/STTC/HYP | Val Macro-F1 | Best / stop |", "|---:|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for rank, row in enumerate(rows, 1):
        flattened = {**row, **row["hyperparameters"], "rank": rank, "loss_weights": json.dumps(row["loss_weights"], separators=(",", ":"))}
        writer.writerow({f: flattened.get(f) for f in fields})
        p = row["hyperparameters"]
        lines.append(f"| {rank} | [{row['run_id']}](../{row['run_path']}/selection.json) | {'prior' if row['origin_kind'] != 'fresh_hpo' else 'HPO'} | {row['seed']} | {p['lr']} | {p['weight_decay']} | {p['dropout']} | {p['feedforward']} | {flattened['loss_weights']} | {row['validation_macro_f1']!r} | {row['best_epoch']} / {row['stop_epoch']} |")
    lines += ["", "All 43 recorded histories pass strict global F1/patience12/max100/earlier-on-tie/restore-best checks, including four finite loss columns each epoch. Hash verification of actual weight bytes is a separate explicit command; see the latest verification log for its policy and count.",
              "", "Original command paths in run evidence are historical. For portable execution, use `reproduce_v2_43.slurm`. See the [archive README](../README.md) for environment/data preparation, resource layout and limits of deterministic GPU replay.", ""]
    atomic(archive / "reports/leaderboard.csv", out.getvalue().encode("utf-8"))
    atomic(archive / "reports/SUMMARY.md", "\n".join(lines).encode("utf-8"))
    outputs = {name: sha(archive / name) for name in ("reports/leaderboard.csv", "reports/SUMMARY.md")}
    atomic(archive / "reports/report_manifest.json", encoded({"status": "completed", "input_index_sha256": sha(archive / "run_index.json"),
        "outputs": outputs, "counts": index["counts"]}))
    print("REPORT_COMPLETED", json.dumps(outputs, sort_keys=True), flush=True)
    return verification


def replay_command(archive, output, row, worker, data):
    work = output / "workers" / str(worker)
    runtime = work / "runtime"
    return ["bash", str(runtime / "model/train.slurm"), "train", "--config", str(safe(archive, row["config_path"])),
            "--seed", str(row["seed"]), "--device", "cuda", "--run-dir", str(work / "runs" / row["run_id"]),
            "--check-output", str(work / "preflight" / row["run_id"]), "--data-dir", str(data)]


def plan(archive, output):
    require(output.is_absolute(), "Output root must be absolute")
    verify(archive, "none")
    for i, row in enumerate(read(archive / "run_index.json")["rows"]):
        worker = i % 6
        runtime = output / "workers" / str(worker) / "runtime"
        command = replay_command(archive, output, row, worker, Path("/ABSOLUTE/DATA_DIR"))
        print(f"# {row['run_id']} worker={worker}; isolated runtime is created by replay-worker")
        print("ECG_PROJECT_ROOT=" + shlex.quote(str(runtime)) + " ECG_PYTHON=/ABSOLUTE/TRAINING_PYTHON " + shlex.join(command))


def replay_worker(archive, output, data, worker, workers):
    require(workers == 6 and 0 <= worker < 6, "Exactly six workers are required")
    require(output.is_absolute() and data.is_absolute(), "Absolute output/data paths required")
    require(os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_PROCID") == str(worker) and os.environ.get("SLURM_CPUS_PER_TASK") == "8", "Refusing replay outside allocated worker")
    require(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES")) == "3" and os.environ.get("SLURM_NTASKS") == "6", "Require three nodes/six tasks")
    nodes = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True, timeout=20).splitlines()
    require(socket.gethostname().split(".")[0] in nodes, "Login/nonallocated host refused")
    require(archive.resolve() not in output.resolve().parents and output.resolve() != archive.resolve(), "Cannot write replay into archive")
    launch = read(output / "replay_launch.json")
    require(launch["job_id"] == os.environ["SLURM_JOB_ID"] and Path(launch["archive"]).resolve() == archive.resolve() and launch["status"] == "reserved", "Invalid replay reservation")
    verify(archive, "none")
    work = output / "workers" / str(worker)
    work.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "started", "started_at_chicago": timestamp(), "worker": worker,
               "job_id": os.environ["SLURM_JOB_ID"], "step_id": os.environ.get("SLURM_STEP_ID"), "runs": []}
    atomic(work / "worker.json", encoded(receipt))
    try:
        contract = read(archive / "data_contract.json")
        for name, expected in contract["required_files"].items():
            require(sha(safe(data, name)) == expected, "Data SHA mismatch: " + name)
        shutil.copytree(archive / "runtime", work / "runtime")
        env = dict(os.environ, ECG_PROJECT_ROOT=str(work / "runtime"), ECG_PYTHON=sys.executable,
                   PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
        rows = read(archive / "run_index.json")["rows"][worker::workers]
        for row in rows:
            run = work / "runs" / row["run_id"]
            require(not run.exists(), "Existing replay run refused")
            command = replay_command(archive, output, row, worker, data)
            entry = {"run_id": row["run_id"], "started_at_chicago": timestamp(), "command": command, "status": "pending"}
            receipt["runs"].append(entry)
            atomic(work / "worker.json", encoded(receipt))
            print("REPLAY", json.dumps(entry), flush=True)
            with (work / (row["run_id"] + ".log")).open("xb") as log:
                process = subprocess.Popen(command, env=env, cwd=work / "runtime", stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    returncode = process.wait(timeout=43200)
                except BaseException as exc:
                    # Terminate only this worker's own training process group, including
                    # the Python child of the frozen Bash wrapper. Preserve its evidence.
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=20)
                    entry.update(status="failed", error=repr(exc), ended_at_chicago=timestamp(), exit_code=process.returncode)
                    atomic(work / "worker.json", encoded(receipt))
                    raise
            entry.update(exit_code=returncode, ended_at_chicago=timestamp(), status="completed" if returncode == 0 else "failed")
            atomic(work / "worker.json", encoded(receipt))
            require(returncode == 0, "Replay training failed; preserved logs, no automatic retry")
            audit_run(run)
        receipt.update(status="completed", exit_code=0, ended_at_chicago=timestamp())
    except BaseException as exc:
        receipt.update(status="failed", error=repr(exc), ended_at_chicago=timestamp())
        atomic(work / "worker.json", encoded(receipt))
        raise
    atomic(work / "worker.json", encoded(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--archive", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("build", "verify", "report"):
        p = sub.add_parser(mode)
        p.add_argument("--checkpoints", choices=("all", "available", "none"), default="none" if mode == "report" else "all")
    p = sub.add_parser("plan")
    p.add_argument("--output-root", type=Path, required=True)
    p = sub.add_parser("replay-worker")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--worker-index", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    project = args.project_dir.resolve()
    archive = (args.archive or project / "hypersearch_bench/campaigns" / COLLECTION).resolve()
    print("ARCHIVE_OPERATION", json.dumps({"mode": args.mode, "started_at_chicago": timestamp(),
        "argv": sys.argv, "program_sha256": sha(__file__), "python": sys.version, "archive": str(archive)}), flush=True)
    if args.mode == "build":
        build(project, archive, args.checkpoints)
    elif args.mode == "verify":
        verify(archive, args.checkpoints)
    elif args.mode == "report":
        report(archive, args.checkpoints)
    elif args.mode == "plan":
        plan(archive, args.output_root)
    else:
        replay_worker(archive, args.output_root, args.data_dir, args.worker_index, args.workers)
    print("END_CHICAGO=" + timestamp() + " EXIT_STATUS=0", flush=True)


if __name__ == "__main__":
    main()
