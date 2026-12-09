#!/usr/bin/env python3
"""Import frozen ECG histories without rewriting or deleting original artifacts.

Standard library only. Hardlinks preserve one physical copy on this filesystem;
hash checks reject changed existing destinations. No training or network access.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/work/11260/jiafeng24/ML.course/transformer.EEG"
SCHEMA = "ecg.historical-run.v1"
ROWS = []
ARTIFACTS = []
RECOVERY = ROOT / "tmp/benchmark_remote_recovery"


def rel(path):
    return str(Path(path).relative_to(ROOT))


def original_rel(path):
    path = Path(path)
    try:
        return str(path.relative_to(RECOVERY))
    except ValueError:
        return rel(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def preserve(source, target, run_id="", kind="artifact", copy=False):
    source, target = Path(source), Path(target)
    sha = digest(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and digest(target) != sha and kind in {
            "historical_log", "recovered_execution_log", "source_or_historical_document", "recovered_source_or_document"}:
        target = target.parent / "versions" / sha / target.name
        target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target) != sha:
            raise RuntimeError(f"Refusing to overwrite differing artifact: {target}")
        method = "existing_verified"
    elif copy:
        shutil.copy2(source, target)
        method = "copy"
    else:
        try:
            os.link(source, target)
            method = "hardlink"
        except OSError:
            shutil.copy2(source, target)
            method = "copy_cross_filesystem"
    if digest(target) != sha:
        raise RuntimeError(f"Verification failed: {target}")
    ROWS.append(dict(original_path=original_rel(source), canonical_path=rel(target),
                     sha256=sha, bytes=source.stat().st_size, run_id=run_id,
                     kind=kind, preservation_method=method))
    ARTIFACTS.append(dict(path=rel(target), original_path=original_rel(source), sha256=sha,
                          bytes=source.stat().st_size, run_id=run_id, kind=kind,
                          availability="local_verified", remote_candidate=REMOTE_ROOT + "/" + original_rel(source)))


def tree(source, target, run_id="", kind="artifact", copy=False):
    for file in sorted(Path(source).rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts and file.name != ".DS_Store":
            preserve(file, Path(target) / file.relative_to(source), run_id, kind, copy)


def alias(source, target):
    """A relative alias within one canonical run; does not duplicate storage."""
    if not Path(source).exists():
        return
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = os.path.relpath(source, target.parent)
    if target.is_symlink():
        if os.readlink(target) != wanted:
            raise RuntimeError(f"Conflicting alias: {target}")
    elif target.exists():
        raise RuntimeError(f"Refusing to replace file with alias: {target}")
    else:
        target.symlink_to(wanted)


def import_run(source, model_id, run_id, shared_source=None, evaluation_only=False):
    original_source = str(source)
    local_source = ROOT / source
    recovered_source = RECOVERY / source
    source = local_source if (local_source / "config.json").exists() else recovered_source
    dest = ROOT / "model/runs" / model_id / run_id
    if local_source.exists():
        tree(local_source, dest / "legacy", run_id)
    if recovered_source.exists():
        tree(recovered_source, dest / "legacy", run_id)
    conf = read(source / "config.json", {})
    selection = read(source / "selection.json", {})
    identity = conf.get("identity", conf)
    training = identity.get("training", conf.get("training", conf.get("optimization", {})))
    seed = identity.get("seed", training.get("seed", conf.get("seed", 42)))
    expected_sha = selection.get("best_checkpoint_sha256", selection.get("checkpoint_sha256"))
    checkpoint = dest / "legacy/best.pt"
    if checkpoint.exists() and expected_sha and digest(checkpoint) != expected_sha:
        raise RuntimeError(f"Checkpoint does not match frozen selection: {source}")
    for name in ("history.csv", "selection.json", "initialization.json"):
        alias(dest / "legacy" / name, dest / name)
    for name in ("best.pt", "last.pt"):
        alias(dest / "legacy" / name, dest / "checkpoints" / name)
    if shared_source and (ROOT / shared_source / "source_snapshot").is_dir():
        snapshot = ROOT / "provenance/legacy_experiments" / Path(shared_source).name / "source_snapshot"
        tree(ROOT / shared_source / "source_snapshot", snapshot, kind="source_snapshot", copy=True)
        alias(snapshot, dest / "source_snapshot")
    elif (source / "source_snapshot.py").exists():
        alias(dest / "legacy/source_snapshot.py", dest / "source_snapshot/source_snapshot.py")
    elif (source / "source_snapshot").exists():
        alias(dest / "legacy/source_snapshot", dest / "source_snapshot")
    config_resolved = {
        "schema": SCHEMA, "record_type": "historical_config_projection",
        "model_id": model_id, "run_id": run_id, "seed": seed,
        "original_config": "legacy/config.json", "original_config_sha256": digest(source / "config.json"),
        "training": training, "architecture": identity.get("architecture", conf.get("architecture")),
        "data": identity.get("data", conf.get("data")),
        "note": "Projected for inspection; unchanged original config remains authoritative. Not a new train.py input.",
    }
    write(dest / "config.resolved.yaml", config_resolved)
    write(dest / "environment.json", conf.get("environment", {}))
    # This is an audit record, not silently rewritten into a portable replay command.
    command = conf.get("command")
    (dest / "command.original.txt").write_text((command if isinstance(command, str) else json.dumps(command)) + "\n")
    evaluation_refs = []
    for name in ("test_predictions.npz", "chapman_shaoxing_predictions.npz", "georgia_predictions.npz"):
        if (dest / "legacy" / name).exists():
            evaluation_refs.append(rel(dest / "legacy" / name))
    if (source / "evaluations").is_dir():
        evaluation_refs += [rel(dest / "legacy" / p.relative_to(source)) for p in sorted((source / "evaluations").rglob("*_predictions.npz"))]
    if (dest / "legacy/external_evaluation").is_dir():
        evaluation_refs += [rel(p) for p in sorted((dest / "legacy/external_evaluation").glob("*_predictions.npz"))]
    if (dest / "legacy/heldout_evaluation.npz").exists():
        evaluation_refs.append(rel(dest / "legacy/heldout_evaluation.npz"))
    if run_id.startswith("weights_5a508720514921fd_seed"):
        evaluation_source = ROOT / f"models/results/patch25_v10_w2_selected_test/seed{seed}"
        eval_dest = dest / "evaluations/selected_test/legacy"
        tree(evaluation_source, eval_dest, run_id, kind="evaluation")
        evaluation_refs += [rel(p) for p in sorted(eval_dest.glob("*_predictions.npz"))]
        write(dest / "evaluations/selected_test/manifest.json", {
            "evaluation_id": "selected_test", "run_id": run_id,
            "checkpoint_sha256": expected_sha, "legacy_directory": rel(eval_dest),
            "original_directory": rel(evaluation_source),
            "shared_provenance": "model/reports/selected_test/",
        })
    env = conf.get("environment", {})
    resources = env.get("resources", {})
    log_refs = []
    if (source / "execution.log").exists():
        log_refs.append({"path": rel(dest / "legacy/execution.log"), "scope": "run", "sha256": digest(source / "execution.log")})
    if "/trials/" in str(source):
        log_refs.append({"index": "hypersearch_bench/campaigns/log_index.json", "lookup_run_id": run_id,
                         "scope": "shared_search_log_with_line_ranges"})
    elif shared_source and (ROOT / shared_source / "logs").is_dir():
        log_dest = ROOT / "provenance/legacy_experiments" / Path(shared_source).name / "logs"
        tree(ROOT / shared_source / "logs", log_dest, kind="shared_execution_log")
        for file in sorted(log_dest.rglob("*.log")):
            lines = file.read_text(errors="replace").splitlines()
            matches = [i + 1 for i, line in enumerate(lines) if source.name in line or str(seed) in line and run_id in line]
            log_refs.append({"path": rel(file), "sha256": digest(file), "scope": "shared_experiment",
                             "run_mention_lines": matches,
                             "line_range_status": "mentions_only_not_exact_training_boundaries"})
    if not log_refs and RECOVERY.exists():
        job = resources.get("SLURM_JOB_ID", resources.get("SLURM_JOBID"))
        for log_folder in ("models/logs", "3_benchmarking/logs"):
            for log_file in sorted((RECOVERY / log_folder).glob("*.log")):
                lines = log_file.read_text(errors="replace").splitlines()
                mentions = [i + 1 for i, line in enumerate(lines) if original_source in line or run_id in line]
                if mentions or (job and str(job) in log_file.name):
                    log_refs.append({"path": "provenance/legacy_logs/recovered/" + log_folder + "/" + log_file.name,
                                     "sha256": digest(log_file), "scope": "original_execution_or_audit_log",
                                     "run_mention_lines": mentions, "job_id": job,
                                     "line_range_status": "mentions_or_job_match_not_exact_training_boundaries"})
    write(dest / "logs/legacy_log_refs.json", log_refs)
    missing = []
    if not checkpoint.exists():
        missing.append("best_checkpoint_not_local")
        ARTIFACTS.append({"path": rel(dest / "checkpoints/best.pt"), "run_id": run_id, "kind": "checkpoint",
                          "availability": "missing_local_remote_recorded_not_reverified", "sha256": expected_sha,
                          "remote_candidate": conf.get("source_checkpoint_path", REMOTE_ROOT + "/" + original_source + "/best.pt")})
    if not (dest / "legacy/history.csv").exists() and not evaluation_only:
        missing.append("training_history_not_local")
    if not log_refs:
        missing.append("execution_log_not_local")
    if not (dest / "source_snapshot").exists():
        missing.append("per_run_source_snapshot_not_local_see_legacy_sources_and_recorded_hashes")
    if checkpoint.exists():
        ARTIFACTS.append({"path": rel(dest / "checkpoints/best.pt"), "run_id": run_id, "kind": "checkpoint",
                          "availability": "local_verified", "sha256": digest(checkpoint), "bytes": checkpoint.stat().st_size,
                          "original_path": original_source + "/best.pt", "remote_candidate": REMOTE_ROOT + "/" + original_source + "/best.pt"})
    manifest = {
        "schema": SCHEMA, "record_type": "historical_evaluation_reference" if evaluation_only else "historical_training_run",
        "model_id": model_id, "run_id": run_id, "seed": seed,
        "original_directory": original_source, "legacy_directory": rel(dest / "legacy"),
        "run_fingerprint": conf.get("run_fingerprint", selection.get("run_fingerprint", conf.get("config_fingerprint"))),
        "config_sha256": digest(source / "config.json"), "selection_sha256": digest(source / "selection.json") if (source / "selection.json").exists() else None,
        "status": "historical_selected_checkpoint_recorded", "status_basis": "frozen selection.json; local availability recorded separately",
        "job_id": resources.get("SLURM_JOB_ID"), "step_id": resources.get("SLURM_STEP_ID"),
        "started_at": conf.get("started_at_utc", conf.get("started_at")),
        "ended_at": selection.get("completed_at_utc", selection.get("frozen_at")),
        "exit_code": None, "exit_code_note": "Consult linked execution logs; unknown is not silently converted to zero.",
        "checkpoint_sha256": expected_sha, "checkpoint_local": checkpoint.exists(),
        "checkpoint": rel(dest / "checkpoints/best.pt") if checkpoint.exists() else None,
        "best_epoch": selection.get("best_epoch"), "best_validation_macro_f1": selection.get("best_validation_macro_f1"),
        "epochs_completed": selection.get("epochs_completed", selection.get("completed_epochs")),
        "evaluation_predictions": evaluation_refs, "missing_local": missing,
        "log_refs": rel(dest / "logs/legacy_log_refs.json"),
        "preservation": "Original artifact bytes unchanged. Canonical legacy files are hardlinks when supported; do not modify frozen files in either location.",
    }
    write(dest / "manifest.json", manifest)
    print(f"IMPORTED {model_id}/{run_id} checkpoint_local={checkpoint.exists()} predictions={len(evaluation_refs)}")
    return dict(run_id=run_id, model_id=model_id, seed=seed, run_directory=rel(dest),
                legacy_directory=rel(dest / "legacy"), original_directory=original_source,
                manifest=rel(dest / "manifest.json"), checkpoint_local=checkpoint.exists(),
                evaluation_cache_count=len(evaluation_refs), record_type=manifest["record_type"])


def export_registry(runs):
    main_config = read(ROOT / "model/configs/main_d256_w2.yaml")
    if not main_config:
        raise RuntimeError("Main portable config must exist before generating alternative configs")
    models = [
        ("d256_w2", "Current selected D256/W2 single-scale CNN Transformer", "patch25_transformer_v10", "build_model", {"window": 2}),
        ("v0_reference_pe", "V0 D160 overlapped-patch CNN Transformer with PE", "reference_transformer", "build_model", {"input_shape": [12, 2500], "num_classes": 4}),
        ("v0_nope", "V0 without explicit positional encoding", "cnn_transformer_nope", "build_model", {"input_shape": [12, 2500], "num_classes": 4}),
        ("v1_cls_mean", "V1 D128 non-overlapping 25-sample patches; CLS+mean", "patch25_transformer", "build_model", {}),
        ("v2_cls_attention", "V2 internal CLS attention weighted patch pooling", "patch25_transformer_v2", "build_model", {}),
        ("v3_nope", "V3 V1 without explicit positional encoding", "patch25_transformer_v3", "build_model", {}),
        ("v4_d160", "V4 V2 widened to D160", "patch25_transformer_v4", "build_model", {}),
        ("v5_four_layers", "V5 V2 with four encoder layers", "patch25_transformer_v5", "build_model", {}),
        ("v6_patch_fusion", "V6 V1 second convolution kernel7", "patch25_transformer_v6", "build_model", {}),
        ("v7_cls_max", "V7 overlapped CNN, D128, global attention, CLS+max", "patch25_transformer_v7", "build_model", {}),
        ("v7_gaussian", "V7 training-only IID Gaussian noise std0.05", "patch25_transformer_v7", "build_model", {}),
        ("v8_p15", "V8 15-sample stride, D128, four encoder layers", "patch_transformer_v8", "build_model", {"patch_points": 15}),
        ("v8_p20", "V8 20-sample stride, D128, four encoder layers", "patch_transformer_v8", "build_model", {"patch_points": 20}),
        ("v9_p30", "V9 30-sample stride, D128, four encoder layers", "patch_transformer_v9", "build_model", {"patch_points": 30}),
        ("v9_p40", "V9 40-sample stride, D128, four encoder layers", "patch_transformer_v9", "build_model", {"patch_points": 40}),
        ("v9_p50", "V9 50-sample stride, D128, four encoder layers", "patch_transformer_v9", "build_model", {"patch_points": 50}),
        ("d256_w1", "V10 D256 single-scale W1, unweighted CE", "patch25_transformer_v10", "build_model", {"window": 1}),
        ("d256_w5", "V10 D256 single-scale W5, unweighted CE", "patch25_transformer_v10", "build_model", {"window": 5}),
        ("d256_w10", "V10 D256 single-scale W10, unweighted CE", "patch25_transformer_v10", "build_model", {"window": 10}),
        ("d256_global", "V10 D256 global patch attention, one-way CLS", "patch25_transformer_v10", "build_model", {"window": "global"}),
        ("d128_w2_cap5", "V11 D128/W2, class weights capped at5", "patch25_transformer_v11", "build_model", {"window": 2}),
        ("multiscale_d128_mean", "500-token D128 parallel5/10/20 branches; mean readout", "token_scale_transformer", "TokenScaleTransformer", {"readout": "mean"}),
        ("multiscale_d128_cls", "500-token D128 parallel5/10/20 branches; CLS attention readout", "token_scale_transformer", "TokenScaleTransformer", {"readout": "cls"}),
        ("bilstm", "Original BiLSTM architecture; new matched-main protocol", "baselines", "build_model", {"name": "bilstm"}),
        ("resnet", "Original ResNet1dWang architecture; new matched-main protocol", "baselines", "build_model", {"name": "resnet"}),
    ]
    entries = []
    inventory = []
    for model_id, description, module, factory, kwargs in models:
        model_runs = [r for r in runs if r["model_id"] == model_id]
        architecture = dict(module="model.architectures." + module, factory=factory, kwargs=kwargs)
        config_paths = []
        if model_id == "d256_w2":
            config_paths.append("model/configs/main_d256_w2.yaml")
            selected_runs = [r for r in model_runs if r["run_id"].startswith("v10_")]
        elif model_id in {"bilstm", "resnet"}:
            config_paths.append(f"model/configs/baselines/{model_id}.yaml")
            selected_runs = []
        else:
            selected_runs = model_runs[:1]
        for run in selected_runs:
            config = read(ROOT / run["legacy_directory"] / "config.json")
            old_training = config.get("training", config.get("optimization", {}))
            training = dict(main_config["training"])
            training.update({key: value for key, value in old_training.items() if key not in {"bootstrap", "class_weights"}})
            training["loss_weights"] = old_training.get("loss_weights", old_training.get("class_weights"))
            if training["loss_weights"] == "none":
                training["loss_weights"] = None
            training["training_loss"] = "unweighted cross entropy" if training["loss_weights"] is None else "weighted CE mean: sum(w[y]*NLL)/sum(w[y])"
            training["initialization"] = "from scratch; no warm start"
            training["augmentation"] = config.get("augmentation")
            if model_id.startswith("multiscale_"):
                details = config["training_details"]
                training.update(precision="fp32", grad_clip=details["gradient_clip_norm"], betas=details["betas"], eps=details["eps"])
            if model_id == "v7_gaussian":
                training["augmentation"] = {"type": "gaussian", "std": 0.05, "seed_offset": 1000000,
                                             "implementation": "dedicated CPU torch.Generator; per-record draw; clean validation/test"}
            cfg_path = "model/configs/alternatives/" + (run["run_id"].replace("_seed42", "") if model_id == "d256_w2" else model_id) + ".yaml"
            write(ROOT / cfg_path, {
                "schema_version": 1, "model_id": model_id, "architecture": architecture,
                "protocol_id": "historical_design_" + model_id, "training": training,
                "data": main_config["data"], "source_run_id": run["run_id"],
                "source_config": run["legacy_directory"] + "/config.json",
                "source_config_sha256": digest(ROOT / run["legacy_directory"] / "config.json"),
                "migration_note": "New training with this config is a new run. Historic scores remain bound to unchanged source/config/checkpoint; identical bits are not promised.",
                "execution_requirements": ["Architecture module present", "Trainer supports this declared precision/augmentation; unsupported settings must fail, never silently change"],
            })
            config_paths.append(cfg_path)
        source_path = ROOT / "model/architectures" / (module + ".py")
        local_checkpoints = sum(bool(read(ROOT / r["manifest"], {}).get("checkpoint_local")) for r in model_runs)
        entry = dict(model_id=model_id, description=description, architecture=architecture,
                     implementation_status="local" if source_path.exists() else "awaiting_architecture_migration",
                     source_path=rel(source_path), source_sha256=digest(source_path) if source_path.exists() else None,
                     configs=config_paths, historical_run_ids=[r["run_id"] for r in model_runs],
                     local_checkpoint_count=local_checkpoints,
                     historical_result_status="metadata_and_available_predictions_imported",
                     historical_comparison_scope="exploratory; historic protocols differ; not a controlled new ablation",
                     training_authorization="six matched baseline runs approved; no other retraining implied")
        entries.append(entry)
        inventory.append(dict(model_id=model_id, description=description, implementation=entry["implementation_status"],
                              historical_records=len(model_runs), local_checkpoints=local_checkpoints,
                              configs=";".join(config_paths), run_ids=";".join(entry["historical_run_ids"])))
    entries.append(dict(model_id="planned_d256_multiscale", description="Future parallel multi-scale D256 design",
                        implementation_status="not_implemented", configs=[], historical_run_ids=[],
                        training_authorization="not authorized by this migration; no fabricated model or scores"))
    write(ROOT / "model/registry.yaml", {"schema_version": 1, "current_main_model_id": "d256_w2",
        "selected_config_id": "weights_5a508720514921fd", "class_names": ["Normal", "CD", "STTC", "HYP"], "models": entries})
    with (ROOT / "model/reports/model_inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0])); writer.writeheader(); writer.writerows(inventory)


def main():
    print(f"START_UTC {dt.datetime.now(dt.timezone.utc).isoformat()}")
    print(f"COMMAND {' '.join(sys.argv)}")
    print(f"PYTHON {platform.python_version()} PLATFORM {platform.platform()} SOURCE_SHA256 {digest(__file__)}")
    print("JOB_ID none (local metadata import; no model training/inference)")
    runs = []
    for campaign in ("patch25_v10_w2_weighted_search", "patch25_v10_w2_loss_weight_search"):
        for trial in sorted((ROOT / "models/results" / campaign / "trials").iterdir()):
            if (trial / "config.json").exists():
                runs.append(import_run(rel(trial), "d256_w2", trial.name, f"models/results/{campaign}"))
    for window in ("w1", "w2", "w5", "w10", "global"):
        runs.append(import_run(f"models/results/patch25_v10_seed42/{window}_seed42", f"d256_{window}", f"v10_unweighted_{window}_seed42", "models/results/patch25_v10_seed42"))
    runs.append(import_run("models/results/patch25_v10_w2_weighted_seed42/w2_seed42", "d256_w2", "v10_frequency_weighted_w2_seed42", "models/results/patch25_v10_w2_weighted_seed42"))
    runs.append(import_run("models/results/patch25_v11_w2_cap5_seed42/w2_seed42", "d128_w2_cap5", "v11_w2_cap5_seed42", "models/results/patch25_v11_w2_cap5_seed42"))
    runs.append(import_run("models/results/patch25_v7_seed42", "v7_cls_max", "patch25_v7_seed42"))
    runs.append(import_run("models/results/cnn_transformer_nope_seed42/pe_control", "v0_reference_pe", "v0_reference_pe_seed42", evaluation_only=True))
    for readout, folder in (("mean", "token_scale_seed42"), ("cls", "token_scale_cls_seed42")):
        runs.append(import_run(f"2_transformer_implementation/results/{folder}", f"multiscale_d128_{readout}", folder))
    recovered_models = [
        ("cnn_transformer_nope_seed42", "v0_nope"),
        ("patch25_seed42", "v1_cls_mean"),
        ("patch25_v2_seed42", "v2_cls_attention"),
        ("patch25_v3_seed42", "v3_nope"),
        ("patch25_v4_seed42", "v4_d160"),
        ("patch25_v5_seed42", "v5_four_layers"),
        ("patch25_v6_seed42", "v6_patch_fusion"),
        ("patch25_v7_gaussian_seed42", "v7_gaussian"),
        ("patch15_v8_seed42", "v8_p15"),
        ("patch20_v8_seed42", "v8_p20"),
        ("patch30_v9_seed42", "v9_p30"),
        ("patch40_v9_seed42", "v9_p40"),
        ("patch50_v9_seed42", "v9_p50"),
    ]
    for folder, model_id in recovered_models:
        if (RECOVERY / "models/results" / folder / "config.json").exists():
            runs.append(import_run(f"models/results/{folder}", model_id, folder))
    for folder, model_id in (("bistm", "bilstm"), ("resnet", "resnet")):
        source = f"3_benchmarking/{folder}/results/seed42"
        if (RECOVERY / source / "config.json").exists():
            runs.append(import_run(source, model_id, f"historical_{model_id}_seed42"))
    # Preserve shared evaluation provenance and reports without duplicating the seed caches.
    selected = ROOT / "models/results/patch25_v10_w2_selected_test"
    for file in sorted(selected.rglob("*")):
        if file.is_file() and file.relative_to(selected).parts[0] not in {"seed42", "seed43", "seed44"}:
            preserve(file, ROOT / "model/reports/selected_test" / file.relative_to(selected), kind="shared_evaluation_provenance", copy=file.suffix in {".py", ".slurm"})
    for folder in ("models", "2_transformer_implementation", "3_benchmarking", "transformer_eeg_normalization"):
        for file in sorted((ROOT / folder).iterdir()):
            if file.is_file() and file.suffix in {".py", ".slurm", ".sh", ".md"}:
                preserve(file, ROOT / "provenance/legacy_sources" / folder / file.name, kind="source_or_historical_document", copy=True)
    for folder in ("models", "3_benchmarking"):
        if (RECOVERY / folder).exists():
            for file in sorted((RECOVERY / folder).iterdir()):
                if file.is_file() and (file.suffix in {".py", ".slurm", ".sh", ".md", ".txt"} or "LICENSE" in file.name):
                    preserve(file, ROOT / "provenance/legacy_sources/recovered" / folder / file.name, kind="recovered_source_or_document", copy=True)
            if (RECOVERY / folder / "logs").exists():
                tree(RECOVERY / folder / "logs", ROOT / "provenance/legacy_logs/recovered" / folder / "logs", kind="recovered_execution_log", copy=True)
    # Keep a source-hashed inventory of original log files; large original logs are not rewritten.
    for folder in ("models/logs", "2_transformer_implementation/logs"):
        for file in sorted((ROOT / folder).rglob("*")):
            if file.is_file() and file.name != ".DS_Store":
                preserve(file, ROOT / "provenance/legacy_logs" / folder / file.relative_to(ROOT / folder), kind="historical_log", copy=True)
    index = ROOT / "model/runs/index.csv"
    if index.exists():
        with index.open(newline="") as handle:
            previous = list(csv.DictReader(handle))
        ids = {r["run_id"] for r in runs}
        runs += [r for r in previous if r["run_id"] not in ids]
    with index.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]))
        writer.writeheader(); writer.writerows(runs)
    export_registry(runs)
    baseline_history = read(ROOT / "baseline_bench/comparisons/historical_reports/manifest.json", {})
    for artifact in baseline_history.get("files", []):
        preserve(ROOT / artifact["source"], ROOT / artifact["destination"], kind="historical_benchmark_report")
    # De-duplicate shared snapshots recorded while importing multiple runs.
    prior_map = ROOT / "provenance/migration_map.csv"
    previous_mappings = list(csv.DictReader(prior_map.open())) if prior_map.exists() else []
    mappings = list({(r["original_path"], r["canonical_path"]): r for r in previous_mappings + ROWS}.values())
    with (ROOT / "provenance/migration_map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mappings[0]))
        writer.writeheader(); writer.writerows(mappings)
    previous_artifacts = read(ROOT / "provenance/artifact_manifest.json", {}).get("artifacts", [])
    artifacts = list({(r["path"], r.get("run_id", "")): r for r in previous_artifacts + ARTIFACTS}.values())
    source_lookup = {}
    for artifact in artifacts:
        if Path(artifact["path"]).suffix in {".py", ".slurm", ".sh"} and artifact.get("sha256"):
            source_lookup.setdefault(artifact["sha256"], []).append(artifact["path"])
    def recorded_hashes(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from recorded_hashes(v, key + "." + k)
        elif isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            yield key.lstrip("."), value
    for run in runs:
        config_path = ROOT / run["legacy_directory"] / "config.json"
        if not config_path.exists():
            continue
        manifest = read(ROOT / run["manifest"])
        manifest["verified_source_hash_matches"] = [
            {"original_config_field": key, "sha256": sha, "preserved_sources": sorted(set(source_lookup[sha]))}
            for key, sha in recorded_hashes(read(config_path)) if sha in source_lookup]
        write(ROOT / run["manifest"], manifest)
    write(ROOT / "provenance/artifact_manifest.json", {
        "schema": "ecg.artifact-manifest.v1", "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "remote_access": "Original project owner/TACC access required. Remote candidates are recorded provenance, not verified public download URLs.",
        "integrity_policy": "Verify SHA256 after retrieval. Never overwrite a differing existing artifact. Null SHA means not verified/recovered.",
        "artifacts": artifacts,
    })
    summary = {"imported_records": len(runs), "training_records": sum(r["record_type"] == "historical_training_run" for r in runs),
               "evaluation_reference_records": sum(r["record_type"] == "historical_evaluation_reference" for r in runs),
               "search_runs": sum(r["run_id"].startswith(("cfg_", "weights_")) for r in runs),
               "local_verified_mappings": len(mappings), "all_mapped_file_hashes_verified": True,
               "originals_deleted": False, "training_or_inference_executed": False}
    write(ROOT / "model/reports/migration_validation.json", summary)
    print(json.dumps(summary)); print(f"END_UTC {dt.datetime.now(dt.timezone.utc).isoformat()} EXIT_CODE 0")


if __name__ == "__main__":
    main()
