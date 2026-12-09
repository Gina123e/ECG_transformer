#!/usr/bin/env python3
"""V7-derived D256 attention-window experiment: train, freeze, test, report.

Each attention window is a separate model, never a parallel multi-scale branch.
All requested candidates complete fold-9 selection before any new test inference.
The V7 helper's optimizer, minibatches, BF16 epochs and recovery rules are reused.
Existing V7 checkpoints/predictions are read-only; no baseline inference occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import logging
import os
from pathlib import Path
import shlex
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader
import patch25_transformer_v10 as model_definition

CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
COHORT_NAMES = {"test": "PTB-XL fold 10", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
STATS_SHA = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
V7_CHECKPOINT_SHA = "b33f84d5820a9fe962def73d6057491bc3270a5201b6e32370aa7aaf817376a9"
V7_FINGERPRINT = "dafd8886cafeaeff998da2d7957259a878b5054b2d3f4d66a34e0ed8805ae4d8"
LOG = logging.getLogger("patch25_v10")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    """Hash provenance and model artifacts, never full ECG waveform files."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path, name, expected=None):
    require(expected is None or sha256(path) == expected, "Frozen dependency changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot import " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(value):
    return hashlib.sha256(helpers.canonical(value).encode()).hexdigest()


def window_name(window):
    return "global" if window == "global" else "w" + str(window)


def run_directory(args, window):
    return args.output_dir / (window_name(window) + "_seed" + str(args.seed))


def original_reference(args):
    root = args.source_results
    config, selection, metrics = (helpers.read_json(root / name) for name in
                                   ("config.json", "selection.json", "metrics.json"))
    require(config["model"] == metrics["model"] == "patch25_v7" and metrics.get("complete") is True,
            "The read-only reference must be the completed original V7")
    require(config.get("augmentation") is None and tuple(metrics["class_names"]) == CLASSES,
            "Expected V7 without augmentation and unchanged four-class ordering")
    require(config["run_fingerprint"] == selection["run_fingerprint"] == metrics["run_fingerprint"] == V7_FINGERPRINT,
            "Original V7 run identity changed")
    require(selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] ==
            sha256(root / "best.pt") == V7_CHECKPOINT_SHA, "Original V7 selected checkpoint changed")
    require(selection["best_epoch"] == metrics["best_epoch"] == 11 and
            abs(selection["best_validation_macro_f1"] - .4637998293149541) < 1e-12,
            "Original V7 validation selection changed")
    require(all((root / (cohort + "_predictions.npz")).is_file() for cohort in COHORTS),
            "All original V7 prediction caches are required; they will not be regenerated")
    reference = {"directory": str(root), "read_only": True, "run_fingerprint": V7_FINGERPRINT,
                 "checkpoint_sha256": V7_CHECKPOINT_SHA,
                 "config_sha256": sha256(root / "config.json"),
                 "selection_sha256": sha256(root / "selection.json"),
                 "prediction_sha256": {cohort: sha256(root / (cohort + "_predictions.npz")) for cohort in COHORTS}}
    return reference, config


def establish_experiment(args, device):
    """Validate metadata only, then commit candidate list and immutable choices."""
    reference, reference_config = original_reference(args)
    metadata, data_info = helpers.inspect_data(args.data_dir)
    require(reference_config["data"]["stats_id"] == data_info["stats_id"] and
            reference_config["data"]["split_hashes"] == data_info["split_hashes"],
            "Use exactly the original V7 normalization and official PTB-XL split provenance")
    external = helpers.prepare_external(args, data_info["stats_id"])
    training = {key: getattr(args, key) for key in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay",
                "patience", "min_delta", "precision", "workers", "threads", "bootstrap")}
    require(all(reference_config["training"][key] == value for key, value in training.items()),
            "Optimization/evaluation settings must match the completed V7 protocol")
    training.update(selection="highest validation Macro-F1, earlier on ties", shuffle=True, drop_last=False,
                    optimizer="AdamW", betas=[.9, .999], scheduler=None, loss="unweighted cross entropy",
                    early_stopping=True, grad_clip=None)
    wrapper = Path(__file__).with_suffix(".slurm")
    require(wrapper.is_file(), "Reproducible Bash/Slurm launcher must exist")
    sources = {"trainer": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
               "model": {"path": str(Path(model_definition.__file__).resolve()), "sha256": sha256(model_definition.__file__)},
               "launcher": {"path": str(wrapper), "sha256": sha256(wrapper)},
               "helper": {"path": str(Path(helpers.__file__).resolve()), "sha256": HELPER_SHA},
               "helper_model_dependency": {"path": str(Path(__file__).with_name("cnn_transformer_nope.py")), "sha256": HELPER_MODEL_SHA},
               "macro_f1_statistics": {"path": str(args.protocol_dir / "compare_token_scale.py"),
                                       "sha256": sha256(args.protocol_dir / "compare_token_scale.py")},
               "statistics_dependency": {"path": str(args.protocol_dir / "finalize_benchmark.py"), "sha256": STATS_SHA}}
    identity = {"experiment": "patch25_v10_attention_windows", "windows": args.windows, "sources": sources,
                "architectures": {window_name(w): model_definition.architecture(w) for w in args.windows},
                "data": data_info, "training": training, "reference_v7": reference,
                "external": {name: {"metadata": item["metadata"], "csv_sha256": item["csv_sha256"], "audit": item["audit"]}
                             for name, item in external.items()},
                "georgia_patient_map_sha256": sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
                "task": "four-class single-label; existing normalized 12 x 2500 samples, 500 Hz",
                "augmentation": None, "normalization_reapplied": False,
                "test_policy": "freeze every requested candidate on fold 9 before any new test waveform inference",
                "comparison_scope": "D256 windows versus D256 global isolate attention masks. Original D128 V7 comparison also changes width and CLS connectivity; it is not a pure width ablation.",
                "attention_policy": "independent fixed-window models, two serial encoders; CLS queries globally, patch queries cannot attend CLS; no shifted windows",
                "initialization": "from scratch; reset seed before each candidate; shared D256 architecture receives identical initial parameters",
                "interpretation": "exploratory single-seed benchmark; fixed-model, unadjusted bootstrap intervals; prior test results already viewed"}
    run_id = fingerprint(identity)
    root_config = args.output_dir / "config.json"
    if root_config.exists():
        require(args.resume, "Existing experiment requires --resume")
        existing = helpers.read_json(root_config)
        require(existing["run_fingerprint"] == run_id and all(existing.get(k) == v for k, v in identity.items()),
                "Frozen experiment configuration changed")
    else:
        require(args.stage in ("all", "train"), "No frozen experiment exists; run training first")
        require(not args.resume, "Cannot resume an experiment without config.json")
        # A prior --check-only may have left its check artifact and execution logs.
        allowed = {"logs", "check.json"}
        require(all(p.name in allowed for p in args.output_dir.iterdir()), "New output contains unrelated artifacts")
        helpers.write_json(root_config, {**identity, "run_fingerprint": run_id,
                           "started_at_utc": helpers.utcnow(), "command": shlex.join(sys.argv),
                           "environment": helpers.environment(device)})
    snapshot = args.output_dir / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for source in sources.values():
        path = Path(source["path"])
        target = snapshot / path.name
        if target.exists():
            require(sha256(target) == source["sha256"], "Frozen source snapshot changed: " + str(target))
        else:
            helpers.atomic_write(target, lambda stream, path=path: stream.write(path.read_bytes()))
            require(sha256(target) == source["sha256"], "Source changed while snapshotting")
    for window in args.windows:
        output = run_directory(args, window)
        output.mkdir(exist_ok=True)
        run_identity = {"experiment_fingerprint": run_id, "model": "patch25_v10_" + window_name(window),
                        "window": window, "architecture": model_definition.architecture(window),
                        "class_names": list(CLASSES), "training": training, "data": data_info,
                        "model_code_sha256": sources["model"]["sha256"], "code_sha256": sources["trainer"]["sha256"]}
        run_fingerprint = fingerprint(run_identity)
        if (output / "config.json").exists():
            existing = helpers.read_json(output / "config.json")
            require(existing["run_fingerprint"] == run_fingerprint and
                    all(existing.get(k) == v for k, v in run_identity.items()),
                    "Candidate configuration changed: " + str(window))
        else:
            require(not any(output.iterdir()), "Uncommitted candidate output is not empty")
            helpers.write_json(output / "config.json", {**run_identity, "run_fingerprint": run_fingerprint,
                               "environment": helpers.environment(device), "started_at_utc": helpers.utcnow(),
                               "command": shlex.join(sys.argv)})
    LOG.info("EXPERIMENT fingerprint=%s windows=%s configuration=%s", run_id, args.windows, helpers.canonical(identity))
    return {"metadata": metadata, "data": data_info, "external": external, "identity": identity, "fingerprint": run_id}


def train_candidate(args, window, context, device):
    output = run_directory(args, window)
    config = helpers.read_json(output / "config.json")
    run_id = config["run_fingerprint"]
    if (output / "selection.json").exists():
        selection = helpers.read_json(output / "selection.json")
        require(selection["run_fingerprint"] == run_id and
                sha256(output / "best.pt") == selection["best_checkpoint_sha256"], "Frozen candidate selection changed")
        LOG.info("TRAINING_REUSED window=%s best_epoch=%d no training waveform reads", window, selection["best_epoch"])
        return selection
    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "patience_reference": -1.0,
             "bad_epochs": 0, "training_finished": False}
    saved = None
    if (output / "last.pt").exists():
        require(args.resume, "Checkpoint recovery requires --resume")
        saved = helpers.load_checkpoint(output / "last.pt", "cpu")
        require(saved["run_fingerprint"] == run_id, "Candidate checkpoint identity changed")
        state = saved["training_state"]
        helpers.rebuild_history(output, state["history"])
        LOG.info("RESUME window=%s committed_epoch=%d finished=%s", window, state["epoch"], state["training_finished"])
    elif args.resume:
        helpers.rebuild_history(output, [])
    helpers.seed_all(args.seed)
    if not state["training_finished"]:
        model = model_definition.build_model(window).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        generator = torch.Generator().manual_seed(args.seed)
        if saved is not None:
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            helpers.restore_rng(saved["rng"], generator)
            if saved.get("best_model") is not None:
                helpers.save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
        datasets = {split: helpers.load_split(args.data_dir, split, context["data"]["split_hashes"][split])
                    for split in ("train", "validation")}
        common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
        train_loader = DataLoader(datasets["train"], shuffle=True, generator=generator, **common)
        val_loader = DataLoader(datasets["validation"], shuffle=False, **common)
        best_model = helpers.load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None
        LOG.info("TRAIN_START window=%s parameter_count=%d", window, sum(p.numel() for p in model.parameters()))
        while state["epoch"] < args.epochs and not state["training_finished"]:
            epoch = state["epoch"] + 1
            tm, _, _ = helpers.run_epoch(model, train_loader, device, args.precision, optimizer)
            vm, _, _ = helpers.run_epoch(model, val_loader, device, args.precision)
            row = {"epoch": epoch, **{"train_" + k: v for k, v in tm.items()},
                   **{"validation_" + k: v for k, v in vm.items()}, "completed_at_utc": helpers.utcnow()}
            state["history"].append(row)
            if vm["macro_f1"] > state["best_f1"]:
                state.update(best_f1=vm["macro_f1"], best_epoch=epoch)
                best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                helpers.save_checkpoint(output / "best.pt", {"model": best_model, "epoch": epoch,
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
            if vm["macro_f1"] > state["patience_reference"] + args.min_delta:
                state.update(patience_reference=vm["macro_f1"], bad_epochs=0)
            else:
                state["bad_epochs"] += 1
            state["epoch"] = epoch
            state["training_finished"] = state["bad_epochs"] >= args.patience or epoch == args.epochs
            helpers.history_append(output, row)
            helpers.save_checkpoint(output / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": helpers.rng_state(generator), "training_state": state, "best_model": best_model, "run_fingerprint": run_id})
            LOG.info("EPOCH window=%s epoch=%d train_loss=%.6f train_f1=%.5f val_loss=%.6f val_f1=%.5f seconds=%.1f best_epoch=%d patience=%d/%d",
                     window, epoch, tm["loss"], tm["macro_f1"], vm["loss"], vm["macro_f1"],
                     tm["seconds"] + vm["seconds"], state["best_epoch"], state["bad_epochs"], args.patience)
        del datasets, train_loader, val_loader, optimizer, model, best_model
        torch.cuda.empty_cache()
    require(state["training_finished"] and state["best_epoch"] > 0, "Candidate training is not complete")
    selection = {"best_epoch": state["best_epoch"], "best_validation_macro_f1": state["best_f1"],
                 "best_checkpoint_sha256": sha256(output / "best.pt"), "run_fingerprint": run_id,
                 "epochs_completed": state["epoch"],
                 "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit"}
    helpers.write_json(output / "selection.json", selection)
    LOG.info("TRAINING_FROZEN window=%s selection=%s", window, helpers.canonical(selection))
    return selection


def freeze_all(args, context):
    selections = {}
    for window in args.windows:
        root = run_directory(args, window)
        require((root / "selection.json").is_file(), "Every requested candidate must finish training before test access")
        selection = helpers.read_json(root / "selection.json")
        require(selection["run_fingerprint"] == helpers.read_json(root / "config.json")["run_fingerprint"] and
                selection["best_checkpoint_sha256"] == sha256(root / "best.pt"), "Frozen checkpoint identity changed")
        selections[window_name(window)] = selection
    chosen = max(args.windows, key=lambda w: selections[window_name(w)]["best_validation_macro_f1"])
    identity = {"experiment_fingerprint": context["fingerprint"], "selections": selections,
                "candidate_order": args.windows, "validation_selected_candidate": window_name(chosen),
                "candidate_selection_rule": "highest fold-9 Macro-F1; supplied candidate order breaks ties",
                "test_results_used_for_selection": False}
    path = args.output_dir / "selection.json"
    if path.exists():
        require(helpers.read_json(path) == identity, "Whole-experiment frozen selection changed")
    else:
        helpers.write_json(path, identity)
    LOG.info("ALL_CANDIDATES_FROZEN validation_selected=%s selections=%s", window_name(chosen), helpers.canonical(selections))
    return identity


def read_cache(root, cohort, selection):
    """Read and verify an already completed prediction cache without rewriting it."""
    path = root / (cohort + "_predictions.npz")
    audit = helpers.read_json(root / "evaluation.json")
    require(cohort in audit and audit[cohort]["checkpoint_sha256"] == selection["best_checkpoint_sha256"],
            "Prediction cache has no matching evaluation attempt")
    with np.load(path, allow_pickle=False) as cache:
        require(str(cache["run_fingerprint"].item()) == selection["run_fingerprint"] and
                str(cache["checkpoint_sha256"].item()) == selection["best_checkpoint_sha256"], "Cache source identity changed")
        item = {key: cache[key].copy() for key in ("y", "probabilities", "record_id", "groups", "primary")}
    y, prob, ids, groups, mask = (item[k] for k in ("y", "probabilities", "record_id", "groups", "primary"))
    n = len(y)
    require(n > 0 and y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.isin(y, range(4)).all(), "Invalid cached targets")
    require(prob.shape == (n, 4) and np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all() and
            np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid cached probabilities")
    require(ids.shape == groups.shape == mask.shape == (n,) and mask.dtype == np.bool_ and mask.any(), "Invalid cohort metadata")
    require(len(np.unique(ids.astype(str))) == n and all(str(v).strip() for v in ids), "Missing/duplicate record identifiers")
    require(all(str(v).strip().lower() not in ("", "nan", "none", "null") for v in groups), "Missing bootstrap groups")
    return item


def evaluate_candidate(args, window, context, device):
    root = run_directory(args, window)
    config = helpers.read_json(root / "config.json")
    selection = helpers.read_json(root / "selection.json")
    metrics_path = root / "metrics.json"
    metrics = helpers.read_json(metrics_path) if metrics_path.exists() else {
        **selection, "model": config["model"], "window": window, "class_names": list(CLASSES),
        "complete": False, "model_stage_complete": False, "parameter_count": None}
    require(all(metrics[k] == value for k, value in selection.items()), "Candidate metrics selection changed")
    if metrics.get("model_stage_complete"):
        for cohort in COHORTS:
            read_cache(root, cohort, selection)
        LOG.info("EVALUATION_REUSED window=%s complete predictions, no model construction or waveform reads", window)
        return
    model = None
    missing = [cohort for cohort in COHORTS if not (root / (cohort + "_predictions.npz")).exists()]
    if missing:
        helpers.seed_all(args.seed)
        model = model_definition.build_model(window).to(device)
        selected = helpers.load_checkpoint(root / "best.pt", device)
        require(selected["run_fingerprint"] == selection["run_fingerprint"] and selected["epoch"] == selection["best_epoch"],
                "Selected checkpoint metadata changed")
        model.load_state_dict(selected["model"], strict=True)
        metrics["parameter_count"] = sum(p.numel() for p in model.parameters())
    elif metrics["parameter_count"] is None:
        # Checkpoint tensor shapes suffice; no need to construct a model or read input waveforms.
        model = model_definition.build_model(window)
        metrics["parameter_count"] = sum(p.numel() for p in model.parameters())
        model = None
    common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
    for cohort in COHORTS:
        if cohort == "test":
            meta = context["metadata"]["test"]
            ids, groups = meta["record_id"], meta["patient_id"]
            mask = np.ones(helpers.COUNTS["test"], dtype=bool)
            unit = "patient (official PTB-XL patient_id)"
            factory = lambda: DataLoader(helpers.load_split(args.data_dir, "test", context["data"]["split_hashes"]["test"]), shuffle=False, **common)
        else:
            entry = context["external"][cohort]
            ids, groups, mask, unit = entry["record_id"], entry["groups"], entry["primary"], entry["unit"]
            factory = lambda entry=entry: DataLoader(helpers.ExternalDataset(args.data_dir, entry["source"], entry["selected"]), shuffle=False, **common)
            cohort_path = root / (cohort + "_cohort.json")
            cohort_info = {"audit": entry["audit"], "selected": entry["selected"], "excluded": entry["excluded"]}
            if cohort_path.exists():
                require(helpers.read_json(cohort_path) == cohort_info, "Frozen external cohort changed")
            else:
                helpers.write_json(cohort_path, cohort_info)
        if (root / (cohort + "_predictions.npz")).exists():
            item = read_cache(root, cohort, selection)
            for key, expected in (("record_id", ids), ("groups", groups), ("primary", mask)):
                require(np.array_equal(item[key], expected), "Cached cohort changed: " + key)
            y, prob = item["y"], item["probabilities"]
            # Recover the audit commit if atomic cache writing preceded a crash.
            audit = helpers.read_json(root / "evaluation.json")
            if audit[cohort].get("status") != "completed":
                audit[cohort].update(status="completed", cache_recovered_at_utc=helpers.utcnow())
                if audit[cohort].get("attempts"):
                    audit[cohort]["attempts"][-1].update(status="completed", cache_recovered_at_utc=helpers.utcnow())
                helpers.write_json(root / "evaluation.json", audit)
        else:
            y, prob = helpers.cache_evaluation(model, factory, root, cohort, selection, ids, groups, mask, device, args.precision)
        values = helpers.quick_metrics(y[mask], prob[mask].argmax(1))
        cm = np.bincount(4 * y[mask] + prob[mask].argmax(1), minlength=16).reshape(4, 4)
        metrics[cohort] = {**values, "n_records": int(mask.sum()), "confusion_matrix": cm.tolist(), "bootstrap_unit": unit}
        helpers.write_json(metrics_path, metrics)
        LOG.info("TEST_RESULT window=%s cohort=%s n=%d macro_f1=%.6f", window, cohort, int(mask.sum()), values["macro_f1"])
    metrics.update(model_stage_complete=True, model_stage_completed_at_utc=helpers.utcnow())
    helpers.write_json(metrics_path, metrics)
    del model
    torch.cuda.empty_cache()


def formal_comparison(args, context):
    """Macro-F1 only, sharing patient/record bootstrap draws across every model."""
    directories = {"v7": args.source_results, **{window_name(w): run_directory(args, w) for w in args.windows}}
    bundles, input_hashes, configurations = {}, {}, {}
    for name, root in directories.items():
        config, selection, metrics = (helpers.read_json(root / f) for f in ("config.json", "selection.json", "metrics.json"))
        require(metrics.get("model_stage_complete") is True and tuple(metrics["class_names"]) == CLASSES,
                "All candidates require completed model evaluation before comparison")
        require(config["run_fingerprint"] == selection["run_fingerprint"] == metrics["run_fingerprint"] and
                selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == sha256(root / "best.pt"),
                "Comparison checkpoint provenance mismatch")
        input_hashes[name] = {f: sha256(root / f) for f in ("config.json", "selection.json", "best.pt")}
        bundles[name] = {}
        configurations[name] = {"architecture": config["architecture"], "training": config["training"],
                                "parameter_count": metrics["parameter_count"], "selection": selection}
        for cohort in COHORTS:
            item = read_cache(root, cohort, selection)
            audit = helpers.read_json(root / "evaluation.json")
            require(audit[cohort].get("status") == "completed", "Prediction audit is not committed")
            item["unit"] = metrics[cohort].get("bootstrap_unit") or metrics[cohort]["bootstrap_95ci"]["unit"]
            require(metrics[cohort]["n_records"] == int(item["primary"].sum()), "Primary cohort size changed")
            item["stored_macro_f1"] = metrics[cohort]["macro_f1"]
            bundles[name][cohort] = item
            input_hashes[name][cohort + "_predictions.npz"] = sha256(root / (cohort + "_predictions.npz"))
    provenance = {"experiment_fingerprint": context["fingerprint"], "inputs": input_hashes,
                  "statistic_source_sha256": context["identity"]["sources"]["macro_f1_statistics"]["sha256"],
                  "bootstrap_repetitions": args.bootstrap, "seed": args.seed,
                  "difference_references": ["v7"] + (["global"] if "global" in directories else []),
                  "primary_policy": "identical committed primary masks; all-zero Georgia indicator records excluded"}
    report_fingerprint = fingerprint(provenance)
    report_path = args.output_dir / "summary.json"
    if report_path.exists():
        existing = helpers.read_json(report_path)
        if existing.get("complete") and existing.get("report_fingerprint") == report_fingerprint:
            require(all(sha256(args.output_dir / f) == expected for f, expected in existing["artifacts_sha256"].items()),
                    "Completed report artifact changed")
            LOG.info("REPORT_REUSED fingerprint=%s no repeated statistics", report_fingerprint)
            return existing
        require(existing.get("report_fingerprint") == report_fingerprint, "Existing report uses different inputs")
    rows = []
    for index, cohort in enumerate(COHORTS):
        first = bundles["v7"][cohort]
        for name in directories:
            item = bundles[name][cohort]
            for key in ("record_id", "groups", "primary", "y"):
                a, b = first[key], item[key]
                if key in ("record_id", "groups"):
                    a, b = a.astype(str), b.astype(str)
                require(np.array_equal(a, b), "Unpaired " + key + " for " + name + "/" + cohort)
            require(first["unit"] == item["unit"], "Bootstrap units differ")
        mask, unit = first["primary"], first["unit"]
        y, groups = first["y"][mask], first["groups"][mask].astype(str)
        unique, inverse = np.unique(groups, return_inverse=True)
        require(len(unique) >= 2, "Bootstrap requires two independent units")
        if cohort == "test":
            require(len(y) == 1798 and len(unique) == 1604 and unit.startswith("patient ("), "PTB-XL grouping changed")
        elif cohort == "chapman_shaoxing":
            require(len(y) == 8795 and len(unique) == len(y) and unit.startswith("patient ("), "Shaoxing grouping changed")
        else:
            require(len(y) == 8486, "Georgia primary cohort changed")
            if not unit.startswith("patient ("):
                require(np.array_equal(first["record_id"][mask].astype(str), groups), "Georgia record units changed")
        cells = {name: y * 4 + bundles[name][cohort]["probabilities"][mask].argmax(1) for name in directories}
        points = {name: comparison.macro_f1(value) for name, value in cells.items()}
        require(all(abs(points[name] - bundles[name][cohort]["stored_macro_f1"]) < 1e-12 for name in directories),
                "Recomputed Macro-F1 differs from committed metrics")
        samples = {name: np.empty(args.bootstrap) for name in directories}
        seed = args.seed + 10000 + index
        rng = np.random.default_rng(seed)
        LOG.info("BOOTSTRAP_START cohort=%s records=%d units=%d seed=%d repetitions=%d", cohort, len(y), len(unique), seed, args.bootstrap)
        for draw in range(args.bootstrap):
            multiplicity = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
            weights = multiplicity[inverse]
            for name, value in cells.items():
                samples[name][draw] = comparison.macro_f1(value, weights)
            if (draw + 1) % 100 == 0 or draw + 1 == args.bootstrap:
                LOG.info("BOOTSTRAP_PROGRESS cohort=%s draw=%d/%d", cohort, draw + 1, args.bootstrap)
        common = {"dataset": cohort, "n_records": len(y), "n_bootstrap_units": len(unique), "bootstrap_unit": unit,
                  "bootstrap_seed": seed, "bootstrap_repetitions": args.bootstrap, "ci_level": .95,
                  "ci_method": "cluster percentile; shared draws across all models; fixed trained models",
                  "report_fingerprint": report_fingerprint}
        for name in directories:
            low, high = np.quantile(samples[name], [.025, .975])
            rows.append({**common, "model": name, "reference": "", "metric": "macro_f1", "estimate": points[name],
                         "ci_low": float(low), "ci_high": float(high)})
        for reference in provenance["difference_references"]:
            for name in directories:
                if name == "v7" or name == reference:
                    continue
                low, high = np.quantile(samples[name] - samples[reference], [.025, .975])
                rows.append({**common, "model": name, "reference": reference, "metric": "delta_macro_f1",
                             "estimate": points[name] - points[reference], "ci_low": float(low), "ci_high": float(high)})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, max(4.8, len(directories) * .62 + 1.2)), sharey=True)
    labels = {"v7": "Original V7 (D128)", "global": "D256 global", **{"w" + str(w): "D256 window " + str(w) for w in args.windows if w != "global"}}
    names = list(directories)
    for ax, cohort in zip(axes, COHORTS):
        for pos, name in enumerate(names):
            row = next(r for r in rows if r["dataset"] == cohort and r["model"] == name and r["metric"] == "macro_f1")
            ax.hlines(pos, row["ci_low"], row["ci_high"], color="#277da1" if name != "v7" else "#777777", linewidth=2)
            ax.plot(row["estimate"], pos, "o", color="#277da1" if name != "v7" else "#777777")
            ax.annotate(" %.4f" % row["estimate"], (row["ci_high"], pos), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set(yticks=range(len(names)), yticklabels=[labels[n] for n in names], xlabel="Macro-F1", title=COHORT_NAMES[cohort])
        relevant = [r for r in rows if r["dataset"] == cohort and r["metric"] == "macro_f1"]
        ax.set_xlim(max(0, min(r["ci_low"] for r in relevant) - .025), min(1, max(r["ci_high"] for r in relevant) + .075))
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("V7-derived D256 attention-window benchmark | seed 42")
    fig.text(.5, .015, "95% paired bootstrap: PTB-XL/Shaoxing patients; Georgia records unless mapped. Single seed; unadjusted intervals.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .94))
    for suffix in ("png", "pdf"):
        helpers.atomic_write(args.output_dir / ("summary." + suffix),
                             lambda stream, suffix=suffix: fig.savefig(stream, format=suffix, dpi=180))
    plt.close(fig)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    helpers.atomic_write(args.output_dir / "summary.csv", lambda stream: stream.write(table.getvalue().encode()))
    report = {"complete": True, "completed_at_utc": helpers.utcnow(), "report_fingerprint": report_fingerprint,
              "provenance": provenance, "models": configurations, "rows": rows,
              "validation_selection": helpers.read_json(args.output_dir / "selection.json"),
              "limitations": ["Single training seed; bootstrap conditions on fitted models and excludes training variability.",
                              "Exploratory test comparison; prior test results were viewed before proposing this experiment.",
                              "Intervals are descriptive and unadjusted for multiple comparisons.",
                              "Original V7 comparison changes width and CLS connectivity; only D256 masks isolate attention range.",
                              "CNN overlap, SE global channel gating and training BatchNorm retain dependencies beyond local attention windows."],
              "artifacts_sha256": {"summary." + suffix: sha256(args.output_dir / ("summary." + suffix)) for suffix in ("csv", "png", "pdf")}}
    helpers.write_json(report_path, report)
    LOG.info("REPORT_COMPLETE fingerprint=%s rows=%d output=%s", report_fingerprint, len(rows), args.output_dir)
    return report


def commit_completion(args, report):
    for window in args.windows:
        path = run_directory(args, window) / "metrics.json"
        metrics = helpers.read_json(path)
        if metrics.get("complete"):
            require(metrics["report_fingerprint"] == report["report_fingerprint"], "Completed report identity changed")
            continue
        metrics.update(complete=True, completed_at_utc=helpers.utcnow(), report_fingerprint=report["report_fingerprint"],
                       report_path=str(args.output_dir / "summary.json"),
                       macro_f1_report=[r for r in report["rows"] if r["model"] == window_name(window)])
        helpers.write_json(path, metrics)


def check_model(args, device):
    """Reuse a successful synthetic check for the same model/software/GPU."""
    path = args.output_dir / "check.json"
    environment = helpers.environment(device)
    model_sha = sha256(model_definition.__file__)
    if path.exists():
        previous = helpers.read_json(path)
        relevant_environment = ("torch", "cuda_runtime", "cudnn", "gpu")
        if (previous.get("complete") and previous.get("checks", {}).get("passed") is True and
                previous.get("model_sha256") == model_sha and
                all(previous["environment"].get(k) == environment.get(k) for k in relevant_environment)):
            LOG.info("CHECK_REUSED model_sha256=%s source=%s", model_sha, path)
            return
        # Preserve earlier checks if the source/environment changed before training.
        archive = args.output_dir / "logs" / ("check_previous_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + str(os.getpid()) + ".json")
        helpers.atomic_write(archive, lambda stream: stream.write(path.read_bytes()))
    result = model_definition.self_check(device=device)
    require(result.get("passed") is True, "Synthetic model/mask checks did not pass")
    helpers.write_json(path, {"complete": True, "completed_at_utc": helpers.utcnow(), "checks": result,
        "model_sha256": model_sha, "trainer_sha256": sha256(__file__),
        "environment": environment, "command": shlex.join(sys.argv)})
    LOG.info("CHECK_COMPLETE %s", helpers.canonical(result))


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", nargs="+", choices=("1", "2", "5", "10", "global"), default=["1", "2", "5", "10", "global"])
    parser.add_argument("--stage", choices=("all", "train", "test", "report", "check"), default="all")
    parser.add_argument("--check-only", action="store_true", help="Validate synthetic model/mask contracts; never read ECG datasets")
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--label-dir", type=Path, default=here.parent / "1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--output-dir", type=Path, default=here / "results/patch25_v10_seed42")
    parser.add_argument("--source-results", type=Path, default=here / "results/patch25_v7_seed42")
    parser.add_argument("--protocol-dir", type=Path, default=here.parent / "3_benchmarking")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    for name, value in (("seed", 42), ("epochs", 100), ("batch-size", 64), ("patience", 12), ("workers", 0), ("threads", 8), ("bootstrap", 1000)):
        parser.add_argument("--" + name, type=int, default=value)
    for name, value in (("lr", 3e-4), ("weight-decay", .01), ("min-delta", .0001)):
        parser.add_argument("--" + name, type=float, default=value)
    parser.add_argument("--georgia-patient-map", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.windows = ["global" if value == "global" else int(value) for value in args.windows]
    require(len(set(args.windows)) == len(args.windows), "Window candidates must be unique")
    if args.check_only:
        args.stage = "check"
    for key in ("data_dir", "label_dir", "output_dir", "source_results", "protocol_dir", "georgia_patient_map"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    require(args.output_dir == (here / "results/patch25_v10_seed42").resolve(), "V10 writes only its dedicated experiment directory")
    require(args.source_results == (here / "results/patch25_v7_seed42").resolve(), "Reference must be original completed V7")
    expected = {"seed": 42, "epochs": 100, "batch_size": 64, "lr": 3e-4, "weight_decay": .01,
                "patience": 12, "min_delta": .0001, "workers": 0, "threads": 8, "bootstrap": 1000}
    require(all(getattr(args, key) == value for key, value in expected.items()), "Retain the authorized V7 training/evaluation protocol")
    require(os.environ.get("SLURM_JOB_ID"), "Use a real Slurm allocation, never the login node")
    return args


def main():
    global helpers, comparison
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "logs").mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    log_name = time.strftime("execution_%Y%m%dT%H%M%SZ_", time.gmtime()) + str(os.getpid()) + ".log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_dir / "logs" / log_name)])
    here = Path(__file__).resolve().parent
    LOG.info("START stage=%s command=%s job=%s step=%s source_sha256=%s", args.stage, shlex.join(sys.argv),
             os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID"), sha256(__file__))
    try:
        require(sha256(here / "cnn_transformer_nope.py") == HELPER_MODEL_SHA, "Frozen helper model dependency changed")
        helpers = load_module(here / "train_cnn_transformer_nope.py", "v10_frozen_helpers", HELPER_SHA)
        require(sha256(args.protocol_dir / "finalize_benchmark.py") == STATS_SHA, "Frozen statistics dependency changed")
        sys.path.insert(0, str(args.protocol_dir))
        comparison = load_module(args.protocol_dir / "compare_token_scale.py", "v10_macro_f1_statistics")
        torch.set_num_threads(args.threads)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = torch.device(args.device)
        require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
        require(torch.cuda.is_bf16_supported(including_emulation=False), "Allocated GPU must support BF16")
        LOG.info("ENVIRONMENT %s", helpers.canonical(helpers.environment(device)))
        check_model(args, device)
        if args.stage == "check":
            pass
        else:
            context = establish_experiment(args, device)
            if args.stage in ("all", "train"):
                for window in args.windows:
                    train_candidate(args, window, context, device)
            freeze_all(args, context)
            if args.stage in ("all", "test"):
                for window in args.windows:
                    evaluate_candidate(args, window, context, device)
            if args.stage in ("all", "test", "report"):
                report = formal_comparison(args, context)
                commit_completion(args, report)
    except BaseException:
        LOG.exception("FAILED time=%s exit_status=1", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        raise
    LOG.info("END time=%s exit_status=0", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


if __name__ == "__main__":
    main()
