#!/usr/bin/env python3
"""V9.30tp/V9.40tp/V9.50tp: real training and paired evaluation against V8.20tp.

One required patch-points argument selects the 30-, 40- or 50-point variant.
All use four encoder layers, D128, four heads and FFN2048, retaining V8.20tp's
second-convolution local fusion and CLS-plus-max classification head. Other
training, model selection, held-out evaluation and statistical settings remain
frozen. V8.20tp predictions are the sole read-only paired reference. Each variant
has its own output directory, checkpoints, caches, full report and resume state.
No diagnostic, shortened-training, normalization or waveform-prescan mode exists.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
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
import patch_transformer_v9 as model_definition

CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
PARAMETER_COUNTS = {30: 2514965, 40: 2530325, 50: 2545685}
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
STATS_SHA = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
REFERENCE_MODEL_SHA = "78fe6c0dcddf616ee380e0a4357092ce3d2d08592c0640e1f1e762ff47aa7518"
REFERENCE_TRAINER_SHA = "48b55013cea6225ac70a5e18d61620b7dc7b899c7a58bde219e0ae34778e6534"
REFERENCE_CHECKPOINT_SHA = "f7cfa13483e67388e34baee2681bed95dce8a173a106ae9348a99b49f129b560"
REFERENCE_TRAINING_FINGERPRINT = "14a549cfb861bc675186ada8f99d60b2c3fc625ff3c4de48b2b597d5673e309c"
LOG = logging.getLogger("patch_transformer_v9")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    """Hash small provenance files, model weights or prediction caches, never ECGs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_module(path, expected_sha, name):
    require(sha256(path) == expected_sha, "Frozen source changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot import frozen module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def establish_reference(args):
    """Validate completed V8.20tp directly; never construct or evaluate its model."""
    here = Path(__file__).resolve().parent
    reference = args.reference_results
    for filename, expected in (("patch_transformer_v8.py", REFERENCE_MODEL_SHA),
                               ("train_patch_transformer_v8.py", REFERENCE_TRAINER_SHA)):
        require(sha256(here / filename) == expected, "V8.20tp source revision changed: " + filename)
    require(sha256(reference / "best.pt") == REFERENCE_CHECKPOINT_SHA, "Frozen V8.20tp checkpoint changed")
    config = read_json(reference / "config.json")
    selection = read_json(reference / "selection.json")
    metrics = read_json(reference / "metrics.json")
    require(config["run_fingerprint"] == selection["run_fingerprint"] ==
            metrics["run_fingerprint"] == REFERENCE_TRAINING_FINGERPRINT,
            "V8.20tp configuration, selection and metrics must identify its completed training run")
    require(config["model_code_sha256"] == REFERENCE_MODEL_SHA and config["code_sha256"] == REFERENCE_TRAINER_SHA,
            "V8.20tp configuration identifies different source code")
    require(metrics.get("complete") is True and metrics.get("model_stage_complete") is True and
            metrics.get("model") == "patch20_v8" and metrics.get("patch_points") == 20 and
            tuple(metrics["class_names"]) == CLASSES,
            "V8.20tp reference is not the complete four-class experiment")
    require(selection["best_epoch"] == metrics["best_epoch"] == 14 and
            selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == REFERENCE_CHECKPOINT_SHA,
            "Frozen V8.20tp validation selection changed")
    require(abs(selection["best_validation_macro_f1"] - .457403711995424) < 1e-12 and
            selection["best_validation_macro_f1"] == metrics["best_validation_macro_f1"],
            "V8.20tp best validation Macro-F1 changed")
    require(metrics["parameter_count"] == 2499605 and metrics["epochs_completed"] == 26,
            "V8.20tp source architecture or training completion changed")
    require(all((reference / (cohort + "_predictions.npz")).is_file() for cohort in COHORTS),
            "V8.20tp three-cohort reference caches are required; never regenerate them here")
    return {"directory": str(reference), "run_fingerprint": REFERENCE_TRAINING_FINGERPRINT,
            "checkpoint_path": str(reference / "best.pt"), "checkpoint_sha256": REFERENCE_CHECKPOINT_SHA,
            "config_sha256": sha256(reference / "config.json"),
            "selection_sha256": sha256(reference / "selection.json"),
            "model_sha256": REFERENCE_MODEL_SHA, "trainer_sha256": REFERENCE_TRAINER_SHA,
            "read_only": True}, config


def train_and_evaluate(args):
    device = torch.device(args.device)
    require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    require(torch.cuda.is_bf16_supported(including_emulation=False), "The allocated GPU must support BF16")
    reference, reference_config = establish_reference(args)
    metadata, data_info = helpers.inspect_data(args.data_dir)
    require(reference_config["data"]["stats_id"] == data_info["stats_id"] and
            reference_config["data"]["split_hashes"] == data_info["split_hashes"],
            "V9 must use the same normalization and PTB-XL split provenance as V8.20tp")
    external = helpers.prepare_external(args, data_info["stats_id"])
    training = {key: getattr(args, key) for key in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay",
                "patience", "min_delta", "precision", "workers", "threads", "bootstrap")}
    require(all(reference_config["training"][key] == value for key, value in training.items()),
            "V9 optimization/evaluation settings must exactly match V8.20tp")
    training.update(selection="highest validation Macro-F1, earlier on ties", shuffle=True, drop_last=False,
                    optimizer="AdamW", betas=[.9, .999], scheduler=None, loss="unweighted cross entropy",
                    early_stopping=True, grad_clip=None)
    identity = {"model": args.model_name, "model_label": args.model_label, "patch_points": args.patch_points, "model_code_sha256": sha256(model_definition.__file__),
                "code_sha256": sha256(__file__), "launcher_sha256": sha256(Path(__file__).with_suffix(".slurm")),
                "helper_sha256": HELPER_SHA, "helper_model_dependency_sha256": HELPER_MODEL_SHA,
                "statistical_source_sha256": STATS_SHA, "reference_v8_20tp": reference,
                "ablation": "V8.20tp first-convolution patch setting20 -> %d points under kernel=2P+1,stride=P,padding=P; four encoder layers, conv2k7 and CLS+max/head256 retained" % args.patch_points,
                "interpretation": "patch-setting change versus V8.20tp at the same four-layer encoder depth; token count, CNN physical receptive field, first-convolution parameter count and PE physical scale co-vary with patch stride",
                "architecture": model_definition.architecture(args.patch_points), "data": data_info, "training": training,
                "external": {name: {"metadata": item["metadata"], "csv_sha256": item["csv_sha256"], "audit": item["audit"]}
                             for name, item in external.items()},
                "georgia_patient_map_sha256": sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
                "task": "four-class single-label; first 2500 samples, 12 leads, 500 Hz",
                "augmentation": None, "normalization_reapplied": False,
                "input_policy": "existing normalized files; no full waveform hash or independent finite-value traversal",
                "initialization": "from scratch, same seed and initialization rules as V8.20tp; changed first-convolution shape changes RNG consumption; encoder layers are independent clones of one initialized template"}
    fingerprint = hashlib.sha256(canonical(identity).encode()).hexdigest()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists():
        require(args.resume, "Existing output requires --resume with identical configuration")
        require(read_json(output / "config.json")["run_fingerprint"] == fingerprint, "V9 configuration changed")
    else:
        require(not args.resume and not any(output.iterdir()), "New V9 output must be empty and not resumed")
        write_json(output / "config.json", {**identity, "run_fingerprint": fingerprint,
                   "started_at_utc": utcnow(), "command": shlex.join(sys.argv),
                   "environment": helpers.environment(device)})
    LOG.info("RUN fingerprint=%s command=%s architecture=%s", fingerprint, shlex.join(sys.argv), canonical(identity["architecture"]))
    metric_path = output / "metrics.json"
    previous = read_json(metric_path) if metric_path.exists() else {}
    if previous:
        require(previous["run_fingerprint"] == fingerprint, "V9 metrics identity changed")
    if previous.get("model_stage_complete"):
        LOG.info("MODEL_STAGE_REUSED committed metrics/predictions; no model construction or waveforms read")
        return

    # Read the committed training state before deciding whether training inputs are needed.
    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "patience_reference": -1.0,
             "bad_epochs": 0, "training_finished": False}
    saved = None
    if args.resume and (output / "last.pt").exists():
        saved = helpers.load_checkpoint(output / "last.pt", "cpu")
        require(saved["run_fingerprint"] == fingerprint, "V9 checkpoint identity changed")
        state = saved["training_state"]
        if not state["training_finished"]:
            helpers.rebuild_history(output, state["history"])
        LOG.info("RESUME committed_epoch=%d training_finished=%s", state["epoch"], state["training_finished"])
    elif args.resume:
        helpers.rebuild_history(output, [])
    helpers.seed_all(args.seed)
    model, datasets = None, None
    common = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": True, "persistent_workers": False}
    if not state["training_finished"]:
        model = model_definition.build_model(args.patch_points).to(device)
        LOG.info("Model parameters=%d", sum(parameter.numel() for parameter in model.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        generator = torch.Generator().manual_seed(args.seed)
        if saved is not None:
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            helpers.restore_rng(saved["rng"], generator)
            # Recover selection at the same last.pt commit point after an interrupted epoch.
            if saved.get("best_model") is not None:
                helpers.save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": fingerprint})
        datasets = {split: helpers.load_split(args.data_dir, split, data_info["split_hashes"][split])
                    for split in ("train", "validation")}
        train_loader = DataLoader(datasets["train"], shuffle=True, generator=generator, **common)
        val_loader = DataLoader(datasets["validation"], shuffle=False, **common)
        best_model = helpers.load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None
        while state["epoch"] < args.epochs and not state["training_finished"]:
            epoch = state["epoch"] + 1
            tm, _, _ = helpers.run_epoch(model, train_loader, device, args.precision, optimizer)
            vm, _, _ = helpers.run_epoch(model, val_loader, device, args.precision)
            row = {"epoch": epoch, **{"train_" + key: value for key, value in tm.items()},
                   **{"validation_" + key: value for key, value in vm.items()}, "completed_at_utc": utcnow()}
            state["history"].append(row)
            if vm["macro_f1"] > state["best_f1"]:
                state.update(best_f1=vm["macro_f1"], best_epoch=epoch)
                best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                helpers.save_checkpoint(output / "best.pt", {"model": best_model, "epoch": epoch,
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": fingerprint})
            if vm["macro_f1"] > state["patience_reference"] + args.min_delta:
                state.update(patience_reference=vm["macro_f1"], bad_epochs=0)
            else:
                state["bad_epochs"] += 1
            state["epoch"] = epoch
            state["training_finished"] = state["bad_epochs"] >= args.patience or epoch == args.epochs
            helpers.history_append(output, row)
            helpers.save_checkpoint(output / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": helpers.rng_state(generator), "training_state": state, "best_model": best_model,
                "run_fingerprint": fingerprint})
            LOG.info("epoch=%d train_loss=%.6f train_f1=%.5f val_loss=%.6f val_f1=%.5f val_accuracy=%.5f "
                     "seconds=%.1f best_epoch=%d patience=%d/%d", epoch, tm["loss"], tm["macro_f1"],
                     vm["loss"], vm["macro_f1"], vm["accuracy"], tm["seconds"] + vm["seconds"],
                     state["best_epoch"], state["bad_epochs"], args.patience)
        del train_loader, val_loader, optimizer, best_model
    else:
        LOG.info("TRAINING_FINISHED skip training and completed train/validation waveform reads")
    require(state["training_finished"] and state["best_epoch"] > 0, "No selected V9 checkpoint")
    selection = {"best_epoch": state["best_epoch"], "best_validation_macro_f1": state["best_f1"],
                 "best_checkpoint_sha256": sha256(output / "best.pt"), "run_fingerprint": fingerprint}
    if (output / "selection.json").exists():
        require(read_json(output / "selection.json") == selection, "V9 frozen selection changed")
    else:
        write_json(output / "selection.json", selection)
    metrics = previous or {**selection, "model": args.model_name, "model_label": args.model_label, "patch_points": args.patch_points, "complete": False, "model_stage_complete": False,
        "class_names": list(CLASSES), "epochs_completed": state["epoch"],
        "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit",
        "train_metrics_mode": "best-checkpoint evaluation, no dropout",
        "patient_level_ci_requirement_complete": external["georgia"]["unit"].startswith("patient (")}
    require(all(metrics.get(key) == value for key, value in selection.items()), "Incomplete V9 metrics selection changed")
    need_model = any(split not in metrics for split in ("train", "validation")) or any(
        not (output / (cohort + "_predictions.npz")).exists() for cohort in COHORTS)
    if need_model:
        if model is None:
            model = model_definition.build_model(args.patch_points).to(device)
        selected = helpers.load_checkpoint(output / "best.pt", device)
        model.load_state_dict(selected["model"], strict=True)
        metrics["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        require(metrics["parameter_count"] == PARAMETER_COUNTS[args.patch_points], "V9 architecture parameter count changed")
    for split in ("train", "validation"):
        if split not in metrics:
            dataset = datasets[split] if datasets is not None else helpers.load_split(args.data_dir, split, data_info["split_hashes"][split])
            values, y, prob = helpers.run_epoch(model, DataLoader(dataset, shuffle=False, **common), device, args.precision)
            metrics[split] = dict(helpers.full_metrics(y, prob), loss=values["loss"])
            write_json(metric_path, metrics)
            del dataset
    del datasets, saved
    test_meta = metadata["test"]
    y, prob = helpers.cache_evaluation(model,
        lambda: DataLoader(helpers.load_split(args.data_dir, "test", data_info["split_hashes"]["test"]), shuffle=False, **common),
        output, "test", selection, test_meta["record_id"], test_meta["patient_id"],
        np.ones(helpers.COUNTS["test"], dtype=bool), device, args.precision)
    metrics["test"] = dict(helpers.full_metrics(y, prob), bootstrap_unit="patient (official PTB-XL patient_id)")
    write_json(metric_path, metrics)
    for cohort, entry in external.items():
        write_json(output / (cohort + "_cohort.json"),
                   {"audit": entry["audit"], "selected": entry["selected"], "excluded": entry["excluded"]})
        y, prob = helpers.cache_evaluation(model,
            lambda entry=entry: DataLoader(helpers.ExternalDataset(args.data_dir, entry["source"], entry["selected"]), shuffle=False, **common),
            output, cohort, selection, entry["record_id"], entry["groups"], entry["primary"], device, args.precision)
        mask = entry["primary"]
        metrics[cohort] = dict(helpers.full_metrics(y[mask], prob[mask]), cohort=entry["audit"], bootstrap_unit=entry["unit"])
        if not mask.all():
            metrics[cohort]["frozen_csv_labels_sensitivity_including_zero_indicators"] = helpers.full_metrics(y, prob)
        write_json(metric_path, metrics)
    helpers.reports(output, state["history"], metrics)
    metrics.update(model_stage_complete=True, model_stage_completed_at_utc=utcnow())
    write_json(metric_path, metrics)
    LOG.info("COMPLETE_V9_MODEL_STAGE variant=%s best_epoch=%d PTBXL_macro_f1=%.6f Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f",
             args.model_name, state["best_epoch"], metrics["test"]["macro_f1"], metrics["chapman_shaoxing"]["macro_f1"], metrics["georgia"]["macro_f1"])

def formal_comparison(args):
    """Commit paired V9-minus-V8.20tp statistics from the three frozen prediction caches.

    This is the experiment's requested final report, with no further inference.
    The established statistics implementation is reused without editing it.
    """
    import importlib.util
    import io

    statistical_source = args.protocol_dir / "finalize_benchmark.py"
    statistical_sha = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
    require(sha256(statistical_source) == statistical_sha, "Frozen statistical implementation SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("patch_v9_frozen_statistics", statistical_source)
    require(spec is not None and spec.loader is not None, "Cannot load the frozen statistics module")
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    cohorts = ("test", "chapman_shaoxing", "georgia")
    cohort_names = {"test": "PTB-XL test", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
    target_model = args.model_name
    directories = {"v8_20tp": args.reference_results, target_model: args.output_dir}
    names = {"v8_20tp": "V8.20tp: 20-point stride, 4 encoder layers", target_model: args.model_label + ": 4 encoder layers"}
    figures = ("macro_f1_comparison.png", "external_confusion_matrices.png", "calibration.png")
    require(args.bootstrap >= 2, "At least two bootstrap repetitions are required for final intervals")
    bundles, hashes = {}, {}
    for model, output in directories.items():
        config = read_json(output / "config.json")
        selection = read_json(output / "selection.json")
        metrics = read_json(output / "metrics.json")
        audit = read_json(output / "evaluation.json")
        require((metrics.get("complete") if model == "v8_20tp" else metrics.get("model_stage_complete")) is True and
                tuple(metrics.get("class_names", ())) == CLASSES,
                "Final V9 comparison requires committed four-class model stages")
        checkpoint_path = output / "best.pt"
        checkpoint_sha = sha256(checkpoint_path)
        fingerprint = selection["run_fingerprint"]
        require(config.get("run_fingerprint") == metrics.get("run_fingerprint") == fingerprint,
                "Model configuration/selection/result fingerprints disagree")
        require(selection["best_checkpoint_sha256"] == metrics.get("best_checkpoint_sha256") == checkpoint_sha,
                "Frozen selected model checksum changed")
        require(metrics.get("best_epoch") == selection["best_epoch"], "Selected checkpoint epoch changed")
        for filename in ("config.json", "selection.json"):
            hashes[model + "/" + filename] = sha256(output / filename)
        hashes[model + "/selected_checkpoint:" + str(checkpoint_path)] = checkpoint_sha
        # Completion timestamps may change when a committed cache is resumed.
        # Log the complete audit/result hashes, but fingerprint stable selections
        # and cache bytes so an otherwise identical resume reuses its report.
        for filename in ("metrics.json", "evaluation.json"):
            LOG.info("REPORT_COMPLETION_SOURCE model=%s path=%s sha256=%s", model, output / filename, sha256(output / filename))
        bundles[model] = {}
        for cohort in cohorts:
            path = output / (cohort + "_predictions.npz")
            hashes[model + "/" + path.name] = sha256(path)
            with np.load(path, allow_pickle=False) as cache:
                require(str(cache["checkpoint_sha256"].item()) == checkpoint_sha and
                        str(cache["run_fingerprint"].item()) == fingerprint, "Prediction source identity mismatch")
                item = {key: cache[key].copy() for key in ("y", "probabilities", "record_id", "groups", "primary")}
            require(audit.get(cohort, {}).get("status") == "completed" and
                    audit[cohort].get("checkpoint_sha256") == checkpoint_sha, "Prediction cache is not a committed evaluation")
            y, prob, ids, groups, mask = (item[key] for key in ("y", "probabilities", "record_id", "groups", "primary"))
            n = len(y)
            require(n > 0 and y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.isin(y, np.arange(4)).all(),
                    "Invalid final cached labels")
            require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)) and
                    np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid final softmax predictions")
            require(ids.shape == groups.shape == mask.shape == (n,) and mask.dtype == np.bool_ and mask.any(),
                    "Invalid final cohort metadata")
            require(len(np.unique(ids)) == n and all(str(value).strip() for value in ids), "Missing/duplicate cached record IDs")
            require(all(str(value).strip().lower() not in ("", "nan", "none", "null") for value in groups),
                    "Missing bootstrap group identifiers")
            require(metrics[cohort]["n_records"] == int(mask.sum()), "Final primary cohort size changed")
            unit = metrics[cohort].get("bootstrap_unit") or metrics[cohort]["bootstrap_95ci"]["unit"]
            if cohort == "test":
                require(n == 1798 and mask.all() and unit.startswith("patient ("), "PTB-XL patient/cohort provenance changed")
            elif cohort == "chapman_shaoxing":
                require(unit.startswith("patient (") and len(np.unique(groups)) == n,
                        "Shaoxing one-record-per-patient provenance changed")
            elif not unit.startswith("patient ("):
                require(np.array_equal(ids.astype(str), groups.astype(str)),
                        "Georgia record-level intervals require record IDs as groups")
            item["unit"] = unit
            bundles[model][cohort] = item
    for cohort in cohorts:
        first, second = bundles["v8_20tp"][cohort], bundles[target_model][cohort]
        for field in ("record_id", "groups", "primary", "y"):
            left, right = first[field], second[field]
            if field in ("record_id", "groups"):
                left, right = left.astype(str), right.astype(str)
            require(np.array_equal(left, right), "V8.20tp/V9 comparison requires identical paired " + field + " for " + cohort)
        require(first["unit"] == second["unit"], "V8.20tp/V9 bootstrap units differ")
    wrapper = Path(__file__).with_suffix(".slurm")
    require(wrapper.is_file(), "The experiment's reproducible Bash launcher is absent")
    provenance = {"trainer_sha256": sha256(__file__), "launcher_sha256": sha256(wrapper),
                  "statistical_source": str(statistical_source), "statistical_sha256": statistical_sha,
                  "inputs": hashes, "arguments": {"bootstrap": args.bootstrap, "seed": args.seed,
                  "classes": list(CLASSES), "models": list(directories), "target_label": args.model_label,
                  "patch_points": args.patch_points, "cohorts": list(cohorts),
                  "ci_quantiles": [.025, .975], "primary_policy": "identical committed primary masks",
                  "ece_bins": 15, "auprc": "non-interpolated AP", "paired_difference": "v9 minus v8_20tp"}}
    report_fingerprint = hashlib.sha256(canonical(provenance).encode()).hexdigest()
    LOG.info("V9_REPORT_FINGERPRINT=%s PROVENANCE=%s", report_fingerprint, canonical(provenance))
    if stats.reusable_report(args.output_dir, report_fingerprint):
        LOG.info("COMPLETE_V9_COMPARISON identical committed sources; no statistics or figures repeated")
        return {"report_fingerprint": report_fingerprint, "provenance": provenance, "reused": True}

    def summarize(cohort, analysis, mask, seed):
        first = bundles["v8_20tp"][cohort]
        y, groups = first["y"][mask], first["groups"][mask]
        unique, inverse = np.unique(groups, return_inverse=True)
        n_units = len(unique)
        require(n_units >= 2, "At least two independent bootstrap units required")
        engines = {model: stats.MetricEngine(y, bundles[model][cohort]["probabilities"][mask]) for model in directories}
        estimates, matrices, samples = {}, {}, {}
        for model, engine in engines.items():
            estimates[model], matrices[model] = engine.evaluate(np.ones(len(y)))
            samples[model] = np.empty((args.bootstrap, len(stats.METRIC_KEYS)))
        rng = np.random.default_rng(seed)
        started = time.monotonic()
        LOG.info("V9_BOOTSTRAP_START dataset=%s analysis=%s records=%d units=%d unit=%s repetitions=%d seed=%d",
                 cohort, analysis, len(y), n_units, first["unit"], args.bootstrap, seed)
        for draw in range(args.bootstrap):
            multiplicity = np.bincount(rng.integers(0, n_units, size=n_units), minlength=n_units)
            weights = multiplicity[inverse]
            for model, engine in engines.items():
                samples[model][draw], _ = engine.evaluate(weights)
            if (draw + 1) % 100 == 0 or draw + 1 == args.bootstrap:
                LOG.info("V9_BOOTSTRAP_PROGRESS dataset=%s analysis=%s draw=%d/%d seconds=%.1f",
                         cohort, analysis, draw + 1, args.bootstrap, time.monotonic() - started)
        patient_level = first["unit"].startswith("patient (")
        common = {"dataset": cohort, "analysis": analysis, "subgroup": "all", "bootstrap_unit": first["unit"],
                  "n_records": len(y), "n_patients": n_units if patient_level else "", "n_bootstrap_units": n_units,
                  "patient_level_ci_requirement_complete": patient_level, "bootstrap_seed": seed,
                  "bootstrap_repetitions": args.bootstrap, "ci_level": .95,
                  "ci_method": "cluster percentile; 2.5/97.5; shared draws across V8.20tp/V9 models",
                  "metric_definition": "four fixed classes; zero-division P/R/F1=0; OVR AUROC/AP undefined without both classes; non-interpolated AP; ECE 15 equal-width top-label bins"}
        rows, plot_data = [], {}
        f1_index = stats.METRIC_KEYS.index(("all", "macro_f1"))
        for model in directories:
            intervals = []
            for index, (class_name, metric) in enumerate(stats.METRIC_KEYS):
                low, high, valid = stats.interval(samples[model][:, index])
                intervals.append((low, high))
                rows.append({**common, "model": model, "class": class_name, "metric": metric,
                             "estimate": stats.value_or_blank(estimates[model][index]), "ci_low": low, "ci_high": high,
                             "n_valid_bootstrap": valid})
                if valid < args.bootstrap:
                    LOG.warning("V9_UNDEFINED_REPLICATES model=%s dataset=%s analysis=%s class=%s metric=%s valid=%d/%d",
                                model, cohort, analysis, class_name, metric, valid, args.bootstrap)
            for index, class_name in enumerate(CLASSES):
                rows.append({**common, "model": model, "class": class_name, "metric": "support",
                             "estimate": int(matrices[model][index].sum()), "ci_low": "", "ci_high": "", "n_valid_bootstrap": "",
                             "ci_method": "not applicable: descriptive count"})
            plot_data[model] = {"engine": engines[model], "cm": matrices[model], "estimate": estimates[model],
                                "intervals": intervals, "unit": first["unit"]}
        differences = samples[target_model][:, f1_index] - samples["v8_20tp"][:, f1_index]
        low, high, valid = stats.interval(differences)
        rows.append({**common, "model": "v9_minus_v8_20tp", "class": "all", "metric": "delta_macro_f1",
                     "estimate": float(estimates[target_model][f1_index] - estimates["v8_20tp"][f1_index]),
                     "ci_low": low, "ci_high": high, "n_valid_bootstrap": valid,
                     "ci_method": "paired cluster percentile; identical unit draws; V9 minus V8.20tp"})
        return rows, plot_data

    rows, plot_data = [], {}
    for index, cohort in enumerate(cohorts):
        mask = bundles["v8_20tp"][cohort]["primary"]
        current, plot_data[cohort] = summarize(cohort, "primary", mask, args.seed + 10000 + index)
        rows.extend(current)
        if not mask.all():
            sensitivity, _ = summarize(cohort, "frozen_csv_sensitivity_including_zero_indicators",
                                       np.ones(len(mask), dtype=bool), args.seed + 20000 + index)
            rows.extend(sensitivity)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"v8_20tp": "#0072B2", target_model: "#D55E00"}
    f1_index = stats.METRIC_KEYS.index(("all", "macro_f1"))
    ece_index = stats.METRIC_KEYS.index(("all", "ece"))
    georgia_patient = bundles["v8_20tp"]["georgia"]["unit"].startswith("patient (")
    note = "95% patient-cluster bootstrap intervals; fixed trained models, one training seed."
    if not georgia_patient:
        note = "95% bootstrap: PTB-XL/Shaoxing patient-level; Georgia RECORD-level (patient mapping unavailable)."
    LOG.info("V9_FINAL_PLOTS matplotlib=%s", matplotlib.__version__)
    figure, ax = plt.subplots(figsize=(11.5, 5.7))
    x, width = np.arange(len(cohorts)), .32
    for offset, model in zip((-.5, .5), directories):
        centers = x + offset * width
        values = [plot_data[cohort][model]["estimate"][f1_index] for cohort in cohorts]
        ax.bar(centers, values, width, color=colors[model], label=names[model])
        for center, cohort, value in zip(centers, cohorts, values):
            low, high = plot_data[cohort][model]["intervals"][f1_index]
            if low != "" and high != "":
                ax.vlines(center, low, high, color="black", linewidth=1.2)
                ax.hlines([low, high], center - .04, center + .04, color="black", linewidth=1.2)
            ax.text(center, max(value, high if high != "" else value) + .025, "%.3f" % value, ha="center", fontsize=10)
    ax.set(xticks=x, xticklabels=[cohort_names[c] for c in cohorts], ylim=(0, 1.07), ylabel="Macro-F1",
           title="V8.20tp versus " + args.model_label + ": patch setting at fixed encoder depth; PE retained")
    ax.legend(); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, 1))
    stats.atomic_figure(figure, args.output_dir / figures[0], report_fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for row, model in enumerate(directories):
        for column, cohort in enumerate(cohorts[1:]):
            ax, cm = axes[row, column], plot_data[cohort][model]["cm"]
            supports = cm.sum(1)
            normalized = np.divide(cm, supports[:, None], out=np.zeros_like(cm), where=supports[:, None] > 0)
            view = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES,
                   yticklabels=["%s (n=%d)" % (label, support) for label, support in zip(CLASSES, supports)],
                   xlabel="Predicted class", ylabel="True class", title=names[model] + "\n" + cohort_names[cohort])
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, "%.1f%%\n(n=%d)" % (100 * normalized[i, j], cm[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if normalized[i, j] > .55 else "black")
    figure.colorbar(view, ax=axes, label="Fraction within true class", shrink=.75)
    figure.suptitle("External confusion matrices: V8.20tp versus " + args.model_label + "; primary cohorts")
    stats.atomic_figure(figure, args.output_dir / figures[1], report_fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, model in enumerate(directories):
        for column, cohort in enumerate(cohorts):
            entry, ax = plot_data[cohort][model], axes[row, column]
            confidence, accuracy, count = entry["engine"].calibration()
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.plot(confidence, accuracy, color=colors[model], alpha=.7)
            ax.scatter(confidence, accuracy, s=20 + 80 * count / count.max(), color=colors[model])
            low, high = entry["intervals"][ece_index]
            ci = "[%.3f, %.3f]" % (low, high) if low != "" and high != "" else "undefined"
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
                   title="%s\n%s | ECE %.3f; 95%% CI %s" % (names[model], cohort_names[cohort], entry["estimate"][ece_index], ci))
            ax.grid(alpha=.2)
    figure.suptitle("Calibration: uncalibrated softmax, 15 equal-width bins; marker size shows bin count")
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, .95))
    stats.atomic_figure(figure, args.output_dir / figures[2], report_fingerprint); plt.close(figure)
    figure_hashes = {filename: sha256(args.output_dir / filename) for filename in figures}
    metadata = {"report_fingerprint": report_fingerprint, "report_status": "complete", "report_row_count": len(rows),
                "figure_sha256": canonical(figure_hashes),
                "target_model_label": args.model_label, "target_patch_points": args.patch_points,
                "report_scope": "V8.20tp versus " + args.model_label + "; paired fixed models; no isolated-effect/multi-seed/IG/subgroup claim"}
    columns = ("model", "dataset", "analysis", "subgroup", "class", "metric", "estimate", "ci_low", "ci_high",
               "bootstrap_unit", "n_records", "n_patients", "n_bootstrap_units", "n_valid_bootstrap",
               "patient_level_ci_requirement_complete", "bootstrap_seed", "bootstrap_repetitions", "ci_level",
               "ci_method", "metric_definition") + tuple(metadata)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, **metadata})
    atomic_write(args.output_dir / "performance_table.csv", lambda stream: stream.write(table.getvalue().encode()))
    LOG.info("V9_FINAL_TABLE rows=%d path=%s sha256=%s", len(rows), args.output_dir / "performance_table.csv",
             sha256(args.output_dir / "performance_table.csv"))
    for filename, digest in figure_hashes.items():
        LOG.info("V9_FINAL_PNG path=%s sha256=%s", args.output_dir / filename, digest)
    LOG.info("COMPLETE_V9_COMPARISON models=v8_20tp,%s patient_level_ci_requirement_complete=%s Georgia_unit=%s",
             target_model, str(georgia_patient).lower(), bundles["v8_20tp"]["georgia"]["unit"])
    return {"report_fingerprint": report_fingerprint, "provenance": provenance, "reused": False, "rows": len(rows),
            "patient_level_ci_requirement_complete": georgia_patient}


def commit_metrics(args, report):
    """Attach the final CSV's intervals, including paired differences, without recomputing."""
    output = args.output_dir
    metrics = read_json(output / "metrics.json")
    table_sha = sha256(output / "performance_table.csv")
    if metrics.get("complete"):
        require(metrics["report_fingerprint"] == report["report_fingerprint"] and
                metrics["performance_table_sha256"] == table_sha, "Completed V9 report identity changed")
        LOG.info("COMPLETE_V9 identical complete report reused; no inference or statistics repeated")
        return
    with (output / "performance_table.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(row["report_status"] == "complete" and
            row["report_fingerprint"] == report["report_fingerprint"] and
            int(row["report_row_count"]) == len(rows) for row in rows), "Final V9 CSV is incomplete")
    for row in rows:
        if row["model"] == "v9_minus_v8_20tp":
            metrics.setdefault("paired_v9_minus_v8_20tp", {}).setdefault(row["dataset"], {})[row["analysis"]] = {
                "metric": row["metric"], "estimate": float(row["estimate"]),
                "ci_low": float(row["ci_low"]) if row["ci_low"] else None,
                "ci_high": float(row["ci_high"]) if row["ci_high"] else None,
                "valid_repetitions": int(row["n_valid_bootstrap"]),
                "repetitions": int(row["bootstrap_repetitions"]), "seed": int(row["bootstrap_seed"]),
                "unit": row["bootstrap_unit"], "method": row["ci_method"]}
            continue
        if row["model"] != args.model_name or row["metric"] == "support":
            continue
        entry = metrics[row["dataset"]]
        if row["analysis"] != "primary":
            entry = entry["frozen_csv_labels_sensitivity_including_zero_indicators"]
        bootstrap = entry.setdefault("bootstrap_95ci", {"confidence": .95, "unit": row["bootstrap_unit"],
            "repetitions": int(row["bootstrap_repetitions"]), "seed": int(row["bootstrap_seed"]),
            "groups": int(row["n_bootstrap_units"]), "method": "cluster percentile; paired V8.20tp/V9 draws",
            "intervals": {}, "per_class": {}})
        destination = bootstrap["intervals"] if row["class"] == "all" else bootstrap["per_class"].setdefault(row["class"], {})
        destination[row["metric"]] = {"low": float(row["ci_low"]) if row["ci_low"] else None,
            "high": float(row["ci_high"]) if row["ci_high"] else None,
            "valid_repetitions": int(row["n_valid_bootstrap"])}
    metrics.update(complete=True, completed_at_utc=utcnow(), report_fingerprint=report["report_fingerprint"],
                   report_provenance=report["provenance"], performance_table_sha256=table_sha,
                   report_recovered_from_committed_table=report["reused"],
                   figure_sha256={name: sha256(output / name) for name in
                       ("macro_f1_comparison.png", "external_confusion_matrices.png", "calibration.png")},
                   ci_definition="1000 fixed-model cluster bootstrap draws; percentile 2.5/97.5; excludes training-seed uncertainty")
    write_json(output / "metrics.json", metrics)
    LOG.info("COMPLETE_V9 variant=%s best_epoch=%d test_macro_f1=%.6f Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f "
             "patient_level_ci_requirement_complete=%s", args.model_name, metrics["best_epoch"], metrics["test"]["macro_f1"],
             metrics["chapman_shaoxing"]["macro_f1"], metrics["georgia"]["macro_f1"],
             metrics["patient_level_ci_requirement_complete"])


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--label-dir", type=Path, default=here.parent / "1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--patch-points", type=int, choices=(30, 40, 50), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-results", type=Path, default=here / "results/patch20_v8_seed42")
    parser.add_argument("--protocol-dir", type=Path, default=here.parent / "3_benchmarking")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=.0001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--georgia-patient-map", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.model_name = "patch%d_v9" % args.patch_points
    args.model_label = "V9.%dtp" % args.patch_points
    expected_output = here / ("results/" + args.model_name + "_seed42")
    if args.output_dir is None:
        args.output_dir = expected_output
    for key in ("data_dir", "label_dir", "output_dir", "source_results", "protocol_dir"):
        setattr(args, key, getattr(args, key).resolve())
    args.reference_results = args.source_results
    if args.georgia_patient_map:
        args.georgia_patient_map = args.georgia_patient_map.resolve()
    require(args.output_dir == expected_output.resolve(), "V9 variant writes only its own unique result directory")
    require(args.source_results == (here / "results/patch20_v8_seed42").resolve(), "The only control is completed V8.20tp")
    expected = {"seed": 42, "epochs": 100, "batch_size": 64, "lr": 3e-4, "weight_decay": .01,
                "patience": 12, "min_delta": .0001, "workers": 0, "threads": 8, "bootstrap": 1000}
    require(all(getattr(args, key) == value for key, value in expected.items()), "V9 must retain the authorized V8.20tp protocol")
    require(os.environ.get("SLURM_JOB_ID"), "A real Slurm GPU allocation is required")
    return args


def main():
    global helpers, canonical, read_json, write_json, utcnow, atomic_write
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", stream=sys.stdout)
    args = parse_args()
    here = Path(__file__).resolve().parent
    require(sha256(here / "cnn_transformer_nope.py") == HELPER_MODEL_SHA, "Frozen helper's model dependency changed")
    helpers = load_frozen_module(here / "train_cnn_transformer_nope.py", HELPER_SHA, "patch_v9_frozen_helpers")
    canonical, read_json, write_json = helpers.canonical, helpers.read_json, helpers.write_json
    utcnow, atomic_write = helpers.utcnow, helpers.atomic_write
    require(sha256(args.protocol_dir / "finalize_benchmark.py") == STATS_SHA, "Frozen final statistics source changed")
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    LOG.info("START_V9 variant=%s patch_points=%d time=%s command=%s trainer_sha256=%s model_sha256=%s helper_sha256=%s statistics_sha256=%s",
             args.model_name, args.patch_points, utcnow(), shlex.join(sys.argv), sha256(__file__), sha256(model_definition.__file__), HELPER_SHA, STATS_SHA)
    try:
        train_and_evaluate(args)
        report = formal_comparison(args)
        commit_metrics(args, report)
    except BaseException:
        LOG.exception("FAILED_V9 variant=%s time=%s exit_status=1", args.model_name, utcnow())
        raise
    LOG.info("END_V9 variant=%s time=%s exit_status=0", args.model_name, utcnow())


if __name__ == "__main__":
    main()
