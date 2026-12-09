#!/usr/bin/env python3
"""V1 Patch25 Transformer: frozen-checkpoint evaluation on three test cohorts.

The completed V1 training and its PTB-XL predictions are read-only inputs.
Only Chapman-Shaoxing and Georgia need new model inference. Existing committed
external caches are reused after interruption. The official full-metric report
is generated from those caches, using the same frozen cohort and statistics
implementations as the other benchmark experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import shlex
import sys
import time

# Read-only imports must not write __pycache__ into any completed experiment.
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader

MODEL_NAME = "patch25_v1_with_pe"
MODEL_LABEL = "V1 CNN Transformer: non-overlapping patches + PE"
CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
COHORT_NAMES = {"test": "PTB-XL test", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
FIGURES = ("macro_f1_comparison.png", "external_confusion_matrices.png", "calibration.png")
MODEL_SHA = "f44b9bfb01430bae49d285616c54040cc57b0b72e77942a5d84e94d48eee1540"
TRAINER_SHA = "1831819fbd8fdc724c0177607241d5b2d1ff7721125987e36746ab0965bc5f78"
CHECKPOINT_SHA = "f801fa7a02a18e205527a94ab73e046f514f53e76c8fc4f9df93de2559c1f3fe"
TRAINING_FINGERPRINT = "dbdb92c3f1d4d99d1617be1e132d4817636199b21f96d70e2567e04d6d3a3060"
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
STATS_SHA = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
LOG = logging.getLogger("evaluate_patch25_v1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_module(path, expected_sha, name):
    require(sha256(path) == expected_sha, "Frozen source changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot load pinned module: " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--label-dir", type=Path, default=here.parent / "1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--source-results", type=Path, default=here / "results/patch25_seed42")
    parser.add_argument("--output-dir", type=Path, default=here / "results/patch25_seed42/external_evaluation")
    parser.add_argument("--protocol-dir", type=Path, default=here.parent / "3_benchmarking")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--georgia-patient-map", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for key in ("data_dir", "label_dir", "source_results", "output_dir", "protocol_dir"):
        setattr(args, key, getattr(args, key).resolve())
    if args.georgia_patient_map:
        args.georgia_patient_map = args.georgia_patient_map.resolve()
    require(args.batch_size > 0 and args.workers >= 0 and args.threads > 0 and args.bootstrap >= 2,
            "Positive batch/thread settings and at least two bootstrap repetitions required")
    require(args.source_results == (here / "results/patch25_seed42").resolve(), "Only the completed V1 source is supported")
    require(args.output_dir == (args.source_results / "external_evaluation").resolve(), "Write only the V1 external_evaluation subdirectory")
    require(os.environ.get("SLURM_JOB_ID"), "A real Slurm GPU allocation is required")
    return args


def source_inputs(args, helpers):
    """Resolve and validate the real selected V1 checkpoint; never select again."""
    here, source = Path(__file__).resolve().parent, args.source_results
    paths = {name: source / name for name in ("config.json", "selection.json", "metrics.json", "best.pt",
             "heldout_evaluation.npz", "test_predictions.csv", "history.csv", "training_curves.png")}
    paths["model_source"] = here / "patch25_transformer.py"
    paths["training_source"] = here / "train_patch25_transformer.py"
    hashes = {name: sha256(path) for name, path in paths.items()}
    require(hashes["model_source"] == MODEL_SHA and hashes["training_source"] == TRAINER_SHA,
            "V1 frozen source differs from the completed experiment")
    require(hashes["best.pt"] == CHECKPOINT_SHA, "V1 selected checkpoint SHA256 changed")
    config, selection, metrics = (helpers.read_json(paths[name]) for name in ("config.json", "selection.json", "metrics.json"))
    require(config["run_fingerprint"] == selection["run_fingerprint"] == metrics["run_fingerprint"] == TRAINING_FINGERPRINT,
            "V1 source run identity changed")
    require(metrics.get("complete") is True and tuple(metrics.get("class_names", ())) == CLASSES,
            "V1 original evaluation is not complete or has different classes")
    require(config["model_code_sha256"] == MODEL_SHA and config["code_sha256"] == TRAINER_SHA,
            "V1 source configuration identifies different code")
    require(selection["best_epoch"] == metrics["best_epoch"] == 30 and
            selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == CHECKPOINT_SHA,
            "V1 validation-selected model changed")
    require(abs(selection["best_validation_macro_f1"] - .45822021169681193) < 1e-12,
            "V1 original validation selection value changed")
    require(metrics["parameter_count"] == 1252117 and metrics["epochs_completed"] == 42,
            "V1 source architecture/training completion changed")
    for name in ("device", "precision", "batch_size", "workers", "threads", "seed", "bootstrap"):
        require(config["training"][name] == getattr(args, name), "Evaluation changed original V1 setting: " + name)
    metadata, data_info = helpers.inspect_data(args.data_dir)
    require(config["data"]["stats_id"] == data_info["stats_id"] and
            config["data"]["split_hashes"] == data_info["split_hashes"], "V1 data normalization or split provenance changed")
    external = helpers.prepare_external(args, data_info["stats_id"])
    return {"paths": paths, "hashes": hashes, "config": config, "selection": selection,
            "metrics": metrics, "metadata": metadata, "data": data_info, "external": external}


def establish_output(args, helpers, source):
    here = Path(__file__).resolve().parent
    wrapper = here / "evaluate_patch25_transformer.slurm"
    require(wrapper.is_file(), "The reproducible Bash launcher is missing")
    identity = {"model": MODEL_NAME, "model_label": MODEL_LABEL, "code_sha256": sha256(__file__),
        "launcher_sha256": sha256(wrapper), "frozen_external_helper_sha256": HELPER_SHA,
        "frozen_helper_model_dependency_sha256": HELPER_MODEL_SHA, "statistical_source_sha256": STATS_SHA,
        "model_source_sha256": MODEL_SHA, "source_training_sha256": TRAINER_SHA,
        "source_training_run_fingerprint": TRAINING_FINGERPRINT,
        "source_checkpoint_path": str(source["paths"]["best.pt"]), "source_checkpoint_sha256": CHECKPOINT_SHA,
        "source_artifacts": {name: {"path": str(source["paths"][name]), "sha256": digest}
                             for name, digest in source["hashes"].items()},
        "training": dict(source["config"]["training"], selection="highest PTB-XL validation Macro-F1; frozen epoch 30"),
        "architecture": source["config"]["architecture"], "data": source["data"],
        "external": {name: {"metadata": entry["metadata"], "csv_sha256": entry["csv_sha256"], "audit": entry["audit"]}
                     for name, entry in source["external"].items()},
        "evaluation": {key: getattr(args, key) for key in ("device", "precision", "batch_size", "workers", "threads", "seed", "bootstrap")},
        "georgia_patient_map_sha256": sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
        "evaluation_only": True, "original_files_read_only": True,
        "internal_test_policy": "reuse saved V1 predictions; zero new PTB-XL model forward passes",
        "external_policy": "one committed prediction pass per external cohort; completed caches reused",
        "training_evidence_policy": "reference existing history.csv and training_curves.png without duplicating or modifying them",
        "report_scope": "single frozen V1 model across three test datasets; no paired-model, IG or subgroup analysis"}
    fingerprint = hashlib.sha256(helpers.canonical(identity).encode()).hexdigest()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        require(args.resume, "V1 external result directory already exists; use --resume")
        require(helpers.read_json(config_path)["run_fingerprint"] == fingerprint, "External evaluation identity changed")
    else:
        require(not any(output.iterdir()), "Nonempty V1 external output has no committed configuration")
        helpers.write_json(config_path, {**identity, "run_fingerprint": fingerprint,
            "started_at_utc": helpers.utcnow(), "command": shlex.join(sys.argv),
            "environment": helpers.environment(torch.device(args.device))})
    selection = {"best_epoch": 30, "best_validation_macro_f1": source["selection"]["best_validation_macro_f1"],
                 "best_checkpoint_sha256": CHECKPOINT_SHA, "run_fingerprint": fingerprint,
                 "source_training_run_fingerprint": TRAINING_FINGERPRINT}
    selection_path = output / "selection.json"
    if selection_path.exists():
        require(helpers.read_json(selection_path) == selection, "Frozen V1 evaluation selection changed")
    else:
        helpers.write_json(selection_path, selection)
    LOG.info("EVALUATION_FINGERPRINT=%s SOURCE_TRAINING_FINGERPRINT=%s CONFIG_SHA256=%s",
             fingerprint, TRAINING_FINGERPRINT, sha256(config_path))
    return selection


def import_internal_cache(args, helpers, source, selection):
    """Import exact probabilities and align identities, without reading test ECGs."""
    with np.load(source["paths"]["heldout_evaluation.npz"], allow_pickle=False) as archive:
        require(archive["checkpoint_sha256"].item() == CHECKPOINT_SHA, "V1 held-out cache belongs to another model")
        y, prob, loss = archive["y"].copy(), archive["probabilities"].copy(), float(archive["loss"])
    with source["paths"]["test_predictions.csv"].open(newline="") as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == len(y) == 1798, "V1 test cache row count differs")
    ids = np.array([row["record_id"] for row in records])
    patients = np.array([row["patient_id"] for row in records])
    labels = np.array([int(row["true_label"]) for row in records], dtype=np.int64)
    metadata = source["metadata"]["test"]
    require(np.array_equal(labels, y) and np.array_equal(ids, metadata["record_id"].astype(str)) and
            np.array_equal(patients, metadata["patient_id"].astype(str)), "V1 saved predictions and official test identifiers differ")
    primary = np.ones(len(y), dtype=bool)
    cache = args.output_dir / "test_predictions.npz"
    audit_path = args.output_dir / "evaluation.json"
    audit = helpers.read_json(audit_path) if audit_path.exists() else {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            require(archive["checkpoint_sha256"].item() == CHECKPOINT_SHA and
                    archive["run_fingerprint"].item() == selection["run_fingerprint"] and
                    np.array_equal(archive["y"], y) and np.array_equal(archive["probabilities"], prob) and
                    np.array_equal(archive["record_id"], metadata["record_id"]) and
                    np.array_equal(archive["groups"], metadata["patient_id"]) and np.array_equal(archive["primary"], primary),
                    "Imported V1 cache differs from the completed source test")
    else:
        require(audit.get("test", {}).get("status") != "completed", "Completed V1 imported cache missing; restore it")
        helpers.atomic_write(cache, lambda stream: np.savez_compressed(stream, y=y, probabilities=prob, loss=np.asarray(loss),
            record_id=metadata["record_id"], groups=metadata["patient_id"], primary=primary,
            checkpoint_sha256=np.asarray(CHECKPOINT_SHA), run_fingerprint=np.asarray(selection["run_fingerprint"]),
            source_cache_sha256=np.asarray(source["hashes"]["heldout_evaluation.npz"])))
    if "test" not in audit:
        audit["test"] = {"status": "completed", "checkpoint_sha256": CHECKPOINT_SHA,
            "source_training_run_fingerprint": TRAINING_FINGERPRINT, "source_cache_path": str(source["paths"]["heldout_evaluation.npz"]),
            "source_cache_sha256": source["hashes"]["heldout_evaluation.npz"],
            "policy": "import existing selected V1 checkpoint predictions; no new PTB-XL forward",
            "new_forward_passes": 0, "imported_at_utc": helpers.utcnow(), "attempts": []}
        helpers.write_json(audit_path, audit)
    else:
        require(audit["test"].get("status") == "completed" and audit["test"].get("checkpoint_sha256") == CHECKPOINT_SHA and
                audit["test"].get("source_cache_sha256") == source["hashes"]["heldout_evaluation.npz"] and
                audit["test"].get("new_forward_passes") == 0, "Imported V1 evaluation audit changed")
    LOG.info("V1_PTBXL_CACHE_IMPORTED records=%d new_forward_passes=0", len(y))
    return {"y": y, "probabilities": prob, "record_id": metadata["record_id"],
            "groups": metadata["patient_id"], "primary": primary,
            "unit": "patient (official PTB-XL patient_id)", "loss": loss}


def evaluate(args, helpers, source, selection):
    bundles = {"test": import_internal_cache(args, helpers, source, selection)}
    external = source["external"]
    model, device = None, torch.device(args.device)
    if any(not (args.output_dir / (cohort + "_predictions.npz")).exists() for cohort in external):
        # CUDA execution occurs only here for the authorized external predictions.
        definition = load_frozen_module(source["paths"]["model_source"], MODEL_SHA, "frozen_patch25_v1_model")
        helpers.seed_all(args.seed)
        model = definition.build_model().to(device)
        checkpoint = helpers.load_checkpoint(source["paths"]["best.pt"], device)
        require(checkpoint["run_fingerprint"] == TRAINING_FINGERPRINT and checkpoint["epoch"] == 30,
                "Selected V1 checkpoint embedded identity changed")
        model.load_state_dict(checkpoint["model"], strict=True)
        require(sum(parameter.numel() for parameter in model.parameters()) == 1252117,
                "V1 model parameter count changed")
        del checkpoint
        LOG.info("FROZEN_V1_LOADED best_epoch=30 checkpoint_sha256=%s", CHECKPOINT_SHA)
    common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
    for cohort, entry in external.items():
        cohort_path = args.output_dir / (cohort + "_cohort.json")
        cohort_record = {"audit": entry["audit"], "selected": entry["selected"], "excluded": entry["excluded"]}
        if cohort_path.exists():
            require(helpers.read_json(cohort_path) == json.loads(helpers.canonical(cohort_record)), "Frozen external cohort audit changed")
        else:
            helpers.write_json(cohort_path, cohort_record)
        LOG.info("V1_EXTERNAL_EVALUATION dataset=%s selected_records=%d primary_records=%d",
                 cohort, len(entry["selected"]), int(entry["primary"].sum()))
        y, prob = helpers.cache_evaluation(model,
            lambda entry=entry: DataLoader(helpers.ExternalDataset(args.data_dir, entry["source"], entry["selected"]),
                                           shuffle=False, **common),
            args.output_dir, cohort, selection, entry["record_id"], entry["groups"], entry["primary"], device, args.precision)
        expected_y = np.array([row["y"] for row in entry["selected"]], dtype=np.int64)
        require(np.array_equal(y, expected_y), "External prediction labels differ from the frozen cohort")
        bundles[cohort] = {"y": y, "probabilities": prob, "record_id": entry["record_id"],
                           "groups": entry["groups"], "primary": entry["primary"], "unit": entry["unit"]}
    del model
    return bundles


def validate_bundles(args, helpers, bundles, selection):
    audit = helpers.read_json(args.output_dir / "evaluation.json")
    for cohort, item in bundles.items():
        y, prob, ids, groups, mask = (item[key] for key in ("y", "probabilities", "record_id", "groups", "primary"))
        n = len(y)
        require(n > 0 and y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.isin(y, range(4)).all(), "Invalid cached labels")
        require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)) and
                np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid cached softmax predictions")
        require(ids.shape == groups.shape == mask.shape == (n,) and mask.dtype == np.bool_ and mask.any(), "Invalid cohort fields")
        require(len(np.unique(ids)) == n and all(str(value).strip() for value in ids), "Missing or duplicated record IDs")
        require(all(str(value).strip().lower() not in ("", "nan", "none", "null") for value in groups), "Invalid bootstrap group IDs")
        require(audit.get(cohort, {}).get("status") == "completed" and
                audit[cohort].get("checkpoint_sha256") == selection["best_checkpoint_sha256"], "Prediction cache is not a committed evaluation")
        if cohort == "test":
            require(n == 1798 and mask.all() and item["unit"].startswith("patient ("), "PTB-XL source protocol differs")
        elif cohort == "chapman_shaoxing":
            require(item["unit"].startswith("patient (") and len(np.unique(groups)) == n, "Shaoxing patient basis changed")
        elif not item["unit"].startswith("patient ("):
            require(np.array_equal(ids.astype(str), groups.astype(str)), "Georgia record-level grouping changed")


def formal_report(args, helpers, stats, bundles, selection, source):
    """One final table plus three PNGs, with all score intervals from fixed caches."""
    wrapper = Path(__file__).with_suffix(".slurm")
    hashes = {name: sha256(args.output_dir / name) for name in ("config.json", "selection.json")}
    hashes.update({cohort + "_predictions.npz": sha256(args.output_dir / (cohort + "_predictions.npz")) for cohort in COHORTS})
    provenance = {"evaluator_sha256": sha256(__file__), "launcher_sha256": sha256(wrapper),
        "helper_sha256": HELPER_SHA, "statistical_sha256": STATS_SHA, "source_checkpoint_sha256": CHECKPOINT_SHA,
        "source_training_fingerprint": TRAINING_FINGERPRINT, "evaluation_fingerprint": selection["run_fingerprint"],
        "inputs": hashes, "arguments": {"seed": args.seed, "bootstrap": args.bootstrap, "ci_quantiles": [.025, .975],
        "classes": list(CLASSES), "cohorts": list(COHORTS), "model": MODEL_NAME, "ece_bins": 15,
        "auprc": "one-vs-rest non-interpolated AP", "primary_policy": "committed primary masks; exclude all-zero source indicators"}}
    fingerprint = hashlib.sha256(helpers.canonical(provenance).encode()).hexdigest()
    LOG.info("V1_REPORT_FINGERPRINT=%s PROVENANCE=%s", fingerprint, helpers.canonical(provenance))
    reusable = stats.reusable_report(args.output_dir, fingerprint)
    metric_path = args.output_dir / "metrics.json"
    if metric_path.exists():
        previous = helpers.read_json(metric_path)
        require(previous.get("run_fingerprint") == selection["run_fingerprint"], "External metrics identity changed")
        if previous.get("complete") and reusable:
            require(previous.get("report_fingerprint") == fingerprint, "Completed V1 report identity changed")
            LOG.info("COMPLETE_V1_EXTERNAL identical committed sources reused; no statistics or inference repeated")
            return
    metrics = {**selection, "model": MODEL_NAME, "model_label": MODEL_LABEL, "complete": False,
        "class_names": list(CLASSES), "parameter_count": 1252117, "epochs_completed": source["metrics"]["epochs_completed"],
        "stopping_reason": source["metrics"]["stopping_reason"], "evaluation_only": True, "new_internal_forward_passes": 0,
        "train": source["metrics"]["train"], "validation": source["metrics"]["validation"],
        "training_history_path": str(source["paths"]["history.csv"]),
        "training_plot_path": str(source["paths"]["training_curves.png"]),
        "patient_level_ci_requirement_complete": bundles["georgia"]["unit"].startswith("patient ("),
        "report_fingerprint": fingerprint, "report_provenance": provenance,
        "ci_definition": "1000 fixed-model cluster bootstrap draws; percentile 2.5/97.5; not training-seed uncertainty"}
    for cohort, item in bundles.items():
        mask = item["primary"]
        metrics[cohort] = helpers.full_metrics(item["y"][mask], item["probabilities"][mask])
        metrics[cohort]["bootstrap_unit"] = item["unit"]
        if cohort == "test":
            metrics[cohort]["loss"] = item["loss"]
        else:
            metrics[cohort]["cohort"] = source["external"][cohort]["audit"]
        if not mask.all():
            metrics[cohort]["frozen_csv_labels_sensitivity_including_zero_indicators"] = helpers.full_metrics(item["y"], item["probabilities"])
    # Persist points as incomplete; only a committed table and all PNGs permit complete=true.
    helpers.write_json(metric_path, metrics)
    if reusable:
        # Atomic table survived interruption immediately before the metrics commit.
        with (args.output_dir / "performance_table.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        attach_intervals(metrics, rows)
        metrics.update(complete=True, completed_at_utc=helpers.utcnow(), report_recovered_from_committed_table=True)
        helpers.write_json(metric_path, metrics)
        LOG.info("COMPLETE_V1_EXTERNAL recovered committed table/figures; no bootstrap or inference repeated")
        return

    rows, plots = [], {}
    for cohort_index, cohort in enumerate(COHORTS):
        item = bundles[cohort]
        analyses = [("primary", item["primary"], args.seed + 10000 + cohort_index)]
        if not item["primary"].all():
            analyses.append(("frozen_csv_sensitivity_including_zero_indicators", np.ones(len(item["y"]), dtype=bool),
                             args.seed + 20000 + cohort_index))
        for analysis, mask, seed in analyses:
            y, prob, groups = item["y"][mask], item["probabilities"][mask], item["groups"][mask]
            unique, inverse = np.unique(groups, return_inverse=True)
            require(len(unique) >= 2, "At least two bootstrap units are required")
            engine = stats.MetricEngine(y, prob)
            estimates, cm = engine.evaluate(np.ones(len(y)))
            samples = np.empty((args.bootstrap, len(stats.METRIC_KEYS)))
            rng, started = np.random.default_rng(seed), time.monotonic()
            LOG.info("V1_BOOTSTRAP_START dataset=%s analysis=%s records=%d units=%d unit=%s repetitions=%d seed=%d",
                     cohort, analysis, len(y), len(unique), item["unit"], args.bootstrap, seed)
            for draw in range(args.bootstrap):
                multiplicity = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
                samples[draw], _ = engine.evaluate(multiplicity[inverse])
                if (draw + 1) % 100 == 0 or draw + 1 == args.bootstrap:
                    LOG.info("V1_BOOTSTRAP_PROGRESS dataset=%s analysis=%s draw=%d/%d seconds=%.1f",
                             cohort, analysis, draw + 1, args.bootstrap, time.monotonic() - started)
            patient_level = item["unit"].startswith("patient (")
            common = {"model": MODEL_NAME, "dataset": cohort, "analysis": analysis, "subgroup": "all",
                "bootstrap_unit": item["unit"], "n_records": len(y), "n_patients": len(unique) if patient_level else "",
                "n_bootstrap_units": len(unique), "patient_level_ci_requirement_complete": patient_level,
                "bootstrap_seed": seed, "bootstrap_repetitions": args.bootstrap, "ci_level": .95,
                "ci_method": "cluster percentile; 2.5/97.5; all records of sampled unit retained",
                "metric_definition": "four fixed classes; zero-division P/R/F1=0; OVR AUROC/AP undefined without both classes; non-interpolated AP; top-label ECE with 15 equal-width bins"}
            intervals = []
            for index, (class_name, metric) in enumerate(stats.METRIC_KEYS):
                low, high, valid = stats.interval(samples[:, index])
                intervals.append((low, high))
                rows.append({**common, "class": class_name, "metric": metric, "estimate": stats.value_or_blank(estimates[index]),
                             "ci_low": low, "ci_high": high, "n_valid_bootstrap": valid})
                if valid < args.bootstrap:
                    LOG.warning("V1_UNDEFINED_REPLICATES dataset=%s analysis=%s class=%s metric=%s valid=%d/%d",
                                cohort, analysis, class_name, metric, valid, args.bootstrap)
            for index, class_name in enumerate(CLASSES):
                rows.append({**common, "class": class_name, "metric": "support", "estimate": int(cm[index].sum()),
                             "ci_low": "", "ci_high": "", "n_valid_bootstrap": "", "ci_method": "not applicable: descriptive count"})
            if analysis == "primary":
                plots[cohort] = {"engine": engine, "estimate": estimates, "cm": cm, "intervals": intervals}
    plot_final(args, helpers, stats, plots, fingerprint, metrics["patient_level_ci_requirement_complete"])
    figure_hashes = {filename: sha256(args.output_dir / filename) for filename in FIGURES}
    metadata = {"report_fingerprint": fingerprint, "report_status": "complete", "report_row_count": len(rows),
                "figure_sha256": helpers.canonical(figure_hashes),
                "report_scope": "V1 frozen checkpoint; three test datasets; no training, internal inference, paired comparison, IG or subgroup analysis"}
    columns = ("model", "dataset", "analysis", "subgroup", "class", "metric", "estimate", "ci_low", "ci_high",
               "bootstrap_unit", "n_records", "n_patients", "n_bootstrap_units", "n_valid_bootstrap",
               "patient_level_ci_requirement_complete", "bootstrap_seed", "bootstrap_repetitions", "ci_level",
               "ci_method", "metric_definition") + tuple(metadata)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, **metadata})
    helpers.atomic_write(args.output_dir / "performance_table.csv", lambda handle: handle.write(stream.getvalue().encode()))
    attach_intervals(metrics, rows)
    metrics.update(complete=True, completed_at_utc=helpers.utcnow(), figure_sha256=figure_hashes,
                   performance_table_sha256=sha256(args.output_dir / "performance_table.csv"))
    helpers.write_json(metric_path, metrics)
    LOG.info("COMPLETE_V1_EXTERNAL test_macro_f1=%.6f Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f patient_level_ci_requirement_complete=%s",
             metrics["test"]["macro_f1"], metrics["chapman_shaoxing"]["macro_f1"], metrics["georgia"]["macro_f1"],
             metrics["patient_level_ci_requirement_complete"])


def attach_intervals(metrics, rows):
    """Expose every tabulated interval in the final JSON without recalculating it."""
    for row in rows:
        if row["metric"] == "support":
            continue
        entry = metrics[row["dataset"]]
        if row["analysis"] != "primary":
            entry = entry["frozen_csv_labels_sensitivity_including_zero_indicators"]
        bootstrap = entry.setdefault("bootstrap_95ci", {"confidence": .95, "unit": row["bootstrap_unit"],
            "repetitions": int(row["bootstrap_repetitions"]), "seed": int(row["bootstrap_seed"]),
            "groups": int(row["n_bootstrap_units"]), "method": "cluster percentile; all records of sampled unit retained",
            "intervals": {}, "per_class": {}})
        destination = bootstrap["intervals"] if row["class"] == "all" else bootstrap["per_class"].setdefault(row["class"], {})
        destination[row["metric"]] = {"low": float(row["ci_low"]) if row["ci_low"] != "" else None,
            "high": float(row["ci_high"]) if row["ci_high"] != "" else None, "valid_repetitions": int(row["n_valid_bootstrap"])}


def plot_final(args, helpers, stats, plots, fingerprint, georgia_patient):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    note = "95% patient-cluster bootstrap intervals; fixed trained model, one training seed."
    if not georgia_patient:
        note = "95% bootstrap: PTB-XL/Shaoxing patient-level; Georgia RECORD-level (patient mapping unavailable)."
    f1_index = stats.METRIC_KEYS.index(("all", "macro_f1"))
    ece_index = stats.METRIC_KEYS.index(("all", "ece"))
    figure, ax = plt.subplots(figsize=(10.7, 5.5))
    x = np.arange(3)
    values = [plots[cohort]["estimate"][f1_index] for cohort in COHORTS]
    ax.bar(x, values, width=.5, color="#0072B2")
    for center, cohort, value in zip(x, COHORTS, values):
        low, high = plots[cohort]["intervals"][f1_index]
        if low != "" and high != "":
            ax.vlines(center, low, high, color="black", linewidth=1.2)
            ax.hlines([low, high], center-.05, center+.05, color="black", linewidth=1.2)
        ax.text(center, max(value, high if high != "" else value)+.025, "%.3f" % value, ha="center")
    ax.set(xticks=x, xticklabels=[COHORT_NAMES[cohort] for cohort in COHORTS], ylim=(0, 1.07),
           ylabel="Macro-F1", title=MODEL_LABEL)
    ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, 1))
    stats.atomic_figure(figure, args.output_dir / FIGURES[0], fingerprint); plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), constrained_layout=True)
    for ax, cohort in zip(axes, COHORTS[1:]):
        cm = plots[cohort]["cm"]
        supports = cm.sum(1)
        normalized = np.divide(cm, supports[:, None], out=np.zeros_like(cm), where=supports[:, None] > 0)
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES,
            yticklabels=["%s (n=%d)" % (name, support) for name, support in zip(CLASSES, supports)],
            xlabel="Predicted class", ylabel="True class", title=COHORT_NAMES[cohort])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, "%.1f%%\n(n=%d)" % (100*normalized[i, j], cm[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if normalized[i, j] > .55 else "black")
    figure.colorbar(image, ax=axes, label="Fraction within true class", shrink=.75)
    figure.suptitle("V1 external confusion matrices: row normalized; primary cohorts")
    stats.atomic_figure(figure, args.output_dir / FIGURES[1], fingerprint); plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, cohort in zip(axes, COHORTS):
        entry = plots[cohort]
        confidence, accuracy, count = entry["engine"].calibration()
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot(confidence, accuracy, color="#0072B2", alpha=.7)
        ax.scatter(confidence, accuracy, s=20+80*count/count.max(), color="#0072B2")
        low, high = entry["intervals"][ece_index]
        ci = "[%.3f, %.3f]" % (low, high) if low != "" and high != "" else "undefined"
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
               title="%s\nECE %.3f; 95%% CI %s" % (COHORT_NAMES[cohort], entry["estimate"][ece_index], ci))
        ax.grid(alpha=.2)
    figure.suptitle("V1 calibration: uncalibrated softmax, 15 equal-width bins; marker size shows bin count")
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .08, 1, .92))
    stats.atomic_figure(figure, args.output_dir / FIGURES[2], fingerprint); plt.close(figure)
    LOG.info("V1_FINAL_PLOTS matplotlib=%s", matplotlib.__version__)


def main():
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", stream=sys.stdout)
    args = parse_args()
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    here = Path(__file__).resolve().parent
    LOG.info("START_V1_EXTERNAL command=%s evaluator_sha256=%s job_id=%s step_id=%s", shlex.join(sys.argv),
             sha256(__file__), os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID"))
    try:
        require(sha256(here / "cnn_transformer_nope.py") == HELPER_MODEL_SHA,
                "Frozen external helper's import dependency changed")
        helpers = load_frozen_module(here / "train_cnn_transformer_nope.py", HELPER_SHA, "frozen_ecg_external_helpers")
        stats = load_frozen_module(args.protocol_dir / "finalize_benchmark.py", STATS_SHA, "frozen_ecg_final_statistics")
        source = source_inputs(args, helpers)
        selection = establish_output(args, helpers, source)
        bundles = evaluate(args, helpers, source, selection)
        validate_bundles(args, helpers, bundles, selection)
        formal_report(args, helpers, stats, bundles, selection, source)
    except BaseException:
        LOG.exception("FAILED_V1_EXTERNAL exit_status=1")
        raise
    LOG.info("END_V1_EXTERNAL exit_status=0")


if __name__ == "__main__":
    main()
