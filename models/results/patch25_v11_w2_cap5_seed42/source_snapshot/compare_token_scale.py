#!/usr/bin/env python3
"""Compare frozen TASF, V7/V0 or baseline predictions on matched tests.

No model import, training, inference, waveform reads, or changes to baseline reports.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np

from finalize_benchmark import (
    CLASSES, COHORTS, COHORT_NAMES, MODEL_DIRS, canonical,
    load_completed_results, read_json, require, sha256,
)

LOG = logging.getLogger("compare_token_scale")
MODELS = ("token_scale", "bilstm", "resnet")
NAMES = {"token_scale": "TASF-Transformer", "bilstm": "BiLSTM", "resnet": "ResNet"}
COUNTS = {"test": 1798, "chapman_shaoxing": 8795, "georgia": 8486}
PREFIX = "token_scale_macro_f1"


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def stats_ids(value):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "stats_id":
                found.append(str(item))
            else:
                found.extend(stats_ids(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(stats_ids(item))
    return sorted(set(found))


def clean_strings(values, name):
    result = values.astype(str)
    require(result.ndim == 1 and all(value.strip() and value.strip().lower() not in
            ("nan", "none", "null") for value in result), "Invalid " + name)
    return result


def load_transformer(evaluation, hashes):
    require(evaluation.parent.name == "evaluations", "Use the explicit frozen run/evaluations/<run> directory")
    training = evaluation.parent.parent
    paths = [training / name for name in ("config.json", "selection.json", "best.pt", "source_snapshot.py")]
    paths += [evaluation / name for name in ("evaluation.json", "metrics.json")]
    for path in paths:
        require(path.is_file(), "Required Transformer artifact absent: " + str(path))
        hashes[str(path)] = sha256(path)
    config, selection = read_json(training / "config.json"), read_json(training / "selection.json")
    audit, metrics = read_json(evaluation / "evaluation.json"), read_json(evaluation / "metrics.json")
    require(selection.get("frozen") is True and selection["config_fingerprint"] == fingerprint(config),
            "Transformer selection/config fingerprint mismatch")
    require(selection["data_fingerprint"] == fingerprint(config["data"]), "Transformer data fingerprint mismatch")
    require(selection["checkpoint"] == "best.pt" and selection["checkpoint_sha256"] == hashes[str(training / "best.pt")],
            "Transformer frozen checkpoint mismatch")
    require(config["source_sha256"] == selection["source_sha256"] == hashes[str(training / "source_snapshot.py")],
            "Transformer source snapshot mismatch")
    require(config["architecture"]["classes"] == list(CLASSES), "Transformer class order changed")
    require(audit["selection"] == selection and set(audit["cohorts"]) == set(COHORTS),
            "Transformer evaluation does not identify this selection and all three test cohorts")
    require(metrics.get("complete") is True and set(metrics["cohorts"]) == set(COHORTS),
            "Transformer evaluation is incomplete")
    result = {}
    for cohort in COHORTS:
        path = evaluation / (cohort + "_predictions.npz")
        metric_path = evaluation / (cohort + "_metrics.json")
        for source in (path, metric_path):
            require(source.is_file(), "Missing completed Transformer output: " + str(source))
            hashes[str(source)] = sha256(source)
        require(read_json(metric_path) == metrics["cohorts"][cohort], "Transformer metrics copies disagree")
        with np.load(path, allow_pickle=False) as cache:
            item = {key: cache[key].copy() for key in
                    ("record_id", "groups", "y", "prediction", "probabilities", "class_names")}
        n = len(item["y"])
        require(n == COUNTS[cohort] == metrics["cohorts"][cohort]["n_records"], "Transformer cohort size changed: " + cohort)
        require(tuple(item["class_names"].astype(str)) == CLASSES, "Transformer prediction class order changed")
        y, prob, pred = item["y"], item["probabilities"], item["prediction"]
        require(y.shape == pred.shape == (n,) and np.issubdtype(y.dtype, np.integer)
                and np.issubdtype(pred.dtype, np.integer) and np.all((0 <= y) & (y < 4)), "Invalid Transformer targets")
        require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((0 <= prob) & (prob <= 1))
                and np.allclose(prob.sum(1), 1, atol=1e-5) and np.array_equal(pred, prob.argmax(1)),
                "Invalid Transformer probabilities/prediction")
        for field in ("record_id", "groups"):
            item[field] = clean_strings(item[field], "Transformer " + field)
            require(item[field].shape == (n,), "Transformer identifier count mismatch")
        require(len(np.unique(item["record_id"])) == n, "Duplicate Transformer record IDs")
        item["metrics"] = metrics["cohorts"][cohort]
        result[cohort] = item
    return result, {"training_directory": str(training), "evaluation_directory": str(evaluation),
                    "selection": selection, "normalization_stats_ids": stats_ids(config),
                    "architecture": config["architecture"], "optimization": config["optimization"],
                    "training_seed": config["optimization"]["seed"], "evaluation_finished_at": metrics["finished_at"]}


def checked_hash(path, hashes, expected=None):
    path = Path(path)
    require(path.is_file(), "Required provenance artifact absent: " + str(path))
    digest = sha256(path)
    require(expected is None or digest == expected, "Provenance SHA256 mismatch: " + str(path))
    hashes[str(path)] = digest
    return digest


def load_legacy_transformer(root, model, hashes):
    """Read V7 or the original V0's PE-control evaluation; never load weights."""
    config, selection, metrics, audit = (read_json(root / name) for name in
                                        ("config.json", "selection.json", "metrics.json", "evaluation.json"))
    for name in ("config.json", "selection.json", "metrics.json", "evaluation.json"):
        checked_hash(root / name, hashes)
    expected_model = {"v7": "patch25_v7", "v0": "cnn_transformer_pe_control"}[model]
    require(config["model"] == metrics["model"] == expected_model and metrics.get("complete") is True,
            "Wrong or incomplete frozen model: " + model)
    require(tuple(metrics["class_names"]) == CLASSES, "Legacy class order mismatch: " + model)
    run_id, checkpoint = selection["run_fingerprint"], selection["best_checkpoint_sha256"]
    require(config["run_fingerprint"] == metrics["run_fingerprint"] == run_id
            and metrics["best_checkpoint_sha256"] == checkpoint
            and metrics["best_epoch"] == selection["best_epoch"], "Legacy selection identity mismatch: " + model)
    require(config["training"]["selection"] == "highest validation Macro-F1, earlier on ties",
            "Unexpected legacy selection rule")
    trainer = Path(shlex.split(config["command"])[0])
    checked_hash(trainer, hashes, config["code_sha256"])
    source_config = None
    if model == "v7":
        require(config.get("augmentation") is None and config["architecture"]["variant"] == "patch25_v7",
                "Expected original V7 without Gaussian augmentation")
        checked_hash(root / "best.pt", hashes, checkpoint)
        checked_hash(root.parents[1] / "patch25_transformer_v7.py", hashes, config["model_code_sha256"])
    else:
        require(config.get("evaluation_only") is True, "V0 must reuse the original frozen training run")
        source_checkpoint = Path(config["source_checkpoint_path"])
        checked_hash(source_checkpoint, hashes, checkpoint)
        require(config["source_checkpoint_sha256"] == checkpoint, "V0 source checkpoint differs")
        source_root = source_checkpoint.parent
        for name, key in (("config.json", "source_config_sha256"), ("selection.json", "source_selection_sha256"),
                          ("history.csv", "source_history_sha256"), ("heldout_evaluation.npz", "source_test_cache_sha256"),
                          ("test_predictions.csv", "source_test_predictions_sha256")):
            checked_hash(source_root / name, hashes, config[key])
        source_config, source_selection = read_json(source_root / "config.json"), read_json(source_root / "selection.json")
        require(source_config["run_fingerprint"] == source_selection["run_fingerprint"] == config["source_training_run_fingerprint"]
                and source_selection["best_checkpoint_sha256"] == checkpoint
                and source_selection["best_epoch"] == selection["best_epoch"]
                and source_selection["best_validation_macro_f1"] == selection["best_validation_macro_f1"],
                "V0 original training/selection identity differs")
        require(source_config["architecture"] == config["architecture"], "V0 source architecture differs")
        checked_hash(source_config["reference_path"], hashes, source_config["reference_sha256"])
        require(source_config["reference_sha256"] == config["reference_sha256"], "V0 model source differs")
        checked_hash(Path(shlex.split(source_config["command"])[0]), hashes, source_config["code_sha256"])
        require(audit["test"]["source_cache_sha256"] == config["source_test_cache_sha256"]
                and audit["test"]["source_run_fingerprint"] == config["source_training_run_fingerprint"]
                and audit["test"]["new_forward_passes"] == 0, "V0 internal prediction import provenance differs")
    result = {}
    for cohort in COHORTS:
        path = root / (cohort + "_predictions.npz")
        checked_hash(path, hashes)
        require(audit[cohort]["status"] == "completed" and audit[cohort]["checkpoint_sha256"] == checkpoint,
                "Incomplete legacy cohort evaluation: " + model + "/" + cohort)
        with np.load(path, allow_pickle=False) as cache:
            require(str(cache["run_fingerprint"].item()) == run_id
                    and str(cache["checkpoint_sha256"].item()) == checkpoint, "Legacy prediction identity mismatch")
            item = {key: cache[key].copy() for key in ("y", "probabilities", "record_id", "groups", "primary")}
            if model == "v0" and cohort == "test":
                require(str(cache["source_cache_sha256"].item()) == config["source_test_cache_sha256"],
                        "V0 repackaged prediction source differs")
        y, prob, primary = item["y"], item["probabilities"], item["primary"]
        n = len(y)
        require(y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.all((0 <= y) & (y < 4)),
                "Invalid legacy targets")
        require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((0 <= prob) & (prob <= 1))
                and np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid legacy probabilities")
        require(primary.shape == (n,) and primary.dtype == np.bool_
                and int(primary.sum()) == COUNTS[cohort] == metrics[cohort]["n_records"], "Legacy primary cohort differs")
        require(n == (8544 if cohort == "georgia" else COUNTS[cohort]), "Legacy full cohort count differs")
        for key in ("record_id", "groups"):
            strings = clean_strings(item[key], model + " " + key)
            require(strings.shape == (n,), "Legacy identifier count mismatch")
            if key == "record_id":
                item[key] = strings
        require(len(np.unique(item["record_id"])) == n, "Duplicate legacy record IDs")
        unit = metrics[cohort]["bootstrap_95ci"]["unit"]
        if cohort == "test":
            require(primary.all() and unit.startswith("patient (")
                    and len(np.unique(item["groups"])) == 1604, "PTB-XL patient provenance differs")
        elif cohort == "chapman_shaoxing":
            require(primary.all() and unit.startswith("patient (")
                    and len(np.unique(item["groups"])) == n, "Chapman patient provenance differs")
        else:
            require(unit.startswith("record") and np.array_equal(item["groups"], item["record_id"]),
                    "Georgia record-level provenance differs")
        item["unit"] = unit
        result[cohort] = item
    if model == "v0":
        with np.load(source_root / "heldout_evaluation.npz", allow_pickle=False) as original:
            require(str(original["checkpoint_sha256"].item()) == checkpoint
                    and np.array_equal(original["y"], result["test"]["y"])
                    and np.array_equal(original["probabilities"], result["test"]["probabilities"]),
                    "V0 frozen internal predictions changed during repackaging")
        with (source_root / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
            original_rows = list(csv.DictReader(stream))
        for field, original_field in (("record_id", "record_id"), ("groups", "patient_id")):
            require(np.array_equal(result["test"][field], [row[original_field] for row in original_rows]),
                    "V0 imported record/patient mapping differs from original predictions")
        require(np.array_equal(result["test"]["y"], [int(row["true_label"]) for row in original_rows]),
                "V0 imported label mapping differs from original predictions")
    return result, metrics, config, {"directory": str(root), "selection": selection,
                                    "architecture": config["architecture"], "training": config["training"],
                                    "original_training_config": source_config,
                                    "parameter_count": metrics["parameter_count"],
                                    "normalization_stats_ids": stats_ids(config),
                                    "evaluation_finished_at": metrics["completed_at_utc"]}


def macro_f1(indices, weights=None):
    cm = np.bincount(indices, weights=weights, minlength=16).reshape(4, 4)
    denominator = cm.sum(0) + cm.sum(1)
    return float(np.divide(2 * cm.diagonal(), denominator, out=np.zeros(4), where=denominator > 0).mean())


def compare_cohort(cohort, bundles, transformers, baseline_metrics, repetitions, seed, models,
                   anchor="resnet", all_pairs=False):
    first = bundles[anchor][cohort]
    mask = first["primary"]
    ids = clean_strings(first["record_id"][mask], "baseline record IDs")
    raw_groups = first["groups"][mask]
    groups = clean_strings(raw_groups, "baseline groups")
    y = first["y"][mask]
    require(len(ids) == COUNTS[cohort] and len(np.unique(ids)) == len(ids), "Primary baseline cohort changed")
    unit = first["unit"]
    predictions = {model: bundles[model][cohort]["probabilities"][mask].argmax(1) for model in bundles}
    stored = {model: baseline_metrics[model][cohort]["macro_f1"] for model in bundles}
    transformer_order_matches = {}
    for model, transformer in transformers.items():
        other = transformer[cohort]
        lookup = {record: index for index, record in enumerate(other["record_id"])}
        identity = model + "/" + cohort
        require(set(ids) == set(lookup), "Unmatched exact record IDs for " + identity)
        order = np.asarray([lookup[record] for record in ids])
        require(np.array_equal(y, other["y"][order]), "True labels differ after exact ID alignment: " + identity)
        require(np.array_equal(groups, other["groups"][order]), "Patient/group IDs differ after exact ID alignment: " + identity)
        other_unit = other["metrics"]["bootstrap_95ci"]["unit"]
        require(unit.startswith("patient (") == other_unit.startswith("patient ("), "Bootstrap unit provenance differs: " + identity)
        predictions[model] = other["prediction"][order]
        stored[model] = other["metrics"]["macro_f1"]
        transformer_order_matches[model] = bool(np.array_equal(order, np.arange(len(order))))
    indices = {model: 4 * y + predictions[model] for model in models}
    points = {model: macro_f1(indices[model]) for model in models}
    for model in models:
        require(np.isclose(points[model], stored[model], rtol=0, atol=1e-12),
                "Recomputed point estimate differs from frozen metrics: %s/%s" % (model, cohort))
    # Preserve the baseline cache dtype/order so its existing seed convention
    # remains unchanged (numeric IDs must not be sorted lexicographically).
    unique, inverse = np.unique(raw_groups, return_inverse=True)
    n_groups = len(unique)
    require(n_groups >= 2, "Too few bootstrap groups")
    rng = np.random.default_rng(seed)
    draws = np.empty((repetitions, len(models)))
    LOG.info("BOOTSTRAP_START cohort=%s records=%d groups=%d seed=%d repetitions=%d", cohort, len(y), n_groups, seed, repetitions)
    for draw in range(repetitions):
        multiplicity = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        weights = multiplicity[inverse]
        for column, model in enumerate(models):
            draws[draw, column] = macro_f1(indices[model], weights)
        if (draw + 1) % 100 == 0 or draw + 1 == repetitions:
            LOG.info("BOOTSTRAP_PROGRESS cohort=%s draw=%d/%d", cohort, draw + 1, repetitions)
    common = {"dataset": cohort, "analysis": "primary", "n_records": len(y), "n_bootstrap_units": n_groups,
              "bootstrap_unit": unit, "bootstrap_seed": seed, "bootstrap_repetitions": repetitions,
              "ci_level": 0.95, "ci_method": "paired group percentile bootstrap; identical draws across all models"}
    rows = []
    for column, model in enumerate(models):
        lo, hi = np.percentile(draws[:, column], [2.5, 97.5])
        rows.append({**common, "row_type": "model", "model": model, "comparator": "", "metric": "macro_f1",
                     "estimate": points[model], "ci_low": float(lo), "ci_high": float(hi)})
    target_model = models[0]
    pairs = itertools.combinations(models, 2) if all_pairs else ((target_model, model) for model in models[1:])
    for left, right in pairs:
        delta = draws[:, models.index(left)] - draws[:, models.index(right)]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rows.append({**common, "row_type": "paired_difference", "model": left, "comparator": right,
                     "metric": "macro_f1_difference", "estimate": points[left] - points[right],
                     "ci_low": float(lo), "ci_high": float(hi)})
    audit = {"n_records": len(y), "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=4).tolist())),
             "n_bootstrap_units": n_groups, "bootstrap_unit": unit, "baseline_full_records": len(mask),
             "baseline_excluded_nonprimary": int((~mask).sum()), "alignment": "exact unique record_id strings; targets and groups equal",
             "transformer_order_already_matches": transformer_order_matches[target_model],
             "transformer_orders_already_match": transformer_order_matches,
             "bootstrap_group_order": "np.unique on original baseline group dtype " + str(raw_groups.dtype),
             "stored_point_estimates_verified": True,
             "aligned_record_id_sha256": fingerprint(ids.tolist()), "aligned_group_sha256": fingerprint(groups.tolist())}
    return rows, audit


def plot(rows, output, prefix, models, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"token_scale_cls": "#009E73", "token_scale": "#7B3294", "bilstm": "#D55E00", "resnet": "#0072B2",
              "v7": "#0072B2", "v0": "#D55E00"}
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.6 + .45 * (len(models) - 3)), sharex=True, sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        for position, model in enumerate(models):
            row = next(row for row in rows if row["dataset"] == cohort and row["row_type"] == "model" and row["model"] == model)
            value, lo, hi = row["estimate"], row["ci_low"], row["ci_high"]
            ax.hlines(position, lo, hi, color=colors[model], linewidth=2)
            ax.vlines([lo, hi], position - .06, position + .06, color=colors[model], linewidth=1)
            ax.plot(value, position, "o", color=colors[model], markersize=6)
            ax.text(value, position - .20, "%.3f [%.3f, %.3f]" % (value, lo, hi), ha="center", fontsize=8)
        ax.set(title=COHORT_NAMES[cohort] + " (n=%s)" % format(COUNTS[cohort], ","),
               xlim=(0, 1), ylim=(len(models) - .5, -.65), xlabel="Macro-F1", yticks=range(len(models)), yticklabels=[names[model] for model in models])
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Current CLS, V7 and V0 on identical primary test cohorts" if "v7" in models else
                   "Exploratory CLS comparison on identical primary test cohorts" if "token_scale_cls" in models
                   else "Frozen models on identical primary test cohorts", fontsize=12)
    figure.text(.5, .03, "95% bootstrap CI: patient-level for PTB-XL / Chapman-Shaoxing; record-level for Georgia.\n"
                "One training seed; intervals do not measure variation across training runs.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .13, 1, .96))
    for suffix in ("png", "pdf"):
        figure.savefig(output / (prefix + "." + suffix), dpi=200, bbox_inches="tight")
    plt.close(figure)
    return matplotlib.__version__


def compare_current_v7_v0(args, started, project, evaluation, output, prefix):
    models = ("token_scale_cls", "v7", "v0")
    names = {"token_scale_cls": args.transformer_label or "Current TASF + CLS", "v7": "V7 CNN-Transformer",
             "v0": "V0 CNN-Transformer"}
    hashes = {}
    current, current_audit = load_transformer(evaluation, hashes)
    architecture = current_audit["architecture"]
    require(architecture.get("readout") == "cls" and architecture["pooling"] == "cls_attention_pooling_after_scale_fusion"
            and architecture["position"] == "fixed_sinusoidal", "Current model must be the frozen CLS variant")
    current_config = read_json(evaluation.parent.parent / "config.json")
    bundles, metrics, configs, model_audits = {}, {}, {}, {"token_scale_cls": current_audit}
    for model, root in (("v7", args.v7_results.resolve()), ("v0", args.v0_results.resolve())):
        bundles[model], metrics[model], configs[model], model_audits[model] = load_legacy_transformer(root, model, hashes)
        legacy = configs[model]
        require(stats_ids(legacy) == current_audit["normalization_stats_ids"]
                and current_audit["normalization_stats_ids"], "Normalization statistics differ: " + model)
        internal = current_config["data"]["internal"]
        require(internal["manifest_sha256"] == legacy["data"]["manifest_sha256"], "Internal data manifest differs")
        require({key: value["manifest_npz_sha256"] for key, value in internal["splits"].items()}
                == legacy["data"]["split_hashes"], "Frozen training/validation/test split hashes differ")
        for cohort in COHORTS[1:]:
            external, old_external = current_config["data"]["external"][cohort], legacy["external"][cohort]
            require(external["manifest_sha256"] == old_external["metadata"]["manifest.json"]
                    and external["records_sha256"] == old_external["metadata"]["records.jsonl"],
                    "External data provenance differs: " + cohort)
    alignment = {}
    for cohort in COHORTS:
        first, other = bundles["v7"][cohort], bundles["v0"][cohort]
        lookup = {record: index for index, record in enumerate(other["record_id"])}
        require(set(first["record_id"]) == set(lookup), "V0/V7 full record cohorts differ")
        order = np.asarray([lookup[record] for record in first["record_id"]])
        for key in ("record_id", "groups", "primary", "y"):
            require(np.array_equal(first[key], other[key][order]), "V0/V7 aligned " + key + " differ")
        require(first["unit"] == other["unit"], "V0/V7 bootstrap provenance differs")
        for key in ("record_id", "groups", "primary", "y", "probabilities"):
            other[key] = other[key][order]
        alignment[cohort] = {"v0_order_already_matches_v7": bool(np.array_equal(order, np.arange(len(order)))),
                             "full_primary_masks_equal": True}
    rows, audits = [], {}
    for index, cohort in enumerate(COHORTS):
        current_rows, audits[cohort] = compare_cohort(cohort, bundles, {"token_scale_cls": current}, metrics,
                                                    args.bootstrap, args.seed + 10000 + index, models,
                                                    anchor="v7", all_pairs=True)
        audits[cohort].update(alignment[cohort])
        audits[cohort]["cache_anchor"] = "v7"
        rows.extend(current_rows)
    require(len(rows) == 18 and sum(row["row_type"] == "model" for row in rows) == 9,
            "Expected nine model estimates and nine paired differences")
    destinations = [output / (prefix + "." + suffix) for suffix in ("csv", "json", "png", "pdf")]
    with destinations[0].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matplotlib_version = plot(rows, output, prefix, models, names)
    metadata = {"complete": True, "started_at": started, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "command": shlex.join(sys.argv), "environment": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib_version},
                "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID"),
                "source_sha256": sha256(__file__), "wrapper_sha256": sha256(Path(__file__).with_suffix(".sh")),
                "baseline_loader_sha256": sha256(Path(__file__).with_name("finalize_benchmark.py")),
                "input_sha256": hashes, "model_order": list(models), "model_names": names, "models": model_audits,
                "variant": args.variant, "output_prefix": prefix, "cohorts": audits, "class_order": list(CLASSES),
                "metric_definition": "mean F1 over four fixed classes; zero-division F1=0; prediction=argmax frozen softmax",
                "bootstrap": {"repetitions": args.bootstrap, "seed": args.seed, "cohort_seed_rule": "seed + 10000 + cohort index",
                              "shared_draws_across_all_models": True, "all_records_of_sampled_group_retained": True,
                              "quantiles": [.025, .975], "paired_differences": "all three unordered pairs, first model minus second in model_order"},
                "limitations": ["Single training seed (42); CIs condition on frozen checkpoints, not training variability.",
                                "Georgia patient identities unavailable; its CI resamples records, not patients.",
                                "Primary cohorts only: excludes the same 58 Georgia all-zero-indicator rows.",
                                "Architectures, model sizes, precision, dropout and gradient clipping differ; this is not an isolated architectural ablation.",
                                "Exploratory comparison on previously viewed tests; no training, inference, waveform reads or test-based tuning performed here.",
                                "All confidence intervals are unadjusted descriptive 95% intervals."],
                "rows": rows, "output_sha256": {path.name: sha256(path) for path in destinations if path.suffix != ".json"}}
    with destinations[1].open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for path in destinations:
        LOG.info("OUTPUT path=%s sha256=%s", path, sha256(path))
    LOG.info("COMPLETE rows=%d END_UTC=%s", len(rows), metadata["finished_at"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True, help="Existing 3_benchmarking directory")
    parser.add_argument("--transformer-evaluation", type=Path, required=True, help="Explicit completed evaluations/<run> directory")
    parser.add_argument("--variant", choices=("mean", "cls", "current-v7-v0"), default="mean",
                        help="mean/cls preserve existing baseline comparisons; current-v7-v0 compares three frozen Transformers")
    parser.add_argument("--reference-transformer-evaluation", type=Path, help="Original frozen mean-pooling evaluations/<run> directory, for cls comparison")
    parser.add_argument("--transformer-label", help="Display label for the target Transformer")
    parser.add_argument("--v7-results", type=Path, help="Frozen original V7 results directory, for current-v7-v0")
    parser.add_argument("--v0-results", type=Path, help="Original V0 PE-control evaluation directory, for current-v7-v0")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Defaults to existing 3_benchmarking directory")
    parser.add_argument("--output-prefix", help="Artifact basename; defaults to a separate prefix for each comparison variant")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.Formatter.converter = time.gmtime
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    LOG.info("START_UTC=%s COMMAND=%s", started, shlex.join(sys.argv))
    require(args.bootstrap >= 2 and args.seed >= 0, "Invalid bootstrap/seed")
    require((args.variant == "cls") == (args.reference_transformer_evaluation is not None),
            "Use --variant cls together with --reference-transformer-evaluation; mean mode preserves the original three-model comparison")
    require((args.variant == "current-v7-v0") == (args.v7_results is not None and args.v0_results is not None)
            and (args.variant == "current-v7-v0" or (args.v7_results is None and args.v0_results is None)),
            "Use --v7-results and --v0-results together only with --variant current-v7-v0")
    prefix = args.output_prefix or ("current_v7_v0_macro_f1" if args.variant == "current-v7-v0" else
                                    "token_scale_cls_macro_f1" if args.variant == "cls" else PREFIX)
    require(prefix and all(character.isascii() and (character.isalnum() or character in "_-") for character in prefix),
            "Output prefix must contain only ASCII letters, digits, underscore or hyphen")
    models = ("token_scale_cls", "token_scale", "bilstm", "resnet") if args.variant == "cls" else MODELS
    target_model = models[0]
    names = {**NAMES, "token_scale_cls": "TASF + CLS"}
    if args.variant == "cls":
        names["token_scale"] = "TASF (mean)"
    if args.transformer_label:
        require(args.transformer_label.strip(), "Transformer label must not be blank")
        names[target_model] = args.transformer_label.strip()
    project, evaluation = args.project_dir.resolve(), args.transformer_evaluation.resolve()
    output = (args.output_dir or project).resolve()
    require(project.is_dir() and evaluation.is_dir() and output.is_dir(), "Input/output directory missing")
    destinations = [output / (prefix + "." + suffix) for suffix in ("csv", "json", "png", "pdf")]
    require(not any(path.exists() for path in destinations), "Comparison outputs already exist; preserve them or choose another --output-prefix / existing --output-dir")
    if args.variant == "current-v7-v0":
        compare_current_v7_v0(args, started, project, evaluation, output, prefix)
        return
    bundles, hashes = load_completed_results(project)
    hashes = {str(project / key): value for key, value in hashes.items()}
    transformer, transformer_audit = load_transformer(evaluation, hashes)
    transformers, transformer_audits = {target_model: transformer}, {target_model: transformer_audit}
    require(transformer_audit["normalization_stats_ids"], "Target Transformer normalization stats identity missing")
    if args.variant == "cls":
        architecture = transformer_audit["architecture"]
        require(architecture.get("readout") == "cls" and architecture["pooling"] == "cls_attention_pooling_after_scale_fusion"
                and architecture["position"] == "fixed_sinusoidal", "Target evaluation is not the fixed-PE CLS readout variant")
        reference = args.reference_transformer_evaluation.resolve()
        require(reference.is_dir() and reference != evaluation, "Reference must be a distinct completed Transformer evaluation")
        transformers["token_scale"], transformer_audits["token_scale"] = load_transformer(reference, hashes)
        original = transformer_audits["token_scale"]
        require(original["architecture"]["pooling"] == "time_mean_after_scale_fusion"
                and original["architecture"]["position"] == "fixed_sinusoidal", "Reference evaluation is not the original fixed-PE mean model")
        require(original["normalization_stats_ids"] == transformer_audit["normalization_stats_ids"],
                "Transformer variants use different normalization stats")
        require(original["selection"]["data_fingerprint"] == transformer_audit["selection"]["data_fingerprint"],
                "Transformer variants use different frozen training/validation/test data fingerprints")
    baseline_metrics, selections, normalization = {}, {}, {}
    baseline_training_settings = {}
    for model, folder in MODEL_DIRS.items():
        root = project / folder / "results" / "seed42"
        baseline_metrics[model] = read_json(root / "metrics.json")
        selections[model] = read_json(root / "selection.json")
        baseline_config = read_json(root / "config.json")
        normalization[model] = stats_ids(baseline_config)
        baseline_training_settings[model] = baseline_config["training"]
        require(normalization[model] == transformer_audit["normalization_stats_ids"], "Normalization stats missing or differ: " + model)
    rows, audits = [], {}
    for index, cohort in enumerate(COHORTS):
        current, audits[cohort] = compare_cohort(cohort, bundles, transformers, baseline_metrics, args.bootstrap, args.seed + 10000 + index, models)
        rows.extend(current)
    require(len(rows) == len(COHORTS) * (2 * len(models) - 1)
            and sum(row["row_type"] == "model" for row in rows) == len(COHORTS) * len(models), "Unexpected report row count")
    with (output / (prefix + ".csv")).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matplotlib_version = plot(rows, output, prefix, models, names)
    metadata = {"complete": True, "started_at": started, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "command": shlex.join(sys.argv), "environment": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib_version},
                "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID"),
                "source_sha256": sha256(__file__), "wrapper_sha256": sha256(Path(__file__).with_suffix(".sh")),
                "baseline_loader_sha256": sha256(Path(__file__).with_name("finalize_benchmark.py")),
                "input_sha256": hashes, "transformer": transformer_audit, "transformers": transformer_audits,
                "target_model": target_model, "model_order": list(models), "model_names": {model: names[model] for model in models},
                "variant": args.variant, "output_prefix": prefix, "baseline_selections": selections,
                "baseline_training_settings": baseline_training_settings,
                "baseline_normalization_stats_ids": normalization, "cohorts": audits, "class_order": list(CLASSES),
                "metric_definition": "mean F1 over four fixed classes; zero-division F1=0; prediction=argmax frozen softmax",
                "bootstrap": {"repetitions": args.bootstrap, "cohort_seed_rule": "seed + 10000 + cohort index", "seed": args.seed,
                              "quantiles": [.025, .975], "shared_draws_across_all_models": True, "all_records_of_sampled_group_retained": True},
                "limitations": ["Single training seed (42); CIs condition on frozen trained checkpoints, not training variability.",
                                "Georgia patient identities unavailable; its CI resamples records, not patients.",
                                "Primary cohorts only: excludes 58 Georgia all-zero-indicator rows consistently for all models.",
                                "Training settings differ between the Transformer and the two existing baselines; differences cannot be attributed solely to architecture.",
                                "CIs are unadjusted descriptive 95% intervals; paired differences are the target Transformer minus each comparator."
                                ] + (["Exploratory comparison: the original Transformer test results had already been viewed before the CLS extension was specified; no test-based tuning is performed by this comparison."] if args.variant == "cls" else []),
                "rows": rows, "output_sha256": {path.name: sha256(path) for path in destinations if path.suffix != ".json"}}
    with (output / (prefix + ".json")).open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for path in destinations:
        LOG.info("OUTPUT path=%s sha256=%s", path, sha256(path))
    LOG.info("COMPLETE rows=%d END_UTC=%s", len(rows), metadata["finished_at"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG.exception("Comparison failed")
        raise
