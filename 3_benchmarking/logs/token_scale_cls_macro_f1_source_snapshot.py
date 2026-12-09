#!/usr/bin/env python3
"""Compare frozen TASF variants, BiLSTM and ResNet predictions on matched tests.

No model import, training, inference, waveform reads, or changes to baseline reports.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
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


def macro_f1(indices, weights=None):
    cm = np.bincount(indices, weights=weights, minlength=16).reshape(4, 4)
    denominator = cm.sum(0) + cm.sum(1)
    return float(np.divide(2 * cm.diagonal(), denominator, out=np.zeros(4), where=denominator > 0).mean())


def compare_cohort(cohort, bundles, transformers, baseline_metrics, repetitions, seed, models):
    first = bundles["resnet"][cohort]
    mask = first["primary"]
    ids = clean_strings(first["record_id"][mask], "baseline record IDs")
    raw_groups = first["groups"][mask]
    groups = clean_strings(raw_groups, "baseline groups")
    y = first["y"][mask]
    require(len(ids) == COUNTS[cohort] and len(np.unique(ids)) == len(ids), "Primary baseline cohort changed")
    unit = first["unit"]
    predictions = {model: bundles[model][cohort]["probabilities"][mask].argmax(1) for model in MODEL_DIRS}
    stored = {model: baseline_metrics[model][cohort]["macro_f1"] for model in MODEL_DIRS}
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
    for model in models[1:]:
        delta = draws[:, 0] - draws[:, models.index(model)]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rows.append({**common, "row_type": "paired_difference", "model": target_model, "comparator": model,
                     "metric": "macro_f1_difference", "estimate": points[target_model] - points[model],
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
    colors = {"token_scale_cls": "#009E73", "token_scale": "#7B3294", "bilstm": "#D55E00", "resnet": "#0072B2"}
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
    figure.suptitle("Exploratory CLS comparison on identical primary test cohorts" if "token_scale_cls" in models
                   else "Frozen models on identical primary test cohorts", fontsize=12)
    figure.text(.5, .03, "95% bootstrap CI: patient-level for PTB-XL / Chapman-Shaoxing; record-level for Georgia.\n"
                "One training seed; intervals do not measure variation across training runs.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .13, 1, .96))
    for suffix in ("png", "pdf"):
        figure.savefig(output / (prefix + "." + suffix), dpi=200, bbox_inches="tight")
    plt.close(figure)
    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True, help="Existing 3_benchmarking directory")
    parser.add_argument("--transformer-evaluation", type=Path, required=True, help="Explicit completed evaluations/<run> directory")
    parser.add_argument("--variant", choices=("mean", "cls"), default="mean", help="Target Transformer readout; cls requires the original mean reference")
    parser.add_argument("--reference-transformer-evaluation", type=Path, help="Original frozen mean-pooling evaluations/<run> directory, for cls comparison")
    parser.add_argument("--transformer-label", help="Display label for the target Transformer")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Defaults to existing 3_benchmarking directory")
    parser.add_argument("--output-prefix", help="Artifact basename; defaults to token_scale_macro_f1 or token_scale_cls_macro_f1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.Formatter.converter = time.gmtime
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    LOG.info("START_UTC=%s COMMAND=%s", started, shlex.join(sys.argv))
    require(args.bootstrap >= 2 and args.seed >= 0, "Invalid bootstrap/seed")
    require((args.variant == "cls") == (args.reference_transformer_evaluation is not None),
            "Use --variant cls together with --reference-transformer-evaluation; mean mode preserves the original three-model comparison")
    prefix = args.output_prefix or ("token_scale_cls_macro_f1" if args.variant == "cls" else PREFIX)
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
