#!/usr/bin/env python3
"""Official final statistical report for the two completed ECG baselines.

Read only the committed ResNet/BiLSTM predictions and training artifacts.
No model import, waveform reading, training, inference, or diagnostic jobs.
Write one final long-form table and three final PNGs in the existing project.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import platform
import shlex
import struct
import sys
import time

import numpy as np

CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
COHORT_NAMES = {"test": "PTB-XL test", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
MODEL_DIRS = {"resnet": "resnet", "bilstm": "bistm"}
MODEL_NAMES = {"resnet": "ResNet", "bilstm": "BiLSTM"}
FIGURES = ("macro_f1_comparison.png", "external_confusion_matrices.png", "calibration.png")
TABLE = "performance_table.csv"
GLOBAL_METRICS = ("accuracy", "micro_f1", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auroc", "macro_auprc_ap", "ece")
CLASS_METRICS = ("precision", "recall", "f1", "auroc", "auprc_ap")
METRIC_KEYS = tuple(("all", name) for name in GLOBAL_METRICS) + tuple((label, name) for label in CLASSES for name in CLASS_METRICS)
LOG = logging.getLogger("finalize_ecg_baselines")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text())


def record_key(value):
    return PurePosixPath(str(value).strip()).stem.upper()


def georgia_mapping(path, record_ids):
    """Use exact canonical record identifiers, never demographic matching."""
    mapping = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require({"record_id", "patient_id"}.issubset(reader.fieldnames or []), "Georgia map needs record_id,patient_id columns")
        for row in reader:
            key, patient = record_key(row["record_id"]), row["patient_id"].strip()
            require(key and patient and key not in mapping, "Empty or duplicate Georgia record/patient mapping")
            require(key.lower() not in ("nan", "none", "null") and patient.lower() not in ("nan", "none", "null"), "Missing-value sentinel in Georgia record/patient mapping")
            mapping[key] = patient
    keys = [record_key(value) for value in record_ids]
    require(len(set(keys)) == len(keys), "Georgia record canonicalization is ambiguous")
    missing = sorted(set(keys) - set(mapping))
    require(not missing, "Georgia map misses %d evaluated record IDs; examples=%s" % (len(missing), missing[:5]))
    LOG.info("Georgia patient map: %d evaluated records matched exactly; %d additional map records unused", len(keys), len(set(mapping) - set(keys)))
    return np.asarray([mapping[key] for key in keys])


def load_completed_results(project, patient_map=None):
    """Read committed result caches and their provenance; never load weights."""
    bundles, input_hashes = {}, {}
    for model, directory in MODEL_DIRS.items():
        output = project / directory / "results" / "seed42"
        paths = {name: output / name for name in ("metrics.json", "selection.json", "config.json", "evaluation.json", "best.pt")}
        for path in paths.values():
            require(path.is_file(), "Required completed artifact absent: %s" % path)
            input_hashes[str(path.relative_to(project))] = sha256(path)
        metrics, selection, config, audit = (read_json(paths[name]) for name in ("metrics.json", "selection.json", "config.json", "evaluation.json"))
        require(metrics.get("complete") is True and metrics.get("model") == model, "Incomplete or wrong model metrics: %s" % model)
        require(tuple(metrics.get("class_names", ())) == CLASSES, "Class order mismatch: %s" % model)
        fingerprint = selection["run_fingerprint"]
        checkpoint = selection["best_checkpoint_sha256"]
        require(metrics.get("run_fingerprint") == config.get("run_fingerprint") == fingerprint, "Training fingerprint mismatch: %s" % model)
        require(metrics.get("best_checkpoint_sha256") == checkpoint == input_hashes[str(paths["best.pt"].relative_to(project))], "Selected checkpoint hash mismatch: %s" % model)
        require(metrics.get("best_epoch") == selection["best_epoch"], "Checkpoint selection epoch mismatch")
        require(config["training"]["selection"] == "highest validation Macro-F1, earlier on ties", "Unexpected model-selection rule")
        bundles[model] = {}
        for cohort in COHORTS:
            path = output / (cohort + "_predictions.npz")
            require(path.is_file(), "Completed predictions missing: %s" % path)
            input_hashes[str(path.relative_to(project))] = sha256(path)
            with np.load(path, allow_pickle=False) as cache:
                require(str(cache["run_fingerprint"].item()) == fingerprint and str(cache["checkpoint_sha256"].item()) == checkpoint, "Prediction identity mismatch: %s/%s" % (model, cohort))
                item = {key: cache[key].copy() for key in ("y", "probabilities", "record_id", "groups", "primary")}
            require(audit.get(cohort, {}).get("status") == "completed" and audit[cohort].get("checkpoint_sha256") == checkpoint, "Prediction cache lacks completed evaluation provenance")
            y, prob, ids, groups, primary = (item[key] for key in ("y", "probabilities", "record_id", "groups", "primary"))
            n = len(y)
            require(n > 0 and y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.all((y >= 0) & (y < 4)), "Invalid cached class labels")
            require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)) and np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid cached softmax probabilities")
            require(ids.shape == groups.shape == primary.shape == (n,) and primary.dtype == np.bool_ and primary.any(), "Invalid record/group/primary fields")
            require(len(np.unique(ids)) == n and all(str(value).strip() for value in ids) and all(str(value).strip() for value in groups), "Missing/duplicate record identifiers or missing group IDs")
            require(all(str(value).strip().lower() not in ("nan", "none", "null") for value in groups), "Invalid missing-value patient/group identifier")
            if np.issubdtype(groups.dtype, np.number):
                require(np.isfinite(groups).all(), "Non-finite patient/group identifier")
            require(metrics[cohort]["n_records"] == int(primary.sum()), "Primary cohort count differs from completed metrics")
            unit = metrics[cohort]["bootstrap_95ci"]["unit"]
            if cohort == "test":
                require(n == 1798 and primary.all() and unit.startswith("patient ("), "PTB-XL test cohort/patient provenance changed")
            elif cohort == "chapman_shaoxing":
                require(unit.startswith("patient (") and len(np.unique(groups)) == n, "Shaoxing one-record-per-patient provenance changed")
            elif not unit.startswith("patient ("):
                require(np.array_equal(ids.astype(str), groups.astype(str)), "Georgia record-level group IDs are not the record IDs")
            item["unit"] = unit
            bundles[model][cohort] = item
    for cohort in COHORTS:
        first, second = (bundles[model][cohort] for model in MODEL_DIRS)
        for key in ("record_id", "groups", "primary", "y"):
            require(np.array_equal(first[key], second[key]), "Models do not use identical paired %s for %s" % (key, cohort))
        require(first["unit"] == second["unit"], "Models disagree on bootstrap unit")
    if patient_map:
        require(patient_map.is_file(), "Georgia patient mapping file not found")
        input_hashes["georgia_patient_map:" + str(patient_map.resolve())] = sha256(patient_map)
        groups = georgia_mapping(patient_map, bundles["resnet"]["georgia"]["record_id"])
        for model in MODEL_DIRS:
            bundles[model]["georgia"]["groups"] = groups.copy()
            bundles[model]["georgia"]["unit"] = "patient (user-supplied record-to-patient mapping; report-only)"
    for relative, digest in input_hashes.items():
        LOG.info("INPUT_SHA256 %s %s", digest, relative)
    return bundles, input_hashes


class MetricEngine:
    """Weighted metrics with precomputed score ordering for cluster resamples.

    Multiplicity weights exactly represent repeating all records of a sampled
    patient. AUROC and AP use score-tied thresholds, not histogram approximations.
    """
    def __init__(self, y, probabilities):
        self.y = np.asarray(y, dtype=np.int64)
        original_prob = np.asarray(probabilities)
        self.prob = np.asarray(original_prob, dtype=np.float64)
        self.prediction = self.prob.argmax(1)
        self.confidence = self.prob.max(1)
        # Preserve the frozen trainer's probability dtype when assigning bins:
        # converting float32 first can move a value exactly at a bin boundary.
        self.bucket = np.minimum((original_prob.max(1) * 15).astype(np.int64), 14)
        self.correct = (self.prediction == self.y).astype(float)
        self.cm_index = 4 * self.y + self.prediction
        self.ranks = []
        for index in range(4):
            order = np.argsort(-self.prob[:, index], kind="mergesort")
            scores = self.prob[order, index]
            ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(order) - 1]
            self.ranks.append((order, ends, (self.y[order] == index).astype(float)))

    def evaluate(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        total = weights.sum()
        require(total > 0, "Empty bootstrap replicate")
        cm = np.bincount(self.cm_index, weights=weights, minlength=16).reshape(4, 4)
        support, predicted, diagonal = cm.sum(1), cm.sum(0), cm.diagonal()
        recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
        precision = np.divide(diagonal, predicted, out=np.zeros(4), where=predicted > 0)
        f1 = np.divide(2 * diagonal, support + predicted, out=np.zeros(4), where=(support + predicted) > 0)
        auc, ap = np.full(4, np.nan), np.full(4, np.nan)
        for index, (order, ends, target) in enumerate(self.ranks):
            ranked = weights[order]
            positive = np.cumsum(ranked * target)[ends]
            negative = np.cumsum(ranked * (1 - target))[ends]
            n_positive, n_negative = positive[-1], negative[-1]
            if n_positive <= 0 or n_negative <= 0:
                continue
            previous_positive = np.r_[0., positive[:-1]]
            delta_negative = np.diff(np.r_[0., negative])
            auc[index] = np.sum(delta_negative * (previous_positive + positive)) / (2 * n_positive * n_negative)
            threshold_precision = np.divide(positive, positive + negative, out=np.zeros_like(positive), where=(positive + negative) > 0)
            ap[index] = np.sum((positive - previous_positive) * threshold_precision) / n_positive
        # Sum(n_bin/N * abs(accuracy_bin - mean_confidence_bin)); empty bins add 0.
        correct_sum = np.bincount(self.bucket, weights=weights * self.correct, minlength=15)
        confidence_sum = np.bincount(self.bucket, weights=weights * self.confidence, minlength=15)
        ece = np.abs(correct_sum - confidence_sum).sum() / total
        accuracy = cm.trace() / total
        global_values = (accuracy, accuracy, recall.mean(), precision.mean(), recall.mean(), f1.mean(),
                         auc.mean() if np.isfinite(auc).all() else np.nan,
                         ap.mean() if np.isfinite(ap).all() else np.nan, ece)
        per_class = [(precision[i], recall[i], f1[i], auc[i], ap[i]) for i in range(4)]
        return np.asarray(tuple(global_values) + tuple(value for row in per_class for value in row)), cm

    def calibration(self):
        count = np.bincount(self.bucket, minlength=15)
        correct = np.bincount(self.bucket, weights=self.correct, minlength=15)
        confidence = np.bincount(self.bucket, weights=self.confidence, minlength=15)
        present = count > 0
        return confidence[present] / count[present], correct[present] / count[present], count[present]


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if len(valid) < 2:
        return "", "", len(valid)
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), len(valid)


def value_or_blank(value):
    return float(value) if np.isfinite(value) else ""


def summarize_analysis(bundles, cohort, analysis, mask, repetitions, seed):
    first = bundles["resnet"][cohort]
    y, groups = first["y"][mask], first["groups"][mask]
    unique, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(unique)
    require(n_groups >= 2, "Need at least two independent units for bootstrap")
    unit = first["unit"]
    n_patients = n_groups if unit.startswith("patient (") else ""
    engines = {model: MetricEngine(y, bundles[model][cohort]["probabilities"][mask]) for model in MODEL_DIRS}
    estimates, cms, samples = {}, {}, {}
    for model, engine in engines.items():
        estimates[model], cms[model] = engine.evaluate(np.ones(len(y)))
        samples[model] = np.empty((repetitions, len(METRIC_KEYS)))
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    LOG.info("BOOTSTRAP_START dataset=%s analysis=%s records=%d units=%d unit=%s repetitions=%d seed=%d", cohort, analysis, len(y), n_groups, unit, repetitions, seed)
    for draw in range(repetitions):
        multiplicity = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        weights = multiplicity[inverse]
        for model, engine in engines.items():
            samples[model][draw], _ = engine.evaluate(weights)
        if (draw + 1) % 100 == 0 or draw + 1 == repetitions:
            LOG.info("BOOTSTRAP_PROGRESS dataset=%s analysis=%s draw=%d/%d seconds=%.1f", cohort, analysis, draw + 1, repetitions, time.monotonic() - started)
    common = {"dataset": cohort, "analysis": analysis, "subgroup": "all", "bootstrap_unit": unit,
              "n_records": len(y), "n_patients": n_patients, "n_bootstrap_units": n_groups,
              "patient_level_ci_requirement_complete": unit.startswith("patient ("),
              "bootstrap_seed": seed, "bootstrap_repetitions": repetitions, "ci_level": .95,
              "ci_method": "cluster percentile; 2.5/97.5; shared draws across models",
              "metric_definition": "four fixed classes; zero-division P/R/F1=0; OVR AUROC/AP undefined without both classes; AP non-interpolated; ECE 15 equal-width top-label bins"}
    rows, plot_data = [], {}
    f1_index = METRIC_KEYS.index(("all", "macro_f1"))
    for model in MODEL_DIRS:
        intervals = []
        for index, (class_name, name) in enumerate(METRIC_KEYS):
            low, high, valid = interval(samples[model][:, index])
            intervals.append((low, high))
            rows.append({**common, "model": model, "class": class_name, "metric": name,
                         "estimate": value_or_blank(estimates[model][index]), "ci_low": low, "ci_high": high, "n_valid_bootstrap": valid})
            if valid < repetitions:
                LOG.warning("UNDEFINED_REPLICATES model=%s dataset=%s analysis=%s class=%s metric=%s valid=%d/%d (undefined values excluded, never zero-filled)", model, cohort, analysis, class_name, name, valid, repetitions)
        for index, class_name in enumerate(CLASSES):
            rows.append({**common, "model": model, "class": class_name, "metric": "support",
                         "estimate": int(cms[model][index].sum()), "ci_low": "", "ci_high": "", "n_valid_bootstrap": "", "ci_method": "not applicable: descriptive count"})
        plot_data[model] = {"engine": engines[model], "cm": cms[model], "estimate": estimates[model], "intervals": intervals,
                            "unit": unit, "n_records": len(y), "n_patients": n_patients}
    difference = samples["bilstm"][:, f1_index] - samples["resnet"][:, f1_index]
    low, high, valid = interval(difference)
    rows.append({**common, "model": "bilstm_minus_resnet", "class": "all", "metric": "delta_macro_f1",
                 "estimate": float(estimates["bilstm"][f1_index] - estimates["resnet"][f1_index]),
                 "ci_low": low, "ci_high": high, "n_valid_bootstrap": valid,
                 "ci_method": "paired cluster percentile; identical unit draws; BiLSTM minus ResNet"})
    return rows, plot_data


def png_fingerprint(path):
    """Read this report's embedded PNG provenance without rendering the image."""
    with path.open("rb") as stream:
        require(stream.read(8) == b"\x89PNG\r\n\x1a\n", "Existing figure is not a PNG: %s" % path)
        while True:
            header = stream.read(8)
            require(len(header) == 8, "Truncated existing PNG: %s" % path)
            length, kind = struct.unpack(">I4s", header)
            payload = stream.read(length)
            require(len(payload) == length and len(stream.read(4)) == 4, "Truncated existing PNG chunk")
            if kind == b"tEXt":
                key, separator, value = payload.partition(b"\0")
                if separator and key == b"Description":
                    return value.decode("latin1")
            if kind == b"IEND":
                return None


def reusable_report(project, fingerprint):
    table = project / TABLE
    if table.exists():
        with table.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(rows and all(row.get("report_fingerprint") == fingerprint for row in rows), "Existing final table has different inputs/code/report arguments; refusing overwrite")
        require(all(row.get("report_status") == "complete" and row.get("report_row_count") == str(len(rows)) for row in rows), "Existing final table is incomplete; refusing ambiguous overwrite")
        manifests = {row.get("figure_sha256") for row in rows}
        require(len(manifests) == 1, "Final table has inconsistent figure provenance")
        expected = json.loads(manifests.pop())
        require(set(expected) == set(FIGURES), "Final table figure manifest differs")
        all_present = True
        for filename in FIGURES:
            path = project / filename
            if not path.exists():
                all_present = False
                continue
            require(sha256(path) == expected[filename] and png_fingerprint(path) == fingerprint, "Final figure differs from its committed provenance; refusing overwrite: %s" % filename)
        return all_present
    for filename in FIGURES:
        path = project / filename
        if path.exists():
            require(png_fingerprint(path) == fingerprint, "Uncommitted final figure has different provenance; refusing overwrite: %s" % filename)
    return False


def atomic_figure(figure, path, fingerprint):
    temporary = path.with_name(path.name + ".partial.%d" % os.getpid())
    try:
        with temporary.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=180, metadata={"Software": "ECG baseline final statistical report", "Description": fingerprint})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def plot_reports(project, plot_data, fingerprint):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    LOG.info("Plotting final PNGs with matplotlib=%s", matplotlib.__version__)
    colors = {"resnet": "#0072B2", "bilstm": "#D55E00"}
    f1_index, ece_index = METRIC_KEYS.index(("all", "macro_f1")), METRIC_KEYS.index(("all", "ece"))
    georgia_patient = plot_data["georgia"]["resnet"]["unit"].startswith("patient (")
    note = "95% patient-cluster bootstrap intervals; fixed trained models, one training seed."
    if not georgia_patient:
        note = "95% bootstrap: PTB-XL/Shaoxing patient-level; Georgia RECORD-level (patient mapping unavailable)."
    figure, ax = plt.subplots(figsize=(10.5, 5.5))
    x, width = np.arange(3), .32
    for offset, model in zip((-.5, .5), MODEL_DIRS):
        centers = x + offset * width
        values = [plot_data[cohort][model]["estimate"][f1_index] for cohort in COHORTS]
        ax.bar(centers, values, width, color=colors[model], label=MODEL_NAMES[model])
        for center, cohort, value in zip(centers, COHORTS, values):
            low, high = plot_data[cohort][model]["intervals"][f1_index]
            if low != "" and high != "":
                ax.vlines(center, low, high, color="black", linewidth=1.2)
                ax.hlines([low, high], center - .04, center + .04, color="black", linewidth=1.2)
            ax.text(center, max(value, high if high != "" else value) + .025, "%.3f" % value, ha="center", fontsize=10)
    ax.set(xticks=x, xticklabels=[COHORT_NAMES[c] for c in COHORTS], ylim=(0, 1.07), ylabel="Macro-F1", title="ResNet and BiLSTM: internal and external evaluation")
    ax.legend(); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, 1))
    atomic_figure(figure, project / FIGURES[0], fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 10), constrained_layout=True)
    for row, model in enumerate(MODEL_DIRS):
        for column, cohort in enumerate(COHORTS[1:]):
            ax = axes[row, column]
            cm = plot_data[cohort][model]["cm"]
            supports = cm.sum(1)
            normalized = np.divide(cm, supports[:, None], out=np.zeros_like(cm), where=supports[:, None] > 0)
            view = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES,
                   yticklabels=["%s (n=%d)" % (label, support) for label, support in zip(CLASSES, supports)],
                   xlabel="Predicted class", ylabel="True class", title=MODEL_NAMES[model] + " — " + COHORT_NAMES[cohort])
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, "%.1f%%\n(n=%d)" % (100 * normalized[i, j], cm[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if normalized[i, j] > .55 else "black")
    figure.colorbar(view, ax=axes, label="Fraction within true class", shrink=.75)
    figure.suptitle("External confusion matrices — row normalized; primary cohorts")
    atomic_figure(figure, project / FIGURES[1], fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for row, model in enumerate(MODEL_DIRS):
        for column, cohort in enumerate(COHORTS):
            entry, ax = plot_data[cohort][model], axes[row, column]
            confidence, accuracy, count = entry["engine"].calibration()
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
            ax.plot(confidence, accuracy, color=colors[model], alpha=.7)
            ax.scatter(confidence, accuracy, s=20 + 80 * count / count.max(), color=colors[model])
            low, high = entry["intervals"][ece_index]
            ci = "[%.3f, %.3f]" % (low, high) if low != "" and high != "" else "undefined"
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
                   title="%s — %s\nECE %.3f; 95%% CI %s" % (MODEL_NAMES[model], COHORT_NAMES[cohort], entry["estimate"][ece_index], ci))
            ax.grid(alpha=.2)
    figure.suptitle("Calibration: uncalibrated softmax, 15 equal-width bins; marker size shows bin count")
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, .95))
    atomic_figure(figure, project / FIGURES[2], fingerprint); plt.close(figure)


def write_table(project, rows, fingerprint):
    figure_hashes = {filename: sha256(project / filename) for filename in FIGURES}
    metadata = {"report_fingerprint": fingerprint, "report_status": "complete", "report_row_count": len(rows),
                "figure_sha256": canonical(figure_hashes),
                "report_scope": "ResNet and BiLSTM only; no Transformer/IG/subgroup completion claim"}
    columns = ("model", "dataset", "analysis", "subgroup", "class", "metric", "estimate", "ci_low", "ci_high", "bootstrap_unit", "n_records", "n_patients", "n_bootstrap_units", "n_valid_bootstrap", "patient_level_ci_requirement_complete", "bootstrap_seed", "bootstrap_repetitions", "ci_level", "ci_method", "metric_definition") + tuple(metadata)
    destination = project / TABLE
    temporary = destination.with_name(destination.name + ".partial.%d" % os.getpid())
    try:
        with temporary.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, **metadata})
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    LOG.info("FINAL_TABLE rows=%d path=%s sha256=%s", len(rows), destination, sha256(destination))
    for filename, digest in figure_hashes.items():
        LOG.info("FINAL_PNG path=%s sha256=%s", project / filename, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--georgia-patient-map", type=Path)
    args = parser.parse_args()
    require(args.project_dir.is_dir() and args.bootstrap >= 2 and args.seed >= 0, "Invalid report directory/bootstrap/seed")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.Formatter.converter = time.gmtime
    project = args.project_dir.resolve()
    LOG.info("START_UTC=%s COMMAND=%s python=%s numpy=%s", dt.datetime.now(dt.timezone.utc).isoformat(), shlex.join(sys.argv), platform.python_version(), np.__version__)
    LOG.info("SCOPE two completed baselines only; final statistics from saved probabilities; no training/inference/model loading")
    bundles, hashes = load_completed_results(project, args.georgia_patient_map)
    wrapper = Path(__file__).with_suffix(".sh")
    require(wrapper.is_file(), "Companion reproducible Bash entry is missing")
    provenance = {"code_sha256": sha256(__file__), "wrapper_sha256": sha256(wrapper), "inputs": hashes,
                  "arguments": {"bootstrap": args.bootstrap, "seed": args.seed, "classes": CLASSES,
                                "scope": list(MODEL_DIRS), "cohorts": COHORTS, "ci_quantiles": [.025, .975],
                                "georgia_patient_map": str(args.georgia_patient_map.resolve()) if args.georgia_patient_map else None,
                                "primary_policy": "saved primary masks", "ece_bins": 15, "auprc": "non-interpolated AP"}}
    fingerprint = hashlib.sha256(canonical(provenance).encode()).hexdigest()
    LOG.info("REPORT_FINGERPRINT=%s PROVENANCE=%s", fingerprint, canonical(provenance))
    if reusable_report(project, fingerprint):
        LOG.info("COMPLETE_FINAL_REPORT already committed with identical inputs/code/arguments; no statistics or figures repeated")
        return
    rows, plot_data = [], {}
    for index, cohort in enumerate(COHORTS):
        mask = bundles["resnet"][cohort]["primary"]
        current, plot_data[cohort] = summarize_analysis(bundles, cohort, "primary", mask, args.bootstrap, args.seed + 10000 + index)
        rows.extend(current)
        if not mask.all():
            sensitivity, _ = summarize_analysis(bundles, cohort, "frozen_csv_sensitivity_including_zero_indicators", np.ones(len(mask), dtype=bool), args.bootstrap, args.seed + 20000 + index)
            rows.extend(sensitivity)
    plot_reports(project, plot_data, fingerprint)
    write_table(project, rows, fingerprint)
    georgia_complete = bundles["resnet"]["georgia"]["unit"].startswith("patient (")
    LOG.info("COMPLETE_FINAL_REPORT scope=resnet,bilstm patient_level_ci_requirement_complete=%s; Georgia unit=%s; no claim of complete Transformer interpretation or subgroup analysis", str(georgia_complete).lower(), bundles["resnet"]["georgia"]["unit"])


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        LOG.exception("FINAL_REPORT_FAILED")
        raise
