#!/usr/bin/env python3
"""Supplement a completed three-model comparison from frozen predictions only.

No model imports, training, inference, or modification of the parent report.
Invoked by the comparison's Bash entry after benchmark.py completes.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import itertools
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

# Set these before NumPy is imported, including when invoked directly.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
sys.dont_write_bytecode = True
import numpy as np

_spec = importlib.util.spec_from_file_location("ecg_cached_benchmark", Path(__file__).with_name("benchmark.py"))
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
LOG = logging.getLogger("confusion_supplement")
KEYS = (tuple(("all", name) for name in ("mcc", "cohen_kappa", "multiclass_brier", "unweighted_log_loss"))
        + tuple((label, name) for label in b.CLASSES for name in ("specificity", "npv"))
        + tuple((actual, "predicted_" + predicted) for actual in b.CLASSES for predicted in b.CLASSES))


def now():
    return dt.datetime.now(ZoneInfo("America/Chicago")).isoformat()


def safe_file(root, name):
    root, path = Path(root).resolve(), (Path(root) / name).resolve()
    b.require(path.is_relative_to(root), "Artifact path escapes output: " + str(name))
    return path


def validate_output(comparison, output):
    comparison, output = Path(comparison).resolve(), Path(output).resolve()
    forbidden = (comparison / "reports", comparison / "source_snapshot", comparison / "logs")
    b.require(output != comparison and output not in comparison.parents
              and not any(output == p or p in output.parents for p in forbidden),
              "Use a distinct supplemental directory, not the comparison, its ancestor or its input directories")


class SupplementalEngine:
    """CM arithmetic and probability losses for shared cluster multiplicities."""
    def __init__(self, y, probabilities):
        self.y = np.asarray(y, dtype=np.int64)
        self.prob = np.asarray(probabilities, dtype=np.float64)
        self.pred = self.prob.argmax(1)
        self.cm_index = 4 * self.y + self.pred
        onehot = np.eye(4)[self.y]
        self.brier = np.square(self.prob - onehot).sum(1)
        # Explicit convention: use stored probabilities; clip true-class p only
        # at float64 machine epsilon to make exact-zero probabilities finite.
        self.logloss = -np.log(np.clip(self.prob[np.arange(len(self.y)), self.y], np.finfo(np.float64).eps, 1.0))

    def evaluate(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        cm = np.bincount(self.cm_index, weights=weights, minlength=16).reshape(4, 4)
        total = cm.sum()
        b.require(total > 0, "Empty resample")
        actual, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
        fn, fp = actual - tp, predicted - tp
        tn = total - tp - fn - fp
        specificity = np.divide(tn, tn + fp, out=np.full(4, np.nan), where=(tn + fp) > 0)
        npv = np.divide(tn, tn + fn, out=np.full(4, np.nan), where=(tn + fn) > 0)
        denominator = np.sqrt(max(0.0, total * total - predicted @ predicted)
                              * max(0.0, total * total - actual @ actual))
        mcc = (np.trace(cm) * total - actual @ predicted) / denominator if denominator > 0 else 0.0
        expected = (actual @ predicted) / (total * total)
        kappa = (np.trace(cm) / total - expected) / (1 - expected) if expected < 1 else np.nan
        normalized = np.divide(cm, actual[:, None], out=np.full((4, 4), np.nan), where=actual[:, None] > 0)
        values = [mcc, kappa, weights @ self.brier / total, weights @ self.logloss / total]
        values += [value for i in range(4) for value in (specificity[i], npv[i])]
        values += normalized.ravel().tolist()
        return np.asarray(values), cm


def metric_rows(common, model, estimate, samples, aggregation="single_seed"):
    rows = []
    for index, (label, metric) in enumerate(KEYS):
        low, high, valid = b.interval(samples[:, index])
        rows.append({**common, "model": model, "aggregation": aggregation, "class": label,
                     "metric": metric, "estimate": b.numeric(estimate[index]), "ci_low": low,
                     "ci_high": high, "n_valid_bootstrap": valid,
                     "family": "row_normalized_confusion" if index >= 12 else "supplemental_metric"})
        if valid < len(samples):
            LOG.warning("UNDEFINED_REPLICATES cohort=%s model=%s class=%s metric=%s valid=%d/%d",
                        common["dataset"], model, label, metric, valid, len(samples))
    return rows


def analyze(bundles, models, seed, repetitions, source_confusions):
    rows, differences, confusions = [], [], []
    reference_cm = {(r["dataset"], r["model"], r["seed"]): r for r in source_confusions if r["analysis"] == "primary"}
    for cohort_index, cohort in enumerate(b.COHORTS):
        first = bundles[sorted(bundles)[0]][cohort]
        mask = first["primary"]
        y, groups = first["y"][mask], first["groups"][mask]
        unique, inverse = np.unique(groups, return_inverse=True)
        engines = {model: SupplementalEngine(y, bundles[(model, seed)][cohort]["probabilities"][mask]) for model in models}
        estimates, samples = {}, {}
        for model, engine in engines.items():
            estimate, cm = engine.evaluate(np.ones(len(y)))
            expected = reference_cm[(cohort, model, seed)]
            b.require(tuple(expected["class_order"]) == b.CLASSES and np.array_equal(cm, expected["matrix"]),
                      "Supplemental CM disagrees with parent report: " + cohort + "/" + model)
            estimates[model], samples[model] = estimate, np.empty((repetitions, len(KEYS)))
            confusions.append({"dataset": cohort, "analysis": "primary", "model": model, "seed": seed,
                               "class_order": list(b.CLASSES), "matrix": cm.astype(int).tolist(),
                               "row_normalized": estimate[12:].reshape(4, 4).tolist(),
                               "n_records": len(y), "support": cm.sum(1).astype(int).tolist()})
        rng = np.random.default_rng(42 + 10000 + cohort_index)
        for draw in range(repetitions):
            # Same lexical record alignment, groups, RNG and draws as benchmark.analyze.
            multiplicity = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
            weights = multiplicity[inverse]
            for model, engine in engines.items():
                samples[model][draw], _ = engine.evaluate(weights)
            if (draw + 1) % 100 == 0:
                LOG.info("SUPPLEMENT_PROGRESS cohort=%s draw=%d/%d", cohort, draw + 1, repetitions)
        common = {"dataset": cohort, "analysis": "primary", "seed": seed,
                  "n_records": len(y), "n_bootstrap_units": len(unique),
                  "bootstrap_unit": "record" if cohort == "georgia" else "patient",
                  "bootstrap_seed": 42 + 10000 + cohort_index, "bootstrap_repetitions": repetitions,
                  "ci_level": .95, "ci_method": "paired cluster percentile; same draws as parent benchmark",
                  "ci_scope": "test sampling conditional on fixed fitted checkpoints; excludes training variability"}
        for model in models:
            rows.extend(metric_rows(common, model, estimates[model], samples[model]))
        for a, c in itertools.combinations(models, 2):
            differences.extend(metric_rows(common, a + "_minus_" + c,
                                           estimates[a] - estimates[c], samples[a] - samples[c], "paired_difference"))
    return rows, differences, confusions


def draw_confusions(confusions, models, output, normalized, pdftoppm):
    import reportlab
    from reportlab.graphics import renderPDF, renderSVG
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib.colors import Color, HexColor, white
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for family, filename in (("ECG-Vera", "Vera.ttf"), ("ECG-Vera-Bold", "VeraBd.ttf")):
        font = Path(reportlab.__file__).parent / "fonts" / filename
        b.require(font.is_file(), "Bundled ReportLab font missing: " + str(font))
        pdfmetrics.registerFont(TTFont(family, str(font)))
        LOG.info("FONT_SHA256 %s %s", b.sha256(font), font)
    width, height, cell = 1050, 1020, 53
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=white, strokeColor=None))
    ink = HexColor("#1b2838")
    def text(x, y, value, size=12, bold=False, anchor="start", color=ink):
        drawing.add(String(x, y, str(value), fontName="ECG-Vera-Bold" if bold else "ECG-Vera",
                           fontSize=size, textAnchor=anchor, fillColor=color))
    title = "Confusion matrices: percentage within each true class" if normalized else "Confusion matrices: record counts"
    text(width / 2, height - 35, title, 21, True, "middle")
    text(width / 2, height - 58, "Rows: true class    |    Columns: predicted class", 12, anchor="middle")
    names = {"main_v2": "V2 Transformer", "bilstm": "BiLSTM", "resnet": "ResNet"}
    cohorts = {"test": "PTB-XL fold 10", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia (primary)"}
    for row_index, cohort in enumerate(b.COHORTS):
        for col_index, model in enumerate(models):
            entry = next(c for c in confusions if c["dataset"] == cohort and c["model"] == model)
            x0, top = 101 + col_index * 335, height - 118 - row_index * 290
            text(x0 + 2 * cell, top + 25, names.get(model, model), 16, True, "middle")
            text(x0 + 2 * cell, top + 6, f"{cohorts[cohort]}  |  n={entry['n_records']:,}", 11, anchor="middle")
            values = np.asarray(entry["row_normalized"] if normalized else entry["matrix"])
            maximum = 1.0 if normalized else max(1., float(values.max()))
            for actual in range(4):
                text(x0 - 8, top - (actual + .5) * cell - 4, b.CLASSES[actual], 10.5, anchor="end")
                for predicted in range(4):
                    value = values[actual, predicted]
                    level = float(value / maximum)
                    # One shared percentage scale; count shading is per panel.
                    fill = Color(.95 - .88 * level, .97 - .60 * level, 1.0 - .44 * level)
                    left, bottom = x0 + predicted * cell, top - (actual + 1) * cell
                    drawing.add(Rect(left, bottom, cell, cell, fillColor=fill, strokeColor=white, strokeWidth=1))
                    label = f"{100 * value:.1f}%" if normalized else f"{int(value):,}"
                    text(left + cell / 2, bottom + cell / 2 - 4, label, 12, True, "middle",
                         white if level > .62 else ink)
            for predicted in range(4):
                text(x0 + (predicted + .5) * cell, top - 4 * cell - 18, b.CLASSES[predicted], 10.5, anchor="middle")
    text(width / 2, 22, "Percentage shading: common 0-100% scale." if normalized
         else "Count shading: scaled within each panel. Counts and support are descriptive; rate CIs are in the companion CSV.",
         10, anchor="middle")
    prefix = output / ("confusion_row_normalized" if normalized else "confusion_counts")
    renderPDF.drawToFile(drawing, str(prefix.with_suffix(".pdf")), title=title)
    renderSVG.drawToFile(drawing, str(prefix.with_suffix(".svg")))
    svg = prefix.with_suffix(".svg")
    svg.write_text(svg.read_text().replace("font-family: ECG-Vera-Bold;", "font-family: DejaVu Sans, Arial, sans-serif; font-weight: bold;")
                   .replace("font-family: ECG-Vera;", "font-family: DejaVu Sans, Arial, sans-serif;"), encoding="utf-8")
    command = [pdftoppm, "-singlefile", "-r", "180", "-png", str(prefix.with_suffix(".pdf")), str(prefix)]
    LOG.info("RENDER_COMMAND %s", shlex.join(command))
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (output / "logs").mkdir(exist_ok=True)
    for stream, content in (("stdout", result.stdout), ("stderr", result.stderr)):
        evidence = output / "logs" / (prefix.name + "." + stream + ".txt")
        evidence.write_text(content, encoding="utf-8")
        LOG.info("RENDER_%s path=%s sha256=%s bytes=%d preview=%r", stream, evidence,
                 b.sha256(evidence), len(content.encode()), content[:200])
    LOG.info("RENDER_EXIT=%s", result.returncode)
    b.require(result.returncode == 0, "Poppler rendering failed")


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate(comparison, output, project, pdftoppm="pdftoppm", validation_fixture=False):
    comparison, output, project = Path(comparison).resolve(), Path(output).resolve(), Path(project).resolve()
    validate_output(comparison, output)
    manifest = b.read_json(comparison / "manifest.json")
    b.require(manifest["execution_status"] == "completed" and manifest["comparison_status"] == "complete"
              and not manifest["missing_runs"], "Parent comparison must be complete")
    inputs = manifest["inputs"]
    b.require(b.fingerprint(inputs) == manifest["report_fingerprint"], "Parent fingerprint mismatch")
    b.require(inputs["bootstrap_repetitions"] == 1000 and inputs["bootstrap_seed"] == 42,
              "Expected 1000 shared bootstrap draws with RNG seed 42")
    b.require(inputs["report_code_sha256"] == b.sha256(b.__file__), "Parent benchmark source differs")
    for name, expected in manifest["output_sha256"].items():
        b.require(b.sha256(safe_file(comparison, name)) == expected, "Parent output changed: " + name)
    for name, expected in inputs["files"].items():
        b.require(b.sha256(b.resolve(name, project)) == expected, "Frozen input changed: " + name)
    protocol = b.read_json(comparison / "protocol.resolved.yaml")
    b.require(protocol == inputs["protocol"], "Resolved protocol changed")
    models, seeds = b.expected_runs(protocol)
    b.require(len(models) == 3 and len(seeds) == 1, "Expected three models and one fitted seed")
    refs = b.read_json(comparison / "run_refs.json")["runs"]
    bundles, hashes, evidence = b.load_runs(refs, project, protocol)
    b.require(set(bundles) == set(itertools.product(models, seeds)), "Missing or duplicate runs")
    b.require(all(inputs["files"].get(k) == v for k, v in hashes.items()), "Run inputs differ from parent")
    alignment = b.align_cohorts(bundles)
    b.require(alignment == inputs["cohort_alignment"], "Parent alignment differs")
    parent_sha = b.sha256(comparison / "manifest.json")
    identity = {"parent_manifest_sha256": parent_sha, "parent_fingerprint": manifest["report_fingerprint"],
                "program_sha256": b.sha256(__file__), "benchmark_sha256": b.sha256(b.__file__),
                "bootstrap_repetitions": 1000, "bootstrap_seed": 42, "validation_fixture": validation_fixture,
                "cohort_alignment": alignment, "metric_keys": KEYS}
    fingerprint = b.fingerprint(identity)
    completed = output / "manifest.json"
    if completed.exists():
        old = b.read_json(completed)
        b.require(old["execution_status"] == "completed" and old["fingerprint"] == fingerprint,
                  "Existing supplement is incomplete or has different inputs; preserve it and use a new output")
        for name, expected in old["output_sha256"].items():
            b.require(b.sha256(safe_file(output, name)) == expected, "Supplement output changed: " + name)
        LOG.info("REUSED completed supplemental report fingerprint=%s", fingerprint)
        return old
    b.require(not output.exists() or not any(p.name != "logs" for p in output.iterdir()), "Partial output must be preserved")
    renderer = shutil.which(pdftoppm)
    b.require(renderer is not None, "pdftoppm is required to render PNGs")
    output.mkdir(parents=True, exist_ok=True)
    import reportlab
    record = {"execution_status": "running", "fingerprint": fingerprint, "inputs": identity,
              "started_at_chicago": now(), "no_training_or_inference": True,
              "validation_fixture_not_current_results": validation_fixture,
              "command": shlex.join([sys.executable, *sys.argv]),
              "environment": {"python": sys.version, "numpy": np.__version__, "reportlab": reportlab.Version,
                              "platform": platform.platform(), "threads": 1, "renderer": renderer}}
    b.write_json(completed, record)
    try:
        shutil.copy2(__file__, output / "confusion_report.py")
        b.write_json(output / "cohort_alignment.json", alignment)
        b.write_json(output / "run_evidence.json", evidence)
        rows, differences, confusions = analyze(bundles, models, seeds[0], 1000,
                                                b.read_json(comparison / "reports/confusion_matrices.json"))
        # Diagonal row-normalized cells must reproduce the existing class recall
        # estimates and CIs when all cluster draws contain that true class.
        with (comparison / "reports/metrics.csv").open(newline="", encoding="utf-8") as stream:
            parent_recall = {(r["dataset"], r["model"], r["class"]): r for r in csv.DictReader(stream)
                             if r["analysis"] == "primary" and r["aggregation"] == "single_seed" and r["metric"] == "recall"}
        diagonal_checks = []
        for row in rows:
            if row["metric"] != "predicted_" + row["class"]:
                continue
            reference = parent_recall[(row["dataset"], row["model"], row["class"])]
            b.require(abs(row["estimate"] - float(reference["estimate"])) < 1e-12, "CM diagonal/recall estimate mismatch")
            all_valid = row["n_valid_bootstrap"] == int(reference["n_valid_bootstrap"]) == 1000
            if all_valid:
                b.require(all(abs(row[k] - float(reference[k])) < 1e-12 for k in ("ci_low", "ci_high")),
                          "CM diagonal/recall CI mismatch: shared-draw identity failed")
            diagonal_checks.append({"dataset": row["dataset"], "model": row["model"], "class": row["class"],
                                    "estimate_matches": True, "ci_matches": all_valid,
                                    "reason": "same draws and definitions" if all_valid else "undefined row-normalized draws are omitted; parent recall uses zero"})
        b.write_json(output / "recall_ci_crosscheck.json", diagonal_checks)
        save_csv(output / "supplemental_metrics.csv", [r for r in rows if r["family"] == "supplemental_metric"])
        save_csv(output / "row_normalized_confusion_ci.csv", [r for r in rows if r["family"] == "row_normalized_confusion"])
        save_csv(output / "paired_differences.csv", differences)
        b.write_json(output / "confusion_matrices.json", confusions)
        draw_confusions(confusions, models, output, False, renderer)
        draw_confusions(confusions, models, output, True, renderer)
        summary = ["# Confusion matrices and supplementary metrics", "",
                   "**VALIDATION FIXTURE ONLY: historical predictions; not results of the current retraining.**" if validation_fixture
                   else "Completed single-seed comparison; cached predictions only.", "",
                   "![Raw counts](confusion_counts.png)", "", "![Row-normalized percentages](confusion_row_normalized.png)", "",
                   "Counts/support are descriptive and have no confidence interval. Each row-normalized cell is P(predicted class | true class); its 95% interval is in `row_normalized_confusion_ci.csv`.", "",
                   "`supplemental_metrics.csv`: class-specific specificity (TN/(TN+FP)), NPV (TN/(TN+FN)); multiclass MCC, unweighted Cohen kappa, multiclass Brier score (sum over four classes, range 0-2, no division by class count), and unweighted natural-log loss. Lower Brier/log loss is better; higher specificity/NPV/MCC/kappa is better.", "",
                   "Log loss uses stored continuous true-class probabilities clipped to [float64 epsilon, 1]. Undefined ratios/kappa are omitted from percentiles and the valid replicate count is reported; degenerate MCC is 0 (scikit-learn convention).", "",
                   "95% percentile intervals use 1000 shared draws, exactly the parent benchmark's lexical alignment and RNG seeds 10042/10043/10044. PTB-XL and Chapman use patients; Georgia uses records because no patient mapping is available. Paired differences use the same draws. Intervals condition on these fixed fitted checkpoints and exclude training variability; exploratory multiple comparisons are not multiplicity-adjusted.", "",
                   "The parent benchmark's 29 metrics, report and manifest are unchanged. This supplement adds 12 metrics and 16 confusion rates per model/cohort; `paired_differences.csv` includes the corresponding pairwise differences. There is no seed averaging or ensemble.", ""]
        (output / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
        b.require(b.sha256(comparison / "manifest.json") == parent_sha, "Parent changed during supplement")
        outputs = {str(p.relative_to(output)): b.sha256(p) for p in sorted(output.iterdir())
                   if p.is_file() and p.name != "manifest.json"}
        record.update(execution_status="completed", completed_at_chicago=now(), exit_status=0,
                      output_sha256=outputs, metric_rows=len(rows), paired_difference_rows=len(differences),
                      confusion_panels=len(confusions))
        b.write_json(completed, record)
        LOG.info("SUPPLEMENT_COMPLETED fingerprint=%s panels=%d metric_rows=%d", fingerprint, len(confusions), len(rows))
        return record
    except BaseException as error:
        record.update(execution_status="failed", ended_at_chicago=now(), exit_status=1, error=repr(error))
        b.write_json(completed, record)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pdftoppm", default="pdftoppm")
    parser.add_argument("--validation-fixture", action="store_true", help="Explicitly label temporary validation using historical cached results")
    args = parser.parse_args(argv)
    output = (args.output or args.comparison / "supplemental").resolve()
    validate_output(args.comparison, output)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    log = output / "logs" / ("supplement_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + ".log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log), logging.StreamHandler(sys.stdout)], force=True)
    LOG.info("START_CHICAGO=%s COMMAND=%s PROGRAM_SHA256=%s resources=local_1CPU no_training_or_inference=true",
             now(), shlex.join([sys.executable, *sys.argv]), b.sha256(__file__))
    try:
        generate(args.comparison, output, args.project_dir, args.pdftoppm, args.validation_fixture)
        LOG.info("END_CHICAGO=%s EXIT_STATUS=0", now())
        return 0
    except BaseException:
        LOG.exception("END_CHICAGO=%s EXIT_STATUS=1", now())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
