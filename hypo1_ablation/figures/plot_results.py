#!/usr/bin/env python3
"""Render paired-difference forest plots from the frozen ablation CSV reports.

No inference or bootstrap is rerun. Run from any directory, for example:
  python figures/plot_results.py --project-root . --output-dir figures
The project root must contain baseline_bench/comparisons/main_v2_ablation_v1/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

DATASETS = ("test", "chapman_shaoxing", "georgia")
DATASET_LABELS = ("PTB-XL (fold 10)", "Chapman", "Georgia")
VARIANTS = ("main_v2_no_positional", "main_v2_no_cnn_fusion", "main_v2_no_transformer_fusion")
VARIANT_LABELS = ("Exp. 1: no PE", "Exp. 2: no CNN fusion", "Exp. 3: no Transformer fusion")
COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "^")
CLASSES = ("CD", "STTC", "HYP")
FINGERPRINT = "db099405c8db4ee5a6c25d0cb7f47e6fb15a3af48f0feee71c459873afb0c71a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(rows, dataset, model, metric, cls):
    matches = [row for row in rows if row["dataset"] == dataset
               and row["analysis"] == "primary" and row["model"] == model
               and row["metric"] == metric and row["class"] == cls]
    assert len(matches) == 1, (dataset, model, metric, cls, len(matches))
    row = matches[0]
    assert row["report_fingerprint"] == FINGERPRINT
    assert row["comparison_status"] == "complete" and row["seed"] == "44"
    assert row["bootstrap_repetitions"] == "1000" and float(row["ci_level"]) == .95
    assert all(math.isfinite(float(row[k])) for k in ("estimate", "ci_low", "ci_high"))
    assert float(row["ci_low"]) <= float(row["ci_high"])
    return row


def verify_originals(directory, points):
    """Verify archival screenshot-derived tables against unrounded metrics."""
    if not directory.is_dir():
        return {"status": "not_present"}
    models = ("main_v2",) + VARIANTS
    checks = {"macro_f1_values": 0, "recall_values": 0, "recall_deltas": 0}
    originals = {}
    for kind in ("macro_f1", "recall"):
        stem = "model_ablation_" + kind + "_table"
        metadata = json.loads((directory / (stem + ".json")).read_text())
        assert sha(directory / (stem + ".png")) == metadata["output_sha256"]
        assert sha(directory / (stem + "_source.md")) == metadata["input_sha256"]
        originals[stem] = {p.name: sha(p) for p in sorted(directory.glob(stem + "*"))}
        if kind == "macro_f1":
            assert len(metadata["rows"]) == 4
            for i, model in enumerate(models):
                for j, dataset in enumerate(DATASETS):
                    value = float(select(points, dataset, model, "macro_f1", "all")["estimate"])
                    assert metadata["rows"][i][j + 1] == f"{value:.4f}"
                    checks["macro_f1_values"] += 1
        else:
            assert len(metadata["rows"]) == 9
            for d, dataset in enumerate(DATASETS):
                for c, cls in enumerate(CLASSES):
                    cells = metadata["rows"][d * 3 + c]
                    assert cells[1] == cls
                    full = float(select(points, dataset, "main_v2", "recall", cls)["estimate"])
                    for m, model in enumerate(models):
                        value = float(select(points, dataset, model, "recall", cls)["estimate"])
                        numbers = re.findall(r"[+\-]?\d+\.\d+", cells[m + 2].replace("−", "-"))
                        assert numbers[0] == f"{value * 100:.2f}"
                        checks["recall_values"] += 1
                        if m:
                            assert numbers[1] == f"{(value - full) * 100:+.2f}"
                            checks["recall_deltas"] += 1
    return {"status": "pass", "checks": checks, "files": originals}


def decorate(ax, lim, ticklabels):
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--", zorder=1)
    ax.grid(axis="x", color="#e7e7e7", linewidth=.8, zorder=0)
    ax.set_xlim(*lim)
    ax.set_ylim(-.55, 2.55)
    ax.set_yticks((2, 1, 0), labels=ticklabels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#aaaaaa")


def plot_row(ax, row, index, multiplier=1.):
    lo, value, hi = (float(row[k]) * multiplier for k in ("ci_low", "estimate", "ci_high"))
    # Separate interval and point also handle a percentile interval that does not contain its point.
    ax.hlines(2 - index, lo, hi, color=COLORS[index], linewidth=2.0, zorder=2)
    ax.vlines((lo, hi), 2 - index - .075, 2 - index + .075, color=COLORS[index], linewidth=1.4)
    ax.plot(value, 2 - index, marker=MARKERS[index], color=COLORS[index], markersize=6, zorder=3)


def footer(fig, bottom):
    fig.text(.5, bottom, "Full V2 minus ablation: positive differences favor full V2; negative differences favor the ablation.",
             ha="center", fontsize=9)
    fig.text(.5, bottom - .04, "95% paired bootstrap CIs, 1,000 draws; patients for PTB-XL/Chapman, records for Georgia.",
             ha="center", fontsize=8.5)
    fig.text(.5, bottom - .08, "Fixed seed 44: test-sampling uncertainty only, excluding training-seed variability; unadjusted exploratory comparisons.",
             ha="center", fontsize=8.5)


def save(fig, destination):
    outputs = []
    for ext in ("png", "pdf"):
        path = destination.with_suffix("." + ext)
        metadata = {"Creator": "hypo1_ablation/figures/plot_results.py"}
        if ext == "pdf":
            metadata.update({"CreationDate": None, "ModDate": None})
        fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
        outputs.append({"file": path.name, "sha256": sha(path)})
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report = root / "baseline_bench/comparisons/main_v2_ablation_v1/reports"
    inputs = [report / "metrics.csv", report / "paired_differences.csv"]
    with inputs[0].open(newline="") as handle:
        points = list(csv.DictReader(handle))
    with inputs[1].open(newline="") as handle:
        differences = list(csv.DictReader(handle))
    selected = []
    for dataset in DATASETS:
        for variant in VARIANTS:
            for metric, cls in [("macro_f1", "all")] + [("recall", c) for c in CLASSES]:
                row = select(differences, dataset, "main_v2_minus_" + variant, metric, cls)
                full = select(points, dataset, "main_v2", metric, cls)
                ablated = select(points, dataset, variant, metric, cls)
                expected = float(full["estimate"]) - float(ablated["estimate"])
                assert math.isclose(float(row["estimate"]), expected, rel_tol=0, abs_tol=1e-12)
                selected.append(row)
    originals = verify_originals(out / "original", points)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
    outputs = []
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7))
    fig.subplots_adjust(left=.245, right=.98, top=.72, bottom=.29, wspace=.16)
    fig.suptitle("Macro-F1: paired effect of removing each module", y=.94, fontsize=16, fontweight="bold")
    fig.text(.5, .855, "All nine 95% confidence intervals include zero.", ha="center", fontsize=11)
    for j, dataset in enumerate(DATASETS):
        ax = axes[j]
        decorate(ax, (-.04, .04), VARIANT_LABELS if j == 0 else ("", "", ""))
        ax.set_title(DATASET_LABELS[j], fontsize=11, pad=12)
        ax.set_xticks((-.04, -.02, 0, .02, .04))
        for i, variant in enumerate(VARIANTS):
            row = select(differences, dataset, "main_v2_minus_" + variant, "macro_f1", "all")
            assert float(row["ci_low"]) <= 0 <= float(row["ci_high"])
            plot_row(ax, row, i)
    fig.text(.61, .18, "Macro-F1 difference (full V2 − ablation)", ha="center", fontsize=11)
    footer(fig, .115)
    outputs += save(fig, out / "macro_f1_paired_difference")

    fig, axes = plt.subplots(3, 3, figsize=(12.6, 8.8))
    fig.subplots_adjust(left=.13, right=.98, top=.78, bottom=.22, hspace=.36, wspace=.13)
    fig.suptitle("Abnormal-class recall: paired effect of removing each module", y=.965, fontsize=16, fontweight="bold")
    handles = [Line2D([0], [0], color=COLORS[i], marker=MARKERS[i], lw=2,
                      label=VARIANT_LABELS[i]) for i in range(3)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .915), ncol=3,
               frameon=False, fontsize=10)
    for c, cls in enumerate(CLASSES):
        for d, dataset in enumerate(DATASETS):
            ax = axes[c, d]
            decorate(ax, (-15, 20), ("Exp. 1", "Exp. 2", "Exp. 3") if d == 0 else ("", "", ""))
            ax.set_xticks((-10, 0, 10, 20))
            if c == 0:
                ax.set_title(DATASET_LABELS[d], fontsize=11, pad=13)
            if d == 0:
                ax.set_ylabel(cls, rotation=0, labelpad=37, fontsize=12, fontweight="bold", va="center")
            for i, variant in enumerate(VARIANTS):
                plot_row(ax, select(differences, dataset, "main_v2_minus_" + variant, "recall", cls), i, 100)
    fig.text(.555, .155, "Recall difference (full V2 − ablation), percentage points", ha="center", fontsize=11)
    footer(fig, .105)
    outputs += save(fig, out / "abnormal_recall_paired_difference")
    with (out / "plotted_contrasts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    audit = {
        "status": "pass", "start_utc": started,
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join([sys.executable] + sys.argv), "working_directory": str(Path.cwd()),
        "resources": "1 CPU thread; no GPU; no inference; no bootstrap recomputation",
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "program_sha256": sha(__file__),
        "inputs": {str(p.relative_to(root)): sha(p) for p in inputs},
        "report_fingerprint": FINGERPRINT, "plotted_contrasts": len(selected),
        "contrast_point_checks": 36, "archival_table_validation": originals,
        "direction": "full V2 minus ablation; recall scaled by 100 to percentage points",
        "ci_scope": "single fitted seed44; 1000 paired bootstrap draws; test sampling only; unadjusted",
        "outputs": outputs + [{"file": "plotted_contrasts.csv", "sha256": sha(out / "plotted_contrasts.csv")}]
    }
    (out / "plot_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
