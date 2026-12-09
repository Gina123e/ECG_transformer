#!/usr/bin/env python3
"""Reflow frozen subgroup figures for papers without recalculating statistics.

The original renderer creates the artists.  This program changes only typography
and placement, then verifies that every plotted coordinate, interval, image array
and matrix annotation is unchanged.  Original figures and statistics are retained.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from unittest.mock import patch

import numpy as np

TASK = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(TASK / "logs/matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text

LOG = logging.getLogger("paper_figures")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def data_signature(fig):
    """Sign original artist data, including CI caps and reference-line values."""
    payload = []
    for ax in fig.axes:
        def array(value):
            a = np.ma.asarray(value)
            return {"shape": list(a.shape), "values": a.filled(np.nan).tolist()}
        payload.append({
            "lines": [{"x": array(line.get_xdata(orig=False)),
                       "y": array(line.get_ydata(orig=False))} for line in ax.lines],
            "images": [array(im.get_array()) for im in ax.images],
            "matrix_annotations": [{"text": text.get_text(), "xy": list(text.get_position())}
                                   for text in ax.texts],
            "collections": [None if obj.get_array() is None else array(obj.get_array())
                            for obj in ax.collections],
            "limits": [list(ax.get_xlim()), list(ax.get_ylim())],
        })
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()
    return hashlib.sha256(encoded).hexdigest(), payload


def move_legend(legend, anchor, fontsize=7):
    # Figure-relative transforms remain correct when savefig crops a tight bbox.
    # A freshly constructed transform of parent.bbox follows the temporary crop
    # instead and can move an otherwise visible figure legend outside the file.
    transform = legend.axes.transAxes if legend.axes is not None else legend.get_figure().transFigure
    legend.set_bbox_to_anchor(anchor, transform=transform)
    for text in legend.get_texts():
        text.set_fontsize(fontsize)
    for artist in legend.legend_handles:
        if hasattr(artist, "set_markersize"):
            artist.set_markersize(3.5)


def format_axes(fig):
    for text in fig.findobj(match=Text):
        text.set_fontsize(7)
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=6.5, pad=3, width=.5)
        tick_labels = [text.get_text() for text in ax.get_yticklabels()]
        if any("Unknown / missing" in text for text in tick_labels):
            ax.set_yticklabels([text.replace("Unknown / missing", "Unknown")
                                for text in tick_labels], fontsize=6.5)
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        ax.xaxis.labelpad = 3
        ax.yaxis.labelpad = 3
        ax.title.set_fontsize(8)
        ax.title.set_fontweight("normal")
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
        for line in ax.lines:
            line.set_linewidth(.65)
            line.set_markersize(3.2)
            line.set_markeredgewidth(.7)
        for line in ax.get_xgridlines() + ax.get_ygridlines():
            line.set_linewidth(.4)
        for text in ax.texts:
            text.set_fontsize(6.5)


def reflow(fig, stem):
    # Figure-level title and explanatory footers belong in the separate caption.
    removed = [text.get_text() for text in fig.texts]
    for text in list(fig.texts):
        text.remove()
    fig._suptitle = None
    fig.set_layout_engine(None)
    format_axes(fig)
    axes = fig.axes
    if stem == "06_quality_annotations":
        fig.set_size_inches(7.2, 2.65, forward=True)
        rectangles = [[.110, .245, .130, .535], [.365, .245, .145, .535],
                      [.585, .245, .180, .535], [.815, .245, .180, .535]]
        titles = ["(1) Error rate", "(2) Class recall", "(3) No annotation", "(4) Artifact annotated"]
        for ax, rect, title in zip(axes, rectangles, titles):
            ax.set_position(rect)
            ax.set_title(title, fontsize=7, pad=7)
        short = [text.get_text().replace("No artifact annotation", "No annotation")
                 .replace("Artifact annotated", "Annotated") for text in axes[0].get_yticklabels()]
        for ax in axes[:2]:
            ax.set_yticklabels(short, fontsize=6.5)
        for ax, group in zip(axes[2:], short):
            ax.set_title(ax.get_title() + "\n" + group.splitlines()[-1], fontsize=7, pad=5)
            ax.set_xlabel("Predicted class", fontsize=6.5)
            ax.set_ylabel("True class", fontsize=6.5)
            ax.tick_params(axis="both", labelsize=6, pad=2)
            for text in ax.texts:
                text.set_fontsize(6)
        axes[3].set_ylabel("")
        for legend in fig.legends:
            move_legend(legend, (.5, .95))
    elif stem == "01_cohort_confusion":
        fig.set_size_inches(7.2, 2.65, forward=True)
        for i, ax in enumerate(axes[:3]):
            ax.set_position([.065 + i * .295, .22, .235, .64])
            ax.set_title(f"({i+1}) " + ax.get_title(), fontsize=8, pad=7)
            if i:
                ax.set_ylabel("")
        axes[3].set_position([.94, .25, .012, .57])
        axes[3].tick_params(labelsize=6)
        axes[3].yaxis.label.set_fontsize(6.5)
    elif stem in {"07_site", "08_device"}:
        height = 3.2 if stem == "08_device" else 2.65
        fig.set_size_inches(7.2, height, forward=True)
        for i, ax in enumerate(axes):
            ax.set_position([.17 + i * .48, .17, .32, .62])
            ax.set_title(("(1) Error rate", "(2) Class recall")[i], fontsize=8, pad=8)
        if axes[0].get_legend():
            old = axes[0].get_legend()
            old.get_texts()[0].set_text("PTB-XL overall")
            move_legend(old, (.5, 1.16), 6.5)
        for legend in fig.legends:
            move_legend(legend, (.79, .955), 6.5)
    else:
        recall = stem in {"03_age_recall", "05_sex_recall"}
        if stem.startswith("03_"):
            height = 3.65
        elif stem.startswith("02_"):
            height = 3.15
        elif stem.startswith("09_"):
            height = 3.05
        else:
            height = 2.65
        fig.set_size_inches(7.2, height, forward=True)
        bottom, top = (.14, .82) if recall else (.16, .87)
        for i, ax in enumerate(axes):
            ax.set_position([.115 + i * .325, bottom, .225, top - bottom])
            ax.set_title(f"({i+1}) " + ax.get_title(), fontsize=8, pad=8)
            if stem == "09_label_multiplicity":
                texts = [t.get_text().replace("One target label", "One target")
                         .replace("Multiple target labels", "≥2 targets")
                         .replace("No target labels", "No targets") for t in ax.get_yticklabels()]
                ax.set_yticklabels(texts, fontsize=6.5)
        for legend in fig.legends:
            move_legend(legend, (.5, .965), 7)
    fig.canvas.draw()
    assert not fig.texts, "Figure-level title or footnote remains"
    return removed


def render_failure_modes(args, log_path):
    """Visualize audited counts and existing CIs without changing frozen results."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    started = timestamp()
    results = args.results_dir
    frozen = json.loads((results / "manifest.json").read_text())
    protected = {TASK / name: digest for name, digest in frozen["outputs"].items()}
    protected.update({path: sha256(path) for path in args.figures_dir.glob("0*_paper.*")})
    for path, digest in protected.items():
        assert sha256(path) == digest, f"Frozen artifact changed: {path}"
    filenames = ["confusion_rates.csv", "joined_records.csv", "class_distribution.csv"]
    sources = [Path(__file__), TASK / "run_paper_figures.sh", TASK / "FIGURE_CAPTIONS.md"]
    inputs = [results / name for name in filenames] + [results / "manifest.json"]
    def read_csv(name):
        with (results / name).open(newline="") as stream:
            return list(csv.DictReader(stream))
    rates, joined, distribution = [read_csv(name) for name in filenames]
    cohorts = ["test", "chapman_shaoxing", "georgia"]
    cohort_names = ["PTB-XL", "Chapman", "Georgia"]
    modes = [("Normal", "STTC"), ("HYP", "STTC")]
    classes = ["Normal", "CD", "STTC", "HYP"]
    all_data = {"model": "V2, seed 44, epoch 11", "primary_only": True,
                "panel_1_denominator": "records of the corresponding frozen true class",
                "panel_2_denominator": "errors in the corresponding directed error group",
                "panel_3_denominator": "all eligible records in the split or cohort",
                "panel_2_uncertainty": "descriptive counts; no interval calculated",
                "directed_errors": [], "class_distribution": []}
    for d, expected in zip(cohorts, [1798, 8795, 8486]):
        rows = [r for r in joined if r["dataset"] == d and r["primary"] == "True"]
        assert len(rows) == expected
        for truth, prediction in modes:
            saved = next(r for r in rates if
                         (r["dataset"], r["analysis"], r["dimension"], r["group"],
                          r["true_class"], r["predicted_class"]) ==
                         (d, "primary", "overall", "All", truth, prediction))
            true_rows = [r for r in rows if r["true_class"] == truth]
            errors = [r for r in true_rows if r["predicted_class"] == prediction]
            positive = sum(int(r["indicator_STTC"]) for r in errors)
            assert len(errors) == int(saved["count"])
            assert len(true_rows) == int(saved["class_support"])
            assert positive == sum(int(r["alternate_positive_error"]) for r in errors)
            assert np.isclose(len(errors) / len(true_rows), float(saved["rate"]), rtol=0, atol=1e-12)
            all_data["directed_errors"].append({
                "dataset": d, "true_class": truth, "predicted_class": prediction,
                "error_count": len(errors), "true_class_support": len(true_rows),
                "error_rate": float(saved["rate"]), "ci_low": float(saved["ci_low"]),
                "ci_high": float(saved["ci_high"]), "original_STTC_positive_count": positive,
                "original_STTC_positive_fraction": positive / len(errors)})
    for d, expected in zip(["ptbxl_train", "ptbxl_test", "chapman_shaoxing", "georgia"],
                           [14204, 1798, 8795, 8486]):
        subset = [next(r for r in distribution if r["dataset"] == d and r["class"] == c)
                  for c in classes]
        assert sum(int(r["n"]) for r in subset) == expected
        for r in subset:
            assert np.isclose(int(r["n"]) / expected, float(r["fraction"]), rtol=0, atol=1e-12)
            all_data["class_distribution"].append({"dataset": d, "class": r["class"],
                "n": int(r["n"]), "fraction": float(r["fraction"]), "cohort_n": expected})
    for path in sources + inputs:
        LOG.info("SHA256 %s %s", sha256(path), path)
    LOG.info("FAILURE_MODES_START command=%s pid=%d model=%s bootstrap=not_rerun", sys.argv, os.getpid(), all_data["model"])

    caption_source = (TASK / "FIGURE_CAPTIONS.md").read_text()
    section = re.search(r"^## 10\b.*?(?=^## |\Z)", caption_source, re.M | re.S)
    assert section, "Missing separate figure 10 caption"
    def field(name):
        match = re.search(r"\*\*" + re.escape(name) + r"\*\*\s*(.*?)(?=\n\s*\*\*|\Z)", section.group(), re.S)
        assert match, name
        return match.group(1).strip()
    title, caption, chinese = field("Title:"), field("Caption:"), field("中文说明：")
    colors = ["#0072B2", "#D55E00"]
    class_colors = ["#A6ADB4", "#009E73", "#8172B3", "#E6AB02"]
    style = {"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
             "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
             "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
    with matplotlib.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.05),
                                  gridspec_kw={"width_ratios": [1, 1, 1.22]})
        fig.subplots_adjust(left=.095, right=.987, bottom=.21, top=.74, wspace=.50)
        ybase = np.array([2., 1., 0.])
        for ax in axes:
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_linewidth(.5)
            ax.tick_params(axis="both", width=.5, length=2.5)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color="#DEE2E6", linewidth=.45)
            ax.set_axisbelow(True)
        for ax in axes[:2]:
            ax.set_ylim(-.55, 2.55)
            ax.set_yticks(ybase)
        axes[0].set_yticklabels(cohort_names)
        axes[1].set_yticklabels([])
        plotted = []
        for j, (truth, prediction) in enumerate(modes):
            selected = [next(r for r in all_data["directed_errors"] if
                            r["dataset"] == d and r["true_class"] == truth) for d in cohorts]
            yy = ybase + (.17 if j == 0 else -.17)
            values = np.array([r["error_rate"] for r in selected]) * 100
            lower = np.array([r["ci_low"] for r in selected]) * 100
            upper = np.array([r["ci_high"] for r in selected]) * 100
            bars = axes[0].barh(yy, values, height=.25, color=colors[j], zorder=2)
            axes[0].errorbar(values, yy, xerr=[values-lower, upper-values], fmt="none",
                            ecolor="#263238", elinewidth=.65, capsize=2, capthick=.65, zorder=3)
            for bar, value, high, y in zip(bars, values, upper, yy):
                assert np.isclose(bar.get_width(), value)
                axes[0].text(high+1.4, y, f"{value:.1f}", va="center", fontsize=6.5)
                plotted.append(float(bar.get_width()))
            fractions = np.array([r["original_STTC_positive_fraction"] for r in selected]) * 100
            bars = axes[1].barh(yy, fractions, height=.25, color=colors[j], zorder=2)
            for bar, value, row, y in zip(bars, fractions, selected, yy):
                assert np.isclose(bar.get_width(), value)
                axes[1].text(2.2, y, f"{row['original_STTC_positive_count']}/{row['error_count']}",
                             color="white", va="center", fontsize=6.2)
                axes[1].text(value+2, y, f"{value:.1f}", va="center", fontsize=6.5)
                plotted.append(float(bar.get_width()))
        axes[0].set(xlim=(0, 52), xticks=[0, 10, 20, 30, 40, 50], xlabel="Directed error rate (%)")
        axes[1].set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="STTC also positive (%)")
        axes[0].set_title("(1) Recurring errors", pad=30, loc="left")
        axes[1].set_title("(2) Original-label overlap", pad=30, loc="left")
        fig.legend([Patch(facecolor=c) for c in colors], ["Normal → STTC", "HYP → STTC"],
                   loc="upper left", bbox_to_anchor=(.088, .88), ncol=2, frameon=False,
                   handlelength=1.1, columnspacing=1.4, fontsize=6.8)
        yprior = np.array([3., 2., 1., 0.])
        left = np.zeros(4)
        prior_datasets = ["ptbxl_train", "ptbxl_test", "chapman_shaoxing", "georgia"]
        for c, color in zip(classes, class_colors):
            values = np.array([next(r["fraction"] for r in all_data["class_distribution"]
                                   if r["dataset"] == d and r["class"] == c) for d in prior_datasets]) * 100
            bars = axes[2].barh(yprior, values, left=left, height=.58, color=color,
                                edgecolor="white", linewidth=.45, zorder=2)
            for bar, value, start, y in zip(bars, values, left, yprior):
                assert np.isclose(bar.get_width(), value)
                axes[2].text(start+value/2, y, f"{value:.1f}", ha="center", va="center",
                             color="white" if c in ["CD", "STTC"] else "#1F2933", fontsize=5.8)
                plotted.append(float(bar.get_width()))
            left += values
        assert np.allclose(left, 100)
        axes[2].set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(-.65, 3.65),
                    yticks=yprior, yticklabels=["Train", "PTB-XL", "Chapman", "Georgia"],
                    xlabel="Class proportion (%)")
        axes[2].set_title("(3) Class distribution", pad=30, loc="left")
        axes[2].legend([Patch(facecolor=c) for c in class_colors], classes, frameon=False,
                       loc="lower left", bbox_to_anchor=(-.02, 1.015), ncol=2,
                       handlelength=.9, handletextpad=.45, columnspacing=.8,
                       labelspacing=.3, borderaxespad=0, fontsize=6.2)
        fig.canvas.draw()
        # All annotations and labels must fit within the saved canvas.
        renderer = fig.canvas.get_renderer()
        bounds = fig.bbox
        for text in fig.findobj(match=Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                assert box.x0 >= -.5 and box.y0 >= -.5 and box.x1 <= bounds.x1+.5 and box.y1 <= bounds.y1+.5, text.get_text()
        assert not fig.texts, "Overall title and explanatory footnotes belong outside the figure"
        stem = "10_failure_modes_evidence_paper"
        outputs = []
        for extension in ["png", "pdf", "svg"]:
            path = args.figures_dir / f"{stem}.{extension}"
            fig.savefig(path, dpi=args.dpi, facecolor="white")
            outputs.append(path)
            LOG.info("SAVED %s SHA256=%s", path, sha256(path))
        plt.close(fig)
    text_path = args.figures_dir / f"{stem}.txt"
    text_path.write_text(f"Title: {title}\n\nCaption: {caption}\n\n中文说明：\n{chinese}\n")
    outputs.append(text_path)
    data_path = results / "failure_modes_figure_data.json"
    data_path.write_text(json.dumps(all_data, indent=2) + "\n")
    outputs.append(data_path)
    gallery = TASK / "PAPER_FIGURES.html"
    if gallery.is_file():
        card = ('<section id="figure-10"><h2>Figure 10. '+html.escape(title)+'</h2>'
                f'<img src="figures/{stem}.png" alt="'+html.escape(title)+'">'
                '<p class="caption">'+html.escape(caption)+'</p><p class="links">'+
                ' · '.join(f'<a href="figures/{stem}.{ext}" download>{label}</a>' for ext,label in
                           [('png','PNG (600 dpi)'),('pdf','Vector PDF'),('svg','Vector SVG'),('txt','Title & caption')])+
                '</p><details><summary>中文说明</summary><p>'+html.escape(chinese)+'</p></details></section>')
        page = gallery.read_text()
        page = re.sub(r'<section id="figure-10">.*?</section>', '', page, flags=re.S)
        assert '</main>' in page
        gallery.write_text(page.replace('</main>', card+'</main>'))
        outputs.append(gallery)
    for path, digest in protected.items():
        assert sha256(path) == digest, f"Protected artifact changed: {path}"
    manifest = {"status": "complete", "started_utc": started, "ended_utc": timestamp(),
                "command": sys.argv, "log": str(log_path.relative_to(TASK.parent)),
                "environment": {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
                "sources": {str(p.relative_to(TASK.parent)): sha256(p) for p in sources},
                "inputs": {str(p.relative_to(TASK.parent)): sha256(p) for p in inputs},
                "outputs": {str(p.relative_to(TASK)): sha256(p) for p in outputs},
                "verified": {"directed_error_rates_and_CIs": 6, "original_positive_fractions": 6,
                             "class_proportions": 16, "bar_widths_match_data": len(plotted),
                             "original_outputs_unchanged": len(frozen["outputs"]),
                             "original_paper_artifacts_unchanged": len(protected)-len(frozen["outputs"]),
                             "text_within_canvas": True, "figure_level_titles_or_footnotes": 0},
                "design": {"layout": "1 row x 3 panels", "size_inches": [7.2, 3.05], "dpi": args.dpi,
                           "bootstrap_rerun": False, "causal_claim": False}}
    (args.figures_dir / "failure_modes_plot_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    LOG.info("COMPLETE failure_modes=1 plotted_values=%d protected=%d exit_status=0", len(plotted), len(protected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=TASK / "results")
    parser.add_argument("--figures-dir", type=Path, default=TASK / "figures")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--failure-modes", action="store_true", help="Render only the new three-panel evidence figure from existing results")
    args = parser.parse_args()
    assert args.dpi >= 300, "Publication PNG resolution must be at least 300 dpi"
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    logs = TASK / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"paper_render_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_path), logging.StreamHandler()])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    if args.failure_modes:
        try:
            render_failure_modes(args, log_path)
        except Exception:
            LOG.exception("FAILED failure_modes exit_status=1")
            raise
        return
    started = timestamp()
    source_files = [Path(__file__), TASK / "analyze.py", TASK.parent / "baseline_bench/benchmark.py"]
    input_files = [args.results_dir / "subgroup_metrics.csv", args.results_dir / "confusion_matrices.json"]
    protected_files = sorted(args.results_dir.glob("*.csv")) + [args.results_dir / "manifest.json"]
    protected_files += [p for p in args.figures_dir.glob("*")
                        if "_paper" not in p.name and p.name != "paper_plot_manifest.json"]
    original_hashes = {str(p): sha256(p) for p in protected_files if p.is_file()}
    LOG.info("START command=%s pid=%d environment=%s", sys.argv, os.getpid(),
             {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__})
    for path in source_files + input_files:
        LOG.info("SHA256 %s %s", sha256(path), path)
    spec = importlib.util.spec_from_file_location("frozen_subgroup_analysis", TASK / "analyze.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    savefig = Figure.savefig
    manifest = {"started_utc": started, "status": "running", "command": sys.argv,
                "environment": {"python": sys.version, "numpy": np.__version__,
                                "matplotlib": matplotlib.__version__, "platform": platform.platform()},
                "source_hashes": {str(p.relative_to(TASK.parent)): sha256(p) for p in source_files},
                "input_hashes": {str(p.relative_to(TASK.parent)): sha256(p) for p in input_files},
                "design": {"width_inches": 7.2, "png_dpi": args.dpi, "pdf_fonttype": 42,
                           "quality_panel_layout": "1 row x 4 columns", "figure_titles": "external captions",
                           "statistics_recalculated": False}, "figures": {}}

    def paper_savefig(fig, filename, **kwargs):
        filename = Path(filename)
        stem = filename.stem
        target = args.figures_dir / f"{stem}_paper{filename.suffix}"
        if stem not in manifest["figures"]:
            before, values = data_signature(fig)
            removed = reflow(fig, stem)
            after, _ = data_signature(fig)
            assert before == after, f"Plotted data changed during reflow: {stem}"
            manifest["figures"][stem] = {
                "data_signature_before": before, "data_signature_after": after,
                "data_preserved": True, "footer_count": len(fig.texts),
                "removed_figure_text": removed,
                "size_inches": fig.get_size_inches().tolist(),
                "axes_rectangles": [list(ax.get_position().bounds) for ax in fig.axes],
                "panel_titles": [ax.get_title() for ax in fig.axes],
                "line_count": sum(len(ax.lines) for ax in fig.axes),
                "matrix_cell_annotation_count": sum(len(ax.texts) for ax in fig.axes),
                "outputs": {},
            }
        # Tight bounding removes only whitespace; padding prevents glyph clipping.
        savefig(fig, target, dpi=args.dpi, facecolor="white", bbox_inches="tight", pad_inches=.035)
        manifest["figures"][stem]["outputs"][target.name] = {
            "sha256": sha256(target), "bytes": target.stat().st_size}
        LOG.info("SAVED %s SHA256=%s", target, sha256(target))

    try:
        with tempfile.TemporaryDirectory(prefix="paper_stage_", dir=logs) as staging:
            with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}), patch.object(Figure, "savefig", paper_savefig):
                original.render_figures(args.results_dir, Path(staging))
        assert len(manifest["figures"]) == 9, "Expected all nine original figures"
        for name, digest in original_hashes.items():
            assert sha256(name) == digest, "Protected artifact changed: " + name
        manifest["protected_artifacts_unchanged"] = original_hashes
        manifest["ended_utc"] = timestamp()
        manifest["status"] = "complete"
        manifest["log"] = str(log_path.relative_to(TASK.parent))
        path = args.figures_dir / "paper_plot_manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        LOG.info("COMPLETE figures=9 files=18 protected=%d exit_status=0", len(original_hashes))
    except Exception:
        LOG.exception("FAILED exit_status=1")
        raise


if __name__ == "__main__":
    main()
