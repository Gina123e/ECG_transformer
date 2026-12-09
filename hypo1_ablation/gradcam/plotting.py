"""Scientific figures for gradcam.py; all scores are read from its saved NPZs.

``render_run(run_dir, figure_root=None)`` writes PNG/PDF figures and returns paths
relative to the output root; ``figure_root`` leaves the source run untouched.
Figures compare locations of positive Grad-CAM scores, not absolute importance.
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np


CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORT_NAMES = {
    "test": "PTB-XL (fold 10)", "ptbxl": "PTB-XL (fold 10)",
    "ptbxl_fold10": "PTB-XL (fold 10)", "chapman_shaoxing": "Chapman",
    "chapman": "Chapman", "georgia": "Georgia",
}
MAPS = (
    ("cnn", "CNN fusion output", "#0072B2", "-"),
    ("transformer", "Transformer final output (patch/max-pool path)", "#D55E00", "--"),
    ("transformer_input", "Last Transformer block input (supplement)", "#009E73", ":"),
)
STRIP_LABELS = ("CNN fusion", "TF final: patch path", "TF last-block input")
POSITION_TIME = (np.arange(100) + .5) * .05


def _name(cohort):
    return COHORT_NAMES.get(cohort, cohort.replace("_", " "))


def _load_result(path):
    """Load only the arrays needed for plotting, with no pickle deserialization."""
    required = ("record_id", "y_true", "target_class", "fp32_pred")
    with np.load(path, allow_pickle=False) as z:
        result = {key: z[key] for key in required}
        result.update({f"{key}_normalized": z[f"{key}_normalized"]
                       for key, _, _, _ in MAPS})
    n = len(result["record_id"])
    for key in required:
        if result[key].shape != (n,):
            raise ValueError(f"{path}: {key} must have shape ({n},)")
    for key in ("y_true", "target_class", "fp32_pred"):
        if not np.isin(result[key], np.arange(4)).all():
            raise ValueError(f"{path}: invalid class IDs in {key}")
    for key, _, _, _ in MAPS:
        values = result[f"{key}_normalized"]
        if values.shape != (n, 100) or not np.isfinite(values).all():
            raise ValueError(f"{path}: {key} map must be finite with shape ({n},100)")
        if np.any(values < 0) or np.any(values > 1 + 1e-6):
            raise ValueError(f"{path}: {key} normalized map outside [0,1]")
    return result


def _save(fig, stem, run_dir):
    paths = []
    for suffix in ("png", "pdf"):
        path = stem.with_suffix("." + suffix)
        fig.savefig(path, dpi=300, facecolor="white")
        paths.append(path.relative_to(run_dir).as_posix())
    plt.close(fig)
    return paths


def _examples(run_dir, cohort, result, figure_root):
    path = run_dir / "examples" / f"{cohort}.npz"
    if not path.exists():
        return []
    with np.load(path, allow_pickle=False) as z:
        indices = z["row_indices"].astype(int)
        signals = z["x"]
    if len(indices) == 0:
        return []
    if signals.shape != (len(indices), 12, 2500):
        raise ValueError(f"{path}: example ECG must have shape (K,12,2500)")
    if not np.isfinite(signals).all():
        raise ValueError(f"{path}: non-finite ECG")
    if (np.any(indices < 0) or np.any(indices >= len(result["record_id"]))
            or len(set(indices.tolist())) != len(indices)):
        raise ValueError(f"{path}: invalid or repeated row_indices")

    count = len(indices)
    height = 3.0 * count + 2.7
    fig = plt.figure(figsize=(14, height))
    grid = fig.add_gridspec(count, 1, left=.15, right=.975, top=1 - 1.0 / height,
                           bottom=1.35 / height, hspace=.65)
    fig.suptitle(f"{_name(cohort)} | Class-specific Grad-CAM examples", y=1 - .15 / height,
                 fontsize=16, fontweight="bold")
    fig.text(.5, 1 - .52 / height, "One deterministic correct and incorrect example per true class, where available",
             ha="center", fontsize=10)
    for example, row in enumerate(indices):
        subgrid = grid[example].subgridspec(4, 1, height_ratios=(3.0, .65, .65, .65),
                                         hspace=.10)
        ax = fig.add_subplot(subgrid[0])
        ax.plot(np.arange(2500) / 500., signals[example, 1], color="#273343", linewidth=.65)
        ax.set_xlim(0, 5)
        ax.set_ylabel("Lead II\nz-score", fontsize=9)
        ax.tick_params(axis="x", labelbottom=False, bottom=False)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", color="#eeeeee", linewidth=.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        truth = int(result["y_true"][row])
        target = int(result["target_class"][row])
        fp32 = int(result["fp32_pred"][row])
        verdict = "correct" if truth == target else "incorrect"
        title = f"True: {CLASSES[truth]} | Fixed target: {CLASSES[target]} ({verdict})"
        if fp32 != target:
            title += f" | FP32 prediction: {CLASSES[fp32]}"
        record_id = textwrap.fill(str(result["record_id"][row]), width=115)
        ax.set_title(title + "\nRecord: " + record_id, loc="left", fontsize=9.5, pad=5)
        for index, (key, _, _, _) in enumerate(MAPS):
            strip = fig.add_subplot(subgrid[index + 1], sharex=ax)
            values = result[f"{key}_normalized"][row]
            strip.imshow(values[np.newaxis, :], cmap="magma", vmin=0, vmax=1,
                         aspect="auto", interpolation="nearest", extent=(0, 5, 0, 1))
            strip.set_yticks([])
            strip.set_ylabel(STRIP_LABELS[index], rotation=0, ha="right", va="center",
                             labelpad=6, fontsize=8.5)
            strip.tick_params(axis="x", labelbottom=index == 2, bottom=index == 2,
                              labelsize=8, length=2)
            if index == 2:
                strip.set_xlabel("Time (s); 100 output positions, 50 ms spacing", fontsize=8.5, labelpad=1)
            if not np.any(values):
                strip.text(.5, .5, "No positive Grad-CAM score", color="white", fontsize=8,
                           ha="center", va="center", transform=strip.transAxes)
            for spine in strip.spines.values():
                spine.set_visible(False)

    cax = fig.add_axes((.36, .75 / height, .34, .10 / height))
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"), cax=cax,
                       orientation="horizontal", ticks=(0, .5, 1))
    bar.ax.tick_params(labelsize=8, length=2)
    bar.set_label("Positive Grad-CAM score / that map's maximum; zero maps remain zero", fontsize=8)
    fig.text(.5, .05 / height,
             "Scores locate output features, not isolated causal effects of raw ECG patches. "
             "Final Transformer patch maps exclude the final CLS output.\n"
             "Last-block input is supplementary; independently normalised maps do not compare absolute importance.",
             ha="center", va="bottom", fontsize=8)
    return _save(fig, figure_root / "figures" / f"examples_{cohort}", figure_root)


def _aggregate(figure_root, cohorts):
    rows = len(cohorts)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.0 * rows + 2), squeeze=False,
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.84, bottom=.15, wspace=.12, hspace=.32)
    fig.suptitle("Grad-CAM location distributions by cohort and fixed predicted class", y=.98,
                 fontsize=16, fontweight="bold")
    fig.text(.5, .945, "Each curve averages per-record peak-normalised positive maps; zero maps contribute zero",
             ha="center", fontsize=10)
    handles = [Line2D([0], [0], color=color, linestyle=style, linewidth=2, label=label)
               for _, label, color, style in MAPS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .925), ncol=3,
               fontsize=9, frameon=False)
    for row, (cohort, result) in enumerate(cohorts):
        for target, name in enumerate(CLASSES):
            ax = axes[row, target]
            selected = result["target_class"] == target
            n = int(selected.sum())
            ax.set_title(f"Target {name} | n = {n:,}", fontsize=10.5)
            if n:
                for key, _, color, style in MAPS:
                    values = result[f"{key}_normalized"][selected]
                    ax.plot(POSITION_TIME, values.mean(axis=0), color=color,
                            linestyle=style, linewidth=1.6)
            else:
                ax.text(.5, .5, "No records", transform=ax.transAxes, ha="center", color="#777777")
            ax.set_xlim(0, 5)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(np.arange(6))
            ax.set_yticks((0, .25, .5, .75, 1))
            ax.grid(color="#eeeeee", linewidth=.7)
            ax.tick_params(labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if target == 0:
                ax.set_ylabel(_name(cohort) + "\nMean normalised score", fontsize=10)
            if row == rows - 1:
                ax.set_xlabel("Output-position time (s)", fontsize=10)
    fig.text(.5, .065,
             "Frozen cached predictions define the target class; the true class may differ. "
             "Final Transformer maps describe the patch/max-pool readout path.\n"
             "Cohort averages can hide record-level variation. Similar locations do not establish "
             "equal causal contributions or module redundancy.",
             ha="center", va="center", fontsize=9)
    return _save(fig, figure_root / "figures" / "mean_location_by_target_class", figure_root)


def render_run(run_dir: Path, figure_root: Path | None = None) -> list[str]:
    """Read run_dir and render under figure_root/figures (default: run_dir)."""
    run_dir = Path(run_dir).resolve()
    figure_root = run_dir if figure_root is None else Path(figure_root).resolve()
    sources = sorted((run_dir / "results").glob("*.npz"))
    if not sources:
        raise FileNotFoundError(f"No results/*.npz under {run_dir}")
    order = {"test": 0, "ptbxl": 0, "ptbxl_fold10": 0,
             "chapman_shaoxing": 1, "chapman": 1, "georgia": 2}
    sources.sort(key=lambda path: (order.get(path.stem, 99), path.stem))
    (figure_root / "figures").mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False}):
        cohorts = [(path.stem, _load_result(path)) for path in sources]
        output = _aggregate(figure_root, cohorts)
        for cohort, result in cohorts:
            output.extend(_examples(run_dir, cohort, result, figure_root))
    return output


def _channel_figure(cohort, record_id, truth, target, signal, matrices, scales):
    """Plot signed channel terms without reducing, sorting or scaling channels."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.8),
                             gridspec_kw={"height_ratios": (1, 2.2, 2.2)})
    fig.subplots_adjust(left=.085, right=.88, top=.885, bottom=.14, hspace=.58)
    fig.suptitle(f"{_name(cohort)} | True: {CLASSES[truth]} | Fixed target: {CLASSES[target]}",
                 y=.985, fontsize=14, fontweight="bold")
    fig.text(.5, .952, "Record: " + str(record_id), ha="center", fontsize=10)
    axes[0].plot(np.arange(2500) / 500., signal[1], color="#273343", linewidth=.65)
    axes[0].set(xlim=(0, 5), xlabel="Time (s)", ylabel="Lead II\nz-score")
    axes[0].set_title("Input ECG", loc="left", fontsize=10)
    axes[0].grid(axis="x", color="#eeeeee", linewidth=.6)
    for spine in ("top", "right"):
        axes[0].spines[spine].set_visible(False)
    for i, label in enumerate(("CNN fusion output", "Transformer final patch output")):
        ax = axes[i + 1]
        matrix, scale = matrices[i], scales[i]
        display = matrix / scale if scale > 0 else np.zeros_like(matrix)
        ax.imshow(display, cmap="RdBu_r", norm=Normalize(-1, 1), aspect="auto",
                  interpolation="nearest", origin="upper", extent=(.5, 100.5, 256.5, .5))
        ax.set_title(f"{label}: 256 channels × 100 patches | max |raw term| = {scale:.3e}",
                     loc="left", fontsize=10)
        ax.set_xlabel("Patch index (1–100; output positions at 50 ms spacing)", fontsize=9)
        ax.set_ylabel("Channel index", fontsize=10)
        ax.set_xticks((1, 20, 40, 60, 80, 100))
        ax.set_yticks((1, 64, 128, 192, 256))
        ax.tick_params(labelsize=9)
        if scale == 0:
            ax.text(.5, .5, "All signed channel terms are zero", ha="center", va="center",
                    transform=ax.transAxes, fontsize=11, color="#555555")
    cax = fig.add_axes((.905, .20, .017, .45))
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"), cax=cax,
                       ticks=(-1, -.5, 0, .5, 1))
    bar.set_label("Signed term / that matrix's global maximum absolute term", fontsize=9)
    bar.ax.tick_params(labelsize=9)
    fig.text(.5, .065,
             "Signed Grad-CAM channel terms = activation × spatial-mean gradient, before channel sum or ReLU.\n"
             "Blue: negative terms; red: positive terms. Each whole matrix has its own scale; no per-channel scaling or sorting.\n"
             "Final Transformer patch terms describe the max-pool readout path and exclude the final CLS output.\n"
             "Channel indices are not semantically aligned across layers; colors do not compare absolute importance.",
             ha="center", va="center", fontsize=8.5, linespacing=1.5)
    return fig


def render_channel_features(run_dir: Path, output_root: Path) -> dict:
    """Export 256×100 signed Grad-CAM channel terms for existing saved examples.

    This reads saved activations and gradients only; no inference, gradient
    computation, sample selection or modification of the source run occurs.
    normalization_scale columns are CNN, then Transformer. The raw signed terms
    in each NPZ remain unnormalised; scaling is applied only when plotting.
    """
    import csv
    import logging
    from matplotlib.backends.backend_pdf import PdfPages

    run_dir, output_root = Path(run_dir).resolve(), Path(output_root).resolve()
    if output_root == run_dir or run_dir in output_root.parents:
        raise ValueError("Channel-feature exports must be outside the frozen source run")
    order = {"test": 0, "ptbxl": 0, "ptbxl_fold10": 0,
             "chapman_shaoxing": 1, "chapman": 1, "georgia": 2}
    sources = sorted((run_dir / "examples").glob("*.npz"),
                     key=lambda p: (order.get(p.stem, 99), p.stem))
    if not sources:
        raise FileNotFoundError(f"No examples/*.npz under {run_dir}")
    for directory in ("results", "figures"):
        (output_root / directory).mkdir(parents=True, exist_ok=True)
    figures, result_files, index_rows, validation = [], [], [], {}
    for source in sources:
        cohort = source.stem
        with np.load(source, allow_pickle=False) as z:
            examples = {key: z[key] for key in ("row_indices", "x", "cnn_activation",
                        "cnn_gradient", "transformer_activation", "transformer_gradient")}
        rows = examples["row_indices"].astype(np.int64)
        k = len(rows)
        if k == 0 or len(set(rows.tolist())) != k or np.any(rows < 0):
            raise ValueError(f"{source}: invalid example row_indices")
        if examples["x"].shape != (k, 12, 2500) or not np.isfinite(examples["x"]).all():
            raise ValueError(f"{source}: invalid example ECG shape or values")
        payload = {"row_indices": rows}
        errors = {}
        with np.load(run_dir / "results" / f"{cohort}.npz", allow_pickle=False) as saved:
            if np.any(rows >= len(saved["record_id"])):
                raise ValueError(f"{source}: example row out of range")
            for key in ("record_id", "target_class", "y_true"):
                payload[key] = saved[key][rows]
            for layer in ("cnn", "transformer"):
                activation, gradient = examples[layer + "_activation"], examples[layer + "_gradient"]
                if activation.shape != (k, 100, 256) or gradient.shape != activation.shape:
                    raise ValueError(f"{source}: invalid {layer} activation/gradient shape")
                if not np.isfinite(activation).all() or not np.isfinite(gradient).all():
                    raise ValueError(f"{source}: non-finite {layer} activation/gradient")
                alpha = gradient.mean(axis=1)
                matrix = (activation * alpha[:, None, :]).transpose(0, 2, 1)
                signed = matrix.sum(axis=1)
                for key, actual in (("alpha", alpha), ("signed", signed),
                                    ("cam", np.maximum(signed, 0))):
                    expected = saved[f"{layer}_{key}"][rows]
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-4,
                                               err_msg=f"{cohort}/{layer}_{key} reconstruction")
                    errors[f"{layer}_{key}_max_abs_error"] = float(np.abs(actual - expected).max())
                payload[layer + "_contribution"] = matrix
                payload[layer + "_alpha"] = alpha
                payload[layer + "_normalization_scale"] = np.abs(matrix).max(axis=(1, 2))
        payload["normalization_scale"] = np.stack((payload["cnn_normalization_scale"],
                                                   payload["transformer_normalization_scale"]), axis=1)
        payload["normalization_scale_layer_order"] = np.array(("cnn", "transformer"))
        result_path = output_root / "results" / f"{cohort}.npz"
        np.savez_compressed(result_path, **payload)
        result_files.append(result_path.relative_to(output_root).as_posix())
        validation[cohort] = {"status": "pass", "n_examples": k, **errors}
        pdf_path = output_root / "figures" / f"{cohort}_channel_contributions.pdf"
        with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                             "ps.fonttype": 42, "axes.unicode_minus": False}), PdfPages(pdf_path) as pdf:
            for i, row in enumerate(rows):
                truth, target = int(payload["y_true"][i]), int(payload["target_class"][i])
                scales = payload["normalization_scale"][i]
                fig = _channel_figure(cohort, payload["record_id"][i], truth, target,
                                      examples["x"][i], (payload["cnn_contribution"][i],
                                      payload["transformer_contribution"][i]), scales)
                png_path = output_root / "figures" / f"{cohort}_row{row:06d}.png"
                fig.savefig(png_path, dpi=300, facecolor="white")
                pdf.savefig(fig, facecolor="white")
                plt.close(fig)
                relative_png = png_path.relative_to(output_root).as_posix()
                figures.append(relative_png)
                index_rows.append({"cohort": cohort, "example_index": i, "result_row_index": int(row),
                                   "record_id": str(payload["record_id"][i]), "true_class": CLASSES[truth],
                                   "target_class": CLASSES[target], "png": relative_png,
                                   "pdf": pdf_path.relative_to(output_root).as_posix(), "pdf_page": i + 1,
                                   "cnn_normalization_scale": float(scales[0]),
                                   "transformer_normalization_scale": float(scales[1])})
        figures.append(pdf_path.relative_to(output_root).as_posix())
        logging.getLogger("gradcam").info("CHANNEL_FEATURES cohort=%s examples=%d figures_complete=%d",
                                           cohort, k, len(figures))
    index_path = output_root / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    return {"figures": figures, "result_files": result_files, "index": "index.csv",
            "n_examples": len(index_rows), "validation": validation,
            "validation_tolerance": {"atol": 1e-6, "rtol": 1e-4},
            "matrix_shape_per_example": [256, 100],
            "normalization": "Each complete matrix divided by its own max absolute term for plotting only",
            "definition": "Signed activation times spatial-mean gradient; before channel sum or ReLU"}
