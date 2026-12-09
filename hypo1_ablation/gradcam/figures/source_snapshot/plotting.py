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
