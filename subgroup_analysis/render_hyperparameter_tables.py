#!/usr/bin/env python3
"""Render the two audited 43-run HPO tables as publication table images.

One presentation-only entry: immutable CSV inputs, 600 dpi PNG, embedded-font
vector PDF, external captions and a cell-level rendering manifest. No training.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "logs/matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

LOG = logging.getLogger("hpo_paper_tables")
DPI = 600
WIDTH = 7.2
FONT = 8.5
CELL_RECORDS = []
CHECKED_BOXES = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_csv(name):
    with (ROOT / "results" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def setup(height):
    fig = Figure(figsize=(WIDTH, height), dpi=144, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def rule(ax, left, right, y, width=0.55, color="#222222"):
    ax.plot([left, right], [y, y], color=color, linewidth=width,
            solid_capstyle="butt", clip_on=False)


def text(ax, label, left, right, y, *, align="center", weight="normal",
         size=FONT, run_id=None, field=None, value=None, figure=None):
    pad = 0.035
    x = left + pad if align == "left" else right - pad if align == "right" else (left + right) / 2
    artist = ax.text(x, y, label, ha=align, va="center", fontsize=size,
                     fontweight=weight, color="#111111", linespacing=1.08)
    CHECKED_BOXES.append((artist, left, right, y, label))
    if run_id:
        CELL_RECORDS.append(dict(figure=figure, model_id=run_id, field=field,
                                 display=label, source_value=value, fontsize=size,
                                 fontweight=weight, x=x, y=y))
    return artist


def validate_and_save(fig, name, rows):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    checked = 0
    for artist, left, right, y, label in CHECKED_BOXES:
        if artist.figure is not fig:
            continue
        bbox = artist.get_window_extent(renderer).transformed(fig.axes[0].transData.inverted())
        if bbox.x0 < left - 0.003 or bbox.x1 > right + 0.003:
            raise AssertionError(f"Text exceeds its column: {name} {label!r}, {bbox.x0:.3f}..{bbox.x1:.3f} not {left:.3f}..{right:.3f}")
        if bbox.y0 < 0 or bbox.y1 > fig.get_figheight():
            raise AssertionError(f"Text outside image: {name} {label}")
        checked += 1
    outputs = {}
    for suffix in ("png", "pdf"):
        target = ROOT / "figures" / f"{name}.{suffix}"
        kwargs = {"dpi": DPI} if suffix == "png" else {"metadata": {"Title": name, "Creator": "Matplotlib; frozen HPO table presentation"}}
        fig.savefig(target, facecolor="white", **kwargs)
        outputs[str(target.relative_to(ROOT))] = sha(target)
    LOG.info("SAVED %s rows=%d size_inches=%s checked_text_boxes=%d", name, rows, fig.get_size_inches().tolist(), checked)
    return {"name": name, "rows": rows, "width_inches": WIDTH,
            "height_inches": fig.get_figheight(), "png_dpi": DPI,
            "body_font_pt": FONT, "checked_text_boxes": checked, "outputs": outputs}


def render_table1(rows):
    fig, ax = setup(3.12)
    margin, gap = 0.07, 0.18
    span = (WIDTH - 2 * margin - 2 * gap) / 3
    blocks = (rows[:15], rows[15:29], rows[29:])
    for block, items in enumerate(blocks):
        left = margin + block * (span + gap)
        edges = [left, left + span * .37, left + span * .79, left + span]
        rule(ax, left, left + span, 3.04, width=1.0)
        for j, label in enumerate(["Model", "Validation\nmacro-F1", "Seed"]):
            text(ax, label, edges[j], edges[j + 1], 2.84, weight="bold", size=8.8)
        rule(ax, left, left + span, 2.64, width=.65)
        for i, row in enumerate(items):
            y = 2.53 - i * .163
            marked = row["model_id"] in ("run_033", "run_043")
            weight = "bold" if marked else "normal"
            for j, (field, label, value) in enumerate([
                ("model_id", row["model_id"], row["model_id"]),
                ("validation_macro_f1", f"{float(row['validation_macro_f1']):.6f}", float(row["validation_macro_f1"])),
                ("seed", row["seed"], int(row["seed"]))]):
                text(ax, label, edges[j], edges[j+1], y,
                     align="left" if j == 0 else "right" if j == 1 else "center",
                     weight=weight, run_id=row["model_id"], field=field,
                     value=value, figure="table1")
        rule(ax, left, left + span, .08, width=1.0)
    return validate_and_save(fig, "table1_model_macro_f1_paper", len(rows))


STAGES = {"R1 LR/WD": "R1", "R2 dropout": "R2", "R3 FFN": "R3",
          "HP seed confirmation": "H-seed", "Class-weight grid": "W",
          "Weight seed confirmation": "W-seed", "Prior retraining": "Prior"}
PARAMS = [("learning_rate", "lr"), ("weight_decay", "wd"), ("dropout", "p"),
          ("feedforward_dim", "f")]
WEIGHTS = ["weight_Normal", "weight_CD", "weight_STTC", "weight_HYP"]


def changed(row, base):
    keys = [label for key, label in PARAMS if float(row[key]) != float(base[key])]
    if any(float(row[k]) != float(base[k]) for k in WEIGHTS):
        keys.append("w")
    if row["seed"] != base["seed"]:
        keys.append("s")
    return ", ".join(keys) if keys else "ref."


def render_table2(rows):
    # All 43 runs, including seed expansion; stage boundaries use thin rules.
    fig, ax = setup(7.72)
    widths = [.64, .51, .76, .32, .49, .48, .33, .45, .38, .65, .65, .65]
    scale = (WIDTH - .14) / sum(widths)
    edges = [.07]
    for width in widths:
        edges.append(edges[-1] + width * scale)
    rule(ax, edges[0], edges[-1], 7.64, width=1.0)
    text(ax, "Run and variation", edges[0], edges[4], 7.48, weight="bold", size=8.8)
    text(ax, "Hyperparameters", edges[4], edges[8], 7.48, weight="bold", size=8.8)
    text(ax, "Class weights", edges[8], edges[12], 7.48, weight="bold", size=8.8)
    for a, b in ((0,4),(4,8),(8,12)):
        rule(ax, edges[a] + .035, edges[b] - .035, 7.35, width=.45)
    headers = ["Model", "Stage", "Changed", "Seed", "LR", "WD", "Drop.", "FFN", "Normal", "CD", "STTC", "HYP"]
    for j, label in enumerate(headers):
        text(ax, label, edges[j], edges[j+1], 7.21, weight="bold", size=8.2)
    rule(ax, edges[0], edges[-1], 7.07, width=.65)
    base = next(r for r in rows if r["model_id"] == "run_004")
    previous = None
    for i, row in enumerate(rows):
        y = 6.96 - i * .161
        if previous is not None and previous != row["search_stage"]:
            rule(ax, edges[0], edges[-1], y + .0805, width=.35, color="#999999")
        previous = row["search_stage"]
        values = [row["model_id"], STAGES[row["search_stage"]], changed(row, base), row["seed"],
                  f"{float(row['learning_rate']):.4f}", f"{float(row['weight_decay']):.3f}",
                  f"{float(row['dropout']):.1f}", row["feedforward_dim"], "1"]
        values.extend(f"{float(row[k]):.6f}" for k in WEIGHTS[1:])
        fields = ["model_id", "search_stage", "changed_fields", "seed", "learning_rate", "weight_decay", "dropout", "feedforward_dim", *WEIGHTS]
        for j, (field, label) in enumerate(zip(fields, values)):
            if field == "changed_fields":
                source = changed(row, base)
            elif field in ["model_id", "search_stage"]:
                source = row[field]
            else:
                source = float(row[field])
            different = field in [k for k, _ in PARAMS] + WEIGHTS + ["seed"] and float(row[field]) != float(base[field])
            weight = "bold" if different else "normal"
            text(ax, label, edges[j], edges[j+1], y,
                 align="left" if j in (0,2) else "right" if j in (4,5,6,7,9,10,11) else "center",
                 weight=weight, run_id=row["model_id"], field=field,
                 value=source, figure="table2")
    rule(ax, edges[0], edges[-1], .08, width=1.0)
    return validate_and_save(fig, "table2_model_hyperparameters_paper", len(rows))


def captions():
    return """# Publication captions for the hyperparameter tables

Use the titles and captions outside the table images. The PNGs are 600 dpi; the
PDFs embed TrueType fonts and retain vector text. Both layouts are 7.2 inches
wide with 8.5 pt body text. Do not reduce the figures below their intended width.

## Table 1

**Title:** Validation macro-F1 across 43 V2 training runs

**Caption:** Each entry reports the highest PTB-XL fold 9 validation macro-F1
for one training run, using four fixed classes (Normal, CD, STTC, and HYP), argmax
classification, and zero division set to zero. Read down each block, then from
left to right. Run identifiers are stable archive identifiers, not ranks.
Runs run_001 through run_042 are the 42 fresh hyperparameter-search runs;
run_043 is an earlier compatible seed-44 retraining. Bold entries identify
run_033, the best fresh-search run, and run_043, the highest-scoring run in the
43-run collection and the model used for subgroup analysis. Scores are
single-run validation results, not test performance or averages across seeds.
Six decimal places are displayed; the source CSV retains full precision.

**中文说明：** 保留全部43次训练，按每组从上到下、再从左到右阅读。
编号不是排名。加粗的run_033是本轮42次搜索最佳；run_043为此前兼容重训练，
也是当前子组分析使用的模型。分数均为fold 9验证集macro-F1。

## Table 2

**Title:** Model variations and hyperparameter configurations

**Caption:** Complete configurations for the same 43 V2 training runs. Stage
labels denote the first search stage introducing a run: R1, learning rate and
weight decay; R2, dropout; R3, feedforward width; H-seed, hyperparameter-candidate
seed expansion; W, class-weight search; W-seed, class-weight-candidate seed
expansion; Prior, the earlier compatible retraining. Thin horizontal rules mark
stage boundaries. Changed lists the fields differing from run_004, and those
numeric values are bold: lr, learning rate (LR); wd, weight decay (WD); p,
dropout; f, feedforward width (FFN); w, the class-weight vector; s, seed.
The reference row is marked ref. This common reference is a presentation
convention and does not represent search ancestry. Class weights are ordered
Normal, CD, STTC, HYP; Normal is 1 in every run. Noninteger weights are displayed
to six decimal places. The ratio candidates are exactly 9249/1383, 9249/1630,
and 9249/1942 for CD, STTC, and HYP, respectively; use the source CSV or frozen
configurations for reproduction. All runs share the V2 patch25/W2 family,
256-dimensional interface, two Transformer layers and four attention heads.
Training uses PTB-XL folds 1-8, AdamW, batch size 64, BF16, maximum 100 epochs,
and patience 12 based on strict global improvement of fold 9 validation
macro-F1. Fold 10 loss was observed but did not control selection or stopping.

**中文说明：** 图中保留43行完整超参组合。Changed列简写相对run_004变化的
字段，加粗数值标出具体变化；这仅是统一展示基准，不表示实际搜索父子关系。
Stage为原搜索阶段。四个权重列顺序为Normal/CD/STTC/HYP；完整精度保留在CSV。
"""


def main():
    started = now()
    manifest_path = ROOT / "results/hyperparameter_tables_manifest.json"
    original = json.loads(manifest_path.read_text())
    assert original["status"] == "complete"
    for rel, expected in original["outputs"].items():
        assert sha(ROOT / rel) == expected, rel
    frozen = json.loads((ROOT / "results/manifest.json").read_text())
    for rel, expected in frozen["outputs"].items():
        assert sha(ROOT / rel) == expected, rel
    inputs = {rel: sha(ROOT / rel) for rel in ["results/table1_model_macro_f1.csv", "results/table2_model_hyperparameters.csv", "results/hyperparameter_tables_manifest.json"]}
    first = read_csv("table1_model_macro_f1.csv")
    second = read_csv("table2_model_hyperparameters.csv")
    expected_ids = [f"run_{i:03d}" for i in range(1,44)]
    assert [r["model_id"] for r in first] == [r["model_id"] for r in second] == expected_ids
    assert all(r["comparison_reference"] == "run_004" and float(r["weight_Normal"]) == 1 for r in second)
    assert [int(r["seed"]) for r in first] == [int(r["seed"]) for r in second]
    family = os.environ.get("HPO_TABLE_FONT_FAMILY", "Times New Roman")
    font = font_manager.findfont(family, fallback_to_default=False)
    matplotlib.rcParams.update({"font.family":"serif", "font.serif":[family],
        "font.size":FONT, "pdf.fonttype":42, "ps.fonttype":42,
        "savefig.transparent":False, "axes.unicode_minus":False})
    LOG.info("ENV python=%s matplotlib=%s platform=%s font=%s dpi=%d", platform.python_version(), matplotlib.__version__, platform.platform(), font, DPI)
    figures = [render_table1(first), render_table2(second)]
    outputs = {k:v for figure in figures for k,v in figure["outputs"].items()}
    caption_path = ROOT / "HYPERPARAMETER_TABLE_CAPTIONS.md"
    caption_path.write_text(captions())
    outputs[str(caption_path.relative_to(ROOT))] = sha(caption_path)
    for rel, expected in inputs.items():
        assert sha(ROOT / rel) == expected, rel
    for rel, expected in original["outputs"].items():
        assert sha(ROOT / rel) == expected, rel
    for rel, expected in frozen["outputs"].items():
        assert sha(ROOT / rel) == expected, rel
    result = dict(status="rendered_awaiting_visual_review", started_at_utc=started,
        ended_at_utc=now(), command=sys.argv, job_id=os.environ.get("SLURM_JOB_ID"),
        inputs=inputs, script_sha256=sha(__file__), font_path=font, font_sha256=sha(font),
        environment={"python":platform.python_version(),"matplotlib":matplotlib.__version__},
        tables=figures, cells=CELL_RECORDS, outputs=outputs,
        preserved_hpo_outputs=len(original["outputs"]), preserved_subgroup_outputs=len(frozen["outputs"]))
    (ROOT / "results/hyperparameter_paper_tables_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    LOG.info("COMPLETE rows=43+43 plotted_data_cells=%d exit=0", len(CELL_RECORDS))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main()
