"""Render the user-supplied PTB-XL cohort table as a reproducible paper figure."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import reportlab
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader


CLASSES = ("Normal", "CD", "STTC", "HYP")
COLORS = tuple(map(HexColor, ("#91DFD0", "#FFE69A", "#F59BA1", "#C6B7DE")))
INK = HexColor("#252525")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text(drawing, x, y, value, size=11, color=INK, bold=False, anchor="start"):
    drawing.add(String(x, y, value, fontName="Arial-Bold" if bold else "Arial",
                       fontSize=size, fillColor=color, textAnchor=anchor))


def swatch(drawing, x, y, color, label):
    drawing.add(Rect(x, y - 1, 14, 14, fillColor=color, strokeColor=None))
    text(drawing, x + 21, y, label, 16)


def configure(chart, x, y, width, height):
    chart.x, chart.y, chart.width, chart.height = x, y, width, height
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.valueAxis.visibleAxis = False
    chart.valueAxis.visibleTicks = False
    chart.valueAxis.visibleLabels = False
    chart.valueAxis.visibleGrid = False
    chart.categoryAxis.visibleAxis = False
    chart.categoryAxis.visibleTicks = False
    chart.categoryAxis.visibleLabels = False
    chart.bars.strokeColor = None
    chart.barLabelFormat = None
    return chart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--pdftoppm", default="pdftoppm")
    args = parser.parse_args()
    font_root = Path("/System/Library/Fonts/Supplemental")
    for name, filename in (("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf")):
        path = font_root / filename
        pdfmetrics.registerFont(TTFont(name, str(path)))
        print(f"FONT {path} SHA256={sha256(path)}")
    print(f"Python={sys.version.splitlines()[0]} platform={platform.platform()}")
    print(f"ReportLab={reportlab.Version}; rendering=Poppler; device=CPU; threads=1")
    print(f"Input={args.input}; input_sha256={sha256(args.input)}")
    print(f"Program_sha256={sha256(__file__)}; output_prefix={args.output_prefix}; dpi={args.dpi}")
    print(f"Runner_sha256={sha256(Path(__file__).with_suffix('.sh'))}")
    print("Source: user-pasted table, 2026-12-07; no raw data or training artifacts modified.")
    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["Partition"] for r in rows] == ["Training", "Validation", "Internal Test", "Total"]
    numerical = ("Individuals", "Records", *CLASSES)
    for row in rows:
        for key in numerical:
            row[key] = int(row[key])
            assert row[key] >= 0
        assert sum(row[k] for k in CLASSES) == row["Records"], row
    splits, total = rows[:3], rows[3]
    for key in numerical:
        assert sum(r[key] for r in splits) == total[key], key
    print("VALIDATED: row class sums and all six numeric column totals match.")
    summary = {
        "source": "User-provided PTB-XL four-class cohort table, 2026-12-07",
        "input_sha256": sha256(args.input), "records": total["Records"],
        "individuals": total["Individuals"], "row_and_column_sums_valid": True,
        "overall_class_percent": {k: 100 * total[k] / total["Records"] for k in CLASSES},
        "partitions": {r["Partition"]: {
            "record_share_percent": 100 * r["Records"] / total["Records"],
            "class_percent": {k: 100 * r[k] / r["Records"] for k in CLASSES}
        } for r in splits},
        "scope": "Aggregated descriptive counts; no claim of patient-disjointness or model performance."
    }
    print(json.dumps(summary, indent=2))

    canvas_width, canvas_height = 760, 290
    drawing = Drawing(canvas_width, canvas_height)
    drawing.add(Rect(0, 0, canvas_width, canvas_height, fillColor=white, strokeColor=None))
    reversed_splits = list(reversed(splits))

    # Retain only the requested class-composition panel. Percentages use records
    # within each partition; full counts remain in the source table and audit.
    for i, (key, color) in enumerate(zip(CLASSES, COLORS)):
        swatch(drawing, 250 + i * 105, 252, color, key)
    c = configure(HorizontalBarChart(), 150, 30, 580, 195)
    c.categoryAxis.style = "stacked"
    c.barWidth, c.groupSpacing = 24, 18
    c.data = [tuple(100 * r[key] / r["Records"] for r in reversed_splits) for key in CLASSES]
    for i, color in enumerate(COLORS):
        c.bars[i].fillColor = color
    drawing.add(c.draw())
    for col, row in enumerate(reversed_splits):
        for series, key in enumerate(CLASSES):
            x, y, width, height = c._barPositions[series][col]
            center, middle = x + width / 2, y + height / 2
            text(drawing, center, middle - 5.5, f"{100 * row[key] / row['Records']:.1f}%", 16, anchor="middle")
        text(drawing, 132, middle - 5.5, row["Partition"], 16, anchor="end")

    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf, svg, png = (prefix.with_suffix(ext) for ext in (".pdf", ".svg", ".png"))
    renderPDF.drawToFile(drawing, str(pdf), title="PTB-XL class composition by partition",
                         author="", subject="Descriptive visualization of user-provided cohort counts")
    renderSVG.drawToFile(drawing, str(svg))
    svg.write_text(svg.read_text().replace("font-family: Arial-Bold;", "font-family: Arial; font-weight: bold;"))
    command = [args.pdftoppm, "-singlefile", "-r", str(args.dpi), "-png", str(pdf), str(prefix)]
    print("RENDER_COMMAND " + repr(command), flush=True)
    subprocess.run(command, check=True, timeout=45)
    extracted = "\n".join(p.extract_text() for p in PdfReader(pdf).pages)
    assert len(PdfReader(pdf).pages) == 1
    expected_labels = {f"{100 * row[key] / row['Records']:.1f}%" for row in splits for key in CLASSES}
    expected_labels.update(CLASSES)
    expected_labels.update(row["Partition"] for row in splits)
    for label in expected_labels:
        assert label in extracted, ("Missing rendered PDF label", label)
    assert not any(label in extracted for label in ("(a)", "(b)", "(c)"))
    from PIL import Image
    with Image.open(png) as im:
        summary["png_dimensions"] = list(im.size)
        assert abs(im.width - canvas_width * args.dpi / 72) <= 1
        assert abs(im.height - canvas_height * args.dpi / 72) <= 1
    summary["layout"] = "Only original panel (c): three normalized class-composition bars; percentage labels, pastel colors, no axes or grid."
    caption = ("**Figure S1. Class composition of the PTB-XL four-class cohort.** "
               "Stacked bars show class percentages in the training (folds 1-8), validation (fold 9), "
               "and internal test (fold 10) partitions. Each bar is normalized to 100% of the records "
               "in its partition; displayed percentages may not sum to 100% due to rounding. "
               "CD, conduction disturbance; "
               "STTC, ST-T changes; HYP, hypertrophy.")
    prefix.with_suffix(".md").write_text(f"![PTB-XL cohort composition]({png.name})\n\n{caption}\n")
    summary["artifacts"] = {p.name: sha256(p) for p in (pdf, svg, png, prefix.with_suffix(".md"))}
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print("VALIDATED: one-page PDF, required data labels, and 300-dpi PNG dimensions.")
    for name, checksum in summary["artifacts"].items():
        print(f"OUTPUT_SHA256 {checksum} {prefix.parent / name}")


if __name__ == "__main__":
    main()
