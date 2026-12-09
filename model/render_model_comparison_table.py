"""Render the user's exact Markdown results table as a publication-style PNG."""
import argparse
import csv
import hashlib
import html
import json
import math
import platform
import re
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_best_metrics(args):
    """Draw one table from the authenticated, selected best-model statistics."""
    with args.input.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    provenance_path = args.input.with_name('best_model_metrics.provenance.json')
    provenance = json.loads(provenance_path.read_text())
    assert sha256(args.input) == provenance['output_sha256'][args.input.name]
    assert provenance['current_best']['model'] == 'main_v2'
    metrics = ['macro_f1', 'balanced_accuracy', 'precision', 'recall', 'auroc', 'ece']
    groups = ['all', 'Normal', 'CD', 'STTC', 'HYP']
    datasets = [('test', 'P'), ('chapman_shaoxing', 'C'), ('georgia', 'G')]
    globals_ = {'macro_f1', 'balanced_accuracy', 'ece'}
    values = {(r['dataset'], r['class'], r['metric']): r for r in rows}
    wanted = {(d, c, m) for d, _ in datasets for c in groups for m in metrics
              if (c == 'all') == (m in globals_)}
    assert len(rows) == len(values) == 45 and set(values) == wanted
    for row in rows:
        assert row['model'] == 'main_v2' and row['seed'] == '44'
        assert all(math.isfinite(float(row[k])) and 0 <= float(row[k]) <= 1
                   for k in ['estimate', 'ci_low', 'ci_high'])
        assert float(row['ci_low']) <= float(row['ci_high'])
    font_root = Path('/System/Library/Fonts/Supplemental')
    regular_path = font_root / 'Times New Roman.ttf'
    bold_path = font_root / 'Times New Roman Bold.ttf'
    font = ImageFont.truetype(str(regular_path), 44)
    heading = ImageFont.truetype(str(bold_path), 44)
    foot_font = ImageFont.truetype(str(regular_path), 36)
    headers = ['Model', 'Class', 'Macro-F1', 'Balanced\naccuracy', 'Precision', 'Recall', 'AUROC', 'ECE ↓']
    def cell(d, c, m):
        row = values[d, c, m]
        return '{:.4f} [{:.4f}, {:.4f}]'.format(*(float(row[k]) for k in ['estimate', 'ci_low', 'ci_high']))
    line_values = [abbr + ': ' + cell(d, c, m) for d, abbr in datasets
                   for c in groups for m in metrics if (d, c, m) in values]
    margin, pad, row_height, header_height = 44, 32, 214, 132
    metric_width = math.ceil(max(font.getlength(v) for v in line_values)) + 2 * pad
    widths = [math.ceil(heading.getlength('Model')) + 2 * pad,
              math.ceil(heading.getlength('Normal')) + 2 * pad] + [metric_width] * 6
    width = sum(widths) + 2 * margin
    top = margin
    header_bottom = top + header_height
    bottom = header_bottom + len(groups) * row_height
    height = bottom + 98
    im = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(im)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width / args.dpi:.6f}in" height="{height / args.dpi:.6f}in" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    checks, entries = [], []
    def rule(y, thickness, color='#171717', start=margin):
        draw.line((start, y, width-margin, y), fill=color, width=thickness)
        svg.append(f'<line x1="{start}" y1="{y}" x2="{width-margin}" y2="{y}" stroke="{color}" stroke-width="{thickness}"/>')
    def label(text, x, y, face, anchor='lm', bounds=None):
        box = draw.textbbox((x, y), text, font=face, anchor=anchor)
        if bounds:
            left, upper, right, lower = bounds
            assert box[0] >= left and box[2] <= right and box[1] >= upper and box[3] <= lower, (text, box, bounds)
        draw.text((x, y), text, font=face, fill='#171717', anchor=anchor)
        align = 'middle' if anchor == 'mm' else 'start'
        weight = 'bold' if face is heading else 'normal'
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" dominant-baseline="central" font-family="Times New Roman, Times, serif" font-size="{face.size}" font-weight="{weight}" fill="#171717">{html.escape(text)}</text>')
        checks.append({'text': text, 'bounds': box})
    rule(top, 5)
    rule(header_bottom, 3)
    edges = [margin]
    for w in widths:
        edges.append(edges[-1] + w)
    for j, title in enumerate(headers):
        lines = title.splitlines()
        for k, text in enumerate(lines):
            label(text, (edges[j]+edges[j+1])/2,
                  top + header_height/2 + (k-(len(lines)-1)/2)*48,
                  heading, 'mm', (edges[j], top, edges[j+1], header_bottom))
    label('V2', (edges[0]+edges[1])/2, (header_bottom+bottom)/2,
          heading, 'mm', (edges[0], header_bottom, edges[1], bottom))
    for i, cls in enumerate(groups):
        upper = header_bottom + i * row_height
        lower = upper + row_height
        label('Overall' if cls == 'all' else cls, edges[1]+pad,
              (upper+lower)/2, heading, bounds=(edges[1], upper, edges[2], lower))
        for j, metric in enumerate(metrics, 2):
            if (cls == 'all') != (metric in globals_):
                label('—', (edges[j]+edges[j+1])/2, (upper+lower)/2,
                      font, 'mm', (edges[j], upper, edges[j+1], lower))
                continue
            for k, (dataset, abbr) in enumerate(datasets):
                text = abbr + ': ' + cell(dataset, cls, metric)
                label(text, edges[j]+pad, upper+50+k*57, font,
                      bounds=(edges[j], upper, edges[j+1], lower))
                entries.append({'dataset': dataset, 'class': cls, 'metric': metric,
                                'text': text, **{key: values[dataset, cls, metric][key]
                                                for key in ['estimate', 'ci_low', 'ci_high']}})
        if i < len(groups)-1:
            rule(lower, 2, '#b8b8b8', edges[1])
    rule(bottom, 5)
    label('P: PTB-XL    C: Chapman–Shaoxing    G: Georgia', margin, bottom+50,
          foot_font, bounds=(margin, bottom, width-margin, height))
    assert len(entries) == 45
    args.output.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.output, dpi=(args.dpi, args.dpi), optimize=True)
    svg.append('</svg>')
    args.output.with_suffix('.svg').write_text('\n'.join(svg)+'\n')
    title = 'Best-model performance across three ECG cohorts'
    caption = ('Performance of the validation-selected V2 model (seed 44, epoch 11). '
               'Entries are estimates [95% bootstrap CI] on a 0–1 scale. '
               'P, C, and G denote PTB-XL, Chapman–Shaoxing, and Georgia, respectively. '
               'Intervals use 1,000 resamples of patients for P/C and records for G. '
               'AUROC is one-vs-rest; ECE uses 15 equal-width confidence bins (lower is better). '
               'Dashes indicate metrics not applicable to that row.')
    args.output.with_suffix('.txt').write_text('Title: '+title+'\n\nCaption: '+caption+'\n')
    audit = {'source': 'Authenticated frozen current-best metric selection; formatting only.',
             'input': str(args.input), 'input_sha256': sha256(args.input),
             'provenance_sha256': sha256(provenance_path),
             'program_sha256': sha256(__file__), 'runner_sha256': sha256(Path(__file__).with_suffix('.sh')),
             'font_sha256': {str(p): sha256(p) for p in [regular_path, bold_path]},
             'python': sys.version, 'platform': platform.platform(), 'pillow': pillow_version,
             'image_size': [width, height], 'dpi': args.dpi, 'layout': 'best-metrics',
             'title': title, 'caption': caption, 'headers': headers, 'row_classes': groups,
             'table_count': 1, 'entry_count': 45, 'vertical_rules': 0,
             'bounds_check': 'pass', 'rendered_entries': entries, 'text_bounds': checks,
             'outputs': {p.name: sha256(p) for p in [args.output, args.output.with_suffix('.svg'), args.output.with_suffix('.txt')]},
             'scope': 'No model, prediction, estimate or confidence interval changed.'}
    args.output.with_suffix('.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ['rendered_entries','text_bounds']}, indent=2))
    print('STATUS=complete; 45 entries; one table; text bounds verified')


def render_plain_table(args, headers, rows):
    """Render a compact booktabs-style table without metric-specific parsing."""
    assert len(headers) >= 2 and rows
    assert all(len(row) == len(headers) for row in rows)
    font_root = Path('/System/Library/Fonts/Supplemental')
    regular_path = font_root / 'Times New Roman.ttf'
    bold_path = font_root / 'Times New Roman Bold.ttf'
    font = ImageFont.truetype(str(regular_path), 64)
    heading = ImageFont.truetype(str(bold_path), 64)
    foot_font = ImageFont.truetype(str(regular_path), 42)
    cells = [[cell.strip('*') for cell in row] for row in rows]
    margin, pad, header_height, row_height = 48, 60, 120, 116
    widths = [math.ceil(max(heading.getlength(h),
                           max(font.getlength(r[j]) for r in cells))) + 2 * pad
              for j, h in enumerate(headers)]
    width = sum(widths) + 2 * margin
    table_top = margin + (100 if args.title else 0)
    group_gap = 30
    group_count = (len(cells) - 1) // args.group_every if args.group_every else 0
    table_bottom = table_top + header_height + len(cells) * row_height + group_count * group_gap
    foot_height = 30 + len(args.footnote) * 62 if args.footnote else 0
    height = table_bottom + foot_height + margin
    im = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(im)
    ink = '#171717'
    if args.title:
        draw.text((margin, margin), args.title, font=heading, fill=ink, anchor='lt')
    rule_positions = [table_top, table_top + header_height, table_bottom]
    for y, thickness in zip(rule_positions, [5, 3, 5]):
        draw.line((margin, y, width - margin, y), fill=ink, width=thickness)
    checks = []
    for i, row in enumerate([headers] + cells):
        top = table_top if i == 0 else table_top + header_height + (i - 1) * row_height
        if i > 0 and args.group_every:
            top += ((i - 1) // args.group_every) * group_gap
        cell_height = header_height if i == 0 else row_height
        face = heading if i == 0 else font
        x = margin
        for j, value in enumerate(row):
            px = x + pad if j == 0 else x + widths[j] / 2
            anchor = 'lm' if j == 0 else 'mm'
            py = top + cell_height / 2
            bounds = draw.textbbox((px, py), value, font=face, anchor=anchor)
            assert bounds[0] >= x and bounds[2] <= x + widths[j]
            assert bounds[1] > top and bounds[3] < top + cell_height
            draw.text((px, py), value, font=face, fill=ink, anchor=anchor)
            checks.append({'row': i, 'column': j, 'text': value, 'bounds': bounds})
            x += widths[j]
    for i, note in enumerate(args.footnote):
        px, py = margin, table_bottom + 30 + i * 62
        bounds = draw.textbbox((px, py), note, font=foot_font, anchor='lt')
        assert bounds[2] <= width - margin and bounds[3] < height - 10
        draw.text((px, py), note, font=foot_font, fill=ink, anchor='lt')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.output, dpi=(args.dpi, args.dpi), optimize=True)
    audit = {
        'source': 'Table transcribed from the user-provided screenshot; presentation only.',
        'input': str(args.input), 'input_sha256': sha256(args.input),
        'program_sha256': sha256(__file__),
        'runner_sha256': sha256(Path(__file__).with_suffix('.sh')),
        'font_sha256': {str(p): sha256(p) for p in [regular_path, bold_path]},
        'python': sys.version, 'platform': platform.platform(), 'pillow': pillow_version,
        'output': str(args.output), 'output_sha256': sha256(args.output),
        'image_size': [width, height], 'dpi': args.dpi, 'title': args.title,
        'layout': 'plain', 'horizontal_rules': rule_positions, 'vertical_rules': 0,
        'footnotes': args.footnote, 'group_every': args.group_every,
        'headers': headers, 'rows': cells, 'bounds_check': 'pass',
        'rendered_entries': checks,
        'scope': 'Formatting supplied labels and values; no new measurements or model comparison claims.'
    }
    args.output.with_suffix('.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'rendered_entries'}, indent=2))
    print(f'STATUS=complete; {len(cells)} rows; all text fits inside its cells')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--title', default='')
    parser.add_argument('--layout', choices=['metrics', 'plain', 'best-metrics'], default='metrics')
    parser.add_argument('--footnote', action='append', default=[])
    parser.add_argument('--group-every', type=int, default=0)
    args = parser.parse_args()
    assert args.group_every >= 0
    if args.layout == 'best-metrics':
        render_best_metrics(args)
        return
    source = args.input.read_text()
    table = [[cell.strip() for cell in line.strip().strip('|').split('|')]
             for line in source.splitlines() if line.strip().startswith('|')]
    headers, rows = table[0], table[2:]
    if args.layout == 'plain':
        render_plain_table(args, headers, rows)
        return
    assert len(headers) >= 2 and len(rows) == 3
    metric_count = len(headers) - 1
    assert [r[0].strip('*') for r in rows] == ['V2', 'BiLSTM', 'ResNet']
    pattern = re.compile(r'([PCG]): (\d\.\d{4}) \[(\d\.\d{4}), (\d\.\d{4})\]')
    cells = []
    entry_count = 0
    for row in rows:
        assert len(row) == len(headers)
        parsed = [row[0].strip('*')]
        for cell in row[1:]:
            lines = cell.split('<br>')
            assert len(lines) == 3
            for label, value in zip('PCG', lines):
                match = pattern.fullmatch(value)
                assert match and match[1] == label
                entry_count += 1
            parsed.append(lines)
        cells.append(parsed)
    assert entry_count == len(rows) * metric_count * 3
    font_root = Path('/System/Library/Fonts/Supplemental')
    regular_path = font_root / 'Times New Roman.ttf'
    bold_path = font_root / 'Times New Roman Bold.ttf'
    font = ImageFont.truetype(str(regular_path), 40)
    heading = ImageFont.truetype(str(bold_path), 40)
    model_font = ImageFont.truetype(str(bold_path), 42)
    foot_font = ImageFont.truetype(str(regular_path), 34)
    title_font = ImageFont.truetype(str(bold_path), 48)
    pad, margin, line_height, row_pad, header_height = 25, 38, 56, 26, 96
    model_width = math.ceil(max(model_font.getlength(r[0]) for r in cells)) + 2 * pad
    metric_width = math.ceil(max(
        max(font.getlength(s) for r in cells for col in r[1:] for s in col),
        max(heading.getlength(h) for h in headers[1:]))) + 2 * pad
    widths = [model_width] + [metric_width] * metric_count
    table_width = sum(widths)
    row_height = 3 * line_height + 2 * row_pad
    table_top = margin + (78 if args.title else 0)
    table_bottom = table_top + header_height + len(cells) * row_height
    width = table_width + 2 * margin
    height = table_bottom + 96
    im = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(im)
    ink = '#171717'
    rules = '#B8B8B8'
    right = margin + table_width
    if args.title:
        draw.text((margin, margin), args.title, font=title_font, fill=ink, anchor='lt')
    draw.line((margin, table_top, right, table_top), fill=ink, width=4)
    x = margin
    text_checks = []
    for h, col_width in zip(headers, widths):
        px = x + (col_width - heading.getlength(h)) / 2
        draw.text((px, table_top + 31), h, font=heading, fill=ink, anchor='lt')
        x += col_width
    header_bottom = table_top + header_height
    draw.line((margin, header_bottom, right, header_bottom), fill=ink, width=3)
    for i, row in enumerate(cells):
        top = header_bottom + i * row_height
        draw.text((margin + pad, top + (row_height - 42) / 2), row[0],
                  font=model_font, fill=ink, anchor='lt')
        x = margin + widths[0]
        for j, col in enumerate(row[1:], start=1):
            for k, value in enumerate(col):
                px, py = x + pad, top + row_pad + k * line_height
                bounds = draw.textbbox((px, py), value, font=font, anchor='lt')
                assert bounds[2] <= x + widths[j] - pad + 1
                assert bounds[3] < top + row_height
                draw.text((px, py), value, font=font, fill=ink, anchor='lt')
                text_checks.append({'model': row[0], 'metric': headers[j], 'text': value})
            x += widths[j]
        y = top + row_height
        draw.line((margin, y, right, y), fill=ink if i == 2 else rules,
                  width=4 if i == 2 else 2)
    footer = 'P: PTB-XL    C: Chapman–Shaoxing    G: Georgia'
    draw.text((margin, table_bottom + 29), footer, font=foot_font, fill='#333333', anchor='lt')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.output, dpi=(args.dpi, args.dpi), optimize=True)
    audit = {
        'source': 'User-pasted model results table; all values and intervals reproduced verbatim.',
        'input': str(args.input), 'input_sha256': sha256(args.input),
        'program_sha256': sha256(__file__),
        'runner_sha256': sha256(Path(__file__).with_suffix('.sh')),
        'font_sha256': {str(p): sha256(p) for p in [regular_path, bold_path]},
        'python': sys.version, 'platform': platform.platform(), 'pillow': pillow_version,
        'output': str(args.output), 'output_sha256': sha256(args.output),
        'image_size': [width, height], 'dpi': args.dpi,
        'title': args.title,
        'entry_count': entry_count, 'bounds_check': 'pass', 'rendered_entries': text_checks,
        'scope': 'Presentation only; no experiment recalculation, new metrics, statistical claims or data changes.'
    }
    audit_path = args.output.with_suffix('.json')
    audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'rendered_entries'}, indent=2))
    print(f'STATUS=complete; all {entry_count} entries parsed and fit inside their cells')


if __name__ == '__main__':
    main()
