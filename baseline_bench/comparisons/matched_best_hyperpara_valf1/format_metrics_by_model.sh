#!/usr/bin/env bash
# One CPU, Python >=3.9 standard library only. Reshape completed statistics;
# no training, inference, bootstrap, or changes to the frozen report.
# Input: all_41_metrics.csv, authenticated by delivery_manifest.json.
# Default outputs: BEST_MODEL_METRICS.md, best_model_metrics.html/.csv/.provenance.json.
# --metric-profile full retains the archived three-model, 41-metric presentation.
# Resources: one CPU thread, no GPU; <256 MB expected RAM; <1 minute.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FORMAT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"${PYTHON_BIN:-python3}" - "$FORMAT_DIR" "$@" <<'PY'
import argparse, csv, hashlib, html, json, math, os, platform, shlex, sys, traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

out = Path(sys.argv[1]).resolve()
root = out.parents[2]
entry = out / 'format_metrics_by_model.sh'
log = root / 'baseline_bench/logs/matched_best_hyperpara_valf1_2026-12-07.log'
now = lambda: datetime.now(ZoneInfo('America/Chicago')).isoformat()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def record(event, **details):
    with log.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time_chicago=now(), event=event, **details), ensure_ascii=False) + '\n')

models = [('main_v2', 'V2'), ('bilstm', 'BiLSTM'), ('resnet', 'ResNet')]
datasets = [('test', 'P', 'PTB-XL fold10'), ('chapman_shaoxing', 'C', 'Chapman-Shaoxing'), ('georgia', 'G', 'Georgia primary')]
global_a = [('macro_f1','Macro-F1'), ('accuracy','Accuracy'), ('micro_f1','Micro-F1'), ('balanced_accuracy','Balanced accuracy'), ('macro_precision','Macro-precision'), ('macro_recall','Macro-recall')]
global_b = [('macro_auroc','Macro-AUROC'), ('macro_auprc_ap','Macro-AP'), ('mcc','MCC'), ('cohen_kappa','Cohen κ'), ('ece','ECE ↓'), ('multiclass_brier','Brier ↓'), ('unweighted_log_loss','Log-loss ↓')]
class_metrics = [('precision','Precision'), ('recall','Recall / sensitivity'), ('f1','F1'), ('auroc','AUROC'), ('auprc_ap','AP'), ('specificity','Specificity'), ('npv','NPV')]
sections = [('总体指标：分类表现', 'all', global_a), ('总体指标：排序、一致性与概率质量', 'all', global_b)]
sections += [(c + ' 类别指标', c, class_metrics) for c in ['Normal','CD','STTC','HYP']]

try:
    started = now()
    command = ['bash', str(entry.relative_to(root)), *sys.argv[2:]]
    environment = {'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(), 'threads': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}}
    resources = {'cpu_threads': 1, 'gpu': False, 'expected_memory_mb': 256}
    record('FORMAT_MODEL_ROWS_START', command=command, python=platform.python_version(), executable=sys.executable, cpu_threads=1, source_sha256=sha(entry), environment=environment, resources=resources, started_at_chicago=started)
    parser = argparse.ArgumentParser(description='Present the required current-best metrics, or the archived full comparison.')
    parser.add_argument('--metric-profile', choices=['required','full'], default='required')
    args = parser.parse_args(sys.argv[2:])
    source = out / 'all_41_metrics.csv'
    delivery = out / 'delivery_manifest.json'
    expected = json.loads(delivery.read_text())['files_sha256'][str(source.relative_to(root))]
    assert sha(source) == expected, 'Source differs from completed delivery manifest'
    parent = json.loads((out / 'manifest.json').read_text())
    supplement = json.loads((out / 'supplemental/manifest.json').read_text())
    assert parent['execution_status'] == 'completed' and parent['comparison_status'] == 'complete' and not parent['missing_runs']
    assert supplement['execution_status'] == 'completed'
    with source.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    values = {(r['model'], r['dataset'], r['class'], r['metric']): r for r in rows}
    wanted = {(m,d,c,k) for _,c,metrics in sections for k,_ in metrics for m,_ in models for d,_,_ in datasets}
    assert len(rows) == len(values) == len(wanted) == 369 and set(values) == wanted
    for r in rows:
        assert r['seed'] == '44'
        # Supplemental rows omit the parent-only comparison_status field.
        assert r['comparison_status'] == 'complete' or (r['comparison_status'] == '' and r['source_table'] == 'supplemental/supplemental_metrics.csv')
        assert r['n_valid_bootstrap'] == r['bootstrap_repetitions'] == '1000'
        assert float(r['ci_level']) == 0.95
        assert all(math.isfinite(float(r[k])) for k in ['estimate','ci_low','ci_high'])
        assert float(r['ci_low']) <= float(r['ci_high'])
    if args.metric_profile == 'required':
        delivered = json.loads(delivery.read_text())['files_sha256']
        refs_path = out / 'run_refs.json'
        for p in [out / 'manifest.json', out / 'supplemental/manifest.json', refs_path]:
            assert sha(p) == delivered[str(p.relative_to(root))], 'Frozen provenance differs from delivery: ' + str(p)
        selection_path = root / 'model/configs/best_hyperpara.selection.json'
        selection = json.loads(selection_path.read_text())
        assert selection['model_id'] == 'main_v2' and selection['selected_seed'] == 44
        refs = json.loads(refs_path.read_text())
        current = [r for r in refs['runs'] if r['model'] == 'main_v2']
        verified = [r for r in refs['verified_runs'] if r['model'] == 'main_v2']
        assert len(current) == len(verified) == 1
        current, verified = current[0], verified[0]
        source_run = Path(selection['source_run_dir'])
        assert current['seed'] == 44 and Path(current['evaluation_dir']) == source_run / 'evaluations/frozen_test'
        assert current['checkpoint'] == selection['source_checkpoint_path'] == str(source_run / 'checkpoints/best.pt')
        assert current['selection'] == selection['training_selection_path'] == str(source_run / 'selection.json')
        checkpoint_sha = selection['checkpoint_sha256']
        assert parent['inputs']['files'][current['checkpoint']] == verified['checkpoint_sha256'] == checkpoint_sha
        assert parent['inputs']['files'][current['selection']] == selection['training_selection_sha256']
        assert parent['inputs']['files'][current['training_config']] == selection['config_sha256']
        assert verified['evaluation_dir'] == current['evaluation_dir']
        units = {d: parent['inputs']['cohort_alignment'][d]['bootstrap_unit'] for d,_,_ in datasets}
        assert units == {'test':'patient', 'chapman_shaoxing':'patient', 'georgia':'record'}
        assert parent['inputs']['bootstrap_repetitions'] == 1000
        overall = [('macro_f1','Macro-F1'), ('balanced_accuracy','Balanced accuracy'), ('ece','ECE ↓')]
        per_class = [('precision','Precision'), ('recall','Recall'), ('auroc','AUROC')]
        classes = ['Normal','CD','STTC','HYP']
        selected_keys = [('main_v2',d,'all',k) for d,_,_ in datasets for k,_ in overall]
        selected_keys += [('main_v2',d,c,k) for d,_,_ in datasets for c in classes for k,_ in per_class]
        selected = [values[key] for key in selected_keys]
        assert len(selected) == len(set(selected_keys)) == 45
        csv_path = out / 'best_model_metrics.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
        with csv_path.open(newline='', encoding='utf-8') as f:
            assert list(csv.DictReader(f)) == selected, 'Full-precision CSV failed exact round-trip'
        def estimate(d, c, k):
            return '{:.4f} [{:.4f}, {:.4f}]'.format(*(float(values['main_v2',d,c,k][f]) for f in ['estimate','ci_low','ci_high']))
        def stacked(c, k):
            return '<br>'.join(abbr + ': ' + estimate(d,c,k) for d,abbr,_ in datasets)
        headers = ['Model','Class','Macro-F1','Balanced accuracy','Precision','Recall','AUROC','ECE']
        table_rows = [['V2','Overall',stacked('all','macro_f1'),stacked('all','balanced_accuracy'),'—','—','—',stacked('all','ece')]]
        table_rows += [['V2',c,'—','—',stacked(c,'precision'),stacked(c,'recall'),stacked(c,'auroc'),'—'] for c in classes]
        title = 'Best-model performance'
        description = 'V2, seed 44, selected epoch ' + str(selection['best_epoch']) + '. Values are estimates [95% CI] on a 0–1 scale; lower ECE is better.'
        methods = 'Macro-F1 is the unweighted mean of class F1 scores; balanced accuracy is the mean class recall. AUROC is one-vs-rest using continuous class probabilities. Top-label ECE uses 15 equal-width confidence bins. Intervals use 1,000 bootstrap resamples: patients for PTB-XL and Chapman-Shaoxing, records for Georgia; they measure test-sampling uncertainty conditional on the fixed checkpoint.'
        cohorts = 'P = PTB-XL fold10 (n=1,798); C = Chapman-Shaoxing (n=8,795); G = Georgia primary (n=8,486; 58 records excluded by the frozen primary-cohort rule). Each populated cell lists P, C, and G; — indicates a metric not applicable to that row.'
        tables = [('Required metrics', headers, table_rows)]
        md = ['# ' + title, '', description, '', cohorts, '']
        web_tables = []
        for caption, headers, table_rows in tables:
            md += ['## ' + caption, '', '| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
            md += ['| ' + ' | '.join(row) + ' |' for row in table_rows]
            md.append('')
            header = ''.join('<th scope="col">' + html.escape(v) + '</th>' for v in headers)
            def cell_html(value):
                return '<br>'.join(html.escape(line) for line in value.split('<br>'))
            body = ''.join('<tr>' + ''.join(('<th scope="row">' + cell_html(v) + '</th>') if i == 0 else '<td>' + cell_html(v) + '</td>' for i,v in enumerate(row)) + '</tr>' for row in table_rows)
            web_tables.append('<section><h2>' + caption + '</h2><div class="scroll"><table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table></div></section>')
        reproduce = shlex.join(['bash', str(entry.relative_to(root)), '--metric-profile', 'required'])
        md += [methods, '', '[Full-precision selected metrics](best_model_metrics.csv) · [Provenance](best_model_metrics.provenance.json)', '', 'Reproduce: `' + reproduce + '`.', '']
        (out / 'BEST_MODEL_METRICS.md').write_text('\n'.join(md), encoding='utf-8')
        style = 'body{margin:0;background:#f5f7fa;color:#172537;font:15px/1.55 system-ui,sans-serif}main{max-width:1800px;margin:auto;padding:28px}h1{font-size:27px}h2{font-size:20px;margin-top:28px}p{max-width:1200px}a{color:#185b99}.scroll{overflow-x:auto;background:white;border:1px solid #ccd5df;border-radius:6px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px 13px;border-bottom:1px solid #e1e6ec;text-align:left;white-space:nowrap}thead th{background:#e8eef5}td{font-variant-numeric:tabular-nums}footer{margin-top:24px;font-size:13px}code{overflow-wrap:anywhere}@media print{main{padding:0}.scroll{overflow:visible;border:0}table{font-size:8px}th,td{padding:4px}section{break-inside:avoid}}'
        page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + title + '</title><style>' + style + '</style></head><body><main><h1>' + title + '</h1><p>' + html.escape(description) + '</p><p>' + html.escape(cohorts) + '</p>' + ''.join(web_tables) + '<footer><p>' + html.escape(methods) + '</p><p><a href="best_model_metrics.csv">Full-precision CSV</a> · <a href="BEST_MODEL_METRICS.md">Markdown tables</a> · <a href="best_model_metrics.provenance.json">Provenance</a></p><p>Reproduce: <code>' + html.escape(reproduce) + '</code></p></footer></main></body></html>'
        (out / 'best_model_metrics.html').write_text(page, encoding='utf-8')
        inputs = [source, delivery, out / 'manifest.json', out / 'supplemental/manifest.json', refs_path, selection_path]
        provenance = dict(status='completed', metric_profile='required', started_at_chicago=started, finished_at_chicago=now(), command_argv=command, command=shlex.join(command), reproducible_command=reproduce, working_directory=str(Path.cwd()), environment=environment, resources=resources, job_id=None, exit_code=0, formatter_sha256=sha(entry), input_sha256={str(p.relative_to(root)):sha(p) for p in inputs}, current_best=dict(model='main_v2',seed=44,best_epoch=selection['best_epoch'],source_run_dir=selection['source_run_dir'],checkpoint_sha256=checkpoint_sha), no_metric_recomputation=True, original_rows_validated=369, selected_rows=45, metric_values_per_cohort=15, table_count=1, table_layout=dict(columns=headers,rows=['Overall',*classes],cell_dataset_order=['P','C','G'],not_applicable='—'), datasets=[d for d,_,_ in datasets], class_order=classes, overall_metrics=[k for k,_ in overall], per_class_metrics=[k for k,_ in per_class], digits=4, ci_level=0.95, bootstrap_repetitions=1000, bootstrap_unit=units, output_sha256={name:sha(out/name) for name in ['BEST_MODEL_METRICS.md','best_model_metrics.html','best_model_metrics.csv']})
        provenance_path = out / 'best_model_metrics.provenance.json'
        provenance_path.write_text(json.dumps(provenance,ensure_ascii=False,indent=2) + '\n', encoding='utf-8')
        record('FORMAT_REQUIRED_METRICS_COMPLETE', **provenance, provenance_sha256=sha(provenance_path))
        print(json.dumps(provenance,ensure_ascii=False,indent=2))
        sys.exit(0)
    def text_cell(model, cls, metric):
        return [(abbr, '{:.4f} [{:.4f}, {:.4f}]'.format(*(float(values[model,d,cls,metric][k]) for k in ['estimate','ci_low','ci_high']))) for d,abbr,_ in datasets]

    intro = [
        '每行一个模型，每列一个指标；每格三行依次为 P、C、G。格式为估计值 [95% CI下限, 上限]，保留四位小数。',
        'P = PTB-XL fold10（n=1798）；C = Chapman-Shaoxing（n=8795）；G = Georgia primary（n=8486，完整8544条中排除58条）。',
        '单次训练 seed=44。95% CI来自1000次配对聚类bootstrap：PTB-XL和Chapman按患者抽样，Georgia按记录抽样；反映固定模型的测试抽样不确定性，不含训练随机性，未校正多重比较。',
        '共41项：13项总体指标，以及Normal、CD、STTC、HYP各7项。单标签多分类下Micro-F1与Accuracy相同，Macro-recall与Balanced accuracy相同；按要求保留。',
        '↓表示越低越好，其余指标越高越好。AP为Average Precision，并非梯形积分PR-AUC。Brier使用四类平方误差之和（范围0–2）；Log-loss为无权重自然对数交叉熵。所有数值均为原始单位，未转换为百分数。',
        '原始计数和support是描述计数，不附CI；混淆矩阵及其归一化单元格CI另见原报告。',
    ]
    md = ['# 三模型 × 三测试集：全部41项指标与95% CI', '', *sum(([p,''] for p in intro), []), '[原始完整精度CSV](all_41_metrics.csv) · [混淆矩阵（计数）](supplemental/confusion_counts.png) · [混淆矩阵（归一化）](supplemental/confusion_row_normalized.png)', '']
    web_sections = []
    for num, (title, cls, metrics) in enumerate(sections, 1):
        md += ['## ' + title, '', '| Model | ' + ' | '.join(label for _,label in metrics) + ' |', '|---|' + '---|'*len(metrics)]
        body = []
        for model,label in models:
            cells = ['<br>'.join(abbr + ': ' + val for abbr,val in text_cell(model,cls,k)) for k,_ in metrics]
            md.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
            cells_html = []
            for k,_ in metrics:
                cell = ''.join('<div><span class="dataset">' + abbr + '</span><span class="value">' + html.escape(val) + '</span></div>' for abbr,val in text_cell(model,cls,k))
                cells_html.append('<td data-model="'+model+'" data-class="'+cls+'" data-metric="'+k+'">'+cell+'</td>')
            body.append('<tr><th scope="row">'+label+'</th>'+''.join(cells_html)+'</tr>')
        md.append('')
        header = '<th scope="col">Model</th>' + ''.join('<th scope="col">'+html.escape(label)+'</th>' for _,label in metrics)
        web_sections.append('<section id="table-'+str(num)+'"><h2>'+html.escape(title)+'</h2><div class="scroll" tabindex="0"><table><thead><tr>'+header+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div></section>')
    reproduce = 'bash baseline_bench/comparisons/matched_best_hyperpara_valf1/format_metrics_by_model.sh --metric-profile full'
    md += ['## 来源与复现', '', '仅重排已完成结果；未重新训练、推理或统计抽样。', '', '```bash', reproduce, '```', '', '输入SHA-256：`'+expected+'`。输入身份由原 `delivery_manifest.json` 验证；新表格的来源及输出校验和见 `metrics_by_model.provenance.json`。', '']
    (out/'METRICS_BY_MODEL.md').write_text('\n'.join(md), encoding='utf-8')
    style = '''body{margin:0;background:#f5f7fa;color:#172537;font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1800px;margin:auto;padding:28px}h1{font-size:26px;line-height:1.3}h2{font-size:19px;margin:28px 0 10px}p{max-width:1150px}a{color:#185b99}nav{display:flex;gap:10px;flex-wrap:wrap}nav a{background:white;border:1px solid #ccd5df;padding:5px 10px;border-radius:5px;text-decoration:none}.scroll{overflow-x:auto;background:white;border:1px solid #ccd5df;border-radius:8px}table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px}th,td{padding:11px 13px;border-right:1px solid #e1e6ec;border-bottom:1px solid #e1e6ec;text-align:left}thead th{background:#e8eef5;color:#15354e;white-space:nowrap}tbody th{position:sticky;left:0;background:#eef3f8;z-index:1;min-width:64px}td{min-width:205px;font-variant-numeric:tabular-nums}td div{white-space:nowrap;padding:3px 0;display:flex;gap:8px}.dataset{font-weight:700;color:#516579;min-width:12px}.value{font-family:ui-monospace,"SFMono-Regular",Consolas,monospace}tr:last-child>*{border-bottom:0}tr>*:last-child{border-right:0}footer{margin-top:30px;font-size:13px;color:#536375}code{overflow-wrap:anywhere}@media print{main{padding:0}.scroll{overflow:visible;border:0}table{font-size:8px}th,td{padding:4px;min-width:0}tbody th{position:static}td div{gap:3px}.value{font-size:7px}section{break-inside:avoid}nav{display:none}}'''
    page = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三模型 × 三测试集 · 41项指标与95% CI</title><style>'+style+'</style></head><body><main><h1>三模型 × 三测试集：全部41项指标与95% CI</h1>'+''.join('<p>'+html.escape(p)+'</p>' for p in intro)+'<nav>'+''.join('<a href="#table-'+str(i)+'">'+html.escape(t)+'</a>' for i,(t,_,_) in enumerate(sections,1))+'</nav>'+''.join(web_sections)+'<footer><p><a href="all_41_metrics.csv">原始完整精度CSV</a> · <a href="METRICS_BY_MODEL.md">Markdown表格</a> · <a href="supplemental/confusion_counts.png">混淆矩阵计数</a> · <a href="supplemental/confusion_row_normalized.png">归一化混淆矩阵</a></p><p>仅重排已完成结果，未重新计算指标或CI。复现：<code>'+reproduce+'</code></p><p>输入SHA-256：<code>'+expected+'</code></p></footer></main></body></html>'
    (out/'metrics_by_model.html').write_text(page, encoding='utf-8')
    provenance = dict(status='completed', created_at_chicago=now(), source=str(source.relative_to(root)), source_sha256=expected, source_delivery_manifest_sha256=sha(delivery), formatter_sha256=sha(entry), python_version=platform.python_version(), command=reproduce, no_metric_recomputation=True, model_order=[x[0] for x in models], dataset_order=[x[0] for x in datasets], digits=4, metric_columns=41, unique_triplets=369, output_sha256={name:sha(out/name) for name in ['METRICS_BY_MODEL.md','metrics_by_model.html']})
    (out/'metrics_by_model.provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    record('FORMAT_MODEL_ROWS_COMPLETE', exit_code=0, **provenance)
    print(json.dumps(provenance,ensure_ascii=False,indent=2))
except Exception:
    record('FORMAT_MODEL_ROWS_FAILURE', exit_code=1, traceback=traceback.format_exc())
    raise
except SystemExit as exc:
    if exc.code:
        record('FORMAT_MODEL_ROWS_ARGUMENT_FAILURE', exit_code=exc.code, command=command)
    raise
PY
