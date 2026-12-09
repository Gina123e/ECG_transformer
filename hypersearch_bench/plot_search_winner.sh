#!/usr/bin/env bash
# Plot-only delivery for a completed strict validation-Macro-F1 V2 search.
# Usage: PYTHON_BIN=/path/to/python3 bash hypersearch_bench/plot_search_winner.sh CAMPAIGN
# Resources: local 1 CPU thread; no Torch, GPU, training, or model inference.
# Inputs: completed campaign artifacts and synchronized selected-run evidence/best.pt.
# Outputs: CAMPAIGN/winner_training.{png,svg,json}; append-only current HPO task log.
set -Eeuo pipefail
task_root="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
task_python="${PYTHON_BIN:-python3}"
cd "$task_root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$task_python" - "$@" <<'PY'
import csv, datetime as dt, hashlib, json, math, os, platform, shlex, subprocess, sys, tempfile, traceback
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path.cwd().resolve()
script = root / 'hypersearch_bench/plot_search_winner.sh'
logpath = root / 'hypersearch_bench/logs/main_v2_valf1_earlystop_search_2026-12-07.log'
policy = {'monitor': 'validation_macro_f1', 'mode': 'max'}
diagnostics = {'enabled': True, 'train_eval': True, 'test_split': 'test', 'purpose': 'observation_only'}

def now():
    return dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()

def log(message):
    line = now() + ' WINNER_PLOT ' + message
    print(line, flush=True)
    with logpath.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()

def project_path(value):
    path = (root / value).resolve()
    require(path.is_relative_to(root), 'Path is outside this project: ' + str(value))
    return path

def rel(path):
    return str(Path(path).resolve().relative_to(root))

def command(argv, timeout=60):
    log('COMMAND=' + shlex.join(argv))
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        log('COMMAND_TIMEOUT stdout=' + repr(error.stdout) + ' stderr=' + repr(error.stderr))
        raise
    log('EXIT=' + str(result.returncode) + ' STDOUT=' + repr(result.stdout) + ' STDERR=' + repr(result.stderr))
    require(result.returncode == 0, 'Rendering command failed')
    return result

def main():
    started = now()
    log('START command=' + shlex.join(['bash', rel(script), *sys.argv[1:]]) +
        ' script_sha256=' + sha(script) + ' python_executable=' + sys.executable +
        ' python=' + repr(sys.version) + ' platform=' + platform.platform() +
        ' resources=local_1CPU_no_GPU model_inference=none')
    require(len(sys.argv) == 2, 'Usage: bash hypersearch_bench/plot_search_winner.sh CAMPAIGN')
    campaign = project_path(sys.argv[1])
    state, plan = read(campaign / 'state.json'), read(campaign / 'plan.json')
    require(state['stage'] == 'complete' and state['failure'] is None and not state['claims'],
            'Campaign is not complete and claim-free')
    require(plan.get('native_six_workers') is True and plan.get('fresh_r1') is True,
            'Expected the fresh native six-worker search')
    require(sha(campaign / 'plan.json') == state['plan_sha256'], 'Plan identity changed')
    artifact_names = {'selection.json', 'best_config.yaml', 'leaderboard.csv', 'run_index.json', 'RESULTS.md'}
    require(set(state['artifacts_sha256']) == artifact_names, 'Completed artifact set differs')
    for name, expected in state['artifacts_sha256'].items():
        require(sha(campaign / name) == expected, 'Completed artifact changed: ' + name)
    require(state['selection_sha256'] == sha(campaign / 'selection.json'), 'Selection SHA differs')
    require(set(state['workers']) == set(map(str, range(6))), 'Missing worker terminal evidence')
    terminal_paths = []
    for index in range(6):
        owner = state['workers'][str(index)]
        attempt_path = campaign / 'worker_attempts' / owner['attempt_id'] / 'attempt.json'
        attempt = read(attempt_path)
        require(owner['status'] == attempt['status'] == 'completed' and
                owner['exit_code'] == attempt['exit_code'] == 0, 'Worker is not completed/exit0')
        require(all(owner.get(key) == attempt.get(key) for key in
                    ('attempt_id', 'worker_index', 'job_id', 'step_id', 'hostname', 'launch_token')),
                'Worker/attempt identity differs')
        terminal_paths.append(attempt_path)
    chosen = read(campaign / 'selection.json')
    index = read(campaign / 'run_index.json')
    require(chosen['complete'] is True and chosen['plan_sha256'] == index['plan_sha256'] == state['plan_sha256'],
            'Selection/run index plan identity differs')
    expected_count = 42 if state['ratio_in_top_two'] else 44
    results = index['results']
    require(len(results) == expected_count and len({row['task_key'] for row in results}) == expected_count,
            'Unexpected complete result count')
    require(len({(canonical(row['hyperparameters']), canonical(row['loss_weights'])) for row in results}) == 36,
            'Expected 36 distinct hyperparameter/weight configurations')
    require(sum(row['origin'] == 'fresh_R1_fit' for row in results) == 9 and
            all(row['worker_index'] is not None for row in results), 'Expected nine fresh R1 fits and no imported results')
    require(all(math.isfinite(row['validation_macro_f1']) and 0 <= row['validation_macro_f1'] <= 1
                for row in results), 'Invalid ranking F1')
    winner = sorted(results, key=lambda row: (-row['validation_macro_f1'], row['task_key']))[0]
    require(winner['task_key'] == chosen['selected_task_key'], 'Selection is not the all-run F1/tie winner')
    for key, selected_key in [('seed', 'selected_seed'), ('hyperparameters', 'selected_hyperparameters'),
                             ('loss_weights', 'selected_loss_weights'), ('validation_macro_f1', 'selected_validation_macro_f1'),
                             ('best_epoch', 'selected_best_epoch'), ('run_dir', 'selected_run_dir'),
                             ('run_fingerprint', 'selected_run_fingerprint'), ('checkpoint_path', 'selected_checkpoint_path'),
                             ('checkpoint_sha256', 'selected_checkpoint_sha256'), ('selection_sha256', 'selected_training_selection_sha256'),
                             ('config_path', 'selected_config_path'), ('config_sha256', 'selected_config_sha256')]:
        require(winner[key] == chosen[selected_key], 'Winner identity differs: ' + key)
    seed = chosen['selected_seed']
    require(type(seed) is int and chosen['selected_seed_set'] == [seed], 'Expected one selected seed')
    run = project_path(chosen['selected_run_dir'])
    config_path = project_path(chosen['selected_config_path'])
    checkpoint = project_path(chosen['selected_checkpoint_path'])
    require(checkpoint == run / 'checkpoints/best.pt', 'Unexpected selected checkpoint path')
    require(sha(config_path) == chosen['selected_config_sha256'], 'Selected config changed')
    require(project_path(chosen['best_config_path']) == campaign / 'best_config.yaml' and
            sha(campaign / 'best_config.yaml') == chosen['best_config_sha256'] == chosen['selected_config_sha256'],
            'Campaign best config differs from selected config')
    registered = read(config_path)
    config, selected, manifest = (read(run / name) for name in ('config.resolved.yaml', 'selection.json', 'manifest.json'))
    resolved = json.loads(canonical(registered))
    resolved['seed'] = resolved['training']['seed'] = seed
    require(config == resolved, 'Resolved winner config differs')
    training = config['training']
    require(training['early_stopping'] == training['checkpoint_monitor'] == policy and
            training['patience'] == 12 and training['epochs'] == 100 and training['seed'] == seed,
            'Expected strict validation-F1 stopping/checkpoint policy')
    require('min_delta' not in training and 'delta_loss' not in training, 'Delta thresholds are not allowed')
    require(config.get('epoch_loss_diagnostics') == diagnostics, 'Missing observational loss diagnostics')
    require(training['loss_weights'] == chosen['selected_loss_weights'], 'Loss weights differ')
    require(manifest['status'] in ('training_completed', 'completed') and manifest['exit_code'] == 0,
            'Winner training has not completed successfully')
    require(manifest['config_sha256'] == sha(run / 'config.resolved.yaml'), 'Resolved config hash differs')
    require(manifest['source_sha256'] == winner['training_sources'], 'Winner training source identity differs')
    source_paths = []
    for path, expected in winner['training_sources'].items():
        source = run / 'source_snapshot' / path
        require(sha(source) == expected, 'Winner source snapshot changed: ' + path)
        source_paths.append(source)
    identity = {'config': config, 'sources': manifest['source_sha256'],
                'data': {key: value for key, value in manifest['data'].items() if key != 'directory'}}
    require(digest(identity) == manifest['run_fingerprint'] == selected['run_fingerprint'] == chosen['selected_run_fingerprint'],
            'Winner run fingerprint differs')
    require(sha(run / 'selection.json') == chosen['selected_training_selection_sha256'], 'Training selection changed')
    require(sha(run / 'history.csv') == winner['history_sha256'], 'Winner history changed')
    require(sha(checkpoint) == selected['best_checkpoint_sha256'] == manifest['checkpoint_sha256'] == chosen['selected_checkpoint_sha256'],
            'Selected checkpoint byte identity differs')
    require(selected['seed'] == seed and selected['early_stopping'] == selected['checkpoint_monitor'] == policy and
            selected['selection_metric'] == 'validation_macro_f1' and selected['selection_mode'] == 'max' and
            selected['checkpoint_tie_rule'] == 'earlier epoch', 'Training selection policy differs')
    require(selected['final_model_restored_from_best'] is True and
            selected['restore_final_best_epoch'] == selected['best_epoch'] and
            selected['restore_final_best_checkpoint_sha256'] == selected['best_checkpoint_sha256'],
            'Selected full best model was not restored')
    require(selected['test_access'] is True and selected['test_used_for_selection'] is False and
            selected['test_used_for_early_stopping'] is False, 'Test observation policy differs')
    with (run / 'history.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(rows, 'Empty winner history')
    loss_keys = ['train_eval_loss', 'validation_loss', 'test_loss', 'train_loss']
    best, best_epoch, bad, stop_epoch, replay = -1.0, 0, 0, None, []
    for epoch, row in enumerate(rows, 1):
        require(int(row['epoch']) == epoch and stop_epoch is None, 'Noncontiguous history or training continued beyond stop')
        values = {key: float(row[key]) for key in loss_keys + ['validation_macro_f1']}
        require(all(math.isfinite(value) for value in values.values()) and
                all(values[key] >= 0 for key in loss_keys) and 0 <= values['validation_macro_f1'] <= 1,
                'Invalid recorded loss/F1')
        if values['validation_macro_f1'] > best:
            best, best_epoch, bad = values['validation_macro_f1'], epoch, 0
        else:
            bad += 1
        require(int(row['bad_epochs']) == bad == epoch - best_epoch and int(row['best_epoch']) == best_epoch and
                float(row['best_f1']) == float(row['best_validation_macro_f1']) == best, 'Recorded F1 stopping state differs from replay')
        replay.append({'epoch': epoch, 'validation_macro_f1': values['validation_macro_f1'],
                       'best_validation_macro_f1': best, 'best_epoch': best_epoch, 'bad_epochs': bad})
        if bad == 12 or epoch == 100:
            stop_epoch = epoch
    require(stop_epoch == len(rows) == selected['epochs_completed'] == winner['epochs_completed'], 'Stopping epoch differs')
    require(best_epoch == selected['best_epoch'] == chosen['selected_best_epoch'] and
            best == selected['best_validation_macro_f1'] == selected['selected_validation_macro_f1'] == chosen['selected_validation_macro_f1'],
            'Selected earliest global maximum differs')
    require(selected['selected_validation_loss'] == float(rows[best_epoch - 1]['validation_loss']), 'Selected validation loss differs')
    reason = 'patience' if bad == 12 else 'epoch_limit'
    require(selected['stopping_reason'] == winner['stopping_reason'] == reason and winner['final_bad_epochs'] == bad,
            'Stopping reason/counter differs')
    require((reason == 'patience' and stop_epoch - best_epoch == 12) or
            (reason == 'epoch_limit' and stop_epoch == 100 and bad < 12), 'Invalid stopping boundary')

    from reportlab.graphics import renderPDF, renderSVG
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Rect, Line, Circle
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import reportlab
    sys.path.insert(0, str(root / 'model'))
    from plot_ptbxl_partitions import text
    log('ENV reportlab=' + reportlab.Version + ' CPU_THREADS=1 MODEL_INFERENCE=none')
    renderer = Path(os.environ.get('ECG_PDFTOPPM', '/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm')).resolve()
    require(renderer.is_file(), 'PDF-to-PNG renderer is missing')
    fonts = []
    for name, filename in [('Arial', 'Arial.ttf'), ('Arial-Bold', 'Arial Bold.ttf')]:
        font = Path('/System/Library/Fonts/Supplemental') / filename
        pdfmetrics.registerFont(TTFont(name, str(font)))
        fonts.append(font)
    inputs = [script, root / 'model/plot_ptbxl_partitions.py', campaign / 'plan.json', campaign / 'state.json',
              *[campaign / name for name in sorted(artifact_names)], config_path,
              *[run / name for name in ('config.resolved.yaml', 'selection.json', 'manifest.json', 'history.csv')],
              checkpoint, *source_paths, *terminal_paths]
    input_sha256 = {rel(path): sha(path) for path in inputs}
    rendering = {'reportlab_version': reportlab.Version, 'font_sha256': {str(path): sha(path) for path in fonts},
                 'renderer': str(renderer), 'renderer_sha256': sha(renderer)}
    fingerprint = digest({'input_sha256': input_sha256, 'rendering': rendering})
    output = campaign / 'winner_training'
    outputs = [Path(str(output) + suffix) for suffix in ('.png', '.svg', '.json')]
    if any(path.exists() for path in outputs):
        require(all(path.is_file() for path in outputs), 'Partial figure outputs exist; inspect evidence before retry')
        previous = read(outputs[2])
        require(previous['fingerprint'] == fingerprint and previous['input_sha256'] == input_sha256,
                'Existing figure inputs differ; do not overwrite')
        require(previous['execution_status'] == 'completed', 'Existing figure manifest is incomplete')
        require(set(previous['output_sha256']) == {rel(path) for path in outputs[:2]}, 'Existing figure output set differs')
        for path, expected in previous['output_sha256'].items():
            require(sha(project_path(path)) == expected, 'Existing figure changed: ' + path)
        log('REUSED verified_outputs=' + canonical(previous['output_sha256']))
        return

    drawing = Drawing(1120, 1020)
    drawing.add(Rect(0, 0, 1120, 1020, fillColor=HexColor('#FFFFFF'), strokeColor=None))
    ink, muted = HexColor('#172B40'), HexColor('#556779')
    text(drawing, 60, 975, 'V2 search winner: recorded loss and validation Macro-F1', 24, bold=True)
    text(drawing, 60, 946, f'Patch25 | Seed {seed} | Best epoch {best_epoch} | Stopped at epoch {stop_epoch} ({reason.replace("_", " ")})', 14, color=muted)
    colors = ['#1976B9', '#E08C22', '#C33C55', '#7DA7C7']
    labels = ['Train: epoch-end eval mode', 'Validation: fold9', 'Test: fold10, observation only', 'Train: online weighted objective']
    xmax = max(2, len(rows))
    tick_step = 5 if len(rows) <= 30 else 10
    xsteps = sorted(set([1, len(rows)] + list(range(tick_step, len(rows), tick_step))))
    def panel(data, y, height, top, steps):
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height, chart.data = 85, y, 950, height, data
        chart.xValueAxis.valueMin, chart.xValueAxis.valueMax, chart.xValueAxis.valueSteps = 1, xmax, xsteps
        chart.yValueAxis.valueMin, chart.yValueAxis.valueMax, chart.yValueAxis.valueSteps = 0, top, steps
        for axis in [chart.xValueAxis, chart.yValueAxis]:
            axis.labels.fontName, axis.labels.fontSize, axis.labels.fillColor = 'Arial', 11, muted
            axis.strokeColor = HexColor('#A5B4C2')
        chart.xValueAxis.tickDown, chart.yValueAxis.tickLeft = 4, 4
        chart.yValueAxis.visibleGrid, chart.yValueAxis.gridStrokeColor = True, HexColor('#E7ECF0')
        return chart
    def xpos(epoch):
        return 85 + (epoch - 1) / (xmax - 1) * 950
    def markers(y, height):
        drawing.add(Line(xpos(best_epoch), y, xpos(best_epoch), y + height, strokeColor=ink, strokeDashArray=[3, 4]))
        drawing.add(Line(xpos(stop_epoch), y, xpos(stop_epoch), y + height, strokeColor=HexColor('#707E89'), strokeDashArray=[1, 3]))
    ymax = max(float(row[key]) for row in rows for key in loss_keys)
    top = max(1, math.ceil(ymax * 1.12 * 2) / 2)
    chart = panel([[(int(row['epoch']), float(row[key])) for row in rows] for key in loss_keys], 600, 270, top, [top * i / 5 for i in range(6)])
    for i, color in enumerate(colors):
        chart.lines[i].strokeColor, chart.lines[i].strokeWidth = HexColor(color), 2.5
    chart.lines[3].strokeDashArray = [5, 3]
    drawing.add(chart)
    markers(600, 270)
    text(drawing, 85, 893, 'A. Cross-entropy loss', 13, bold=True, color=ink)
    text(drawing, 1035, 893, f'Best: {best_epoch} | Stop: {stop_epoch}', 11, color=muted, anchor='end')
    text(drawing, 550, 568, 'Epoch', 11, color=muted, anchor='middle')
    for i, (label, color) in enumerate(zip(labels, colors)):
        xx, yy = 85 + (i % 2) * 490, 536 - (i // 2) * 24
        drawing.add(Line(xx, yy + 4, xx + 27, yy + 4, strokeColor=HexColor(color), strokeWidth=3, strokeDashArray=[5, 3] if i == 3 else None))
        text(drawing, xx + 36, yy, label, 12, color=muted)
    f1color = HexColor('#137F78')
    f1chart = panel([[(int(row['epoch']), float(row['validation_macro_f1'])) for row in rows]], 235, 220, 1, [i / 5 for i in range(6)])
    f1chart.lines[0].strokeColor, f1chart.lines[0].strokeWidth = f1color, 2.5
    drawing.add(f1chart)
    markers(235, 220)
    drawing.add(Circle(xpos(best_epoch), 235 + best * 220, 4.5, strokeColor=ink, fillColor=f1color))
    text(drawing, 85, 478, 'B. Validation Macro-F1: fold9', 13, bold=True, color=ink)
    text(drawing, 1035, 478, f'Global best {best:.4f} at epoch {best_epoch}', 11, color=muted, anchor='end')
    text(drawing, 550, 203, 'Epoch', 11, color=muted, anchor='middle')
    drawing.add(Line(85, 177, 112, 177, strokeColor=f1color, strokeWidth=3))
    text(drawing, 121, 173, 'Validation Macro-F1', 12, color=muted)
    drawing.add(Line(420, 177, 447, 177, strokeColor=ink, strokeDashArray=[3, 4]))
    text(drawing, 456, 173, f'Best checkpoint: epoch {best_epoch}', 12, color=muted)
    drawing.add(Line(775, 177, 802, 177, strokeColor=HexColor('#707E89'), strokeDashArray=[1, 3]))
    text(drawing, 811, 173, f'Stop: epoch {stop_epoch}', 12, color=muted)
    text(drawing, 60, 115, 'Solid loss curves: unweighted CE, same epoch-end model and eval mode. No smoothing.', 11, color=muted)
    text(drawing, 60, 92, 'Stop and save: strict global validation Macro-F1 increase; ties count as no improvement; patience12; max100.', 11, color=muted)
    text(drawing, 60, 69, 'Test is PTB-XL fold10, observed each epoch only; it never controls stopping or checkpoint selection.', 11, color=muted)
    boundary = (f'Patience audit: stop {stop_epoch} - best {best_epoch} = 12.' if reason == 'patience'
                else f'Epoch100 limit: use recorded best epoch {best_epoch}; do not subtract patience.')
    text(drawing, 60, 46, boundary + f' Saved best restored: epoch {best_epoch}.', 11, color=muted)
    payload = {'execution_status': 'completed', 'started_at_chicago': started, 'completed_at_chicago': None,
               'fingerprint': fingerprint, 'campaign': rel(campaign), 'selected_task_key': chosen['selected_task_key'],
               'run_dir': rel(run), 'run_fingerprint': manifest['run_fingerprint'], 'seed': seed,
               'hyperparameters': chosen['selected_hyperparameters'], 'class_order': config['data']['class_names'],
               'loss_weights': training['loss_weights'], 'epochs': len(rows), 'selected_epoch': best_epoch,
               'stop_epoch': stop_epoch, 'best_validation_macro_f1': best, 'final_bad_epochs': bad,
               'stop_rule_replayed': True, 'stopping_reason': reason, 'replay': replay,
               'early_stopping': policy, 'checkpoint_monitor': policy, 'checkpoint_tie_rule': 'earlier epoch',
               'final_model_restored_from_best': True, 'restore_final_best_epoch': best_epoch,
               'restore_final_best_checkpoint_sha256': selected['best_checkpoint_sha256'],
               'patience_boundary_checked': reason == 'patience', 'patience_epoch_difference': stop_epoch - best_epoch,
               'test_used_for_early_stopping': False, 'test_used_for_selection': False,
               'ranking_scope': 'All fresh audited configuration/weight/seed runs; descending validation Macro-F1, then task_key',
               'metric_definitions': {'validation_macro_f1': 'PTB-XL fold9; four-class macro average, argmax, zero division=0; raw unrounded values drive stopping and selection'},
               'loss_definitions': {'train_loss': 'Online train-mode weighted CE; weights are recorded in loss_weights',
                                    'train_eval_loss': 'Epoch-end unweighted CE in eval mode on training folds1-8',
                                    'validation_loss': 'Epoch-end unweighted CE in eval mode on fold9',
                                    'test_loss': 'Epoch-end unweighted CE in eval mode on fold10; observation only'},
               'input_sha256': input_sha256, 'rendering': rendering,
               'execution_environment': {'python': sys.version, 'python_executable': sys.executable, 'platform': platform.platform(), 'cpu_threads': 1, 'model_inference': False},
               'slurm_exit_verification': 'Required separately in final delivery audit; this plot checks six terminal worker attempt records'}
    with tempfile.TemporaryDirectory(prefix='ecg_winner_plot_') as temporary:
        temporary = Path(temporary)
        temp_output = temporary / 'winner_training'
        renderSVG.drawToFile(drawing, str(temp_output) + '.svg')
        pdf = temporary / 'winner_training.pdf'
        renderPDF.drawToFile(drawing, str(pdf))
        command([str(renderer), '-png', '-singlefile', '-scale-to', '2200', str(pdf), str(temp_output)], 60)
        require({rel(path): sha(path) for path in inputs} == input_sha256, 'Inputs changed while rendering; outputs were not committed')
        payload['output_sha256'] = {rel(Path(str(output) + suffix)): sha(str(temp_output) + suffix) for suffix in ('.png', '.svg')}
        payload['completed_at_chicago'] = now()
        for suffix in ('.png', '.svg'):
            with Path(str(output) + suffix).open('xb') as stream:
                stream.write(Path(str(temp_output) + suffix).read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
        with outputs[2].open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    log('PLOT_COMPLETE ' + canonical({key: payload[key] for key in ('selected_task_key', 'seed', 'epochs', 'selected_epoch', 'stop_epoch', 'stopping_reason', 'output_sha256')}))

try:
    main()
except Exception as error:
    log('END exit_code=1 error=' + repr(error) + ' traceback=' + traceback.format_exc())
    raise
log('END exit_code=0')
PY
