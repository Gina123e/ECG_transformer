#!/usr/bin/env bash
# Single entry for the user-designated strict-val-F1 best and official baselines.
# prepare: stdlib-only immutable registration, no training/inference/selection.
# {bilstm|resnet} JOB: one fresh train+evaluate on an idle existing allocation.
# main_v2 JOB: evaluate-only if no frozen evaluation exists (normally reused).
# report: local one-CPU cached-prediction statistics + confusion supplement.
# Resources: each fit one A100 / 8 CPUs / BF16 / batch64; seed44 only.
set -Eeuo pipefail
export ECG_PROJECT_ROOT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ECG_PYTHON="${ECG_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
export ECG_ACCOUNT="${ECG_ACCOUNT:-MCB25081}"
export ECG_PARTITION="${ECG_PARTITION:-gpu-a100-small}"
export PYTHONDONTWRITEBYTECODE=1
cd "$ECG_PROJECT_ROOT"
exec "${ECG_METADATA_PYTHON:-python3}" - "$@" <<'PY'
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(os.environ['ECG_PROJECT_ROOT']).resolve()
PROTOCOL = 'matched_best_hyperpara_valf1'
PREFIX = ROOT / 'baseline_bench/protocols' / PROTOCOL
REQUEST = Path(str(PREFIX) + '.request.json')
SOURCES = Path(str(PREFIX) + '.sources')
SCRIPT = ROOT / 'baseline_bench/run_matched_best_hyperpara.sh'
LOG = ROOT / 'baseline_bench/logs/matched_best_hyperpara_valf1_2026-12-07.log'
BEST = ROOT / 'model/configs/best_hyperpara.selection.json'
MODELS = ('main_v2', 'bilstm', 'resnet')
COMMON = ('training', 'data', 'epoch_loss_diagnostics', 'loss_weighting', 'seed', 'seeds')
BEST_SHA = '11ca0c6ce287dcc87f6a04a5710c4d375eb3bbe546ef64fd924dcf1859375653'
CHECKPOINT_SHA = '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7'
CONFIG_SHA = '4b9702113083db05da3ae0e3c46d6822063dd59c571863209479418373e4049c'
VENDOR_SHA = 'f3a0841e870b2b3f69c04be9ad011386051bb765b50d523c3858be7b94f26b4c'
OFFICIAL_SHA = '50e633f13be703dfc7bf0524414d33805d0bbad34cc2fc45c8f651c821a5b382'
BENCHMARK_SHA = '453c68edad214fb30b2915b739973eec4db23ab83129fe03af60129a049e0bd2'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()


def log(message):
    line = now() + ' ' + message
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def local(path):
    path = Path(path)
    require(not path.is_absolute() and '..' not in path.parts, 'Expected project-relative path: ' + str(path))
    target = ROOT / path
    require(ROOT in target.resolve().parents, 'Path escapes project: ' + str(path))
    for part in (target, *target.parents):
        if part == ROOT:
            break
        require(not part.is_symlink(), 'Symlink input/output refused: ' + str(part))
    return target


def rel(path):
    return str(Path(path).relative_to(ROOT))


def immutable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def checked_command(command, timeout=30, allowed=(0,)):
    log('COMMAND=' + shlex.join(command))
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout, check=False, cwd=ROOT)
    except subprocess.TimeoutExpired as error:
        log('COMMAND_TIMEOUT timeout=%s stdout=%r stderr=%r' % (timeout, error.stdout, error.stderr))
        raise
    log('COMMAND_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
    require(result.returncode in allowed, 'Command failed: ' + shlex.join(command))
    return result


def selected_best():
    require(sha(BEST) == BEST_SHA, 'Designated best pointer changed; do not silently select a different model')
    best = read(BEST)
    require(best['selected_seed'] == 44 and best['validation_macro_f1'] == 0.4954673944381526
            and best['best_epoch'] == 11 and best['stop_epoch'] == 23, 'Fixed best identity differs')
    require(best['checkpoint_sha256'] == CHECKPOINT_SHA and best['config_sha256'] == CONFIG_SHA,
            'Fixed best hash differs')
    for name, expected in best['source_artifacts_sha256'].items():
        require(sha(local(name)) == expected, 'Best source artifact changed: ' + name)
    for name, expected in best['training_sources_sha256'].items():
        require(sha(local(name)) == expected, 'Frozen trainer/model changed: ' + name)
    run = local(best['source_run_dir'])
    require(run.is_relative_to(ROOT / 'model/runs/main_v2'), 'Best is not the canonical V2 run')
    for path, expected in ((local(best['config_path']), CONFIG_SHA),
                           (local(best['source_config_path']), CONFIG_SHA),
                           (run / 'config.resolved.yaml', CONFIG_SHA),
                           (local(best['checkpoint_path']), CHECKPOINT_SHA),
                           (run / 'checkpoints/best.pt', CHECKPOINT_SHA),
                           (local(best['training_selection_path']), best['training_selection_sha256'])):
        require(sha(path) == expected, 'Best alias/source mismatch: ' + rel(path))
    config, selection, manifest = read(run / 'config.resolved.yaml'), read(run / 'selection.json'), read(run / 'manifest.json')
    require(manifest['status'] in ('completed', 'training_completed') and manifest['exit_code'] == 0,
            'Selected V2 training is incomplete')
    require(manifest['run_fingerprint'] == selection['run_fingerprint'] == best['source_run_fingerprint']
            and manifest['config_sha256'] == CONFIG_SHA and manifest['checkpoint_sha256'] == CHECKPOINT_SHA,
            'Selected run fingerprint/config/checkpoint differs')
    require(manifest['source_sha256'] == best['training_sources_sha256'], 'Selected training source set differs')
    for name, expected in manifest['source_sha256'].items():
        require(sha(run / 'source_snapshot' / name) == expected, 'Original source snapshot differs: ' + name)
    t = config['training']
    monitor = {'mode': 'max', 'monitor': 'validation_macro_f1'}
    require(t['early_stopping'] == t['checkpoint_monitor'] == monitor and t['patience'] == 12 and t['epochs'] == 100,
            'Expected strict global validation-F1 stopping and selection')
    require(not any(key in t or key in t['early_stopping'] for key in ('min_delta', 'delta_loss')), 'Delta is forbidden')
    require((t['seed'], t['batch_size'], t['precision'], t['threads'], t['optimizer']) == (44, 64, 'bf16', 8, 'AdamW'),
            'Training/seed/resource contract differs')
    require(config['seed'] == 44 and config['seeds'] == [44], 'Exactly seed44 is required')
    require(config['epoch_loss_diagnostics'] == {'enabled': True, 'purpose': 'observation_only', 'test_split': 'test', 'train_eval': True},
            'Per-epoch three-way loss diagnostics differ')
    require(not selection['test_used_for_selection'] and not selection['test_used_for_early_stopping'], 'Test selection prohibited')
    history = list(csv.DictReader((run / 'history.csv').open(encoding='utf-8', newline='')))
    maximum, epoch_of_best, bad = -1.0, 0, 0
    for epoch, row in enumerate(history, 1):
        require(int(row['epoch']) == epoch, 'History epoch gap')
        require(all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in ('train_loss', 'train_eval_loss', 'validation_loss', 'test_loss')),
                'Missing/nonfinite epoch loss')
        f1 = float(row['validation_macro_f1'])
        require(math.isfinite(f1) and 0 <= f1 <= 1, 'Invalid validation F1')
        if f1 > maximum:
            maximum, epoch_of_best, bad = f1, epoch, 0
        else:
            bad += 1
        require(int(row['best_epoch']) == epoch_of_best and int(row['bad_epochs']) == bad, 'Strict early-stopping counters differ')
        require(epoch == len(history) or bad < 12, 'Training continued after patience')
    require((maximum, epoch_of_best, len(history), bad) == (best['validation_macro_f1'], 11, 23, 12), 'Best history differs')
    require(selection['best_epoch'] == selection['restore_final_best_epoch'] == 11
            and selection['best_checkpoint_sha256'] == selection['restore_final_best_checkpoint_sha256'] == CHECKPOINT_SHA
            and selection['final_model_restored_from_best'], 'Recorded restored model differs')
    return best, config


def evaluation_state(run, best):
    directory = run / 'evaluations/frozen_test'
    if not directory.exists():
        return {'mode': 'evaluate_only_required', 'evaluation_dir': rel(directory), 'files_sha256': {}}
    manifest, metrics, plan = [read(directory / name) for name in ('manifest.json', 'metrics.json', 'evaluation_plan.json')]
    require(manifest['status'] == 'completed' and metrics['complete'] is True, 'Existing V2 evaluation is partial; inspect, never resubmit')
    require(manifest['checkpoint_sha256'] == plan['checkpoint_sha256'] == best['checkpoint_sha256']
            and plan['run_fingerprint'] == best['source_run_fingerprint'] and manifest['seed'] == 44
            and manifest['model_id'] == 'main_v2', 'Existing V2 evaluation identity differs')
    require(plan['config'] == read(run / 'config.resolved.yaml'), 'Evaluation config differs')
    hashes = {rel(directory / name): sha(directory / name) for name in
              ('manifest.json', 'metrics.json', 'evaluation_plan.json')}
    audit = directory / 'evaluation.json'
    if not audit.is_file():
        audit = directory / 'predictions/evaluation.json'
    require(audit.is_file(), 'Completed V2 prediction audit is missing')
    hashes[rel(audit)] = sha(audit)
    for cohort, count in {'test': 1798, 'chapman_shaoxing': 8795, 'georgia': 8486}.items():
        item = manifest['cohorts'][cohort]
        require(item == metrics['cohorts'][cohort] and item['n_records'] == count, 'V2 cohort identity/count differs')
        prediction = directory / 'predictions' / (cohort + '_predictions.npz')
        require(sha(prediction) == item['prediction_sha256'], 'Frozen V2 prediction hash differs: ' + cohort)
        hashes[rel(prediction)] = item['prediction_sha256']
    return {'mode': 'reuse_completed', 'evaluation_dir': rel(directory), 'files_sha256': hashes,
            'evaluation_fingerprint': manifest['evaluation_fingerprint']}


def dependencies(best):
    vendor = ROOT / 'model/architectures/vendor'
    require(sha(vendor / 'source_manifest.json') == VENDOR_SHA, 'Pinned vendor manifest changed')
    require(sha(ROOT / 'model/architectures/ptbxl_official.py') == OFFICIAL_SHA, 'Official compatibility entry changed')
    require(sha(ROOT / 'baseline_bench/benchmark.py') == BENCHMARK_SHA, 'Frozen benchmark program changed')
    upstream = {'model/architectures/vendor/source_manifest.json': VENDOR_SHA,
                'model/architectures/ptbxl_official.py': OFFICIAL_SHA}
    declared = read(vendor / 'source_manifest.json')['files']
    actual = {str(p.relative_to(vendor)) for p in vendor.rglob('*') if p.is_file()
              and p.name != 'source_manifest.json' and '__pycache__' not in p.parts and not p.name.endswith('.pyc')}
    require(actual == set(declared), 'Unexpected/missing vendor files')
    for name, item in declared.items():
        path = local('model/architectures/vendor/' + name)
        require(sha(path) == item['sha256'] and path.stat().st_size == item['bytes'], 'Official vendor bytes changed: ' + name)
        upstream[rel(path)] = item['sha256']
    source = dict(best['training_sources_sha256'], **upstream)
    for name in ('baseline_bench/run_matched_best_hyperpara.sh', 'baseline_bench/benchmark.py',
                 'baseline_bench/benchmark.slurm',
                 'model/__init__.py', 'model/common/__init__.py', 'model/architectures/__init__.py',
                 'requirements.lock'):
        source[name] = sha(local(name))
    return upstream, source


def prepare():
    best, config = selected_best()
    upstream, source = dependencies(best)
    evaluation = evaluation_state(local(best['source_run_dir']), best)
    outputs, runs, launches = {}, [], {}
    for model in MODELS:
        if model == 'main_v2':
            path, run = local(best['config_path']), local(best['source_run_dir'])
        else:
            body = {key: copy.deepcopy(config[key]) for key in COMMON}
            body.update(schema_version=1, model_id=model, protocol_id=PROTOCOL,
                        architecture={'module': 'model.architectures.ptbxl_official', 'factory': 'build_model',
                                      'kwargs': {'name': 'bilstm' if model == 'bilstm' else 'resnet1d_wang'}},
                        source_selected_config=best['config_path'], source_selected_config_sha256=CONFIG_SHA,
                        upstream_source_sha256=upstream,
                        source_note='Fresh official PTB-XL baseline, four-class task adaptation. Copy all common training/data/epoch-loss/weight/seed fields from the user-designated V2 best. Official architecture/head dropout is retained; V2 FFN/dropout is not copied. Supplemental source snapshot under protocol .sources binds vendor dependencies beyond the trainer flat snapshot.')
            require(all(body[key] == config[key] for key in COMMON), 'Common config fields not copied exactly')
            path = ROOT / ('model/configs/baselines/' + model + '_best_hyperpara_valf1.yaml')
            run = ROOT / ('model/runs/' + model + '/' + PROTOCOL + '_seed44')
            outputs[path] = encode(body)
        runs.append({'model': model, 'seed': 44, 'evaluation_dir': rel(run / 'evaluations/frozen_test'),
                     'training_config': rel(run / 'config.resolved.yaml'), 'selection': rel(run / 'selection.json'),
                     'checkpoint': rel(run / 'checkpoints/best.pt')})
        launches[model] = {'seed': 44, 'config': rel(path), 'run_dir': rel(run),
                           'mode': 'evaluate' if model == 'main_v2' else 'train'}
    protocol = {'schema_version': 1, 'protocol_id': PROTOCOL, 'comparison_type': 'matched_training_conditions',
                'models': list(MODELS), 'seeds': [44], 'expected_seeds': [44],
                **{key: copy.deepcopy(config[key]) for key in ('training', 'data', 'epoch_loss_diagnostics', 'loss_weighting')},
                'source_selected_config': best['config_path'], 'source_selection_sha256': BEST_SHA,
                'primary_metrics': ['macro_f1'], 'primary_visualizations': ['confusion_matrix_counts', 'confusion_matrix_row_normalized'],
                'supplemental_metrics': 'All existing benchmark metrics and paired differences, plus supplemental confusion report; no metric-based model reselection.',
                'optimizer_eps': {'value': config['training']['eps'], 'evidence': 'Copied explicit best training.eps'},
                'bootstrap': {'repetitions': 1000, 'seed': 42, 'ci_level': 0.95, 'method': 'paired cluster percentile',
                              'unit': {'test': 'patient', 'chapman_shaoxing': 'patient', 'georgia': 'record'},
                              'shared_draws_across_models_and_seeds': True,
                              'aggregation': 'One fixed fitted seed44 checkpoint/model; test-sampling CI only, no seed SD or ensemble.'},
                'architecture_policy': 'Execute pinned official PTB-XL fastai_lstm_bidir and resnet1d_wang definitions via the existing compatibility entry. Preserve native heads/dropout0.25/0.5 and four-class output adaptation.',
                'limits': ['Common training settings were selected for V2, not independently tuned for baselines.',
                           'Original test sets were already examined; they are not fresh blind holdouts.',
                           'Test losses are observation only; strict global fold9 F1 governs stopping/checkpoint selection.',
                           'CI describes test sampling conditional on these fitted models, not training-seed uncertainty.',
                           'Georgia uses record bootstrap because patient IDs are unavailable.',
                           'CPU FP32 source-equivalence checks do not establish bit-identical long A100 BF16 trajectories.']}
    outputs[Path(str(PREFIX) + '.yaml')] = encode(protocol)
    outputs[Path(str(PREFIX) + '_runs.json')] = encode({'runs': runs})
    snapshot_map = {}
    for name, expected in source.items():
        path = SOURCES / name
        content = local(name).read_bytes()
        require(hashlib.sha256(content).hexdigest() == expected, 'Source changed while preparing: ' + name)
        outputs[path] = content
        snapshot_map[rel(path)] = expected
    outputs[SOURCES / 'snapshot_manifest.json'] = encode({
        'schema_version': 1, 'protocol_id': PROTOCOL, 'source_sha256': source,
        'snapshot_sha256': snapshot_map,
        'scope': 'Supplemental execution/vendor source preservation; not claimed to be the unchanged trainer automatic source_snapshot.',
        'upstream_commit': 'cdbf4e66d7e57d9b6a2657b6024716212b8d0afa',
        'original_training_sources_preserved': True})
    registration = {'schema_version': 1, 'protocol_id': PROTOCOL,
                    'authorization': 'User requested fresh official BiLSTM and ResNet with designated best_hyperpara common conditions and seed44; V2 reuses hyper_best_checkpoint. No HPO or V2 retraining.',
                    'selected_seed': 44, 'best_registration_path': rel(BEST), 'best_registration_sha256': BEST_SHA,
                    'selected_v2': best, 'v2_evaluation': evaluation, 'launch': launches,
                    'source_sha256': source, 'upstream_source_sha256': upstream,
                    'artifacts_sha256': {rel(p): hashlib.sha256(content).hexdigest() for p, content in outputs.items()},
                    'statistics': {'bootstrap_repetitions': 1000, 'bootstrap_seed': 42, 'single_selected_seed': 44,
                                   'no_seed_comparison': True, 'test_used_for_selection': False,
                                   'supplement_source_binding': 'confusion_report.py SHA is logged at report execution and frozen by its separate supplemental manifest; it is not a training dependency.'}}
    outputs[REQUEST] = encode(registration)  # Last file is the complete prepare commit marker.
    existing = [p for p in outputs if p.exists()]
    require(not existing or len(existing) == len(outputs), 'Partial prepare artifacts exist; inspect them, do not overwrite/retry prepare')
    for path, content in outputs.items():
        local(rel(path))
        require(not path.exists() or path.read_bytes() == content, 'Prepared artifact differs: ' + rel(path))
    if existing:
        log('PREPARE_REUSED exact_complete_artifact_set request_sha256=' + sha(REQUEST))
        return
    for path, content in outputs.items():
        immutable(path, content)
    log('PREPARED request_sha256=%s selected_seed=44 best_epoch=11 stop_epoch=23 v2_evaluation=%s source_files=%d' %
        (sha(REQUEST), evaluation['mode'], len(source)))


def verify_registration():
    require(REQUEST.is_file(), 'Run prepare once before launch/report')
    registration = read(REQUEST)
    require(registration['protocol_id'] == PROTOCOL and registration['best_registration_sha256'] == BEST_SHA, 'Wrong prepared request')
    for name, expected in {**registration['source_sha256'], **registration['artifacts_sha256']}.items():
        require(sha(local(name)) == expected, 'Prepared source/artifact changed: ' + name)
    best, config = selected_best()
    require(registration['selected_v2'] == best, 'Prepared best differs')
    for model in ('bilstm', 'resnet'):
        body = read(local(registration['launch'][model]['config']))
        require(all(body[key] == config[key] for key in COMMON), 'Baseline common settings differ: ' + model)
        require(body['upstream_source_sha256'] == registration['upstream_source_sha256'], 'Vendor binding differs')
    for name, expected in registration['v2_evaluation']['files_sha256'].items():
        require(sha(local(name)) == expected, 'Prepared V2 evaluation changed: ' + name)
    return registration


def launch_model(model, allocation):
    require(allocation.isdigit(), 'Allocation must be an existing numeric job ID')
    registration = verify_registration()
    task = registration['launch'][model]
    run = local(task['run_dir'])
    if model == 'main_v2':
        evaluation = evaluation_state(run, registration['selected_v2'])
        if evaluation['mode'] == 'reuse_completed':
            log('REUSE_COMPLETED_V2 no submission; evaluation_fingerprint=' + evaluation['evaluation_fingerprint'])
            return
    receipt = Path(str(PREFIX) + '.' + model + '.submission.json')
    outcome_path = receipt.with_suffix('.outcome.json')
    if receipt.exists() or outcome_path.exists() or (model != 'main_v2' and run.exists()):
        log('DUPLICATE_REFUSED receipt=%s outcome=%s run_exists=%s' %
            (read(receipt) if receipt.is_file() else None, read(outcome_path) if outcome_path.is_file() else None, run.exists()))
        raise RuntimeError('Existing receipt/outcome/run; reconcile current attempts, Slurm and tmux, never resubmit automatically')
    status = checked_command(['squeue', '-h', '-j', allocation, '-o', '%T|%N'])
    rows = [line.strip().split('|') for line in status.stdout.splitlines() if line.strip()]
    require(len(rows) == 1 and len(rows[0]) == 2 and rows[0][0] == 'RUNNING', 'Allocation is not RUNNING')
    nodes = checked_command(['scontrol', 'show', 'hostnames', rows[0][1]]).stdout.splitlines()
    require(len(nodes) == 1, 'Expected one-node existing allocation')
    steps = checked_command(['squeue', '--steps', '-h', '-j', allocation, '-o', '%i|%j|%N'])
    require(not any(re.fullmatch(re.escape(allocation) + r'\.\d+', line.split('|')[0].strip())
                    for line in steps.stdout.splitlines()), 'Allocation has active compute steps')
    session = 'ecg_matched_' + allocation
    tmux = checked_command(['tmux', 'has-session', '-t', session], allowed=(0, 1))
    require(tmux.returncode != 0, 'Existing tmux launcher; inspect instead of duplicating')
    command = ['bash', 'model/train.slurm', '--on-allocation', allocation, task['mode'], '--config', task['config'],
               '--seed', '44', '--device', 'cuda', '--run-dir', task['run_dir'],
               '--data-dir', str(ROOT / 'data_normalized_500hz'),
               '--label-dir', str(ROOT / '1_data_check/normalization_input_audit/benchmd_labels'),
               '--evaluation-id', 'frozen_test']
    if model != 'main_v2':
        command.append('--evaluate-after')
    pending = {'status': 'submission_pending', 'model': model, 'allocation': allocation,
               'node': nodes[0], 'tmux_session': session, 'request_sha256': sha(REQUEST),
               'config_sha256': sha(local(task['config'])), 'source_sha256': registration['source_sha256'],
               'command': command, 'started_at_chicago': now(),
               'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'actual_step': None, 'note': 'Launcher exit0 is not training success; record actual step/attempt from compute logs.'}
    immutable(receipt, encode(pending))
    log('LAUNCH_COMMAND=' + shlex.join(command))
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=90, check=False, cwd=ROOT)
        outcome = dict(pending, status='launcher_succeeded' if result.returncode == 0 else 'launcher_failed',
                       launcher_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                       ended_at_chicago=now(), ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        immutable(outcome_path, encode(outcome))
        log('LAUNCH_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
        require(result.returncode == 0, 'Launcher failed; preserve evidence and reconcile before any retry')
    except subprocess.TimeoutExpired as error:
        text = lambda value: value.decode('utf-8', 'replace') if isinstance(value, bytes) else value
        immutable(outcome_path, encode(dict(pending, status='submission_unknown', error=repr(error),
                  stdout=text(error.stdout), stderr=text(error.stderr), ended_at_chicago=now())))
        raise RuntimeError('Possible submitted job after timeout; do not retry, inspect receipt/Slurm/tmux') from error
    except OSError as error:
        immutable(outcome_path, encode(dict(pending, status='launcher_exception', error=repr(error), ended_at_chicago=now())))
        raise
    log('SUBMITTED model=%s allocation=%s node=%s; actual step/attempt completion must be verified separately' % (model, allocation, nodes[0]))


def report():
    verify_registration()
    output = ROOT / 'baseline_bench/comparisons' / PROTOCOL
    command = ['bash', 'baseline_bench/benchmark.slurm', '--protocol', str(PREFIX) + '.yaml',
               '--runs', str(PREFIX) + '_runs.json', '--output', str(output),
               '--bootstrap-repetitions', '1000', '--bootstrap-seed', '42', '--skip-secondary-georgia']
    checked_command(command, timeout=1800)
    manifest = read(output / 'manifest.json')
    require(manifest['execution_status'] == 'completed' and manifest['comparison_status'] == 'complete'
            and manifest['missing_runs'] == [], 'Benchmark is not a complete three-model report')
    statistics_python = os.environ.get('PYTHON_BIN', sys.executable)
    log('SUPPLEMENT_SOURCE_SHA256=' + sha(ROOT / 'baseline_bench/confusion_report.py'))
    checked_command([statistics_python, 'baseline_bench/confusion_report.py', '--comparison', str(output),
                     '--project-dir', str(ROOT), '--pdftoppm', os.environ.get('ECG_PDFTOPPM', 'pdftoppm')], timeout=1800)
    log('REPORT_COMPLETED main_manifest_sha256=' + sha(output / 'manifest.json'))


try:
    log('START command=%s python=%s script_sha256=%s' %
        (shlex.join(['bash', rel(SCRIPT), *sys.argv[1:]]), sys.version.split()[0], sha(SCRIPT)))
    args = sys.argv[1:]
    if args == ['prepare']:
        prepare()
    elif args == ['verify']:
        registration = verify_registration()
        log('VERIFIED request_sha256=' + sha(REQUEST) + ' selected_seed=44')
    elif args == ['report']:
        report()
    elif len(args) == 2 and args[0] in MODELS:
        launch_model(*args)
    elif args in ([], ['--help'], ['help']):
        print('Usage: prepare | verify | {bilstm|resnet|main_v2} ALLOCATION | report\n'
              'No automatic submissions. Reuses completed V2 evaluation; baselines train once.\n'
              'Metadata Python: ECG_METADATA_PYTHON; training Python: ECG_PYTHON; statistics Python: PYTHON_BIN.')
    else:
        raise RuntimeError('Usage: prepare | verify | {bilstm|resnet|main_v2} ALLOCATION | report')
except Exception as error:
    log('END exit_code=1 error=%r' % error)
    sys.exit(1)
log('END exit_code=0')
PY
