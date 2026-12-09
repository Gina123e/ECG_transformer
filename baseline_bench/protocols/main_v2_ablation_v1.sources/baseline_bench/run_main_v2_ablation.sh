#!/usr/bin/env bash
# Current-best V2: three fresh seed44 module ablations, then three-cohort tests.
# prepare / verify: metadata only, freeze and validate sources and completed CPU tests.
# train {1|2|3|no_positional|no_cnn_fusion|no_transformer_fusion} ALLOCATION:
#   one idle existing A100 allocation, 8 CPUs, BF16, batch64, max100/patience12.
# report: existing frozen predictions, 1 CPU, 4 GB, no GPU/inference; paired1000bootstrap.
# Inputs: fixed best_hyperpara, PTB folds1-8/9 and unchanged three test cohorts.
# Outputs: model/runs/<variant>/main_v2_ablation_v1_seed44 and comparisons/main_v2_ablation_v1.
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
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(os.environ['ECG_PROJECT_ROOT']).resolve()
PROTOCOL = 'main_v2_ablation_v1'
PREFIX = ROOT / 'baseline_bench/protocols' / PROTOCOL
REQUEST = Path(str(PREFIX) + '.request.json')
SCRIPT = ROOT / 'baseline_bench/run_main_v2_ablation.sh'
VALIDATION = ROOT / 'model/reports/validation/main_v2_ablation_validation.json'
LOG = ROOT / 'baseline_bench/logs/main_v2_ablation_2026-12-07.log'
BEST = ROOT / 'model/configs/best_hyperpara.selection.json'
CONFIG_SHA = '4b9702113083db05da3ae0e3c46d6822063dd59c571863209479418373e4049c'
CHECKPOINT_SHA = '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7'
VARIANTS = ('no_positional', 'no_cnn_fusion', 'no_transformer_fusion')
MODELS = ('main_v2',) + tuple('main_v2_' + name for name in VARIANTS)
COMMON = ('training', 'data', 'loss_weighting', 'epoch_loss_diagnostics', 'seed', 'seeds')


def require(condition, message):
    if not condition:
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
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return str(Path(path).relative_to(ROOT))


def local(name):
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts, 'Expected project-relative path: ' + str(name))
    target = ROOT / path
    require(ROOT in target.resolve().parents, 'Path escapes project: ' + str(name))
    for part in (target, *target.parents):
        if part == ROOT:
            break
        require(not part.is_symlink(), 'Symlink input/output refused: ' + str(name))
    return target


def immutable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def command(args, timeout=30, allowed=(0,)):
    log('COMMAND=' + shlex.join(args))
    result = subprocess.run(args, text=True, capture_output=True, timeout=timeout, cwd=ROOT, check=False)
    log('COMMAND_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
    require(result.returncode in allowed, 'Command failed: ' + shlex.join(args))
    return result


def reference():
    best = read(BEST)
    require(best['role'] == 'user_designated_current_v2_best' and best['selected_seed'] == 44,
            'Expected user-designated best V2 seed44')
    require(best['config_sha256'] == CONFIG_SHA and best['checkpoint_sha256'] == CHECKPOINT_SHA,
            'Current best identity differs; no automatic reference replacement')
    require(best['validation_macro_f1'] == 0.4954673944381526 and best['best_epoch'] == 11 and best['stop_epoch'] == 23,
            'Unexpected best training record')
    checked = {**best['source_artifacts_sha256'], **best['training_sources_sha256'],
               best['config_path']: CONFIG_SHA, best['checkpoint_path']: CHECKPOINT_SHA,
               relative(BEST): sha(BEST)}
    for name, expected in checked.items():
        require(sha(local(name)) == expected, 'Reference artifact/source changed: ' + name)
    config = read(local(best['config_path']))
    require(config['seed'] == config['training']['seed'] == 44 and config['seeds'] == [44], 'Expected exactly seed44')
    require(config['training']['early_stopping'] == config['training']['checkpoint_monitor'] ==
            {'mode': 'max', 'monitor': 'validation_macro_f1'}, 'Expected strict validation-F1 stopping/selection')
    require(not any(key in config['training'] for key in ('min_delta', 'delta_loss')), 'Unexpected delta threshold')
    evaluation = local(best['source_run_dir']) / 'evaluations/frozen_test'
    manifest, metrics = read(evaluation / 'manifest.json'), read(evaluation / 'metrics.json')
    require(manifest['status'] == 'completed' and metrics['complete'] is True and
            manifest['checkpoint_sha256'] == CHECKPOINT_SHA, 'Reference test evaluation is incomplete or mismatched')
    expected_counts = {'test': 1798, 'chapman_shaoxing': 8795, 'georgia': 8486}
    for cohort, count in expected_counts.items():
        item = metrics['cohorts'][cohort]
        path = evaluation / 'predictions' / (cohort + '_predictions.npz')
        require(item['n_records'] == count and sha(path) == item['prediction_sha256'], 'Reference cohort/cache differs: ' + cohort)
    checked.update({relative(path): sha(path) for path in evaluation.rglob('*') if path.is_file()})
    return best, config, checked


def audit_configs(config):
    protocol = read(Path(str(PREFIX) + '.yaml'))
    runs = read(Path(str(PREFIX) + '_runs.json'))['runs']
    require(protocol['models'] == list(MODELS) and protocol['expected_seeds'] == protocol['seeds'] == [44], 'Wrong report roster/order')
    require([entry['model'] for entry in runs] == list(MODELS), 'Wrong run roster/order')
    for field in COMMON[:4]:
        require(protocol[field] == config[field], 'Protocol common settings differ: ' + field)
    launches = {}
    for ablation, entry in zip(VARIANTS, runs[1:]):
        model = 'main_v2_' + ablation
        path = ROOT / 'model/configs/ablations' / (model + '.yaml')
        candidate = read(path)
        require(all(candidate[key] == config[key] for key in COMMON), 'Ablation common settings differ: ' + model)
        expected = copy.deepcopy(config['architecture'])
        expected['module'] = 'model.architectures.main_model_v2_ablation'
        expected['kwargs']['ablation'] = ablation
        require(candidate['model_id'] == model and candidate['architecture'] == expected, 'Wrong single-module ablation: ' + model)
        run = 'model/runs/' + model + '/' + PROTOCOL + '_seed44'
        require(entry == {'model': model, 'seed': 44, 'evaluation_dir': run + '/evaluations/frozen_test',
                'training_config': run + '/config.resolved.yaml', 'selection': run + '/selection.json',
                'checkpoint': run + '/checkpoints/best.pt'}, 'Unexpected run paths: ' + model)
        launches[ablation] = {'model': model, 'config': relative(path), 'run_dir': run,
                              'module_boundary': protocol['ablation_boundaries'][ablation]}
    best_run = 'model/runs/main_v2/main_v2_valf1_earlystop_seed44'
    require(runs[0] == {'model': 'main_v2', 'seed': 44, 'evaluation_dir': best_run + '/evaluations/frozen_test',
            'training_config': best_run + '/config.resolved.yaml', 'selection': best_run + '/selection.json',
            'checkpoint': best_run + '/checkpoints/best.pt'}, 'Unexpected full-model reference')
    return launches


def prepare():
    if REQUEST.exists():
        verify()
        log('PREPARE_REUSED verified complete frozen request')
        return
    best, config, references = reference()
    launches = audit_configs(config)
    validation = read(VALIDATION)
    require(validation['status'] == 'passed' and validation['tests_run'] > 0 and validation['skipped'] == 0,
            'Actual completed synthetic tests with zero skips are required before prepare')
    tested = validation['source_sha256']
    require('model/architectures/main_model_v2_ablation.py' in tested and
            any(name.startswith('tests/') for name in tested), 'Validation must bind the ablation module and test source')
    for name, expected in tested.items():
        require(sha(local(name)) == expected, 'Validated source changed: ' + name)
    source_names = set(best['training_sources_sha256']) | set(tested) | {
        relative(SCRIPT), 'model/architectures/main_model_v2_ablation.py',
        'baseline_bench/benchmark.py', 'baseline_bench/benchmark.slurm', 'requirements.lock'}
    sources = {name: sha(local(name)) for name in sorted(source_names)}
    artifacts = {relative(VALIDATION): sha(VALIDATION), relative(Path(str(PREFIX) + '.yaml')): sha(Path(str(PREFIX) + '.yaml')),
                 relative(Path(str(PREFIX) + '_runs.json')): sha(Path(str(PREFIX) + '_runs.json'))}
    artifacts.update({item['config']: sha(local(item['config'])) for item in launches.values()})
    snapshot = Path(str(PREFIX) + '.sources')
    require(not snapshot.exists(), 'Partial preparation snapshot exists; inspect it rather than overwrite')
    for name, expected in sources.items():
        content = local(name).read_bytes()
        require(hashlib.sha256(content).hexdigest() == expected, 'Source changed during prepare: ' + name)
        target = snapshot / name
        immutable(target, content)
        artifacts[relative(target)] = expected
    registration = {'schema_version': 1, 'protocol_id': PROTOCOL, 'prepared_at_chicago': now(),
        'authorization': 'Three fresh single-module V2 ablations and selected-checkpoint tests on all three existing cohorts. Reuse full best V2 reference; no HPO or full-model retraining.',
        'selected_seed': 44, 'selected_v2': best, 'launch': launches,
        'common_settings_audit': {key: config[key] for key in COMMON},
        'source_sha256': sources, 'artifacts_sha256': artifacts, 'reference_sha256': references,
        'validation': validation, 'reference_reused': True,
        'statistics': {'bootstrap_repetitions': 1000, 'bootstrap_seed': 42, 'primary_differences': 'full V2 minus each ablation',
                       'primary_metrics': ['macro_f1', 'CD_recall', 'STTC_recall', 'HYP_recall'],
                       'test_used_for_checkpoint_selection': False, 'test_used_for_stopping': False,
                       'test_loss_observed_each_epoch': True, 'training_seed_variability_measured': False}}
    immutable(REQUEST, encode(registration))  # Commit marker after every frozen source exists.
    log('PREPARED request_sha256=' + sha(REQUEST))


def verify():
    registration = read(REQUEST)
    require(registration['protocol_id'] == PROTOCOL, 'Wrong request identity')
    for group in ('source_sha256', 'artifacts_sha256', 'reference_sha256'):
        for name, expected in registration[group].items():
            require(sha(local(name)) == expected, 'Frozen input changed: ' + name)
    best, config, references = reference()
    require(best == registration['selected_v2'] and references == registration['reference_sha256'], 'Reference changed')
    require(audit_configs(config) == registration['launch'], 'Prepared ablation configurations changed')
    return registration


def train(name, allocation):
    aliases = dict(zip(('1', '2', '3'), VARIANTS))
    name = aliases.get(name, name)
    require(name in VARIANTS and allocation.isdigit(), 'Use train EXP ALLOCATION with EXP 1/2/3 or its ablation name')
    registration = verify()
    task = registration['launch'][name]
    receipt = Path(str(PREFIX) + '.' + name + '.submission.json')
    outcome_path = Path(str(PREFIX) + '.' + name + '.submission.outcome.json')
    require(not receipt.exists() and not outcome_path.exists() and not local(task['run_dir']).exists(),
            'Existing submission/outcome/run: inspect actual job and attempts; no automatic retry')
    rows = command(['squeue', '-h', '-j', allocation, '-o', '%T|%N']).stdout.strip().splitlines()
    require(len(rows) == 1 and rows[0].split('|')[0] == 'RUNNING', 'Existing allocation must be RUNNING')
    nodes = command(['scontrol', 'show', 'hostnames', rows[0].split('|')[1]]).stdout.strip().splitlines()
    require(len(nodes) == 1, 'Expected one allocated node')
    steps = command(['squeue', '--steps', '-h', '-j', allocation, '-o', '%i|%j|%N']).stdout
    require(not any(re.fullmatch(re.escape(allocation) + r'\.\d+', row.split('|')[0].strip()) for row in steps.splitlines()),
            'Allocation has active compute steps; do not overlap training')
    session = 'ecg_matched_' + allocation
    require(command(['tmux', 'has-session', '-t', session], allowed=(0, 1)).returncode == 1, 'Existing allocation launcher')
    args = ['bash', 'model/train.slurm', '--on-allocation', allocation, 'train', '--config', task['config'],
            '--seed', '44', '--device', 'cuda', '--run-dir', task['run_dir'], '--evaluate-after',
            '--data-dir', str(ROOT / 'data_normalized_500hz'),
            '--label-dir', str(ROOT / '1_data_check/normalization_input_audit/benchmd_labels'), '--evaluation-id', 'frozen_test']
    pending = {'status': 'submission_pending', 'experiment': name, 'model': task['model'], 'allocation': allocation,
               'node': nodes[0], 'tmux_session': session, 'request_sha256': sha(REQUEST),
               'config_sha256': sha(local(task['config'])), 'source_sha256': registration['source_sha256'],
               'command': args, 'started_at_chicago': now(), 'actual_step': None,
               'note': 'Launcher exit0 is not compute completion; inspect actual Slurm step and run/evaluation manifests.'}
    immutable(receipt, encode(pending))
    log('LAUNCH_COMMAND=' + shlex.join(args))
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=90, cwd=ROOT, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        text = lambda value: value.decode('utf-8', 'replace') if isinstance(value, bytes) else value
        immutable(outcome_path, encode(dict(pending, status='submission_unknown', error=repr(error), ended_at_chicago=now(),
                  stdout=text(getattr(error, 'stdout', None)), stderr=text(getattr(error, 'stderr', None)))))
        raise RuntimeError('Submission may have started: preserve evidence and inspect before any retry') from error
    immutable(outcome_path, encode(dict(pending, status='launcher_succeeded' if result.returncode == 0 else 'launcher_failed',
              launcher_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr, ended_at_chicago=now())))
    log('LAUNCH_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
    require(result.returncode == 0, 'Launcher failed; inspect before retry, retain all evidence')
    log('SUBMITTED experiment=%s allocation=%s node=%s; actual completion pending' % (name, allocation, nodes[0]))


def report():
    verify()
    output = ROOT / 'baseline_bench/comparisons' / PROTOCOL
    statistics_python = os.environ.get('PYTHON_BIN', os.environ['ECG_PYTHON'])
    command(['env', 'PYTHON_BIN=' + statistics_python, 'bash', 'baseline_bench/benchmark.slurm', '--protocol', str(PREFIX) + '.yaml',
             '--runs', str(PREFIX) + '_runs.json', '--output', str(output),
             '--bootstrap-repetitions', '1000', '--bootstrap-seed', '42', '--skip-secondary-georgia'], timeout=1800)
    manifest = read(output / 'manifest.json')
    require(manifest['execution_status'] == 'completed' and manifest['comparison_status'] == 'complete'
            and manifest['missing_runs'] == [], 'Four-model benchmark is incomplete')
    metrics = list(csv.DictReader((output / 'reports/metrics.csv').open()))
    differences = list(csv.DictReader((output / 'reports/paired_differences.csv').open()))
    wanted = lambda row: (row['metric'] == 'macro_f1' and row['class'] == 'all') or (row['metric'] == 'recall' and row['class'] in ('CD', 'STTC', 'HYP'))
    primary = [row for row in metrics if row['analysis'] == 'primary' and wanted(row)]
    paired = [row for row in differences if row['analysis'] == 'primary' and wanted(row)
              and row['model'] in ['main_v2_minus_' + model for model in MODELS[1:]]]
    require(len(primary) == 48 and len(paired) == 36, 'Expected 4models x3cohorts x4metrics and 3paired contrasts')
    summary = ['# Current-best V2 module ablation', '', 'Fixed seed44; all shared training conditions match best_hyperpara. Best checkpoint and early stopping use strict fold9 macro-F1, patience12, max100. Full V2 reuses its verified completed run.', '',
               'Values are estimate [95% CI], from 1000 paired cluster-bootstrap draws. PTB/Chapman resample patients; Georgia resamples records. Intervals describe test sampling conditional on these fitted checkpoints, not training-seed variability.', '',
               '| Dataset | Model | Macro-F1 | CD Recall | STTC Recall | HYP Recall |', '|---|---|---:|---:|---:|---:|']
    def cell(rows, dataset, model, metric, label):
        values = [row for row in rows if row['dataset'] == dataset and row['model'] == model and row['metric'] == metric and row['class'] == label]
        require(len(values) == 1, 'Missing or duplicate summary metric')
        row = values[0]
        return '%.6f [%.6f, %.6f]' % tuple(float(row[key]) for key in ('estimate', 'ci_low', 'ci_high'))
    for dataset in ('test', 'chapman_shaoxing', 'georgia'):
        for model in MODELS:
            values = [cell(primary, dataset, model, 'macro_f1', 'all')] + [cell(primary, dataset, model, 'recall', label) for label in ('CD', 'STTC', 'HYP')]
            summary.append('| ' + ' | '.join([dataset, model, *values]) + ' |')
    summary += ['', '## Paired differences: full V2 minus ablation', '', 'Positive differences favor the full model. Intervals are exploratory and unadjusted for multiple comparisons.', '',
                '| Dataset | Removed module | Macro-F1 difference | CD Recall difference | STTC Recall difference | HYP Recall difference |', '|---|---|---:|---:|---:|---:|']
    for dataset in ('test', 'chapman_shaoxing', 'georgia'):
        for variant, model in zip(VARIANTS, MODELS[1:]):
            contrast = 'main_v2_minus_' + model
            values = [cell(paired, dataset, contrast, 'macro_f1', 'all')] + [cell(paired, dataset, contrast, 'recall', label) for label in ('CD', 'STTC', 'HYP')]
            summary.append('| ' + ' | '.join([dataset, variant, *values]) + ' |')
    summary += ['', 'Complete original 29 metrics and descriptive support/confusion counts: reports/metrics.csv and reports/confusion_matrices.json. The unchanged statistics engine retains every model-pair contrast in reports/paired_differences.csv; the ablation interpretation above uses only full-minus-ablation contrasts.', '',
                'Module boundaries and limitations: baseline_bench/protocols/main_v2_ablation_v1.yaml. Removing CNN fusion removes its Conv/BN/GELU/SE block but preserves independent patch encoding. Removing Transformer fusion retains CLS+Max and the same classifier; CLS then has no sample-dependent context. Previously inspected tests are not new blind holdouts.', '']
    content = '\n'.join(summary).encode()
    path = output / 'ABLATION_SUMMARY.md'
    if path.exists():
        require(path.read_bytes() == content, 'Existing summary differs; preserve old report')
    else:
        immutable(path, content)
    log('REPORT_COMPLETED manifest_sha256=%s summary_sha256=%s' % (sha(output / 'manifest.json'), sha(path)))


try:
    log('START command=%s python=%s platform=%s script_sha256=%s' %
        (shlex.join(['bash', relative(SCRIPT), *sys.argv[1:]]), sys.version.replace('\n', ' '), platform.platform(), sha(SCRIPT)))
    args = sys.argv[1:]
    if args == ['prepare']:
        prepare()
    elif args == ['verify']:
        verify()
        log('VERIFIED request_sha256=' + sha(REQUEST))
    elif args == ['report']:
        report()
    elif len(args) == 3 and args[0] == 'train':
        train(args[1], args[2])
    elif args in ([], ['help'], ['--help']):
        print('Usage: prepare | verify | train {1|2|3|no_positional|no_cnn_fusion|no_transformer_fusion} ALLOCATION | report')
    else:
        raise RuntimeError('Unknown command; use --help')
except BaseException as error:
    log('END exit_status=1 error=' + repr(error))
    raise
else:
    log('END exit_status=0')
PY
