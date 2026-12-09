#!/usr/bin/env bash
# Prepare only after corrected HPO and all six steps finish successfully.
# Usage: bash baseline_bench/run_main_v2_trainloss_best.sh prepare
#        bash baseline_bench/run_main_v2_trainloss_best.sh {main_v2|bilstm|resnet} ALLOCATION
# Three idle existing allocations: one GPU / 8 CPUs / 12h per task. Reuses
# model/train.slurm; main_v2 evaluates its selected fit, baselines train + evaluate.
# prepare uses Python's standard library, no model/data imports or test reads.
set -Eeuo pipefail
export ECG_PROJECT_ROOT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ECG_PYTHON="${ECG_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
export ECG_ACCOUNT="${ECG_ACCOUNT:-MCB25081}"
export ECG_PARTITION="${ECG_PARTITION:-gpu-a100-small}"
cd "$ECG_PROJECT_ROOT"
exec "${ECG_METADATA_PYTHON:-python3}" - "$@" <<'PY'
import collections
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(os.environ['ECG_PROJECT_ROOT']).resolve()
CAMPAIGN = ROOT / 'hypersearch_bench/campaigns/main_v2_loss_earlystop_search'
PROTOCOL = 'matched_main_v2_trainloss_best'
PREFIX = ROOT / 'baseline_bench/protocols' / PROTOCOL
REGISTRY = Path(str(PREFIX) + '.selection.json')
SCRIPT = ROOT / 'baseline_bench/run_main_v2_trainloss_best.sh'
LOG = ROOT / 'baseline_bench/logs/main_v2_trainloss_best_followup_2026-12-07.log'
MODELS = ('main_v2', 'bilstm', 'resnet')
ARTIFACTS = ('selection.json', 'leaderboard.csv', 'finalist_seed_summary.csv', 'run_index.json', 'RESULTS.md')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def log(message):
    line = dt.datetime.now(ZoneInfo('America/Chicago')).isoformat() + ' ' + message
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def read(path):
    return json.loads(Path(path).read_text())


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def local(path):
    target = (ROOT / path).resolve()
    require(target.is_relative_to(ROOT), 'Path escapes project: ' + str(path))
    return target


def rel(path):
    return str(Path(path).relative_to(ROOT))


def immutable(path, content):
    """Exclusive creation; an existing artifact must be byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        require(path.read_bytes() == content, 'Immutable artifact differs: ' + rel(path))


def completed_campaign():
    state = read(CAMPAIGN / 'state.json')
    require(state.get('stage') == 'complete' and state.get('failure') is None,
            'HPO is not successfully complete; nothing has been registered')
    require(not state.get('claims'), 'HPO still has active task claims')
    require(sha(CAMPAIGN / 'plan.json') == state['plan_sha256'], 'HPO plan hash differs')
    plan = read(CAMPAIGN / 'plan.json')
    require(plan.get('fresh_r1') is True, 'Only the corrected all-fresh campaign is eligible')
    for name in ARTIFACTS:
        require(sha(CAMPAIGN / name) == state['artifacts_sha256'].get(name), 'HPO artifact hash differs: ' + name)
    require(sha(CAMPAIGN / 'selection.json') == state['selection_sha256'], 'HPO selection hash differs')
    selected = read(CAMPAIGN / 'selection.json')
    expected = 42 if state['ratio_in_top_two'] else 44
    require(selected.get('complete') is True and selected.get('selected_seed_set') == [42, 43, 44]
            and selected.get('selected_seed') is None, 'Frozen three-seed HPO selection is incomplete')
    require(selected['plan_sha256'] == state['plan_sha256'] and selected['unique_configurations'] == 36
            and selected['distinct_configuration_seed_results'] == expected
            and selected.get('new_training_fits') == expected and selected.get('imported_R1_results') == 0,
            'HPO count/provenance mismatch')
    require(selected.get('test_access_for_selection') is False, 'HPO selection accessed tests')
    workers = state['workers']
    require(set(workers) == set(map(str, range(6))), 'Expected six latest worker records')
    steps = {}
    for key, worker in workers.items():
        require(worker.get('status') == 'completed' and worker.get('exit_code') == 0,
                'Latest worker is not successfully finished: ' + key)
        attempt_id = worker['attempt_id']
        require(Path(attempt_id).name == attempt_id, 'Invalid attempt ID')
        attempt = read(CAMPAIGN / 'worker_attempts' / attempt_id / 'attempt.json')
        require(attempt.get('status') == 'completed' and attempt.get('exit_code') == 0,
                'Latest attempt is not successfully finished: ' + key)
        for field in ('attempt_id', 'worker_index', 'job_id', 'step_id'):
            require(attempt[field] == worker[field], 'Worker/attempt identity differs: ' + field)
        job, step = str(worker['job_id']), str(worker['step_id'])
        require(job.isdigit() and step.isdigit(), 'Invalid Slurm step identity')
        steps[job + '.' + step] = key
    require(len(steps) == 6 and sorted(collections.Counter(s.split('.')[0] for s in steps).values()) == [2, 2, 2],
            'Expected six unique steps on three allocations')
    command = ['sacct', '-n', '-P', '-j', ','.join(sorted({s.split('.')[0] for s in steps})),
               '--format=JobIDRaw,State,ExitCode']
    log('READ_ONLY_COMMAND=' + shlex.join(command))
    result = subprocess.run(command, text=True, capture_output=True, timeout=30, check=False)
    log('SACCT_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
    require(result.returncode == 0, 'sacct failed; retry only the read-only completion check')
    accounting = {}
    for line in result.stdout.splitlines():
        cells = line.strip().split('|')
        if len(cells) >= 3 and cells[0] in steps:
            require(cells[0] not in accounting, 'Duplicate sacct step record')
            accounting[cells[0]] = {'state': cells[1], 'exit_code': cells[2]}
    require(set(accounting) == set(steps) and all(row == {'state': 'COMPLETED', 'exit_code': '0:0'}
            for row in accounting.values()), 'Six HPO Slurm steps have not all completed with exit 0:0')
    indexed = read(CAMPAIGN / 'run_index.json')
    require(indexed['plan_sha256'] == state['plan_sha256'], 'Run index belongs to another plan')
    rows = indexed['results']
    keys = [row['task_key'] for row in rows]
    require(len(rows) == len(set(keys)) == expected and set(keys) == set(state['tasks'])
            and set(keys) == {p.stem for p in (CAMPAIGN / 'trial_results').glob('*.json')},
            'Task/result count or identity mismatch')
    require(sum(row['origin'] == 'fresh_R1_fit' for row in rows) == 9
            and all(row['origin'] in ('fresh_R1_fit', 'new_sequential_fit') for row in rows),
            'Old/imported results are forbidden')
    unique = {json.dumps([row['hyperparameters'], row['loss_weights']], sort_keys=True) for row in rows}
    require(len(unique) == 36, 'Expected 36 distinct HP/weight configurations')
    with (CAMPAIGN / 'leaderboard.csv').open() as stream:
        board = list(csv.DictReader(stream))
    require(len(board) == expected and {r['task_key'] for r in board} == set(keys), 'Leaderboard count differs')
    scores = {r['task_key']: float(r['validation_macro_f1']) for r in board}
    for row in rows:
        require(read(CAMPAIGN / 'trial_results' / (row['task_key'] + '.json')) == row,
                'Trial result differs from frozen run index')
        require(all(row.get(k) == v for k, v in state['tasks'][row['task_key']].items()), 'Frozen task differs')
        require(row['seed'] in (42, 43, 44) and row.get('test_access_for_selection') is False
                and row.get('early_stopping_monitor') == 'train_loss', 'Invalid trial provenance')
        require(math.isfinite(row['validation_macro_f1']) and 0 <= row['validation_macro_f1'] <= 1
                and row['validation_macro_f1'] == scores[row['task_key']], 'Invalid or inconsistent validation score')
        require(sha(local(row['config_path'])) == row['config_sha256'], 'Candidate config hash differs')
    return state, rows, accounting


def selected_run(row):
    run = local(row['run_dir'])
    require(run.is_relative_to(ROOT / 'model/runs/main_v2'), 'Selected run is not a canonical V2 run')
    config = read(local(row['config_path']))
    resolved = copy.deepcopy(config)
    resolved['training']['seed'] = resolved['seed'] = row['seed']
    require(read(run / 'config.resolved.yaml') == resolved, 'Selected resolved config differs')
    require(sha(run / 'selection.json') == row['selection_sha256'], 'Selected run selection hash differs')
    require(local(row['checkpoint_path']) == run / 'checkpoints/best.pt'
            and sha(local(row['checkpoint_path'])) == row['checkpoint_sha256'], 'Selected checkpoint hash/path differs')
    selection, manifest = read(run / 'selection.json'), read(run / 'manifest.json')
    require(selection['seed'] == row['seed'] and selection['best_epoch'] == row['best_epoch']
            and selection['best_validation_macro_f1'] == row['validation_macro_f1']
            and selection.get('test_access') is False and selection['selection_data'] == 'PTB-XL fold 9 only',
            'Selected checkpoint/score/seed provenance differs')
    require(selection['run_fingerprint'] == manifest['run_fingerprint'] == row['run_fingerprint']
            and selection['best_checkpoint_sha256'] == manifest['checkpoint_sha256'] == row['checkpoint_sha256']
            and manifest['status'] in ('training_completed', 'completed') and manifest['exit_code'] == 0
            and manifest['config_sha256'] == sha(run / 'config.resolved.yaml'), 'Selected training manifest differs')
    require(sha(run / 'history.csv') == row['history_sha256'], 'Audited selected training history changed')
    require(manifest['source_sha256'] == row['training_sources'], 'Selected training source identity differs')
    for source, expected in row['training_sources'].items():
        require(sha(local(source)) == expected and sha(run / 'source_snapshot' / source) == expected,
                'Training source changed: ' + source)
    training = resolved['training']
    require(training['early_stopping'] == {'monitor': 'train_loss', 'mode': 'min'}
            and training['checkpoint_monitor'] == {'monitor': 'validation_macro_f1', 'mode': 'max'}
            and training['patience'] == 12 and training['epochs'] == 100
            and 'min_delta' not in training and 'delta_loss' not in training, 'Training policy differs')
    require(training['loss_weights'] == row['loss_weights'] and training['lr'] == row['hyperparameters']['lr']
            and training['weight_decay'] == row['hyperparameters']['weight_decay'], 'Selected training HP differ')
    return resolved


def prepare():
    state, rows, accounting = completed_campaign()
    # The frozen mean-ranked HPO artifacts remain untouched. This is the user's
    # separate deployment decision: seed is part of the candidate configuration.
    winner = min(rows, key=lambda row: (-row['validation_macro_f1'], row['task_key']))
    config = selected_run(winner)
    seed = winner['seed']
    main_config = ROOT / 'model/configs/main_v2_trainloss_best.yaml'
    outputs = {main_config: encode(config)}
    runs, launch = [], {}
    baseline_sources = {}
    for model in MODELS:
        if model == 'main_v2':
            run, path = local(winner['run_dir']), main_config
        else:
            template = ROOT / ('model/configs/baselines/' + model + '_main_v2_best_seed44.yaml')
            original = read(template)
            baseline_sources[rel(template)] = sha(template)
            body = {'schema_version': 1, 'model_id': model, 'architecture': copy.deepcopy(original['architecture']),
                    'protocol_id': PROTOCOL, 'training': copy.deepcopy(config['training']), 'data': copy.deepcopy(config['data']),
                    'seed': seed, 'seeds': [seed], 'source_selected_config': winner['config_path'],
                    'source_note': 'Single validation-selected HP/weight/seed; common training and data copied exactly. Native baseline architecture/dropout retained; Transformer FFN/dropout do not apply.'}
            path = ROOT / ('model/configs/baselines/' + model + '_main_v2_trainloss_best.yaml')
            outputs[path] = encode(body)
            run = ROOT / ('model/runs/' + model + '/' + PROTOCOL + '_seed' + str(seed))
        runs.append({'model': model, 'seed': seed, 'evaluation_dir': rel(run / 'evaluations/frozen_test'),
                     'training_config': rel(run / 'config.resolved.yaml'), 'selection': rel(run / 'selection.json'),
                     'checkpoint': rel(run / 'checkpoints/best.pt')})
        launch[model] = {'seed': seed, 'config': rel(path), 'run_dir': rel(run),
                         'mode': 'evaluate' if model == 'main_v2' else 'train'}
    protocol = {'schema_version': 1, 'protocol_id': PROTOCOL, 'comparison_type': 'matched_training_conditions',
                'models': list(MODELS), 'seeds': [seed], 'expected_seeds': [seed],
                'training': copy.deepcopy(config['training']), 'data': copy.deepcopy(config['data']),
                'source_selected_config': winner['config_path'],
                'optimizer_eps': {'value': config['training']['eps'], 'evidence': 'Explicit selected V2 training.eps, copied identically to baselines.'},
                'primary_metrics': ['macro_f1', 'macro_auroc', 'CD_recall', 'STTC_recall', 'HYP_recall'],
                'bootstrap': {'repetitions': 1000, 'seed': 42, 'ci_level': 0.95, 'method': 'paired cluster percentile',
                              'unit': {'test': 'patient', 'chapman_shaoxing': 'patient', 'georgia': 'record'},
                              'shared_draws_across_models_and_seeds': True,
                              'aggregation': 'One selected-seed fitted checkpoint per model; paired sample/cluster bootstrap CI; no training-seed SD or ensemble.'},
                'architecture_policy': 'Preserve baseline architecture, width, layers, and architecture-specific dropout. Copy all common training/data fields from selected V2.',
                'limits': ['HP, class weights and seed selected by single-run validation Macro-F1, not three-seed mean.',
                           'Shared HP were tuned on V2, not independently optimized for baselines.',
                           'CI conditions on fitted checkpoints; it does not measure training-seed uncertainty.',
                           'Georgia CI uses records because patient identities are unavailable.',
                           'Previously examined test sets are not fresh blind holdouts.']}
    outputs[Path(str(PREFIX) + '.yaml')] = encode(protocol)
    outputs[Path(str(PREFIX) + '_runs.json')] = encode({'runs': runs})
    provenance = {'schema_version': 1, 'protocol_id': PROTOCOL, 'campaign': rel(CAMPAIGN),
                  'selection_rule': 'highest single-run fold9 validation_macro_f1 across all fresh trial_results; ties by ascending task_key; seed participates in selection',
                  'hpo_mean_selection_preserved': True, 'hpo_plan_sha256': state['plan_sha256'],
                  'hpo_selection_sha256': state['selection_sha256'], 'hpo_artifacts_sha256': state['artifacts_sha256'],
                  'hpo_completed_at_utc': state['completed_at_utc'], 'hpo_result_count': len(rows),
                  'hpo_unique_configurations': 36, 'hpo_worker_attempts': {k: w['attempt_id'] for k, w in state['workers'].items()},
                  'hpo_slurm_steps': accounting, 'selected_seed': seed, 'selected_trial': winner,
                  'test_access_for_selection': False, 'launch': launch,
                  'baseline_architecture_templates_sha256': baseline_sources,
                  'source_sha256': {rel(SCRIPT): sha(SCRIPT), 'model/architectures/baselines.py': sha(ROOT / 'model/architectures/baselines.py')},
                  'artifacts_sha256': {rel(p): hashlib.sha256(data).hexdigest() for p, data in outputs.items()}}
    outputs[main_config.with_suffix('.selection.json')] = encode(provenance)
    # Preflight every existing destination before creating anything. Registry is
    # written last and acts as the immutable commit marker for launch commands.
    outputs[REGISTRY] = encode(provenance)
    for path, content in outputs.items():
        require(not path.exists() or path.read_bytes() == content, 'Existing follow-up artifact differs: ' + rel(path))
    for path, content in outputs.items():
        immutable(path, content)
    log('PREPARED selected_task=%s seed=%d validation_macro_f1=%.17g registry=%s sha256=%s' %
        (winner['task_key'], seed, winner['validation_macro_f1'], rel(REGISTRY), sha(REGISTRY)))


def launch_model(model, allocation):
    require(allocation.isdigit(), 'Allocation must be a numeric existing idle job ID')
    registration = read(REGISTRY)
    state, _, accounting = completed_campaign()
    require(registration['hpo_selection_sha256'] == state['selection_sha256']
            and registration['hpo_slurm_steps'] == accounting, 'Registered HPO completion evidence changed')
    for path, expected in {**registration['artifacts_sha256'], **registration['source_sha256'],
                           **registration['baseline_architecture_templates_sha256']}.items():
        require(sha(local(path)) == expected, 'Registered follow-up input changed: ' + path)
    require(read(ROOT / 'model/configs/main_v2_trainloss_best.selection.json') == registration,
            'Main selected pointer differs from follow-up registration')
    selected_run(registration['selected_trial'])
    task = registration['launch'][model]
    run = local(task['run_dir'])
    require(model == 'main_v2' or not run.exists(), 'Baseline run already exists; inspect instead of repeating training')
    require(model != 'main_v2' or not (run / 'evaluations/frozen_test').exists(),
            'Selected V2 evaluation already exists; inspect instead of repeating submission')
    command = ['bash', 'model/train.slurm', '--on-allocation', allocation, task['mode'], '--config', task['config'],
               '--seed', str(task['seed']), '--device', 'cuda', '--run-dir', task['run_dir'],
               '--data-dir', str(ROOT / 'data_normalized_500hz'),
               '--label-dir', str(ROOT / '1_data_check/normalization_input_audit/benchmd_labels'), '--evaluation-id', 'frozen_test']
    if model != 'main_v2':
        command.append('--evaluate-after')
    receipt = Path(str(PREFIX) + '.' + model + '.submission.json')
    pending = {'status': 'submission_pending', 'model': model, 'allocation': allocation,
               'registered_selection_sha256': sha(REGISTRY), 'command': command,
               'started_at_chicago': dt.datetime.now(ZoneInfo('America/Chicago')).isoformat(),
               'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    # This cross-node exclusive claim remains after every outcome. A launcher
    # timeout/connection failure may already have submitted work: never retry it blindly.
    with receipt.open('x') as stream:
        json.dump(pending, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    log('LAUNCH_COMMAND=' + shlex.join(command))
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=60, check=False)
        outcome = dict(pending, status='launcher_succeeded' if result.returncode == 0 else 'launcher_failed',
                       launcher_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                       ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        log('LAUNCH_EXIT=%d STDOUT=%r STDERR=%r' % (result.returncode, result.stdout, result.stderr))
        immutable(receipt.with_suffix('.outcome.json'), encode(outcome))
        require(result.returncode == 0, 'Launcher failed; preserve receipt and reconcile before any retry')
    except subprocess.TimeoutExpired as error:
        immutable(receipt.with_suffix('.outcome.json'), encode(dict(pending, status='submission_uncertain', error=str(error))))
        raise RuntimeError('Submission outcome is uncertain; inspect allocation/tmux/logs, do not resubmit') from error
    log('SUBMITTED model=%s allocation=%s; launcher success is not training completion' % (model, allocation))


try:
    log('START command=%s python=%s script_sha256=%s' % (shlex.join(['bash', rel(SCRIPT), *sys.argv[1:]]), sys.version.split()[0], sha(SCRIPT)))
    args = sys.argv[1:]
    if args == ['prepare']:
        prepare()
    elif len(args) == 2 and args[0] in MODELS:
        launch_model(*args)
    else:
        raise RuntimeError('Usage: prepare | {main_v2|bilstm|resnet} ALLOCATION')
except Exception as error:
    log('END exit_code=1 error=%r' % error)
    sys.exit(1)
log('END exit_code=0')
PY
