#!/usr/bin/env python3
"""Validation-only adaptive V2 HPO; metadata preparation uses the standard library.

R1 optimizer-grid runs may be imported or fitted afresh within this campaign. Two workers
train disjoint deterministic tasks, with barriers between adaptive stages. The
campaign lock covers metadata transitions/claims only, never model training.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import csv
import datetime as dt
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path(os.environ.get('ECG_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
CLASSES = ('Normal', 'CD', 'STTC', 'HYP')
SEEDS = (42, 43, 44)
LRS = (0.0001, 0.0003, 0.001)
DECAYS = (0.001, 0.01, 0.05)
DROPOUTS = (0.1, 0.2, 0.3, 0.4)
FFNS = (512, 1024, 2048)
RATIO = [1.0, 9249 / 1383, 9249 / 1630, 9249 / 1942]
STAGES = ('r1_import', 'r1_fresh', 'r2_dropout', 'r3_feedforward', 'hp_confirmation', 'weight_grid', 'weight_confirmation')
LOG = logging.getLogger('main_v2_sequential_search')
RUNTIME_FILES = ('hypersearch_bench/sequential_search.py', 'hypersearch_bench/sequential_search.slurm')
EXTENSION_POLICY = 'claim_pending_unclaimed_preserve_frozen_task_identity'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def write(path, value, frozen=False):
    path = Path(path)
    if frozen and path.exists():
        require(canonical(read(path)) == canonical(value), 'Frozen metadata changed: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.partial')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextlib.contextmanager
def locked(campaign, timeout_seconds=60.0):
    """Atomic directory creation also excludes peers on Lustre localflock mounts.

    Never steal a timed-out lock: an interrupted holder must be inspected before
    explicit recovery. The lock covers only short metadata transactions.
    """
    directory = Path(campaign) / 'campaign.metadata.lock'
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            directory.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError('Campaign metadata lock busy; inspect owner.json and stopped processes before recovery: ' + str(directory))
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    owner = directory / 'owner.json'
    try:
        write(owner, {'hostname': socket.gethostname(), 'pid': os.getpid(),
                      'job_id': os.environ.get('SLURM_JOB_ID'), 'step_id': os.environ.get('SLURM_STEP_ID'),
                      'acquired_at_utc': now(), 'token': uuid.uuid4().hex})
        yield
    finally:
        # Only this holder removes its directory; waiters never remove it.
        owner.unlink(missing_ok=True)
        directory.rmdir()


def execution_identity(index=None):
    raw = 'node_%s_worker_%s_job_%s_step_%s' % (
        socket.gethostname().split('.')[0], index if index is not None else 'na',
        os.environ.get('SLURM_JOB_ID', 'local'), os.environ.get('SLURM_STEP_ID', 'none'))
    return re.sub(r'[^A-Za-z0-9_.-]', '_', raw)


def log_formatter(index=None):
    return logging.Formatter('%(asctime)sZ %(levelname)s [' + execution_identity(index) + '] %(message)s')


def check_sources(sources):
    for path, expected in sources.items():
        require(sha(ROOT / path) == expected, 'Frozen source changed: ' + path)


def check_runtime_sources(campaign, plan):
    """An explicit scheduler-only revision never changes the frozen experiment."""
    revision_path = campaign / 'runtime_revision.json'
    if not revision_path.exists():
        check_sources(plan['frozen_sources'])
        return
    revision = read(revision_path)
    require(revision['plan_sha256'] == sha(campaign / 'plan.json'), 'Runtime revision belongs to another plan')
    require(set(revision['replacement_sources']) == set(RUNTIME_FILES), 'Runtime revision may change only scheduler files')
    require(revision['original_sources'] == {path: plan['frozen_sources'][path] for path in RUNTIME_FILES},
            'Runtime revision does not preserve original source identities')
    check_sources({path: value for path, value in plan['frozen_sources'].items() if path not in RUNTIME_FILES})
    for path in RUNTIME_FILES:
        require(sha(campaign / 'source_snapshot' / path) == plan['frozen_sources'][path], 'Original scheduler snapshot changed')
        expected = revision['replacement_sources'][path]
        require(sha(campaign / 'runtime_source_snapshot' / path) == expected, 'Runtime source snapshot changed')
        require(sha(ROOT / path) == expected, 'Runtime scheduler source changed: ' + path)


def check_runtime_extension(campaign, plan, state):
    """Authorize a separately launched helper snapshot; canonical sources stay frozen.

    Existing workers never read this manifest. The extension must not replace
    canonical scheduler files or change trial/configuration/result identities.
    """
    reference = os.environ.get('ECG_RUNTIME_EXTENSION')
    if not reference:
        return None
    path = Path(reference)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    extension_root = (campaign / 'runtime_extensions').resolve()
    require(path.is_relative_to(extension_root), 'Runtime extension must stay under this campaign/runtime_extensions')
    require(sha(path) == os.environ.get('ECG_RUNTIME_EXTENSION_SHA256'), 'Runtime extension manifest changed or was not pinned')
    value = read(path)
    version = value.get('schema_version')
    require(version in (1,2) and value.get('plan_sha256') == sha(campaign / 'plan.json'), 'Runtime extension plan/schema differs')
    allowed = [2] if version == 1 else [3,4,5]
    require(value.get('allowed_worker_indices') == allowed and value.get('execution_policy') == EXTENSION_POLICY,
            'Runtime extension helper roster or claim policy differs')
    require(value.get('canonical_sources') == {key:plan['frozen_sources'][key] for key in RUNTIME_FILES},
            'Runtime extension changes frozen canonical scheduler identities')
    check_sources(value['canonical_sources'])
    sources = value.get('extension_sources', {})
    program, wrapper = value.get('scheduler_source'), value.get('scheduler_wrapper')
    require(isinstance(program, str) and isinstance(wrapper, str) and program.endswith('.py') and wrapper.endswith('.slurm')
            and set(sources) == {program, wrapper}, 'Runtime extension requires exactly its scheduler and wrapper snapshots')
    for relative, expected in sources.items():
        source = (ROOT / relative).resolve()
        require(source.is_relative_to(extension_root) and sha(source) == expected, 'Runtime extension source changed: ' + relative)
    require((ROOT / program).resolve() == Path(__file__).resolve(), 'Runtime extension must execute its pinned scheduler snapshot')
    owners = value.get('original_worker_attempt_ids', {})
    expected_owners = {'0','1'} if version == 1 else {'0','1','2'}
    require(set(owners) == expected_owners and all(state['workers'].get(key, {}).get('attempt_id') == attempt
            for key, attempt in owners.items()), 'Original worker ownership changed after helper authorization')
    if version == 2:
        require(value.get('max_workers_per_allocation') == 2, 'Shared allocations permit exactly two worker slots')
        placements = value.get('placements', {})
        require(set(placements) == {'3','4','5'}, 'Placements must cover helpers3/4/5')
        require(len({row['job_id'] for row in placements.values()}) == 3 and
                len({row['hostname'] for row in placements.values()}) == 3,
                'Only one new helper is authorized per allocation/node')
        for key, row in placements.items():
            require(row.get('co_worker_index') == int(key)-3, 'Each helper must share its designated existing worker allocation')
            owner = state['workers'][str(row['co_worker_index'])]
            require(str(row.get('job_id')) == str(owner.get('job_id')) and
                    row.get('hostname') == owner.get('hostname','').split('.')[0] and
                    str(row.get('co_worker_step_id')) == str(owner.get('step_id')), 'Shared placement differs from existing worker')
            require(row.get('cpu_threads_per_worker') == 8 and row.get('cpu_policy') == 'shared_os_scheduling_8_threads_each',
                    'Keep eight CPU threads per worker with the existing OS scheduling policy')
        dependencies = value.get('prior_runtime_extensions', {})
        require(len(dependencies) == 1, 'Pin the existing worker2 runtime extension')
        for reference, expected in dependencies.items():
            prior_path = (ROOT / reference).resolve()
            require(prior_path.is_relative_to(extension_root) and sha(prior_path) == expected and
                    state['workers']['2'].get('runtime_extension_sha256') == expected, 'Existing worker2 runtime extension changed')
            prior = read(prior_path)
            check_sources(prior['extension_sources'])
    return value


def check_shared_placement(extension, state, index, allocation, node, active_steps=None, current_step=None, check_affinity=False):
    """Validate a second worker slot before launch and again before registration."""
    require(extension and extension.get('schema_version') == 2 and index in extension['allowed_worker_indices'],
            'Shared allocation requires the pinned helpers3/4/5 extension')
    row = extension['placements'][str(index)]
    require(str(allocation) == str(row['job_id']) and node.split('.')[0] == row['hostname'], 'Worker launched on the wrong allocation/node')
    owner_index = row['co_worker_index']
    existing = state['workers'].get(str(index))
    require(not existing or existing.get('status') != 'running', 'Shared helper already has a running attempt')
    for key, owner in state['workers'].items():
        if owner.get('status') != 'running' or int(key) == index:
            continue
        same_job = str(owner.get('job_id')) == str(allocation)
        same_node = owner.get('hostname','').split('.')[0] == row['hostname']
        require(not (same_job or same_node) or int(key) == owner_index, 'Allocation/node already has a second or unrelated worker')
    if active_steps is not None:
        expected = {str(allocation)+'.'+str(row['co_worker_step_id'])}
        if current_step is not None:
            expected.add(str(allocation)+'.'+str(current_step))
        found = set()
        for line in active_steps.splitlines():
            if not line.strip():
                continue
            fields = line.strip().split('|')
            require(len(fields) == 3, 'Invalid active-step inventory')
            step, name, host = fields
            require(step in expected and name == 'ecg_v2_full_search' and host.split('.')[0] == row['hostname'],
                    'Unrelated or duplicate step occupies the shared allocation: '+line)
            found.add(step)
        require(found == expected, 'Designated existing/shared worker step is missing')
    if check_affinity:
        owner = state['workers'][str(owner_index)]
        affinities = {}
        for label, pid in (('helper',0),('existing_worker',owner.get('pid')),('existing_trainer',owner.get('child_pid'))):
            if pid is None or not hasattr(os,'sched_getaffinity'):
                continue
            try:
                affinities[label] = sorted(os.sched_getaffinity(int(pid)))
            except ProcessLookupError:
                affinities[label] = 'exited before affinity observation'
        LOG.info('SHARED_CPU_POLICY threads_per_worker=8 max_workers=2 policy=OS_scheduling affinity=%s',canonical(affinities))
    return row


def normalize_placements(value):
    require(isinstance(value, dict) and set(value) == set(map(str, range(6))), 'Exactly six worker placements 0..5 are required')
    normalized = {}
    for key, row in value.items():
        job, host = str(row['job_id']), row['hostname'].split('.')[0]
        require(job.isdigit() and re.fullmatch(r'[A-Za-z0-9_-]+', host), 'Invalid worker job/node')
        require(row.get('cpu_threads_per_worker', 8) == 8 and
                row.get('cpu_policy', 'shared_os_scheduling_8_threads_each') == 'shared_os_scheduling_8_threads_each',
                'Native workers require eight CPU threads with shared OS scheduling')
        normalized[key] = {'job_id':job, 'hostname':host, 'cpu_threads_per_worker':8,
                           'cpu_policy':'shared_os_scheduling_8_threads_each'}
    for index in range(3):
        require(normalized[str(index)] == normalized[str(index + 3)], 'Worker pairs must be 0/3, 1/4 and 2/5')
    require(len({row['job_id'] for row in normalized.values()}) == 3 and
            len({row['hostname'] for row in normalized.values()}) == 3, 'Require three distinct allocations/nodes, two workers each')
    return normalized


def native_placement(plan, index, allocation, node):
    require(plan.get('native_six_workers') and index in range(6), 'Native six-worker roster required')
    row = plan['worker_placements'][str(index)]
    require(str(allocation) == row['job_id'] and node.split('.')[0] == row['hostname'], 'Worker allocation/node differs from frozen placement')
    return row


def native_receipt(campaign, plan, index, token):
    path = campaign / 'launches' / ('worker_' + str(index) + '.json')
    require(path.is_file(), 'Worker has no exclusive launch reservation')
    receipt = read(path)
    require(receipt.get('plan_sha256') == sha(campaign / 'plan.json') and receipt.get('worker_index') == index and
            receipt.get('launch_token') == token, 'Launch reservation plan/worker/token differs')
    native_placement(plan, index, receipt['job_id'], receipt['hostname'])
    expected_name = 'ecg_v2_' + receipt['plan_sha256'][:10] + '_w' + str(index) + '_' + token[:8]
    require(receipt.get('step_name') == expected_name, 'Reserved step name changed')
    return path, receipt


def native_launch_check(campaign, plan, index, allocation, node, active_steps, current_step=None,
                        token=None, reserve=False, dispatch=False):
    """Coordinate cross-host launches using the campaign metadata lock, not flock."""
    placement = native_placement(plan, index, allocation, node)
    require(isinstance(token, str) and re.fullmatch(r'[A-Za-z0-9_-]{16,80}', token), 'Native launch token required')
    require(not (reserve and dispatch), 'Reserve and dispatch are separate transitions')
    with locked(campaign):
        state = read(campaign / 'state.json')
        require(state['failure'] is None and state['stage'] != 'complete', 'Campaign failed or already complete')
        path = campaign / 'launches' / ('worker_' + str(index) + '.json')
        if reserve:
            require(not path.exists() and str(index) not in state['workers'], 'Worker launch already reserved/registered; inspect retained evidence')
            receipt = {'schema_version':1, 'status':'reserved', 'plan_sha256':sha(campaign / 'plan.json'),
                       'worker_index':index, **placement, 'launch_token':token, 'created_at_utc':now()}
            receipt['step_name'] = 'ecg_v2_' + receipt['plan_sha256'][:10] + '_w' + str(index) + '_' + token[:8]
        else:
            path, receipt = native_receipt(campaign, plan, index, token)
            require(receipt['status'] in ('reserved','dispatching','registered'), 'Invalid native launch status')
        allowed = {}
        for other in range(6):
            other_path = campaign / 'launches' / ('worker_' + str(other) + '.json')
            if not other_path.exists():
                continue
            other_value = read(other_path)
            _, peer = native_receipt(campaign, plan, other, other_value.get('launch_token'))
            if peer['job_id'] == str(allocation):
                require(peer['hostname'] == placement['hostname'], 'Peer launch node differs')
                allowed[peer['step_name']] = peer
        if reserve:
            allowed[receipt['step_name']] = receipt
        found = {}
        for line in active_steps.splitlines():
            if not line.strip():
                continue
            fields = line.strip().split('|')
            require(len(fields) == 3, 'Invalid native active-step inventory')
            step, name, host = fields
            require(re.fullmatch(re.escape(str(allocation)) + r'\.[0-9]+', step) and
                    name in allowed and host.split('.')[0] == placement['hostname'], 'Unrelated active step occupies native allocation: ' + line)
            peer = allowed[name]
            require(peer['status'] in ('dispatching','registered'), 'Step started without exclusive dispatch')
            slot = peer['worker_index']
            require(slot not in found, 'More than one actual step occupies a worker slot')
            if peer.get('step_id') is not None:
                require(step == str(allocation) + '.' + str(peer['step_id']), 'Registered worker step changed')
            found[slot] = step
        require(len(found) <= 2, 'More than two workers occupy this node')
        if current_step is not None:
            require(not reserve and not dispatch and receipt['status'] in ('dispatching','registered') and
                    found.get(index) == str(allocation) + '.' + str(current_step), 'Current compute step lacks its exact launch reservation')
        elif reserve or dispatch:
            require(index not in found, 'Worker already has a running compute step')
        if reserve:
            write(path, receipt, frozen=True)
        elif dispatch:
            require(receipt['status'] == 'reserved', 'Launch was already dispatched; inspect retained evidence')
            receipt.update(status='dispatching', dispatched_at_utc=now())
            write(path, receipt)
        return receipt


def check_native_registration(campaign, plan, state, index, attempt):
    native_placement(plan, index, attempt['job_id'], attempt['hostname'])
    path, receipt = native_receipt(campaign, plan, index, attempt.get('launch_token'))
    require(receipt['status'] == 'dispatching', 'Native launch is not awaiting its first registration')
    require(str(index) not in state['workers'], 'Native worker already registered; manual recovery must retain prior attempts')
    require(str(attempt['step_id']).isdigit(), 'Native worker requires a numbered compute step')
    for other, owner in state['workers'].items():
        native_placement(plan, int(other), owner['job_id'], owner['hostname'])
        require(not (str(owner['job_id']) == str(attempt['job_id']) and str(owner['step_id']) == str(attempt['step_id'])), 'Another worker already owns this step')
    return path, {**receipt, 'status':'registered', 'step_id':str(attempt['step_id']),
                  'attempt_id':attempt['attempt_id'], 'registered_at_utc':now()}


def completion_gate(campaign, plan, state):
    """Artifact completion precedes worker exit; absent terminal evidence is pending."""
    if not plan.get('native_six_workers'):
        return {'complete':state['stage'] == 'complete', 'pending_workers':[]}
    pending = []
    for index in range(6):
        owner = state['workers'].get(str(index), {})
        attempt_path = campaign / 'worker_attempts' / owner.get('attempt_id','absent') / 'attempt.json'
        attempt = read(attempt_path) if attempt_path.is_file() else {}
        try:
            native_placement(plan, index, owner.get('job_id'), owner.get('hostname',''))
            _, receipt = native_receipt(campaign, plan, index, owner.get('launch_token'))
            same = owner.get('worker_index') == index and all(attempt.get(key) == owner.get(key) for key in
                       ('attempt_id','worker_index','job_id','step_id','hostname','launch_token'))
            terminal = same and receipt['status'] == 'registered' and receipt.get('attempt_id') == owner.get('attempt_id') and str(receipt.get('step_id')) == str(owner.get('step_id')) and owner.get('status') == attempt.get('status') == 'completed' and owner.get('exit_code') == attempt.get('exit_code') == 0
        except (ValueError, KeyError, TypeError, AttributeError):
            terminal = False
        if not terminal:
            pending.append(index)
    artifacts = state['stage'] == 'complete'
    if artifacts:
        require(state.get('selection_sha256') == sha(campaign / 'selection.json'), 'Completed selection changed')
        for name, expected in state.get('artifacts_sha256', {}).items():
            require(sha(campaign / name) == expected, 'Completed artifact changed: ' + name)
    return {'complete':artifacts and state['failure'] is None and not state['claims'] and not pending,
            'pending_workers':pending, 'slurm_exit_verification_required':True}


def static_training_sources(config):
    """Mirror train.py's AST-only dependency traversal without importing Torch."""
    files = [ROOT / 'model/train.py', ROOT / 'model/train.slurm', ROOT / 'model/common/protocol.py']
    directory = ROOT / 'model/architectures'
    pending, seen = [config['architecture']['module'].split('.')[-1]], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = directory / (name + '.py')
        require(path.is_file(), 'Missing architecture dependency: ' + str(path))
        files.append(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [value.name.split('.')[-1] for value in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = ([node.module.split('.')[-1]] if node.module else []) + [value.name for value in node.names]
            pending.extend(name for name in names if (directory / (name + '.py')).is_file())
    return {rel(path): sha(path) for path in files}


def hp_value(lr, weight_decay, dropout=0.3, feedforward=2048):
    return {'lr': float(lr), 'weight_decay': float(weight_decay), 'dropout': float(dropout), 'feedforward': int(feedforward)}


def task_key(hp, weights, seed):
    return 'trial_' + digest({'hyperparameters': hp, 'loss_weights': weights, 'seed': seed})[:20]


def weight_vectors():
    return [[1.0, cd, sttc, hyp] for cd, sttc, hyp in itertools.product((2.0, 5.0, RATIO[1]), (2.0, 5.0, RATIO[2]), (2.0, RATIO[3]))]


def rank_runs(rows):
    """Rank candidate hyperparameters, class weights and seed as one run."""
    return sorted(rows, key=lambda row: (-row['validation_macro_f1'], row['task_key']))


def rank_single(rows, kind='hp'):
    field = 'hyperparameters' if kind == 'hp' else 'loss_weights'
    return sorted(rows, key=lambda row: (-row['validation_macro_f1'], digest(row[field])))


def rank_means(groups, results, kind='hp'):
    """Groups contain all three task keys; tie on full HP SHA or raw-list SHA."""
    rows = []
    field = 'hyperparameters' if kind == 'hp' else 'loss_weights'
    for keys in groups:
        runs = sorted((results[key] for key in keys), key=lambda row: row['seed'])
        require([row['seed'] for row in runs] == list(SEEDS), 'Finalist must have all three fixed seeds')
        require(len({canonical(row[field]) for row in runs}) == 1, 'Finalist configuration differs across seeds')
        scores = [row['validation_macro_f1'] for row in runs]
        rows.append({'hyperparameters': runs[0]['hyperparameters'], 'loss_weights': runs[0]['loss_weights'],
                     'seed_scores': dict(zip(map(str, SEEDS), scores)), 'mean_validation_macro_f1': sum(scores) / 3,
                     'std_validation_macro_f1': statistics.stdev(scores), 'task_keys': [row['task_key'] for row in runs]})
    return sorted(rows, key=lambda row: (-row['mean_validation_macro_f1'], digest(row[field])))


def resolved_config(config, seed):
    value = copy.deepcopy(config)
    value['training']['seed'] = seed
    value['seed'] = seed
    return value


def strict_f1_stopping(config):
    t = config['training']
    policy = {'monitor': 'validation_macro_f1', 'mode': 'max'}
    return t.get('early_stopping') == policy and t.get('checkpoint_monitor') == policy


def train_loss_stopping(config):
    """Match the trainer's explicit policy without importing training libraries."""
    training = config['training']
    early, checkpoint = training.get('early_stopping'), training.get('checkpoint_monitor')
    if strict_f1_stopping(config):
        require('min_delta' not in training and 'delta_loss' not in training, 'Strict F1 stopping forbids delta thresholds')
        return False
    if 'early_stopping' not in training and 'checkpoint_monitor' not in training:
        return False
    require(early == {'monitor': 'train_loss', 'mode': 'min'} and
            checkpoint == {'monitor': 'validation_macro_f1', 'mode': 'max'},
            'Use train_loss/min stopping and validation_macro_f1/max checkpoint selection')
    require('min_delta' not in training and 'delta_loss' not in training,
            'Training-loss stopping uses strict decreases without min_delta or delta_loss')
    return True


def audit_trial(task, plan):
    """Read training provenance/history/checkpoints; never read evaluation outputs."""
    run, config_path = ROOT / task['run_dir'], ROOT / task['config_path']
    require(sha(config_path) == task['config_sha256'], 'Frozen candidate config changed')
    config = read(config_path)
    resolved = read(run / 'config.resolved.yaml')
    require(resolved == resolved_config(config, task['seed']), 'Resolved configuration differs')
    require(config['data'] == plan['base_config']['data'], 'Training data configuration differs')
    train_loss_stop = train_loss_stopping(config)
    strict_f1 = strict_f1_stopping(config)
    require(strict_f1 == strict_f1_stopping(plan['base_config']), 'Candidate strict-F1 policy differs')
    require(train_loss_stop == train_loss_stopping(plan['base_config']), 'Candidate stopping/checkpoint policy differs from campaign')
    require(config['training']['loss_weights'] == task['loss_weights'], 'Candidate class weights differ')
    for field in ('lr', 'weight_decay'):
        require(config['training'][field] == task['hyperparameters'][field], 'Candidate optimizer differs')
    manifest, selected = read(run / 'manifest.json'), read(run / 'selection.json')
    sources = task['training_sources']
    require(manifest['status'] in ('training_completed', 'completed') and manifest.get('exit_code') == 0, 'Training not completed')
    require(manifest['source_sha256'] == sources, 'Training source identity differs')
    require(manifest['config_sha256'] == sha(run / 'config.resolved.yaml'), 'Resolved configuration hash differs')
    identity = {'config': resolved, 'sources': sources, 'data': {key: value for key, value in manifest['data'].items() if key != 'directory'}}
    require(digest(identity) == manifest['run_fingerprint'] == selected['run_fingerprint'], 'Training fingerprint differs')
    data, expected = manifest['data'], config['data']
    require(data['manifest_sha256'] == expected['manifest_sha256'] and data['stats_id'] == expected['stats_id'], 'Normalization/data manifest differs')
    for split in ('train', 'validation'):
        require(data['split_hashes'][split] == expected['recorded_split_sha256'][split], 'Recorded split differs: ' + split)
        require(data['patient_counts'][split] == expected['patient_counts'][split], 'Patient count differs: ' + split)
    require(selected['seed'] == task['seed'] and selected['selection_data'] == 'PTB-XL fold 9 only', 'Selection must use only fold9 for the designated seed')
    if strict_f1:
        diagnostics = {'enabled': True, 'train_eval': True, 'test_split': 'test', 'purpose': 'observation_only'}
        require(config.get('epoch_loss_diagnostics') == diagnostics, 'Strict-F1 campaign requires observational per-epoch losses')
        disclosed = manifest.get('epoch_loss_diagnostics', {})
        require(all(disclosed.get(key) == value for key, value in diagnostics.items()) and
                disclosed.get('test_used_for_selection') is False and disclosed.get('test_used_for_early_stopping') is False and
                selected.get('epoch_loss_diagnostics') == disclosed and 'each epoch' in data.get('test_access_before_selection', ''),
                'Manifest/selection must disclose the same observational loss diagnostics')
        require(selected['test_access'] is True and selected.get('test_used_for_selection') is False and
                selected.get('test_used_for_early_stopping') is False, 'Test diagnostics must never select or stop training')
        require(config['architecture']['kwargs'] == {'window_patches': 2, 'dropout': task['hyperparameters']['dropout'],
                'feedforward': task['hyperparameters']['feedforward']}, 'Architecture hyperparameters differ')
        require(selected.get('final_model_restored_from_best') is True and selected.get('restore_final_best_epoch') == selected['best_epoch'] and
                selected.get('restore_final_best_checkpoint_sha256') == selected['best_checkpoint_sha256'], 'Selected full best model was not restored')
    else:
        require(selected['test_access'] is False, 'Historical search cannot access test observations')
    require(sha(run / 'checkpoints/best.pt') == selected['best_checkpoint_sha256'] == manifest['checkpoint_sha256'], 'Checkpoint identity changed')
    for path, expected_hash in sources.items():
        require(sha(run / 'source_snapshot' / path) == expected_hash, 'Training source snapshot changed: ' + path)
    with (run / 'history.csv').open() as stream:
        history = list(csv.DictReader(stream))
    require(history and len(history) == selected['epochs_completed'], 'History incomplete')
    require([int(row['epoch']) for row in history] == list(range(1, len(history) + 1)), 'History epochs not contiguous')
    scores = [float(row['validation_macro_f1']) for row in history]
    require(all(math.isfinite(score) and 0 <= score <= 1 for score in scores), 'Invalid validation Macro-F1')
    for row in history:
        for key, value in row.items():
            if key.endswith('_loss'):
                require(math.isfinite(float(value)), 'Nonfinite training/validation loss')
    train_losses = [float(row['train_loss']) for row in history] if train_loss_stop else None
    monitored = train_losses if train_loss_stop else scores
    best = max(range(len(scores)), key=scores.__getitem__)
    require(best + 1 == selected['best_epoch'] and scores[best] == selected['best_validation_macro_f1'], 'True earliest best history epoch differs from selection')
    if train_loss_stop or strict_f1:
        require(selected.get('selection_metric') == 'validation_macro_f1' and selected.get('selection_mode') == 'max',
                'Validation-F1 checkpoint policy missing from selection')
        require(selected.get('selected_validation_loss') == float(history[best]['validation_loss']) and
                selected.get('selected_validation_macro_f1') == scores[best], 'Selected validation loss/F1 does not match maximum-F1 epoch')
        require(selected.get('best_train_loss') == min(float(row['train_loss']) for row in history), 'Best training loss differs from history')
        require(selected.get('early_stopping') == config['training']['early_stopping'], 'Selection stopping policy differs')
        require(selected.get('checkpoint_monitor') == config['training']['checkpoint_monitor'], 'Selection checkpoint policy differs')
    patience_reference, bad = (math.inf if train_loss_stop else -1.0), 0
    for index, score in enumerate(monitored):
        improved = (score < patience_reference if train_loss_stop else
                    score > patience_reference + (0.0 if strict_f1 else config['training']['min_delta']))
        if improved:
            patience_reference, bad = score, 0
        else:
            bad += 1
        if strict_f1:
            row = history[index]
            for name in ('train_loss', 'train_eval_loss', 'validation_loss', 'test_loss'):
                require(name in row and math.isfinite(float(row[name])) and float(row[name]) >= 0, 'Missing/invalid per-epoch loss: ' + name)
            best_so_far = max(range(index + 1), key=scores.__getitem__)
            require(int(row['bad_epochs']) == bad and int(row['best_epoch']) == best_so_far + 1 and
                    float(row['best_f1']) == float(row['best_validation_macro_f1']) == scores[best_so_far], 'Recorded strict F1 state differs from history')
        if index < len(scores) - 1:
            require(bad < config['training']['patience'], 'Training continued beyond early-stop threshold')
    require(len(history) <= config['training']['epochs'] and
            (bad >= config['training']['patience'] or len(history) == config['training']['epochs']), 'Training stopped before its fixed stopping rule')
    if strict_f1:
        reason = 'patience' if bad == config['training']['patience'] else 'epoch_limit'
        require(selected.get('stopping_reason') == reason, 'Stopping reason differs')
        require(bad == len(history) - selected['best_epoch'], 'F1 patience differs from selected epoch distance')
    result = {**task, 'validation_macro_f1': scores[best], 'best_epoch': best + 1, 'epochs_completed': len(history),
            'selection_sha256': sha(run / 'selection.json'), 'history_sha256': sha(run / 'history.csv'),
            'checkpoint_path': rel(run / 'checkpoints/best.pt'), 'checkpoint_sha256': selected['best_checkpoint_sha256'],
            'run_fingerprint': selected['run_fingerprint'], 'test_access_for_selection': False}
    if train_loss_stop:
        result.update(selected_validation_loss=float(history[best]['validation_loss']),
                      best_train_loss=min(train_losses), early_stopping_monitor='train_loss',
                      selection_metric='validation_macro_f1', selection_mode='max')
    if strict_f1:
        result.update(selected_validation_loss=float(history[best]['validation_loss']),
                      best_train_loss=min(float(row['train_loss']) for row in history), early_stopping_monitor='validation_macro_f1',
                      selection_metric='validation_macro_f1', selection_mode='max', stopping_reason=selected['stopping_reason'],
                      final_bad_epochs=bad, final_model_restored_from_best=True, test_loss_observed_each_epoch=True)
    if task.get('reference_evidence'):
        for field in ('selection_sha256', 'checkpoint_sha256', 'run_fingerprint', 'best_epoch', 'epochs_completed', 'validation_macro_f1'):
            require(result[field] == task['reference_evidence'][field], 'Original R1 reference differs from its frozen evidence: ' + field)
    return result


def protocol(fresh_r1=False, train_loss_stop=False, valf1_stop=False):
    value = {'schema_version': 1, 'seeds': list(SEEDS), 'workers': 2,
            'hp_grid': {'learning_rates': list(LRS), 'weight_decays': list(DECAYS), 'dropouts': list(DROPOUTS), 'feedforwards': list(FFNS)},
            'ratio_weights': RATIO, 'weight_vectors': weight_vectors(),
            'stages': ['R1: import nine optimizer-grid seed42 runs, including one original reference',
                       'R2: R1 top two x four dropouts; eight references, six new configurations',
                       'R3: R2 top two x three FFN widths; six references, four new configurations',
                       'HP confirmation: top two across all 19 seed42 configurations x seeds43/44; select three-seed mean',
                       'Weights: fix selected HP; 18 vectors at seed42, reuse selected ratio baseline',
                       'Weight confirmation: seed42 top two union ratio baseline; reuse ratio seeds42/43/44; select three-seed mean'],
            'hp_tie_rule': 'ascending full SHA256 of canonical four-key HP dictionary',
            'weight_tie_rule': 'ascending full SHA256 of canonical raw weight LIST, not named weight-ID object',
            'ranking': 'descending full-precision best fold9 Macro-F1; final descending arithmetic mean across42/43/44',
            'epoch_selection': 'earliest strict maximum, independent of patience min_delta',
            'validation_only': True, 'test_evaluation_performed': False,
            'heldout_metadata_policy': 'No test waveforms, labels, predictions, or metrics are read for training/selection. Unchanged common trainer inspects heldout identifiers/provenance for split-leakage checks.',
            'historical_deviation': 'Completed external V2 R1 runs are reused rather than re-fitting them; their original source/config identities remain separate from the equivalent configurable adapter.',
            'expected_totals': {'unique_configurations': 36, 'distinct_config_seed_runs': [42, 44],
                                'additional_fits_beyond_external_R1': [33, 35], 'new_search_fits_excluding_original_V2_reference': [41, 43]}}
    if fresh_r1:
        value['stages'][0] = 'R1: train all nine optimizer-grid seed42 configurations afresh within this campaign'
        value['historical_deviation'] = 'None: every configuration/seed result is newly fitted in this campaign; no earlier R1 results or checkpoints are imported.'
        value['expected_totals'] = {'unique_configurations': 36, 'distinct_config_seed_runs': [42, 44],
                                    'fresh_R1_fits': 9, 'imported_R1_results': 0,
                                    'additional_fits_after_R1': [33, 35], 'new_training_fits': [42, 44]}
    if train_loss_stop:
        value['epoch_selection'] = 'earliest strict maximum validation Macro-F1, independent of training-loss stopping'
        value['early_stopping'] = {'monitor': 'train_loss', 'mode': 'min', 'patience': 12, 'epochs': 100,
                                   'patience_reset': 'train_loss < best_train_loss; no delta threshold'}
        value['checkpoint_monitor'] = {'monitor': 'validation_macro_f1', 'mode': 'max'}
    if valf1_stop:
        require(fresh_r1 and not train_loss_stop, 'Strict F1 search requires all-fresh runs')
        value.update(workers=6, native_six_workers=True,
            hp_tie_rule='ascending task_key', weight_tie_rule='ascending task_key',
            ranking='descending full-precision single-run best fold9 Macro-F1, then ascending task_key; seed is a candidate parameter',
            epoch_selection='earliest strict global maximum validation Macro-F1; same decision resets patience; no delta',
            early_stopping={'monitor':'validation_macro_f1','mode':'max','patience':12,'epochs':100,'initial_best':-1.0,
                            'patience_reset':'validation_macro_f1 > global best; ties are non-improvements; restore best'},
            checkpoint_monitor={'monitor':'validation_macro_f1','mode':'max'},
            test_evaluation_performed=True, test_access_for_selection=False,
            heldout_metadata_policy='PTB-XL train/fold9/fold10 loss is observed each epoch; test loss never participates in ranking, stopping or checkpoint selection. No external cohort inference during HPO.',
            selection_scope='all fresh audited configuration/weight/seed runs in this campaign')
        value['stages'][3]='HP seed expansion: top two across all19 seed42 configurations x seeds43/44; best single run across all23 selects HP'
        value['stages'][5]='Weight seed expansion: seed42 top two union ratio baseline x seeds43/44; best single run across all42/44 selects full parameters plus seed'
    return value


def add_task(campaign, plan, state, hp, weights, seed, external=None, origin='new_sequential_fit'):
    key = task_key(hp, weights, seed)
    if key in state['tasks']:
        old = state['tasks'][key]
        require(old['hyperparameters'] == hp and old['loss_weights'] == weights and old['seed'] == seed, 'Truncated task-key collision')
        return key, False
    task = {'task_key': key, 'hyperparameters': hp, 'loss_weights': list(weights), 'seed': seed,
            'hp_sha256': digest(hp), 'weight_list_sha256': digest(weights)}
    if external is not None:
        task.update(config_path=external['config_path'], config_sha256=external['config_sha256'],
                    run_dir=external['run_dir'], training_sources=plan['r1_training_sources'],
                    origin='imported_R1_' + external['origin'], worker_index=None,
                    external_candidate_id=external['candidate_id'])
        if 'reference_evidence' in external:
            task['reference_evidence'] = external['reference_evidence']
    else:
        config = copy.deepcopy(plan['base_config'])
        config['protocol_id'] = plan.get('training_protocol_id', 'main_v2_sequential_search_v1')
        config['architecture'] = {'module': 'model.architectures.main_model_v2_search', 'factory': 'build_model',
                                  'kwargs': {'window_patches': 2, 'dropout': hp['dropout'], 'feedforward': hp['feedforward']}}
        config['training'].update(seed=seed, lr=hp['lr'], weight_decay=hp['weight_decay'], loss_weights=list(weights),
                                  training_loss='weighted CE mean: sum(w[y]*NLL)/sum(w[y]); explicit frozen candidate class weights')
        config['seeds'] = [seed]
        config['seed'] = seed
        config['loss_weighting'] = {'class_order': list(CLASSES), 'weights': list(weights),
                                    'scope': 'explicit campaign vector; training-fold counts only define ratio candidates',
                                    'ratio_baseline': RATIO, 'training_counts': {'Normal': 9249, 'CD': 1383, 'STTC': 1630, 'HYP': 1942}}
        config['source_note'] = ('Fresh adaptive V2 HPO; strict validation-F1 stopping and checkpoint selection. Per-epoch PTB test loss is observation only; never used for ranking, stopping or selection.' if strict_f1_stopping(config) else
                                 'Adaptive V2 validation-only HPO; fixed candidate semantics; initialize from scratch. No test labels/waveforms/metrics or evaluation.')
        config['search'] = {'campaign': rel(campaign), 'task_key': key, 'hyperparameters': hp,
                            'class_weight_list_sha256': digest(weights), 'validation_only': True}
        config_path = campaign / 'configs' / (key + '.yaml')
        write(config_path, config, frozen=True)
        run_prefix = ('main_v2_valf1_v1_' if strict_f1_stopping(config) else
                      'main_v2_trainloss_v1_' if train_loss_stopping(config) else 'main_v2_seq_v1_')
        run = ROOT / 'model/runs/main_v2' / (run_prefix + digest(rel(campaign))[:8] + '_' + key + '_seed' + str(seed))
        index = state['next_training_index']
        state['next_training_index'] += 1
        task.update(config_path=rel(config_path), config_sha256=sha(config_path), run_dir=rel(run),
                    training_sources=plan['adapter_training_sources'],
                    origin=origin,
                    training_index=index, worker_index=index % (6 if plan.get('native_six_workers') else 2))
    state['tasks'][key] = task
    return key, True


def create_stage(campaign, plan, state, name, specifications, parent=None, expected_new=None):
    keys, new_keys = [], []
    for hp, weights, seed in specifications:
        key, fresh = add_task(campaign, plan, state, hp, weights, seed,
                              origin='fresh_R1_fit' if name == 'r1_fresh' else 'new_sequential_fit')
        keys.append(key)
        if fresh:
            new_keys.append(key)
    require(len(keys) == len(set(keys)), 'Duplicate reference within a stage')
    if expected_new is not None:
        require(len(new_keys) == expected_new, 'Unexpected new-run count in ' + name)
    document = {'stage': name, 'plan_sha256': sha(campaign / 'plan.json'), 'task_keys': keys,
                'new_task_keys': new_keys, 'parent_selection': parent,
                'parent_selection_sha256': sha(campaign / parent) if parent else None,
                'tasks': [state['tasks'][key] for key in keys], 'validation_only': True}
    write(campaign / 'stages' / (name + '_plan.json'), document, frozen=True)
    state['stage'] = name
    state['stage_task_keys'] = keys
    state['stage_plan_sha256'] = sha(campaign / 'stages' / (name + '_plan.json'))


def stage_results(campaign, keys):
    paths = [campaign / 'trial_results' / (key + '.json') for key in keys]
    return None if not all(path.is_file() for path in paths) else {key: read(path) for key, path in zip(keys, paths)}


def advance(campaign, plan, state):
    """Short locked metadata transition; inputs have already passed artifact audits."""
    if state['stage'] in ('complete', 'final_audit'):
        return
    results = stage_results(campaign, state['stage_task_keys'])
    if results is None:
        return
    stage = state['stage']
    single_run = strict_f1_stopping(plan['base_config'])
    selection_path = 'stages/' + stage + '_selection.json'
    if stage in ('r1_import', 'r1_fresh', 'r2_dropout', 'r3_feedforward'):
        ranking = rank_runs(results.values()) if single_run else rank_single(list(results.values()))
        write(campaign / selection_path, {'stage': stage, 'stage_plan_sha256': state['stage_plan_sha256'],
              'ranking': ranking, 'top_two_task_keys': [row['task_key'] for row in ranking[:2]],
              'tie_rule': plan['protocol']['hp_tie_rule'], 'validation_only': True}, frozen=True)
        if stage in ('r1_import', 'r1_fresh'):
            specs = [({**row['hyperparameters'], 'dropout': dropout}, RATIO, 42) for row in ranking[:2] for dropout in DROPOUTS]
            create_stage(campaign, plan, state, 'r2_dropout', specs, selection_path, 6)
        elif stage == 'r2_dropout':
            specs = [({**row['hyperparameters'], 'feedforward': width}, RATIO, 42) for row in ranking[:2] for width in FFNS]
            create_stage(campaign, plan, state, 'r3_feedforward', specs, selection_path, 4)
        else:
            all_keys = [key for key, task in state['tasks'].items() if task['seed'] == 42]
            require(len(all_keys) == 19, 'Expected all 19 seed42 HP configurations')
            all_results = stage_results(campaign, all_keys)
            require(all_results is not None, 'Earlier stage results missing')
            global_rank = rank_runs(all_results.values()) if single_run else rank_single(list(all_results.values()))
            state['hp_finalists'] = [row['hyperparameters'] for row in global_rank[:2]]
            write(campaign / 'stages/hp_all19_selection.json', {'ranking': global_rank, 'finalists': state['hp_finalists'],
                  'parent_selection_sha256': sha(campaign / selection_path), 'validation_only': True}, frozen=True)
            specs = [(hp, RATIO, seed) for hp in state['hp_finalists'] for seed in SEEDS]
            create_stage(campaign, plan, state, 'hp_confirmation', specs, 'stages/hp_all19_selection.json', 4)
    elif stage == 'hp_confirmation':
        groups = [[task_key(hp, RATIO, seed) for seed in SEEDS] for hp in state['hp_finalists']]
        ranking = rank_runs(stage_results(campaign, state['tasks']).values()) if single_run else rank_means(groups, results)
        state['selected_hp'] = ranking[0]['hyperparameters']
        write(campaign / selection_path, {'ranking': ranking, 'selected_hyperparameters': state['selected_hp'],
              'selected_seed_set': [ranking[0]['seed']] if single_run else list(SEEDS),
              'selected_seed': ranking[0]['seed'] if single_run else None, 'validation_only': True}, frozen=True)
        require(len(state['tasks']) == 23, 'Expected 23 completed HP configuration-seed results')
        specs = [(state['selected_hp'], weights, 42) for weights in weight_vectors()]
        create_stage(campaign, plan, state, 'weight_grid', specs, selection_path, 17)
    elif stage == 'weight_grid':
        ranking = rank_runs(results.values()) if single_run else rank_single(list(results.values()), 'weights')
        top = [row['loss_weights'] for row in ranking[:2]]
        state['weight_finalists'] = top if RATIO in top else top + [RATIO]
        state['ratio_in_top_two'] = RATIO in top
        write(campaign / selection_path, {'ranking': ranking, 'top_two': top, ('seed_expansion_candidates' if single_run else 'mean_candidates'): state['weight_finalists'],
              'ratio_baseline_always_retained': True, 'tie_rule': plan['protocol']['weight_tie_rule'], 'validation_only': True}, frozen=True)
        specs = [(state['selected_hp'], weights, seed) for weights in state['weight_finalists'] for seed in SEEDS]
        create_stage(campaign, plan, state, 'weight_confirmation', specs, selection_path, 2 if RATIO in top else 4)
    else:
        require(stage == 'weight_confirmation', 'Unknown stage')
        groups = [[task_key(state['selected_hp'], weights, seed) for seed in SEEDS] for weights in state['weight_finalists']]
        ranking = rank_runs(stage_results(campaign, state['tasks']).values()) if single_run else rank_means(groups, results, 'weights')
        state['final_ranking'] = ranking
        state['stage'] = 'final_audit'
        write(campaign / selection_path, {'ranking': ranking, 'selected_seed_set': [ranking[0]['seed']] if single_run else list(SEEDS),
              'selected_seed': ranking[0]['seed'] if single_run else None, 'ratio_baseline_always_retained': True, 'validation_only': True}, frozen=True)
    state['updated_at_utc'] = now()

def prepare(args, campaign):
    require(not (campaign / 'plan.json').exists(), 'Campaign already prepared; use worker/status')
    fresh_r1 = bool(getattr(args, 'fresh_r1', False))
    require(args.data_dir is not None, 'prepare requires --data-dir')
    require(fresh_r1 != (args.r1_campaign is not None), 'prepare requires exactly one of --fresh-r1 or --r1-campaign')
    base_path = (getattr(args, 'base_config', None) or ROOT / 'model/configs/main_v2.yaml').resolve()
    base = read(base_path)
    train_loss_stop = train_loss_stopping(base)
    strict_f1 = strict_f1_stopping(base)
    require(not strict_f1 or fresh_r1, 'Strict F1 search cannot import historical fits')
    require(not fresh_r1 or train_loss_stop or strict_f1, 'Fresh R1 requires the current explicit training-loss stopping protocol')
    require(base['model_id'] == 'main_v2' and base['training']['loss_weights'] == RATIO, 'Expected V2 ratio-weight base')
    require(base['training']['seed'] == 42 and base['training']['batch_size'] == 64 and
            base['training']['epochs'] == 100 and base['training']['patience'] == 12 and
            (train_loss_stop or strict_f1 or base['training']['min_delta'] == 0.0001),
            'Unexpected shared training protocol')
    require(base['data']['folds'] == {'train': list(range(1, 9)), 'validation': [9]}, 'Unexpected training/validation folds')
    r1, r1_path, imported = None, None, []
    if not fresh_r1:
        r1_path = args.r1_campaign.resolve() / 'plan.json'
        r1 = read(r1_path)
        require(base['architecture'] == r1['architecture'] and base['data'] == r1['data'], 'R1 architecture/data differ from base')
        require(r1['fixed_training'] == {key: value for key, value in base['training'].items() if key not in ('lr', 'weight_decay')}, 'R1 common training settings differ')
        require(args.data_dir.resolve() == Path(r1['data_dir']).resolve(), 'R1 and sequential data directories differ')
        imported = r1['candidates']
        require(len(imported) == 9 and {(row['lr'], row['weight_decay']) for row in imported} == set(itertools.product(LRS, DECAYS)), 'R1 must contain each of nine optimizer configurations exactly once')
        require(sum(row['origin'] == 'reused_reference' for row in imported) == 1, 'Expected one original V2 reference in R1')
    adapter = copy.deepcopy(base)
    adapter['architecture'] = {'module': 'model.architectures.main_model_v2_search', 'factory': 'build_model',
                               'kwargs': {'window_patches': 2, 'dropout': 0.3, 'feedforward': 2048}}
    sources = static_training_sources(adapter)
    if not fresh_r1:
        require(all(sources.get(path) == value for path, value in r1['training_sources'].items()), 'Existing trainer/base source differs from imported R1')
    frozen_sources = {**sources, rel(Path(__file__)): sha(__file__),
                      rel(Path(__file__).with_suffix('.slurm')): sha(Path(__file__).with_suffix('.slurm')),
                      rel(base_path): sha(base_path)}
    check_sources(frozen_sources)
    campaign.mkdir(parents=True, exist_ok=True)
    plan = {'schema_version': 1, 'created_at_utc': now(), 'campaign': rel(campaign),
            'adapter_training_sources': sources, 'frozen_sources': frozen_sources, 'base_config': base,
            'base_config_path': rel(base_path), 'base_config_sha256': sha(base_path), 'data_dir': str(args.data_dir.resolve()),
            'protocol': protocol(fresh_r1, train_loss_stop, strict_f1), 'r1_candidates': imported, 'selection_test_access': False,
            'adapter_default_equivalence': 'The configurable adapter preserves original constructor order/RNG and default state tensors; adapter tests are recorded separately.'}
    if strict_f1:
        require(getattr(args, 'worker_placements', None) is not None, 'Strict F1 native six-worker search requires --worker-placements')
        placements = normalize_placements(read(args.worker_placements))
        require(base.get('epoch_loss_diagnostics') == {'enabled':True,'train_eval':True,'test_split':'test','purpose':'observation_only'}, 'Strict F1 search requires observational diagnostics')
        require(base['training']['threads'] == 8, 'Each worker requires eight threads')
        plan.update(native_six_workers=True, worker_placements=placements,
                    worker_placements_sha256=digest(placements))
    if fresh_r1:
        plan.update(fresh_r1=True, training_protocol_id='main_v2_strict_valf1_search_v1' if strict_f1 else 'main_v2_train_loss_earlystop_search_v1')
    else:
        plan.update(r1_plan=rel(r1_path), r1_plan_sha256=sha(r1_path), r1_training_sources=r1['training_sources'])
    initial_stage = 'r1_fresh' if fresh_r1 else 'r1_import'
    state = {'schema_version': 1, 'stage': initial_stage, 'tasks': {}, 'next_training_index': 0, 'failure': None,
             'claims': {}, 'workers': {}, 'updated_at_utc': now()}
    for row in imported:
        config_path = ROOT / row['config_path']
        require(sha(config_path) == row['config_sha256'], 'External R1 config changed')
        cfg = read(config_path)
        expected_training = {**base['training'], 'lr': row['lr'], 'weight_decay': row['weight_decay']}
        require(cfg['training'] == expected_training and cfg['data'] == base['data'] and cfg['architecture'] == base['architecture'], 'External R1 candidate differs beyond optimizer settings')
        add_task(campaign, plan, state, hp_value(row['lr'], row['weight_decay']), RATIO, 42, external=row)
    write(campaign / 'plan.json', plan, frozen=True)
    write(campaign / 'protocol.json', plan['protocol'], frozen=True)
    state['plan_sha256'] = sha(campaign / 'plan.json')
    if fresh_r1:
        specs = [(hp_value(lr, wd), RATIO, 42) for lr, wd in itertools.product(LRS, DECAYS)]
        create_stage(campaign, plan, state, initial_stage, specs, expected_new=9)
    else:
        keys = list(state['tasks'])
        stage_plan = {'stage': initial_stage, 'plan_sha256': state['plan_sha256'], 'task_keys': keys, 'new_task_keys': [],
                      'tasks': [state['tasks'][key] for key in keys], 'external_plan_sha256': plan['r1_plan_sha256'],
                      'rank_imports_again': 'full four-key HP SHA tie rule, not external optimizer-only selection', 'validation_only': True}
        write(campaign / 'stages/r1_import_plan.json', stage_plan, frozen=True)
        state.update(stage_task_keys=keys, stage_plan_sha256=sha(campaign / 'stages/r1_import_plan.json'))
    write(campaign / 'state.json', state)
    for relative, expected in frozen_sources.items():
        target = campaign / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
        require(sha(target) == expected, 'Snapshot copy failed')
    if not fresh_r1:
        write(campaign / 'r1_plan.snapshot.json', r1, frozen=True)
    LOG.info('PREPARED plan_sha256=%s imported_R1=%d dispatched_R1=%d stopping_metric=%s checkpoint_metric=validation_macro_f1 data_dir=%s',
             state['plan_sha256'], 0 if fresh_r1 else 9, 9 if fresh_r1 else 0,
             'train_loss' if train_loss_stop else 'validation_macro_f1', plan['data_dir'])


def load_plan(campaign):
    plan, state = read(campaign / 'plan.json'), read(campaign / 'state.json')
    require(sha(campaign / 'plan.json') == state['plan_sha256'], 'Campaign plan changed')
    if not plan.get('fresh_r1'):
        require(sha(ROOT / plan['r1_plan']) == plan['r1_plan_sha256'], 'External R1 plan changed')
    else:
        require('r1_plan' not in plan and not plan['r1_candidates'], 'Fresh R1 may not reference external results')
    require(plan['protocol'] == protocol(bool(plan.get('fresh_r1')), train_loss_stopping(plan['base_config']), strict_f1_stopping(plan['base_config'])), 'Protocol definitions changed')
    if plan.get('native_six_workers'):
        require(plan['worker_placements'] == normalize_placements(plan['worker_placements']) and
                digest(plan['worker_placements']) == plan['worker_placements_sha256'], 'Frozen worker placement differs')
    check_runtime_sources(campaign, plan)
    check_runtime_extension(campaign, plan, state)
    for task in state['tasks'].values():
        require(sha(ROOT / task['config_path']) == task['config_sha256'], 'Candidate configuration changed: ' + task['task_key'])
    return plan


def completed_candidate(task):
    run = ROOT / task['run_dir']
    if not (run / 'selection.json').is_file() or not (run / 'manifest.json').is_file():
        return False
    manifest = read(run / 'manifest.json')
    return manifest.get('status') in ('training_completed', 'completed') and manifest.get('exit_code') == 0


def commit_result(campaign, task, result):
    with locked(campaign):
        state = read(campaign / 'state.json')
        require(state['tasks'][task['task_key']] == task, 'Task identity changed before commit')
        write(campaign / 'trial_results' / (task['task_key'] + '.json'), result, frozen=True)
        state['claims'].pop(task['task_key'], None)
        state['updated_at_utc'] = now()
        write(campaign / 'state.json', state)


def import_completed(campaign, plan):
    """Audits occur outside the campaign lock; frozen result commits are short."""
    if plan.get('fresh_r1'):
        return
    state = read(campaign / 'state.json')
    for task in state['tasks'].values():
        if task['worker_index'] is not None:
            continue
        path = campaign / 'trial_results' / (task['task_key'] + '.json')
        if path.exists():
            continue
        if completed_candidate(task):
            result = audit_trial(task, plan)
            commit_result(campaign, task, result)
            LOG.info('R1_IMPORTED task=%s score=%.9f run=%s', task['task_key'], result['validation_macro_f1'], task['run_dir'])
    state = read(campaign / 'state.json')
    if all((campaign / 'trial_results' / (task['task_key'] + '.json')).exists()
           for task in state['tasks'].values() if task['worker_index'] is None):
        return
    r1_dir = (ROOT / plan['r1_plan']).parent
    for index in (0, 1):
        status = r1_dir / ('worker_' + str(index) + '.json')
        if status.is_file():
            value = read(status)
            require(value.get('status') != 'failed', 'External R1 worker failed: ' + str(status))


def owner_alive(owner):
    """Conservative stale-lease check, without a lock held across computation."""
    if owner.get('hostname') == socket.gethostname():
        try:
            os.kill(int(owner['pid']), 0)
            return True
        except ProcessLookupError:
            return False
        except (PermissionError, ValueError, KeyError):
            return True
    job, step = owner.get('job_id'), owner.get('step_id')
    if job and step and shutil.which('scontrol'):
        result = subprocess.run(['scontrol', 'show', 'step', str(job) + '.' + str(step)], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return not any(word in result.stdout for word in ('State=COMPLETED', 'State=CANCELLED', 'State=FAILED', 'State=TIMEOUT'))
        # An invalid/no-longer-existing step is positive evidence of inactivity.
        return not any(word in result.stderr.lower() for word in ('invalid job', 'invalid step', 'not found', 'already completed'))
    return True


def begin_worker(campaign, index, resume, attempt):
    snapshot = read(campaign / 'state.json')
    owners = list(snapshot['workers'].values()) + list(snapshot['claims'].values())
    if snapshot.get('finalizer'):
        owners.append(snapshot['finalizer'])
    alive = {owner['attempt_id']: owner_alive(owner) for owner in owners}
    with locked(campaign):
        state = read(campaign / 'state.json')
        plan = read(campaign / 'plan.json')
        native_record = None
        if plan.get('native_six_workers'):
            native_record = check_native_registration(campaign, plan, state, index, attempt)
        elif index >= 3:
            plan = read(campaign / 'plan.json')
            extension = check_runtime_extension(campaign, plan, state)
            check_shared_placement(extension, state, index, attempt['job_id'], attempt['hostname'], check_affinity=True)
        if state['failure']:
            require(resume, 'Campaign failed; inspect retained failure logs, then explicitly use worker --resume')
            require(not any(alive.get(value['attempt_id'], True) for value in state['workers'].values() if value.get('status') == 'running'),
                    'Cannot clear failure while an old worker still runs')
            write(campaign / 'failures' / ('recovered_' + attempt['attempt_id'] + '.json'), state['failure'], frozen=True)
            state['failure'] = None
            for old in state['workers'].values():
                old['status'] = 'awaiting_resume'
        previous = state['workers'].get(str(index))
        if previous and previous.get('status') == 'running':
            require(not alive.get(previous['attempt_id'], True), 'Another live process owns worker index ' + str(index))
        for key, claim in list(state['claims'].items()):
            if claim['worker_index'] == index:
                require(not alive.get(claim['attempt_id'], True), 'A live process still owns trial ' + key)
                state['claims'].pop(key)
        if state.get('finalizer') and state['finalizer'].get('worker_index') == index:
            require(not alive.get(state['finalizer']['attempt_id'], True), 'A live finalizer still owns this worker')
            state.pop('finalizer')
        state['workers'][str(index)] = {**attempt, 'status': 'running', 'heartbeat_at_utc': now()}
        write(campaign / 'state.json', state)
        if native_record:
            write(*native_record)


def heartbeat(campaign, index, attempt_id, **extra):
    with locked(campaign):
        state = read(campaign / 'state.json')
        worker = state['workers'][str(index)]
        require(worker['attempt_id'] == attempt_id, 'Worker lease ownership changed')
        worker.update(heartbeat_at_utc=now(), **extra)
        write(campaign / 'state.json', state)
        return state['failure']


def mark_failure(campaign, index, attempt, error):
    with locked(campaign):
        state = read(campaign / 'state.json')
        failure = {'at_utc': now(), 'worker_index': index, 'attempt_id': attempt['attempt_id'],
                   'stage': state['stage'], 'error': repr(error)}
        write(campaign / 'failures' / (attempt['attempt_id'] + '.json'), failure, frozen=True)
        if state['failure'] is None:
            state['failure'] = failure
        if state['workers'].get(str(index), {}).get('attempt_id') == attempt['attempt_id']:
            state['workers'][str(index)].update(status='failed', ended_at_utc=now(), error=repr(error), exit_code=1)
        write(campaign / 'state.json', state)


def claim_next(campaign, plan, index, attempt):
    require(index in range(6), 'Unsupported worker index')
    if index >= 2 and not plan.get('native_six_workers'):
        require(attempt.get('runtime_extension_sha256'), 'Helper worker requires a pinned runtime extension')
    with locked(campaign):
        state = read(campaign / 'state.json')
        require(state['failure'] is None, 'Peer worker failed: ' + canonical(state['failure']))
        if plan.get('native_six_workers'):
            require(state['workers'].get(str(index), {}).get('attempt_id') == attempt['attempt_id'], 'Unregistered native claimant')
            native_placement(plan, index, attempt['job_id'], attempt['hostname'])
        if state['stage'] not in ('complete', 'final_audit'):
            advance(campaign, plan, state)
        if state['stage'] == 'complete':
            write(campaign / 'state.json', state)
            return 'complete', None
        if state['stage'] == 'final_audit':
            if plan.get('native_six_workers') and set(state['workers']) != set(map(str, range(6))):
                return 'wait', None
            if not state.get('finalizer'):
                state['finalizer'] = attempt
                write(campaign / 'state.json', state)
                return 'finalize', None
            if state['finalizer']['attempt_id'] == attempt['attempt_id']:
                return 'finalize', None
            return 'wait', None
        for key in state['stage_task_keys']:
            task = state['tasks'][key]
            eligible = plan.get('native_six_workers') or task['worker_index'] == index or (index >= 2 and task['worker_index'] in (0,1))
            if not eligible or (campaign / 'trial_results' / (key + '.json')).exists():
                continue
            if key in state['claims']:
                continue
            if (plan.get('native_six_workers') or index >= 2) and any(owner.get('current_task') == key and owner.get('status') == 'running'
                                  for owner in state['workers'].values()):
                continue
            claim = {**attempt, 'task_key': key, 'claimed_at_utc': now()}
            state['claims'][key] = claim
            if plan.get('native_six_workers') or index >= 2:
                state.setdefault('execution_assignments', {}).setdefault(key, []).append({
                    **claim, 'frozen_worker_index': task['worker_index'], 'executor_worker_index': index,
                    'frozen_task_sha256': digest(task)})
            write(campaign / 'state.json', state)
            return 'train', task
        write(campaign / 'state.json', state)
        return 'wait', None


def stop_process(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def train_task(campaign, plan, task, index, attempt, poll_seconds):
    if completed_candidate(task):
        commit_result(campaign, task, audit_trial(task, plan))
        LOG.info('TRIAL_REUSED task=%s run=%s', task['task_key'], task['run_dir'])
        return
    run = ROOT / task['run_dir']
    command = ['bash', str(ROOT / 'model/train.slurm'), 'train', '--config', str(ROOT / task['config_path']),
               '--seed', str(task['seed']), '--device', 'cuda', '--data-dir', plan['data_dir'], '--run-dir', str(run)]
    if (run / 'manifest.json').exists() or (run / 'checkpoints/last.pt').exists():
        require(not (run / 'selection.json').exists(), 'Selection exists but completed manifest is missing: inspect retained trainer commit-gap artifacts before manual recovery')
        require((run / 'environment.json').is_file(), 'Incomplete startup has no environment record; inspect retained artifacts before manual recovery')
        for source, expected in task['training_sources'].items():
            require((run / 'source_snapshot' / source).is_file() and sha(run / 'source_snapshot' / source) == expected, 'Incomplete startup/source snapshot; inspect before recovery')
        if (run / 'history.csv').exists():
            with (run / 'history.csv').open() as stream:
                has_history = bool(list(csv.DictReader(stream)))
            require(not has_history or (run / 'checkpoints/last.pt').is_file(), 'History exists without an atomic last checkpoint; refusing ambiguous fresh restart')
        command.append('--resume')
    folder = campaign / 'attempts' / task['task_key'] / attempt['attempt_id']
    folder.mkdir(parents=True, exist_ok=False)
    record = {'task_key': task['task_key'], 'worker_index': index, 'command': shlex.join(command),
              'config_sha256': task['config_sha256'], 'training_sources': task['training_sources'],
              'run_dir': task['run_dir'], 'job_id': attempt['job_id'], 'step_id': attempt['step_id'],
              'hostname': attempt.get('hostname', socket.gethostname()),
              'runtime_revision_sha256': attempt.get('runtime_revision_sha256'),
              'runtime_extension_sha256': attempt.get('runtime_extension_sha256'),
              'frozen_worker_index': task['worker_index'],
              'started_at_utc': now(), 'status': 'running', 'resume': '--resume' in command}
    write(folder / 'attempt.json', record)
    (folder / 'command.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n' + shlex.join(command) + '\n')
    process = None
    LOG.info('TRIAL_START worker=%s task=%s command=%s log=%s', index, task['task_key'], shlex.join(command), rel(folder / 'training.log'))
    try:
        with (folder / 'training.log').open('w') as stream:
            stream.write('TRIAL_CONTEXT=' + canonical(record) + '\n')
            stream.flush()
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                monitor_peers(campaign, index)
                failure = heartbeat(campaign, index, attempt['attempt_id'], current_task=task['task_key'], child_pid=process.pid)
                require(failure is None, 'Peer failure stops active training; latest atomic checkpoint is retained')
                time.sleep(poll_seconds)
            require(process.returncode == 0, 'Trainer exited with status ' + str(process.returncode))
        result = audit_trial(task, plan)
        commit_result(campaign, task, result)
        record.update(status='completed', exit_code=0, result_sha256=sha(campaign / 'trial_results' / (task['task_key'] + '.json')))
        LOG.info('TRIAL_COMPLETE worker=%s task=%s best_epoch=%s val_macro_f1=%.9f', index, task['task_key'], result['best_epoch'], result['validation_macro_f1'])
    except BaseException as error:
        stop_process(process)
        record.update(status='failed', exit_code=process.returncode if process is not None else 1, error=repr(error))
        raise
    finally:
        record['ended_at_utc'] = now()
        write(folder / 'attempt.json', record)


def monitor_peers(campaign, index):
    state = read(campaign / 'state.json')
    require(state['failure'] is None, 'Campaign stopped by worker failure: ' + canonical(state['failure']))
    for key, owner in state['workers'].items():
        if int(key) == index:
            continue
        require(owner.get('status') != 'failed', 'Peer worker failed; inspect retained attempt logs')
        if owner.get('status') == 'running':
            age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(owner['heartbeat_at_utc'])).total_seconds()
            require(age <= 180, 'Peer heartbeat stale for more than 180 seconds; stop and inspect worker/step before explicit resume')
            if age > 30:
                require(owner_alive(owner), 'Peer worker disappeared without final status; explicit worker --resume required after inspection')


def save_csv(path, rows):
    require(rows, 'Cannot write empty search table')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = Path(path).with_suffix('.csv.partial')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def finalize_single_run(campaign, plan, state, attempt, results, expected_count):
    """Commit all-run winner; worker terminal/Slurm gates remain separate."""
    require(set(state['workers']) == set(map(str, range(6))) and not state['claims'], 'Native final audit needs all six registered workers and no active claims')
    for index, owner in state['workers'].items():
        native_placement(plan, int(index), owner['job_id'], owner['hostname'])
    ranking = rank_runs(results.values())
    require(canonical(ranking) == canonical(state['final_ranking']), 'Single-run ranking changed during final audit')
    chosen = ranking[0]
    source = ROOT / chosen['config_path']
    target = campaign / 'best_config.yaml'
    require(sha(source) == chosen['config_sha256'], 'Selected source config changed')
    if target.exists():
        require(target.read_bytes() == source.read_bytes(), 'Frozen best configuration changed')
    else:
        shutil.copy2(source, target)
    selection = {'complete':True, 'plan_sha256':state['plan_sha256'], 'selected_task_key':chosen['task_key'],
                 'selected_hyperparameters':chosen['hyperparameters'], 'selected_loss_weights':chosen['loss_weights'],
                 'selected_seed':chosen['seed'], 'selected_seed_set':[chosen['seed']],
                 'selected_validation_macro_f1':chosen['validation_macro_f1'], 'selected_best_epoch':chosen['best_epoch'],
                 'selected_run_dir':chosen['run_dir'], 'selected_run_fingerprint':chosen['run_fingerprint'],
                 'selected_checkpoint_path':chosen['checkpoint_path'], 'selected_checkpoint_sha256':chosen['checkpoint_sha256'],
                 'selected_training_selection_sha256':chosen['selection_sha256'],
                 'selected_config_path':chosen['config_path'], 'selected_config_sha256':chosen['config_sha256'],
                 'best_config_path':rel(target), 'best_config_sha256':sha(target),
                 'ranking_rule':'descending single-run validation Macro-F1, then ascending task_key',
                 'ranking_scope':'all fresh audited configuration/weight/seed runs',
                 'unique_configurations':36, 'distinct_configuration_seed_results':expected_count,
                 'fresh_R1_fits':9, 'imported_R1_results':0, 'new_training_fits':expected_count,
                 'ratio_baseline_in_seed42_top_two':state['ratio_in_top_two'],
                 'early_stopping':plan['protocol']['early_stopping'], 'checkpoint_monitor':plan['protocol']['checkpoint_monitor'],
                 'test_access_for_selection':False, 'test_used_for_early_stopping':False,
                 'test_loss_observed_each_epoch':True, 'external_test_evaluation_performed':False,
                 'worker_completion_gate':'All six current worker attempts and actual Slurm steps must finish with exit0 after artifact commit',
                 'interpretation':'Sequential adaptive search, not full factorial. Seed is a candidate parameter; select one run. Test losses are observations only.'}
    write(campaign / 'selection.json', selection, frozen=True)
    rows = [{'task_key':row['task_key'], 'seed':row['seed'], **row['hyperparameters'],
             **dict(zip(('weight_' + name for name in CLASSES), row['loss_weights'])),
             **{key:row[key] for key in ('validation_macro_f1','best_epoch','epochs_completed','origin','worker_index',
                                        'run_dir','config_path','config_sha256','checkpoint_path','checkpoint_sha256',
                                        'run_fingerprint','history_sha256','selected_validation_loss','early_stopping_monitor')}} for row in ranking]
    save_csv(campaign / 'leaderboard.csv', rows)
    write(campaign / 'run_index.json', {'plan_sha256':state['plan_sha256'], 'results':ranking,
                                      'execution_assignments':state.get('execution_assignments',{})}, frozen=True)
    text = ['# Main V2 strict validation-F1 search', '', 'Status: trial artifacts complete; verify all six worker and Slurm exits separately.', '',
            'Selected task: `' + chosen['task_key'] + '`; seed ' + str(chosen['seed']) + '.',
            'Hyperparameters: `' + canonical(chosen['hyperparameters']) + '`.',
            'Class weights Normal/CD/STTC/HYP: `' + canonical(chosen['loss_weights']) + '`.',
            'Best fold9 validation Macro-F1: %.12f at epoch %d.' % (chosen['validation_macro_f1'], chosen['best_epoch']), '',
            'All %d results are fresh fits in this campaign; 36 distinct configurations; nine fresh R1 fits and zero imported runs.' % expected_count,
            'Every stage ranks single runs by descending unrounded validation Macro-F1, then ascending task_key. Seed42 screens configurations; limited seed43/44 expansions add candidates. Final selection considers every audited run.',
            'This is a sequential adaptive search, not a full factorial search or proof of the global optimum.',
            'Training stops at 12 consecutive epochs without a strict new global maximum validation Macro-F1, or epoch100. No delta threshold. The same improvement saves the checkpoint; the best full model is restored after stopping.',
            'Each epoch records actual online weighted train loss plus comparable unweighted eval-mode PTB-XL train, fold9 validation and fold10 test losses. Test observations never choose hyperparameters, seeds, checkpoints or stopping time. Previously viewed test data are not a fresh blinded holdout.',
            'No external-cohort inference is performed by this search. `best_config.yaml` is the byte-identical selected configuration; exact run/checkpoint/source identities are recorded in `selection.json` and `run_index.json`.', '']
    (campaign / 'RESULTS.md').write_text('\n'.join(text))
    with locked(campaign):
        latest = read(campaign / 'state.json')
        require(latest['failure'] is None and not latest['claims'] and latest['finalizer']['attempt_id'] == attempt['attempt_id'], 'Finalizer lease/failure/claim changed')
        latest.update(stage='complete', completed_at_utc=now(), selection_sha256=sha(campaign / 'selection.json'),
                      artifacts_sha256={name:sha(campaign / name) for name in ('selection.json','best_config.yaml','leaderboard.csv','run_index.json','RESULTS.md')})
        write(campaign / 'state.json', latest)
    LOG.info('SEARCH_ARTIFACTS_COMPLETE fresh_results=%d selected_task=%s seed=%s validation_macro_f1=%.12f; awaiting six worker/Slurm exits',
             expected_count, chosen['task_key'], chosen['seed'], chosen['validation_macro_f1'])


def finalize(campaign, plan, attempt):
    state = read(campaign / 'state.json')
    require(state['stage'] == 'final_audit' and state['finalizer']['attempt_id'] == attempt['attempt_id'], 'Finalizer lease differs')
    if plan.get('native_six_workers') and set(state['workers']) != set(map(str, range(6))):
        heartbeat(campaign, attempt['worker_index'], attempt['attempt_id'], current_action='awaiting_six_worker_registration')
        return
    results = {}
    for key, task in state['tasks'].items():
        heartbeat(campaign, attempt['worker_index'], attempt['attempt_id'], current_action='final_audit')
        results[key] = audit_trial(task, plan)
        require(canonical(results[key]) == canonical(read(campaign / 'trial_results' / (key + '.json'))), 'Previously audited trial changed during search')
    expected_count = 42 if state['ratio_in_top_two'] else 44
    fresh_r1, train_loss_stop = bool(plan.get('fresh_r1')), train_loss_stopping(plan['base_config'])
    imported_count = 0 if fresh_r1 else 9
    require(len(results) == expected_count and state['next_training_index'] == expected_count - imported_count, 'Unexpected distinct-run count')
    require(sum(task['worker_index'] is None for task in state['tasks'].values()) == imported_count, 'Unexpected imported-result count')
    if fresh_r1:
        require(sum(task['origin'] == 'fresh_R1_fit' for task in state['tasks'].values()) == 9, 'Expected nine fresh R1 fits')
    unique = {(digest(task['hyperparameters']), digest(task['loss_weights'])) for task in state['tasks'].values()}
    require(len(unique) == 36, 'Expected 36 unique HP/weight combinations')
    if strict_f1_stopping(plan['base_config']):
        finalize_single_run(campaign, plan, state, attempt, results, expected_count)
        return
    groups = [[task_key(state['selected_hp'], weights, seed) for seed in SEEDS] for weights in state['weight_finalists']]
    ranking = rank_means(groups, results, 'weights')
    require(canonical(ranking) == canonical(state['final_ranking']), 'Final ranking changed during final audit')
    chosen = ranking[0]
    selected = [results[key] for key in chosen['task_keys']]
    for result in selected:
        target = campaign / 'selected_configs' / ('seed' + str(result['seed']) + '.yaml')
        write(target, read(ROOT / result['config_path']), frozen=True)
    write(campaign / 'selected_config.yaml', read(ROOT / selected[0]['config_path']), frozen=True)
    selection = {'complete': True, 'plan_sha256': state['plan_sha256'], 'selected_hyperparameters': chosen['hyperparameters'],
                 'runtime_revision_sha256': sha(campaign / 'runtime_revision.json') if (campaign / 'runtime_revision.json').exists() else None,
                 'selected_loss_weights': chosen['loss_weights'], 'selected_seed_set': list(SEEDS), 'selected_seed': None,
                 'mean_validation_macro_f1': chosen['mean_validation_macro_f1'], 'std_validation_macro_f1': chosen['std_validation_macro_f1'],
                 'selected_checkpoints': [{'seed': row['seed'], 'path': row['checkpoint_path'], 'sha256': row['checkpoint_sha256'],
                     'run_dir': row['run_dir'], 'selection_sha256': row['selection_sha256'], 'training_config': row['config_path'],
                     'training_config_sha256': row['config_sha256'], 'run_fingerprint': row['run_fingerprint']} for row in selected],
                 'finalist_summary': ranking, 'ratio_baseline_always_in_mean_comparison': True,
                 'ratio_baseline_in_seed42_top_two': state['ratio_in_top_two'],
                 'unique_configurations': 36, 'distinct_configuration_seed_results': expected_count,
                 'imported_R1_results': imported_count, 'additional_training_fits_after_R1': expected_count - 9,
                 'new_search_fits_excluding_original_reference': expected_count if fresh_r1 else expected_count - 1,
                 'test_access_for_selection': False, 'test_evaluation_performed': False,
                 'heldout_metadata_policy': plan['protocol']['heldout_metadata_policy'],
                 'interpretation': 'Freeze the winning HP/weight configuration and all three seed checkpoints; no best-seed selection, ensemble, or test evaluation.'}
    if fresh_r1:
        selection.update(fresh_R1_fits=9, new_training_fits=expected_count)
    if train_loss_stop:
        selection.update(early_stopping=plan['protocol']['early_stopping'],
                         checkpoint_monitor=plan['protocol']['checkpoint_monitor'], ranking_metric='best fold9 Macro-F1')
    write(campaign / 'selection.json', selection, frozen=True)
    rows = []
    for row in sorted(results.values(), key=lambda value: (value['seed'], -value['validation_macro_f1'], value['hp_sha256'], value['weight_list_sha256'])):
        rows.append({'task_key': row['task_key'], 'seed': row['seed'], **row['hyperparameters'],
                     **dict(zip(('weight_' + name for name in CLASSES), row['loss_weights'])),
                     'validation_macro_f1': row['validation_macro_f1'], 'best_epoch': row['best_epoch'],
                     'epochs_completed': row['epochs_completed'], 'origin': row['origin'], 'worker_index': row['worker_index'],
                     'run_dir': row['run_dir'], 'config_path': row['config_path'], 'config_sha256': row['config_sha256'],
                     'checkpoint_path': row['checkpoint_path'], 'checkpoint_sha256': row['checkpoint_sha256'],
                     'run_fingerprint': row['run_fingerprint'], 'history_sha256': row['history_sha256'],
                     'hp_sha256': row['hp_sha256'], 'weight_list_sha256': row['weight_list_sha256']})
        if train_loss_stop:
            rows[-1].update(selected_validation_loss=row['selected_validation_loss'], best_train_loss=row['best_train_loss'],
                            early_stopping_monitor=row['early_stopping_monitor'],
                            selection_metric=row['selection_metric'], selection_mode=row['selection_mode'])
    save_csv(campaign / 'leaderboard.csv', rows)
    summary_rows = [{**row['hyperparameters'], **dict(zip(('weight_' + name for name in CLASSES), row['loss_weights'])),
                     **{'seed' + seed + '_validation_macro_f1': score for seed, score in row['seed_scores'].items()},
                     'mean_validation_macro_f1': row['mean_validation_macro_f1'], 'std_validation_macro_f1': row['std_validation_macro_f1']}
                    for row in ranking]
    save_csv(campaign / 'finalist_seed_summary.csv', summary_rows)
    write(campaign / 'run_index.json', {'plan_sha256': state['plan_sha256'], 'results': list(results.values())}, frozen=True)
    score_description = 'Mean best fold-9 Macro-F1'
    r1_description = ('R1 newly trained all nine optimizer-grid runs within this campaign; zero earlier results or checkpoints were imported.' if fresh_r1 else
                      'R1 imported nine completed optimizer-grid runs (one original V2 reference).')
    count_description = ('Counts: 36 unique HP/weight combinations; %d distinct configuration/seed results, all newly fitted; nine fresh R1 fits and %d additional fits after R1.' % (expected_count, expected_count-9)
                         if fresh_r1 else
                         'Counts: 36 unique HP/weight combinations; %d distinct configuration/seed results; %d new fits beyond imported R1; %d new search fits excluding the original V2 reference.' % (expected_count, expected_count-9, expected_count-1))
    text = ['# Main V2 sequential search result', '', 'Status: complete; validation-only selection.', '',
            'Selected hyperparameters: `' + canonical(chosen['hyperparameters']) + '`.',
            'Selected class weights (Normal, CD, STTC, HYP): `' + canonical(chosen['loss_weights']) + '`.',
            score_description + ' across seeds 42/43/44: %.9f; sample SD: %.9f.' % (chosen['mean_validation_macro_f1'], chosen['std_validation_macro_f1']), '',
            'Checkpoint rule: ' + plan['protocol']['epoch_selection'] + '.', '',
            ('Training stops after 12 consecutive epochs without a strictly lower training loss than the best earlier training loss, or after 100 epochs. No delta threshold applies; validation metrics do not control stopping.'
             if train_loss_stop else 'Training stopping follows the historical validation-Macro-F1 patience/min_delta protocol.'), '',
            'All three selected checkpoints remain in their canonical model run directories; paths and SHA256 values are recorded in `selection.json`. No best seed is selected. `selected_configs/seed42.yaml`, `seed43.yaml`, and `seed44.yaml` retain the corresponding exact candidate configurations.', '',
            r1_description + ' R2 added six seed42 settings; R3 added four. HP confirmation selected the top two across all 19 seed42 settings and trained seeds43/44. Weight search then fixed the selected HP, examined 18 vectors, retained the original-ratio baseline in the final mean pool, and confirmed the nonbaseline seed42 finalists.', '',
            count_description, '',
            plan['protocol']['heldout_metadata_policy'],
            'Existing original-reference test results were previously viewed; this search does not create a fresh blind holdout. No test evaluations are triggered by this orchestrator.', '',
            'Ties use full canonical four-HP SHA256 for HP ranking, and full canonical raw-weight-list SHA256 for weight ranking. Final scores are arithmetic three-seed means; sample SD is descriptive, not a confidence interval.', '',
            'Frozen inputs: `plan.json`, `protocol.json`, and `source_snapshot/`. Adaptive decisions: `stages/`. Every candidate/run mapping, command, failed/retried attempt and training log is retained under `configs/`, `trial_results/`, `attempts/`, and the canonical model run directories.', '']
    (campaign / 'RESULTS.md').write_text('\n'.join(text))
    with locked(campaign):
        state = read(campaign / 'state.json')
        require(state['failure'] is None, 'Peer failed before final commit')
        require(state['finalizer']['attempt_id'] == attempt['attempt_id'], 'Finalizer lease changed')
        state.update(stage='complete', completed_at_utc=now(), selection_sha256=sha(campaign / 'selection.json'),
                     artifacts_sha256={name: sha(campaign / name) for name in ('selection.json', 'leaderboard.csv', 'finalist_seed_summary.csv', 'run_index.json', 'RESULTS.md')})
        write(campaign / 'state.json', state)
    LOG.info('SEARCH_COMPLETE distinct_runs=%d new_after_R1=%d mean_fold9_macro_f1=%.9f selected_weights=%s', expected_count, expected_count-9, chosen['mean_validation_macro_f1'], canonical(chosen['loss_weights']))


def worker(args, campaign):
    require(args.worker_index in range(6), 'worker requires a logical worker0/1 or explicitly authorized helper2/3/4/5')
    require(os.environ.get('SLURM_JOB_ID'), 'Workers require an allocated Slurm GPU; use sequential_search.slurm')
    plan = load_plan(campaign)
    index = args.worker_index
    extension = check_runtime_extension(campaign, plan, read(campaign / 'state.json'))
    native = plan.get('native_six_workers', False)
    if native:
        require(extension is None and os.environ.get('ECG_NATIVE_SIX_WORKERS') == '1', 'Native workers require the native wrapper, not legacy runtime extensions')
        native_placement(plan, index, os.environ['SLURM_JOB_ID'], socket.gethostname())
    require(native or (index >= 2) == (extension is not None) and
            (not extension or index in extension['allowed_worker_indices']), 'Helper requires its pinned runtime extension; snapshots may not replace existing workers')
    if index >= 3 and not native:
        check_shared_placement(extension, read(campaign / 'state.json'), index, os.environ['SLURM_JOB_ID'],
                               socket.gethostname(), check_affinity=True)
    attempt = {'attempt_id': '%s_%s_%s' % (execution_identity(index), dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'), os.getpid()),
               'worker_index': index, 'pid': os.getpid(), 'hostname': socket.gethostname(),
               'job_id': os.environ.get('SLURM_JOB_ID'), 'step_id': os.environ.get('SLURM_STEP_ID'),
               'runtime_revision_sha256': sha(campaign / 'runtime_revision.json') if (campaign / 'runtime_revision.json').exists() else None,
               'runtime_extension_sha256': os.environ.get('ECG_RUNTIME_EXTENSION_SHA256') if extension else None,
               'scheduler_source': rel(Path(__file__)), 'scheduler_source_sha256': sha(__file__),
               'started_at_utc': now(), 'command': shlex.join([sys.executable, *sys.argv])}
    if native:
        attempt['launch_token'] = os.environ.get('ECG_LAUNCH_TOKEN')
    begin_worker(campaign, index, args.resume, attempt)
    log_dir = campaign / 'worker_attempts' / attempt['attempt_id']
    log_dir.mkdir(parents=True)
    handler = logging.FileHandler(log_dir / 'worker.log')
    handler.setFormatter(log_formatter(index))
    LOG.addHandler(handler)
    write(log_dir / 'attempt.json', attempt)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Worker interrupted by signal ' + str(signum))
    previous_signals = {number: signal.signal(number, interrupted) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        # Verify all previously committed results before trusting them on resume.
        state = read(campaign / 'state.json')
        for key, task in state['tasks'].items():
            saved = campaign / 'trial_results' / (key + '.json')
            if saved.exists():
                heartbeat(campaign, index, attempt['attempt_id'], current_action='resume_audit')
                require(canonical(audit_trial(task, plan)) == canonical(read(saved)), 'Committed training result changed before resume')
        last_status = None
        while True:
            load_plan(campaign)
            monitor_peers(campaign, index)
            import_completed(campaign, plan)
            action, task = claim_next(campaign, plan, index, attempt)
            heartbeat(campaign, index, attempt['attempt_id'], current_action=action, current_task=task['task_key'] if task else None)
            state = read(campaign / 'state.json')
            status_key = (state['stage'], action, len(list((campaign / 'trial_results').glob('*.json'))))
            if status_key != last_status:
                LOG.info('WORKER_STATUS worker=%d stage=%s action=%s audited_results=%d tasks=%d', index, *status_key, len(state['tasks']))
                last_status = status_key
            if action == 'complete':
                heartbeat(campaign, index, attempt['attempt_id'], status='completed', ended_at_utc=now(), exit_code=0)
                break
            if action == 'finalize':
                finalize(campaign, plan, attempt)
            elif action == 'train':
                train_task(campaign, plan, task, index, attempt, args.poll_seconds)
            else:
                time.sleep(args.poll_seconds)
        attempt.update(status='completed', exit_code=0)
    except BaseException as error:
        mark_failure(campaign, index, attempt, error)
        attempt.update(status='failed', exit_code=1, error=repr(error))
        LOG.exception('WORKER_FAILED worker=%d', index)
        raise
    finally:
        attempt['ended_at_utc'] = now()
        write(log_dir / 'attempt.json', attempt)
        for number, previous in previous_signals.items():
            signal.signal(number, previous)
        LOG.removeHandler(handler)
        handler.close()


def status(campaign):
    plan, state = read(campaign / 'plan.json'), read(campaign / 'state.json')
    completed = {path.stem for path in (campaign / 'trial_results').glob('*.json')}
    pending = [task for key, task in state['tasks'].items() if key not in completed]
    result = {'campaign': rel(campaign), 'stage': state['stage'], 'plan_sha256': state['plan_sha256'],
              'audited_results': len(completed), 'known_tasks': len(state['tasks']),
              'remaining_external_R1': sum(task['worker_index'] is None for task in pending),
              'pending_by_worker': {str(index): sum(task['worker_index'] == index for task in pending) for index in (0, 1)},
              'active_claims_by_executor': {str(index): sum(claim['worker_index'] == index for claim in state['claims'].values())
                                           for index in sorted({0,1} | {int(key) for key in state['workers']})},
              'helper_assignments': state.get('execution_assignments', {}),
              'worker_status': {key: {field: value.get(field) for field in ('status', 'hostname', 'job_id', 'step_id', 'current_action', 'current_task', 'heartbeat_at_utc')}
                                for key, value in state['workers'].items()},
              'failure': state['failure'], 'test_evaluation_performed': False,
              'expected_distinct_results': plan['protocol']['expected_totals']['distinct_config_seed_runs']}
    if plan.get('native_six_workers'):
        result.update(completion_gate=completion_gate(campaign, plan, state),
                      pending_by_worker={str(index):sum(task['worker_index'] == index for task in pending) for index in range(6)},
                      test_evaluation_performed=True, test_loss_observed_each_epoch=True, external_test_evaluation_performed=False)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'worker', 'status', 'launch-check'))
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--r1-campaign', type=Path)
    parser.add_argument('--fresh-r1', action='store_true', help='Fit all nine R1 optimizer configurations afresh; do not import an earlier R1 campaign')
    parser.add_argument('--base-config', type=Path, help='Frozen base configuration; default model/configs/main_v2.yaml')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--worker-placements', type=Path)
    parser.add_argument('--launch-token')
    parser.add_argument('--reserve-launch', action='store_true')
    parser.add_argument('--dispatch-launch', action='store_true')
    parser.add_argument('--worker-index', type=int)
    parser.add_argument('--allocation-id')
    parser.add_argument('--node')
    parser.add_argument('--active-steps')
    parser.add_argument('--current-step')
    parser.add_argument('--check-affinity', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=5.0)
    parser.add_argument('--resume', action='store_true', help='Explicitly recover a failed campaign after all old workers stop; retain every failure/attempt')
    args = parser.parse_args(argv)
    campaign = args.campaign.resolve()
    require(campaign.is_relative_to(ROOT / 'hypersearch_bench/campaigns'), 'Use a campaign under hypersearch_bench/campaigns')
    require(1 <= args.poll_seconds <= 10, 'Poll interval must be 1–10 seconds')
    campaign.mkdir(parents=True, exist_ok=True)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format=log_formatter(args.worker_index)._fmt, stream=sys.stdout)
    log_dir = campaign / 'logs' / socket.gethostname().split('.')[0]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ('orchestrator_' + args.mode + '_' + execution_identity(args.worker_index) + '_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '_' + str(os.getpid()) + '.log')
    handler = logging.FileHandler(log_path)
    handler.setFormatter(log_formatter(args.worker_index))
    LOG.addHandler(handler)
    LOG.info('START mode=%s command=%s python=%s source_sha256=%s job=%s step=%s hostname=%s log=%s', args.mode,
             shlex.join([sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])]),
             sys.version.replace('\n', ' '), sha(__file__), os.environ.get('SLURM_JOB_ID'), os.environ.get('SLURM_STEP_ID'), socket.gethostname(), rel(log_path))
    try:
        if args.mode == 'prepare':
            with locked(campaign):
                prepare(args, campaign)
        elif args.mode == 'launch-check':
            plan = load_plan(campaign)
            state = read(campaign / 'state.json')
            extension = check_runtime_extension(campaign, plan, state)
            require(args.allocation_id and args.node and args.active_steps is not None, 'launch-check requires allocation, node and active-step inventory')
            if plan.get('native_six_workers'):
                native_launch_check(campaign, plan, args.worker_index, args.allocation_id, args.node, args.active_steps,
                                    args.current_step, args.launch_token, args.reserve_launch, args.dispatch_launch)
            else:
                require(not args.reserve_launch and not args.dispatch_launch, 'Legacy launch cannot reserve native slots')
                check_shared_placement(extension, state, args.worker_index, args.allocation_id, args.node,
                                       args.active_steps, args.current_step, args.check_affinity)
            LOG.info('SHARED_PLACEMENT_CHECK_PASSED worker=%s allocation=%s node=%s', args.worker_index,args.allocation_id,args.node)
        elif args.mode == 'worker':
            worker(args, campaign)
        else:
            status(campaign)
        LOG.info('END mode=%s exit_status=0', args.mode)
        return 0
    except BaseException:
        LOG.exception('END mode=%s exit_status=1', args.mode)
        return 1
    finally:
        LOG.removeHandler(handler)
        handler.close()


if __name__ == '__main__':
    raise SystemExit(main())
