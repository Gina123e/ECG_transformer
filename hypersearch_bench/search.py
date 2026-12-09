#!/usr/bin/env python3
"""Run a frozen V2 optimizer grid through the existing common trainer.

Preparation/selection use only standard-library metadata; workers run in Slurm.
No test predictions or test metrics are read by any search/selection operation.
"""
import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LRS = (0.0001, 0.0003, 0.001)
DECAYS = (0.001, 0.01, 0.05)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value, frozen=False):
    path = Path(path)
    if frozen and path.exists():
        require(read(path) == value, 'Frozen metadata differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.partial')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def check_sources(sources):
    for relative, expected in sources.items():
        require(sha(ROOT / relative) == expected, 'Source changed: ' + relative)


def audit_trial(candidate, sources):
    """Verify completed training identity and selection without reading test scores."""
    run = ROOT / candidate['run_dir']
    config = read(ROOT / candidate['config_path'])
    require(sha(ROOT / candidate['config_path']) == candidate['config_sha256'], 'Candidate config changed')
    resolved = read(run / 'config.resolved.yaml')
    require(resolved == {**config, 'seed': 42}, 'Resolved configuration differs')
    manifest, selected = read(run / 'manifest.json'), read(run / 'selection.json')
    require(manifest['status'] in ('training_completed', 'completed') and manifest['exit_code'] == 0, 'Training not complete')
    require(manifest['config_sha256'] == sha(run / 'config.resolved.yaml'), 'Resolved config hash differs')
    require(manifest['source_sha256'] == sources, 'Training source identity differs')
    require(manifest['run_fingerprint'] == selected['run_fingerprint'], 'Selection identity differs')
    identity = {'config': resolved, 'sources': sources,
                'data': {k: v for k, v in manifest['data'].items() if k != 'directory'}}
    require(hashlib.sha256(canonical(identity).encode()).hexdigest() == selected['run_fingerprint'], 'Run fingerprint invalid')
    require(selected['seed'] == 42 and selected['test_access'] is False, 'Selection must use validation only')
    require(selected['selection_data'] == 'PTB-XL fold 9 only', 'Unexpected selection split')
    if 'reference_evidence' in candidate:
        require(sha(run / 'selection.json') == candidate['reference_evidence']['selection_sha256'], 'Frozen reference selection changed')
    require(sha(run / 'checkpoints/best.pt') == selected['best_checkpoint_sha256'] == manifest['checkpoint_sha256'], 'Best checkpoint changed')
    for source, expected in sources.items():
        require(sha(run / 'source_snapshot' / source) == expected, 'Training snapshot differs')
    with (run / 'history.csv').open() as f:
        history = list(csv.DictReader(f))
    require(len(history) == selected['epochs_completed'], 'History incomplete')
    require([int(r['epoch']) for r in history] == list(range(1, len(history) + 1)), 'Epochs not contiguous')
    scores = [float(r['validation_macro_f1']) for r in history]
    require(all(math.isfinite(x) for x in scores), 'Non-finite validation score')
    best = max(range(len(scores)), key=scores.__getitem__)
    require(best + 1 == selected['best_epoch'] and scores[best] == selected['best_validation_macro_f1'], 'History/selection mismatch')
    return {**candidate, 'validation_macro_f1': scores[best], 'best_epoch': best + 1,
            'epochs_completed': len(history), 'selection_sha256': sha(run / 'selection.json'),
            'checkpoint_sha256': selected['best_checkpoint_sha256'], 'run_fingerprint': selected['run_fingerprint']}


def prepare(args, campaign):
    require(not (campaign / 'plan.json').exists(), 'Campaign already prepared; use worker/select')
    base_path = ROOT / 'model/configs/main_v2.yaml'
    reference = ROOT / 'model/runs/main_v2/main_v2_user_v1_seed42'
    base = read(base_path)
    require(base['training']['seed'] == 42 and base['training']['batch_size'] == 64, 'Expected seed42/batch64 base')
    require(base['training']['lr'] == 0.001 and base['training']['weight_decay'] == 0.01, 'Expected original reference optimizer')
    sources = read(reference / 'manifest.json')['source_sha256']
    check_sources(sources)
    worker_sources = {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), Path(__file__).with_suffix('.slurm'))}
    candidates = []
    new_index = 0
    for lr, wd in itertools.product(LRS, DECAYS):
        cid = 'cfg_' + hashlib.sha256(canonical({'lr': lr, 'weight_decay': wd}).encode()).hexdigest()[:12]
        reuse = lr == base['training']['lr'] and wd == base['training']['weight_decay']
        if reuse:
            config_path, run = reference / 'config.resolved.yaml', reference
        else:
            config = copy.deepcopy(base)
            config['protocol_id'] = 'main_v2_optimizer_search_v1'
            config['training'].update(lr=lr, weight_decay=wd)
            config['source_note'] = 'Frozen V2 optimizer-grid candidate; only lr/weight_decay differ. Seed42, batch64, ratio class weights and architecture fixed. Selection uses fold9 validation only.'
            config['search'] = {'campaign': str(campaign.relative_to(ROOT)), 'candidate_id': cid}
            config_path = campaign / 'configs' / (cid + '.yaml')
            write(config_path, config, frozen=True)
            run = ROOT / 'model/runs/main_v2' / ('main_v2_optimizer_v1_' + cid + '_seed42')
            require(not run.exists(), 'New candidate run already exists: ' + str(run))
        row = {'candidate_id': cid, 'lr': lr, 'weight_decay': wd, 'seed': 42,
               'origin': 'reused_reference' if reuse else 'new_fit',
               'config_path': str(config_path.relative_to(ROOT)), 'config_sha256': sha(config_path),
               'run_dir': str(run.relative_to(ROOT)), 'worker_index': None if reuse else new_index % 2}
        if reuse:
            row['reference_evidence'] = audit_trial(row, sources)
        else:
            new_index += 1
        candidates.append(row)
    require(new_index == 8 and len(candidates) == 9, 'Expected eight fresh fits and one reference')
    plan = {'schema_version': 1, 'created_at_utc': now(), 'campaign': str(campaign.relative_to(ROOT)),
            'selection_rule': 'descending full-precision fold9 validation Macro-F1; ties lower lr then lower weight_decay',
            'selection_test_access': False, 'seed': 42, 'workers': 2, 'grid': {'lr': LRS, 'weight_decay': DECAYS},
            'fixed_training': {k: v for k, v in base['training'].items() if k not in ('lr', 'weight_decay')},
            'architecture': base['architecture'], 'data': base['data'], 'data_dir': str(args.data_dir),
            'training_sources': sources, 'worker_sources': worker_sources, 'candidates': candidates,
            'notes': ['Eight fresh fits plus one verified completed reference; no baseline retraining.',
                      'Existing reference and baseline test results were previously viewed; this is not a new blind holdout.',
                      'Only validation enters ranking. Fixed winner is evaluated on three test sets afterwards.',
                      'One seed; finite optimizer grid, not global optimization or equal search budgets across architectures.']}
    write(campaign / 'plan.json', plan, frozen=True)
    for rel in {**sources, **worker_sources}:
        target = campaign / 'source_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
    print('PREPARED', campaign, 'new_fits=', new_index, 'plan_sha256=', sha(campaign / 'plan.json'), flush=True)


def load_plan(campaign):
    plan = read(campaign / 'plan.json')
    check_sources({**plan['training_sources'], **plan['worker_sources']})
    for row in plan['candidates']:
        require(sha(ROOT / row['config_path']) == row['config_sha256'], 'Frozen candidate modified')
    return plan


def worker(args, campaign):
    plan = load_plan(campaign)
    require(os.environ.get('SLURM_JOB_ID'), 'Workers require a GPU allocation')
    require(args.worker_index in range(plan['workers']), 'Unknown worker index')
    status_path = campaign / ('worker_' + str(args.worker_index) + '.json')
    with (campaign / ('worker_' + str(args.worker_index) + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {'worker_index': args.worker_index, 'status': 'running', 'started_at_utc': now(),
                  'job_id': os.environ.get('SLURM_JOB_ID'), 'step_id': os.environ.get('SLURM_STEP_ID'),
                  'plan_sha256': sha(campaign / 'plan.json'), 'completed': []}
        write(status_path, status)
        try:
            for row in plan['candidates']:
                if row['worker_index'] != args.worker_index:
                    continue
                run = ROOT / row['run_dir']
                if not (run / 'selection.json').exists():
                    cmd = ['bash', str(ROOT / 'model/train.slurm'), 'train', '--config', str(ROOT / row['config_path']),
                           '--seed', '42', '--device', 'cuda', '--data-dir', plan['data_dir'], '--run-dir', str(run)]
                    if (run / 'manifest.json').exists():
                        cmd.append('--resume')
                    print('TRIAL_START', now(), row['candidate_id'], 'COMMAND=' + shlex.join(cmd), flush=True)
                    status.update(current_candidate=row['candidate_id'], last_command=shlex.join(cmd))
                    write(status_path, status)
                    subprocess.run(cmd, cwd=ROOT, check=True)
                result = audit_trial(row, plan['training_sources'])
                write(campaign / 'trial_results' / (row['candidate_id'] + '.json'), result, frozen=True)
                status['completed'].append(row['candidate_id'])
                write(status_path, status)
                print('TRIAL_COMPLETE', now(), canonical(result), flush=True)
            status.update(status='completed', ended_at_utc=now(), exit_code=0)
        except BaseException as error:
            status.update(status='failed', ended_at_utc=now(), error=repr(error), exit_code=1)
            raise
        finally:
            write(status_path, status)


def select(campaign):
    plan = load_plan(campaign)
    with (campaign / 'selection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [audit_trial(row, plan['training_sources']) for row in plan['candidates']]
        rows.sort(key=lambda r: (-r['validation_macro_f1'], r['lr'], r['weight_decay']))
        result = {'plan_sha256': sha(campaign / 'plan.json'), 'selection_rule': plan['selection_rule'],
                  'selection_test_access': False, 'winner': rows[0], 'ranking': rows}
        write(campaign / 'selection.json', result, frozen=True)
        fields = ['candidate_id', 'origin', 'lr', 'weight_decay', 'validation_macro_f1', 'best_epoch', 'epochs_completed', 'run_dir']
        with (campaign / 'leaderboard.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        print('SEARCH_SELECTED', canonical(result['winner']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'worker', 'select'))
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--worker-index', type=int)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    require(campaign.is_relative_to(ROOT / 'hypersearch_bench/campaigns'), 'Campaign must use the existing campaigns directory')
    if args.mode == 'prepare':
        require(args.data_dir is not None, 'Preparation requires explicit data directory')
        prepare(args, campaign)
    elif args.mode == 'worker':
        worker(args, campaign)
    else:
        select(campaign)


if __name__ == '__main__':
    main()
