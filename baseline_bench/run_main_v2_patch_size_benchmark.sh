#!/usr/bin/env bash
# Patch-size benchmark: one new patch5 fit; reuse the frozen patch25 fit.
# Train: ECG_PROJECT_ROOT=... ECG_PYTHON=... ECG_ACCOUNT=... ECG_PARTITION=... \
#        bash baseline_bench/run_main_v2_patch_size_benchmark.sh train ALLOCATION
# Report locally: PYTHON_BIN=... bash baseline_bench/run_main_v2_patch_size_benchmark.sh report
# Training resources: existing idle A100 allocation, 8 CPUs, BS64, BF16.
# Statistics: existing cached predictions, 1 CPU, 1000 paired bootstrap draws.
set -Eeuo pipefail
ECG_PATCH_ROOT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ECG_PATCH_ROOT"
python3 - "$@" <<'PY'
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path.cwd()
PREFIX = ROOT / 'baseline_bench/protocols/main_v2_patch_size_benchmark'
LOG = ROOT / 'baseline_bench/logs/main_v2_patch_size_benchmark_2026-12-07.log'
SCRIPT = ROOT / 'baseline_bench/run_main_v2_patch_size_benchmark.sh'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def log(message):
    text = '[' + dt.datetime.now(ZoneInfo('America/Chicago')).isoformat() + '] ' + message
    print(text, flush=True)
    with LOG.open('a') as stream:
        stream.write(text + '\n')

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def exclusive_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())

try:
    log('START command=' + shlex.join(['bash', str(SCRIPT.relative_to(ROOT)), *sys.argv[1:]])
        + ' script_sha256=' + sha(SCRIPT) + ' python=' + sys.version.split()[0])
    request = read(str(PREFIX) + '.request.json')
    for relative, expected in request['files_sha256'].items():
        require(sha(ROOT / relative) == expected, 'Frozen benchmark input changed: ' + relative)
    config = read(ROOT / request['config'])
    reference = read(ROOT / request['reference_config'])
    require(config['training'] == reference['training'] and config['data'] == reference['data'],
            'Common training/data differ from selected patch25 reference')
    require(config['seed'] == 44 and config['architecture']['kwargs'] == {
        'patch_points': 5, 'window_patches': 2, 'dropout': 0.3, 'feedforward': 2048},
        'Unexpected patch5 architecture or seed')
    validation = read(ROOT / request['validation_record'])
    require(validation['passed'] is True and validation['skipped_tests'] == 0,
            'Patch-size structural validation must pass without skipped tests')
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == 'train':
        allocation = args[1]
        require(allocation.isdigit(), 'An existing numeric allocation is required')
        run = ROOT / request['run_dir']
        require(not run.exists(), 'Run already exists; inspect it instead of resubmitting')
        state = subprocess.run(['squeue', '-h', '-j', allocation, '-o', '%T'],
                               capture_output=True, text=True, timeout=20, check=True)
        require(state.stdout.strip() == 'RUNNING', 'Allocation is not running')
        steps = subprocess.run(['squeue', '--steps', '-h', '-j', allocation, '-o', '%i|%j'],
                               capture_output=True, text=True, timeout=20, check=True)
        require(not any(line.split('|')[0].rsplit('.', 1)[-1].isdigit()
                        for line in steps.stdout.splitlines()), 'Allocation has active compute steps')
        session = subprocess.run(['tmux', 'has-session', '-t', 'ecg_matched_' + allocation],
                                 capture_output=True, text=True, timeout=10)
        require(session.returncode != 0, 'Existing launcher must be reconciled before submission')
        command = ['bash', 'model/train.slurm', '--on-allocation', allocation, 'train',
                   '--config', request['config'], '--seed', '44', '--device', 'cuda',
                   '--run-dir', request['run_dir'], '--data-dir', str(ROOT / 'data_normalized_500hz'),
                   '--label-dir', str(ROOT / '1_data_check/normalization_input_audit/benchmd_labels'),
                   '--evaluation-id', 'frozen_test', '--evaluate-after']
        receipt = Path(str(PREFIX) + '.submission.json')
        pending = {'status': 'submission_pending', 'allocation': allocation,
                   'model_id': config['model_id'], 'command': command,
                   'request_sha256': sha(str(PREFIX) + '.request.json'),
                   'started_at_chicago': dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()}
        exclusive_json(receipt, pending)
        log('LAUNCH_COMMAND=' + shlex.join(command))
        try:
            result = subprocess.run(command, text=True, capture_output=True, timeout=60)
            outcome = dict(pending, status='launcher_succeeded' if result.returncode == 0 else 'launcher_failed',
                           launcher_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
                           ended_at_chicago=dt.datetime.now(ZoneInfo('America/Chicago')).isoformat())
            exclusive_json(str(PREFIX) + '.submission.outcome.json', outcome)
            log('LAUNCH_EXIT=' + str(result.returncode) + ' STDOUT=' + repr(result.stdout) + ' STDERR=' + repr(result.stderr))
            require(result.returncode == 0, 'Launcher failed; inspect preserved evidence before retrying')
        except subprocess.TimeoutExpired as error:
            exclusive_json(str(PREFIX) + '.submission.outcome.json',
                           dict(pending, status='submission_uncertain', error=str(error)))
            raise RuntimeError('Submission uncertain; do not blindly retry') from error
        log('SUBMITTED; confirm actual step, preflight and training progress separately')
    elif args == ['report']:
        command = ['bash', 'baseline_bench/benchmark.slurm', '--protocol',
                   'baseline_bench/protocols/main_v2_patch_size_benchmark.yaml', '--runs',
                   'baseline_bench/protocols/main_v2_patch_size_benchmark_runs.json', '--output',
                   'baseline_bench/comparisons/main_v2_patch_size_benchmark',
                   '--bootstrap-repetitions', '1000', '--bootstrap-seed', '42', '--skip-secondary-georgia']
        log('STATISTICS_COMMAND=' + shlex.join(command))
        result = subprocess.run(command, text=True, capture_output=True)
        log('STATISTICS_STDOUT=' + result.stdout + ' STDERR=' + result.stderr + ' EXIT=' + str(result.returncode))
        require(result.returncode == 0, 'Statistics failed; preserve logs and diagnose without retraining')
    else:
        raise RuntimeError('Usage: train ALLOCATION | report')
except Exception as error:
    log('END exit_code=1 error=' + repr(error))
    sys.exit(1)
log('END exit_code=0')
PY
