#!/usr/bin/env bash
# Reproduce the cross-node metadata-lock check on two idle one-node allocations.
# Resource per worker: 1 CPU, no GPU computation, 2-minute Slurm limit.
# Input: scheduler source; output: lock_validation/<UTC>/ (synthetic data only).
# ECG_PROJECT_ROOT=/path/to/repo ECG_PYTHON=/path/to/python bash "$0" JOB0 JOB1
set -Eeuo pipefail
ECG_PROJECT_ROOT="${ECG_PROJECT_ROOT:?Set ECG_PROJECT_ROOT}"
ECG_PYTHON="${ECG_PYTHON:?Set ECG_PYTHON}"
ECG_ACCOUNT="${ECG_ACCOUNT:-MCB25081}"
ECG_PARTITION="${ECG_PARTITION:-gpu-a100-small}"
cd "$ECG_PROJECT_ROOT"
ECG_PROBE_SCRIPT="$ECG_PROJECT_ROOT/hypersearch_bench/campaigns/main_v2_sequential_search/verify_node_logging.sh"
if [[ "${1:-}" != --worker ]]; then
  ECG_PROBE_JOB0="${1:?first allocation}"; ECG_PROBE_JOB1="${2:?second allocation}"
  [[ "$ECG_PROBE_JOB0" =~ ^[0-9]+$ && "$ECG_PROBE_JOB1" =~ ^[0-9]+$ && "$ECG_PROBE_JOB0" != "$ECG_PROBE_JOB1" ]]
  ECG_LOCK_PROBE_DIR="$ECG_PROJECT_ROOT/hypersearch_bench/campaigns/main_v2_sequential_search/lock_validation/$(date -u +%Y%m%dT%H%M%SZ)_$$"
  export ECG_LOCK_PROBE_DIR ECG_PROJECT_ROOT ECG_PYTHON ECG_ACCOUNT ECG_PARTITION
  mkdir -p "$ECG_LOCK_PROBE_DIR"
  exec > >(tee -a "$ECG_LOCK_PROBE_DIR/launch.log") 2>&1
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  printf 'START_UTC=%s COMMAND=' "$(date -u +%FT%TZ)"; printf '%q ' bash "$ECG_PROBE_SCRIPT" "$@"; printf '\n'
  for ECG_PROBE_JOB in "$ECG_PROBE_JOB0" "$ECG_PROBE_JOB1"; do
    [[ "$(squeue -h -j "$ECG_PROBE_JOB" -o '%T')" == RUNNING ]]
    [[ -z "$(squeue --steps -h -j "$ECG_PROBE_JOB" -o '%i' | awk '/[.][0-9]+$/')" ]]
  done
  srun --jobid="$ECG_PROBE_JOB0" --account="$ECG_ACCOUNT" --partition="$ECG_PARTITION" --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --time=00:02:00 --job-name=ecg_lock_probe bash "$ECG_PROBE_SCRIPT" --worker 0 &
  ECG_PROBE_PID0=$!
  srun --jobid="$ECG_PROBE_JOB1" --account="$ECG_ACCOUNT" --partition="$ECG_PARTITION" --nodes=1 --ntasks=1 --cpus-per-task=1 --exact --time=00:02:00 --job-name=ecg_lock_probe bash "$ECG_PROBE_SCRIPT" --worker 1 &
  ECG_PROBE_PID1=$!
  ECG_PROBE_RC=0
  wait "$ECG_PROBE_PID0" || ECG_PROBE_RC=$?
  wait "$ECG_PROBE_PID1" || ECG_PROBE_RC=$?
  [[ "$ECG_PROBE_RC" == 0 ]] || exit "$ECG_PROBE_RC"
  "$ECG_PYTHON" - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ['ECG_LOCK_PROBE_DIR'])
s = json.loads((p/'counter.json').read_text())
assert s['total'] == 40 and {k:v['updates'] for k,v in s['workers'].items()} == {'0':20,'1':20}, s
assert len({v['hostname'] for v in s['workers'].values()}) == 2, s
assert all((p/('completed_'+str(i))).is_file() for i in (0,1))
assert not (p/'campaign.metadata.lock').exists()
print('CROSS_NODE_LOCK_PASS', json.dumps(s, sort_keys=True))
PY
  exit 0
fi
ECG_PROBE_WORKER="${2:?worker index}"
export ECG_PROBE_WORKER CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
exec > >(tee -a "$ECG_LOCK_PROBE_DIR/node_$(hostname -s)_worker_${ECG_PROBE_WORKER}_job_${SLURM_JOB_ID}_step_${SLURM_STEP_ID}.log") 2>&1
trap 'rc=$?; printf "END_UTC=%s NODE=%s WORKER=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_PROBE_WORKER" "$rc"' EXIT
printf 'START_UTC=%s NODE=%s WORKER=%s JOB=%s STEP=%s RESOURCES=1CPU_0GPU\n' "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_PROBE_WORKER" "$SLURM_JOB_ID" "$SLURM_STEP_ID"
sha256sum hypersearch_bench/sequential_search.py "$ECG_PROBE_SCRIPT"
"$ECG_PYTHON" - <<'PY'
import importlib.util, os, socket, sys, time
from pathlib import Path
spec=importlib.util.spec_from_file_location('search', 'hypersearch_bench/sequential_search.py')
s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
p=Path(os.environ['ECG_LOCK_PROBE_DIR']); index=os.environ['ECG_PROBE_WORKER']
print('ENVIRONMENT', sys.version, 'HOST', socket.gethostname(), flush=True)
(p/('ready_'+index)).touch()
deadline=time.monotonic()+45
while not all((p/('ready_'+str(i))).exists() for i in (0,1)):
    if time.monotonic() >= deadline: raise TimeoutError('Peer probe did not start')
    time.sleep(.05)
for i in range(20):
    with s.locked(p):
        state=s.read(p/'counter.json') if (p/'counter.json').exists() else {'total':0,'workers':{}}
        worker=state['workers'].setdefault(index, {'hostname':socket.gethostname(),'updates':0})
        time.sleep(.01)
        state['total']+=1; worker['updates']+=1
        s.write(p/'counter.json',state)
    time.sleep(.01)
(p/('completed_'+index)).touch()
print('WORKER_PASS', index, flush=True)
PY
