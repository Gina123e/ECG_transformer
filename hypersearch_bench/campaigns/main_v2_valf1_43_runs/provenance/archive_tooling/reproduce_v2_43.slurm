#!/usr/bin/env bash
#SBATCH --job-name=ecg_v2_43_archive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --propagate=NONE
# Metadata verification/reporting uses one CPU, standard-library Python, no GPU.
# Replay is opt-in and requires a NEW 3-node allocation, two 8-CPU tasks per node
# sharing one BF16-capable GPU per node. Supply site account/partition/GPU flags.
# Example (this comment does not submit anything):
# ECG_PYTHON=/path/to/training/python sbatch --account=ACCOUNT --partition=GPU \
#   --nodes=3 --ntasks=6 --ntasks-per-node=2 --cpus-per-task=8 --time=12:00:00 \
#   --gpus-per-node=1 hypersearch_bench/reproduce_v2_43.slurm replay \
#   --output-root /absolute/new/replay --data-dir /absolute/normalized-data
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage: reproduce_v2_43.slurm [--project-dir ROOT] [--archive PATH] MODE [ARGS]

Modes (default: verify):
  build | verify | report  Metadata operations; --checkpoints all|available|none.
  plan --output-root ABS  Print the fixed 43-run replay plan; do not train.
  replay --output-root ABS --data-dir ABS
                         Explicit 3-node/6-task Slurm replay, never the default.

PYTHON_BIN selects metadata Python (default python3).
Replay requires ECG_PYTHON or PYTHON_BIN to explicitly select the training Python.
PROJECT_DIR / ECG_PROJECT_ROOT and ECG_V2_ARCHIVE can override default paths.
Existing archived runs are never replay output. No resume or automatic submission.
EOF
}

ECG_REPLAY_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ECG_ORIGINAL_ARGS=("$@")
ECG_PROJECT_ROOT="${PROJECT_DIR:-${ECG_PROJECT_ROOT:-$(cd "$(dirname "$ECG_REPLAY_SCRIPT")/.." && pwd)}}"
ECG_ARCHIVE="${ECG_V2_ARCHIVE:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project-dir) ECG_PROJECT_ROOT="${2:?--project-dir needs a path}"; shift 2 ;;
    --archive) ECG_ARCHIVE="${2:?--archive needs a path}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
ECG_PROJECT_ROOT="$(cd "$ECG_PROJECT_ROOT" && pwd)"
ECG_ARCHIVE="${ECG_ARCHIVE:-$ECG_PROJECT_ROOT/hypersearch_bench/campaigns/main_v2_valf1_43_runs}"
[[ "$ECG_ARCHIVE" = /* ]] || ECG_ARCHIVE="$ECG_PROJECT_ROOT/$ECG_ARCHIVE"
ECG_PROGRAM="$ECG_PROJECT_ROOT/hypersearch_bench/v2_training_archive.py"
ECG_MODE="${1:-verify}"
[[ $# -eq 0 ]] || shift
case "$ECG_MODE" in
  build|verify|report|plan|replay|_worker) ;;
  *) usage >&2; exit 2 ;;
esac
[[ -f "$ECG_PROGRAM" ]] || { printf 'Missing archive program: %s\n' "$ECG_PROGRAM" >&2; exit 2; }

ECG_LOG_DIR="$ECG_PROJECT_ROOT/hypersearch_bench/logs"
mkdir -p "$ECG_LOG_DIR"
ECG_LOG="$ECG_LOG_DIR/v2_43_${ECG_MODE}_${SLURM_JOB_ID:-local}_${SLURM_PROCID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$ECG_LOG") 2>&1
trap 'ECG_RC=$?; printf "END_UTC=%s END_CHICAGO=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$(TZ=America/Chicago date +%FT%T%z)" "$ECG_RC"; exit "$ECG_RC"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s START_CHICAGO=%s MODE=%s HOST=%s JOB=%s STEP=%s\n' \
  "$(date -u +%FT%TZ)" "$(TZ=America/Chicago date +%FT%T%z)" "$ECG_MODE" \
  "$(hostname)" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"
printf 'COMMAND='; printf '%q ' bash "$ECG_REPLAY_SCRIPT" "${ECG_ORIGINAL_ARGS[@]}"; printf '\n'
printf 'PROJECT=%s ARCHIVE=%s LOG=%s\n' "$ECG_PROJECT_ROOT" "$ECG_ARCHIVE" "$ECG_LOG"

if [[ "$ECG_MODE" == replay || "$ECG_MODE" == _worker ]]; then
  [[ -n "${ECG_PYTHON:-${PYTHON_BIN:-}}" ]] || { echo 'Set ECG_PYTHON or PYTHON_BIN explicitly for replay'; exit 2; }
  ECG_RUN_PYTHON="${ECG_PYTHON:-$PYTHON_BIN}"
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
else
  ECG_RUN_PYTHON="${PYTHON_BIN:-python3}"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fi
export PYTHONDONTWRITEBYTECODE=1
"$ECG_RUN_PYTHON" --version
"$ECG_RUN_PYTHON" - "$ECG_REPLAY_SCRIPT" "$ECG_PROGRAM" <<'PY'
import hashlib, platform, sys
from pathlib import Path
print('ENVIRONMENT python=' + sys.version.replace('\n', ' ') + ' platform=' + platform.platform())
for name in sys.argv[1:]:
    print('SOURCE_SHA256', hashlib.sha256(Path(name).read_bytes()).hexdigest(), name)
PY

if [[ "$ECG_MODE" != replay && "$ECG_MODE" != _worker ]]; then
  ECG_COMMAND=("$ECG_RUN_PYTHON" "$ECG_PROGRAM" --project-dir "$ECG_PROJECT_ROOT" --archive "$ECG_ARCHIVE" "$ECG_MODE" "$@")
  printf 'PYTHON_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}"; printf '\n'
  "${ECG_COMMAND[@]}"
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || { echo 'Replay requires a real Slurm compute allocation'; exit 2; }
[[ "${SLURM_CPUS_PER_TASK:-}" == 8 ]] || { echo 'Replay requires 8 CPUs per task'; exit 2; }
[[ "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-}}" == 3 && "${SLURM_NTASKS:-}" == 6 ]] || { echo 'Replay requires exactly 3 nodes and 6 tasks'; exit 2; }
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || { echo 'Refusing replay on a login/nonallocated node'; exit 2; }

ECG_OUTPUT=
ECG_DATA=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root) ECG_OUTPUT="${2:?--output-root needs a path}"; shift 2 ;;
    --data-dir) ECG_DATA="${2:?--data-dir needs a path}"; shift 2 ;;
    *) printf 'Unsupported replay argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ "$ECG_OUTPUT" = /* && "$ECG_DATA" = /* && -d "$ECG_DATA" ]] || { echo 'Replay needs an absolute NEW output root and absolute existing data directory'; exit 2; }

if [[ "$ECG_MODE" == replay ]]; then
  # Verify before reserving a new output root; no model libraries or inference.
  "$ECG_RUN_PYTHON" "$ECG_PROGRAM" --project-dir "$ECG_PROJECT_ROOT" --archive "$ECG_ARCHIVE" verify --checkpoints available
  "$ECG_RUN_PYTHON" - "$ECG_OUTPUT" "$ECG_DATA" "$ECG_ARCHIVE" "$ECG_LOG" "$ECG_RUN_PYTHON" <<'PY'
import datetime as dt, json, os, sys
from pathlib import Path
from zoneinfo import ZoneInfo
output, data, archive, log, python = sys.argv[1:]
target = Path(output)
resolved = target.resolve()
archive_path = Path(archive).resolve()
if resolved == archive_path or archive_path in resolved.parents:
    raise SystemExit('Replay output must be outside the frozen archive')
target.mkdir(exist_ok=False)  # Exclusive reservation: existing/partial runs require inspection.
record = {'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
          'started_at_chicago': dt.datetime.now(ZoneInfo('America/Chicago')).isoformat(),
          'job_id': os.environ['SLURM_JOB_ID'], 'nodes': os.environ['SLURM_JOB_NODELIST'],
          'tasks': 6, 'tasks_per_node': 2, 'cpus_per_task': 8,
          'archive': str(archive_path), 'output_root': str(resolved),
          'data_dir': str(Path(data).resolve()), 'python': python, 'launcher_log': log,
          'purpose': 'fixed 43-candidate replay, not a new adaptive HPO',
          'status': 'reserved'}
with (target / 'replay_launch.json').open('x') as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.write('\n')
PY
  export ECG_PYTHON="$ECG_RUN_PYTHON"
  ECG_COMMAND=(srun --nodes=3 --ntasks=6 --ntasks-per-node=2 --cpus-per-task=8 --cpu-bind=cores \
    bash "$ECG_REPLAY_SCRIPT" --project-dir "$ECG_PROJECT_ROOT" --archive "$ECG_ARCHIVE" _worker \
    --output-root "$ECG_OUTPUT" --data-dir "$ECG_DATA")
else
  [[ "${SLURM_PROCID:-}" =~ ^[0-5]$ && -f "$ECG_OUTPUT/replay_launch.json" ]] || { echo 'Worker requires a reserved replay and task index 0..5'; exit 2; }
  # This imports model libraries only after the real compute-node guards above.
  # Match the frozen trainer's environment isolation; never install or upgrade.
  env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 \
    "$ECG_RUN_PYTHON" - "$ECG_ARCHIVE/protocol.json" <<'PY'
import json, platform, sys
from pathlib import Path
import numpy
import sklearn
import torch
expected = json.loads(Path(sys.argv[1]).read_text())['observed_reference_environment']
observed = {'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': numpy.__version__, 'sklearn': sklearn.__version__,
            'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}
print('REPLAY_ENVIRONMENT_PREFLIGHT', json.dumps({'expected': expected, 'observed': observed}, sort_keys=True), flush=True)
differences = {key: {'expected': expected[key], 'observed': value}
               for key, value in observed.items() if expected[key] != value}
if differences:
    raise SystemExit('Reference training environment mismatch: ' + json.dumps(differences, sort_keys=True))
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('Each replay worker must see the one shared allocated GPU')
if not torch.cuda.is_bf16_supported():
    raise SystemExit('The allocated GPU must support BF16')
print('REPLAY_ENVIRONMENT_PREFLIGHT_PASS gpu=' + torch.cuda.get_device_name(0), flush=True)
PY
  ECG_COMMAND=("$ECG_RUN_PYTHON" "$ECG_PROGRAM" --project-dir "$ECG_PROJECT_ROOT" --archive "$ECG_ARCHIVE" \
    replay-worker --output-root "$ECG_OUTPUT" --data-dir "$ECG_DATA" --worker-index "$SLURM_PROCID" --workers 6)
fi
printf 'REPLAY_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}"; printf '\n'
if "${ECG_COMMAND[@]}"; then ECG_REPLAY_RC=0; else ECG_REPLAY_RC=$?; fi
if [[ "$ECG_MODE" == replay ]]; then
  "$ECG_RUN_PYTHON" - "$ECG_OUTPUT/replay_launch.json" "$ECG_REPLAY_RC" <<'PY'
import datetime as dt, json, os, sys
from pathlib import Path
from zoneinfo import ZoneInfo
path = Path(sys.argv[1])
record = json.loads(path.read_text())
record.update(ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
              ended_at_chicago=dt.datetime.now(ZoneInfo('America/Chicago')).isoformat(),
              launcher_exit_code=int(sys.argv[2]),
              status='completed' if sys.argv[2] == '0' else 'failed')
temporary = path.with_suffix('.json.partial')
with temporary.open('x') as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.write('\n')
os.replace(temporary, path)
PY
fi
exit "$ECG_REPLAY_RC"
