#!/usr/bin/env bash
#SBATCH --job-name=ecg_synthetic_tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:09:00
# Synthetic CPU-only regressions. No ECG data, experiment training, or GPU work.
# sbatch --account=ACCOUNT --partition=CPU_PARTITION tests/validate.slurm
# Optional first argument selects a unittest filename pattern, e.g.
# bash tests/validate.slurm test_main_model_v2.py (default: test_*.py).
# Existing allocation with a spare CPU:
# srun --jobid=JOB --exact --nodes=1 --ntasks=1 --cpus-per-task=1 \
#   --time=00:09:00 env ECG_PROJECT_ROOT=/path/to/repo ECG_PYTHON=/path/to/python \
#   bash /path/to/repo/tests/validate.slurm
set -euo pipefail
if [[ -n "${ECG_PROJECT_ROOT:-}" ]]; then
  ECG_TEST_ROOT="$ECG_PROJECT_ROOT"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/tests/test_training.py" ]]; then
  ECG_TEST_ROOT="$SLURM_SUBMIT_DIR"
else
  ECG_TEST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
[[ -f "$ECG_TEST_ROOT/tests/test_training.py" && -f "$ECG_TEST_ROOT/model/train.py" ]] || {
  echo 'Set ECG_PROJECT_ROOT to the repository root containing tests/ and model/.' >&2
  exit 2
}
ECG_PYTHON="${ECG_PYTHON:-python3}"
ECG_TEST_ROOT="$(cd "$ECG_TEST_ROOT" && pwd)"
ECG_VALIDATION_DIR="${ECG_VALIDATION_DIR:-$ECG_TEST_ROOT/model/reports/validation}"
mkdir -p "$ECG_VALIDATION_DIR"
ECG_TEST_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-none}_$$"
ECG_TEST_LOG="$ECG_VALIDATION_DIR/synthetic_${ECG_TEST_STAMP}.log"
if [[ "${ECG_TEST_LOG_ACTIVE:-0}" != 1 ]]; then
  set +e
  ECG_TEST_LOG_ACTIVE=1 ECG_TEST_LOG_FILE="$ECG_TEST_LOG" \
    bash "$ECG_TEST_ROOT/tests/validate.slurm" "$@" 2>&1 | tee -a "$ECG_TEST_LOG"
  ECG_TEST_PIPE_STATUS=("${PIPESTATUS[@]}")
  [[ "${ECG_TEST_PIPE_STATUS[0]}" == 0 ]] || exit "${ECG_TEST_PIPE_STATUS[0]}"
  exit "${ECG_TEST_PIPE_STATUS[1]}"
fi
ECG_TEST_LOG="$ECG_TEST_LOG_FILE"
trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=$rc JOB_ID=${SLURM_JOB_ID:-local} STEP_ID=${SLURM_STEP_ID:-none}"' EXIT
echo "START_UTC=$(date -u +%FT%TZ) HOST=$(hostname) JOB_ID=${SLURM_JOB_ID:-local} STEP_ID=${SLURM_STEP_ID:-none}"
echo "RESOURCES=1 CPU; GPU=0; threads=1; time_limit=9min; synthetic fixtures only"
echo "PROJECT_ROOT=$ECG_TEST_ROOT PYTHON=$ECG_PYTHON LOG=$ECG_TEST_LOG"
printf 'WRAPPER_COMMAND='; printf '%q ' bash "$ECG_TEST_ROOT/tests/validate.slurm" "$@"; printf '\n'
[[ "${SLURM_CPUS_PER_TASK:-1}" == 1 ]] || { echo 'This validation requires exactly one CPU.' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1 ECG_TORCH_TESTS=1 ECG_TEST_DEVICE=cpu ECG_TEST_THREADS=1
cd "$ECG_TEST_ROOT"
"$ECG_PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import numpy
import sklearn
import torch

root = Path.cwd()
environment = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                   numpy=numpy.__version__, sklearn=sklearn.__version__,
                   cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                   cpu_threads=torch.get_num_threads(),
                   resources={key: value for key, value in os.environ.items()
                              if key in ('SLURM_JOB_ID', 'SLURM_STEP_ID', 'SLURM_CPUS_PER_TASK',
                                         'SLURM_NODELIST', 'SLURM_JOB_PARTITION', 'CUDA_VISIBLE_DEVICES',
                                         'ECG_TEST_DEVICE', 'ECG_TEST_THREADS', 'OMP_NUM_THREADS')})
print('ENVIRONMENT=' + json.dumps(environment, sort_keys=True))
assert not environment['cuda_available'], 'CPU validation must not expose a GPU'
assert environment['cpu_threads'] == 1, 'CPU thread limit was not applied'
revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
print('GIT_REVISION=' + (revision.stdout.strip() if revision.returncode == 0 else 'unavailable; file SHA256 below is authoritative'))
files = [root / 'tests/validate.slurm',
         root / 'model/train.py', root / 'model/common/protocol.py']
files += sorted((root / 'tests/fixtures').glob('*.py'))
files += sorted((root / 'model/architectures').glob('*.py'))
files += sorted((root / 'model/configs').rglob('*.yaml'))
files += sorted((root / 'tests').glob('test_*.py'))
for path in files:
    print('SHA256=' + hashlib.sha256(path.read_bytes()).hexdigest() + ' FILE=' + str(path.relative_to(root)))
PY
ECG_TEST_COMMAND=("$ECG_PYTHON" -m unittest discover -s tests -p "${1:-test_*.py}" -v)
printf 'TEST_COMMAND='; printf '%q ' "${ECG_TEST_COMMAND[@]}"; printf '\n'
"${ECG_TEST_COMMAND[@]}"
