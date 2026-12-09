#!/usr/bin/env bash
# Read-only input audit/report: 1 CPU, 4 GB RAM, 10 minutes; no GPU.
# Environment: Python >=3.9 standard library; optional --figures requires NumPy
# and Matplotlib. Inputs: frozen results, diagnosis metadata and archived audits.
# Outputs: FAILURE_CAUSES.md, LABEL_DIFFERENCES.md, results/*reassessment.json,
# results/label_differences_figure_data.json, and optional figure 13 PNG/PDF/SVG.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TASK_DIR/logs"
run_failure_causes() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$(hostname)" "$$"
  printf 'COMMAND='
  printf '%q ' "$TASK_PYTHON" "$TASK_DIR/reassess_failure_causes.py" "$@"
  printf '\n'
  "$TASK_PYTHON" - "$TASK_DIR" "$@" <<'PY'
import hashlib,platform,sys
from pathlib import Path
p=Path(sys.argv[1]);print('PYTHON',sys.version,'PLATFORM',platform.platform())
print('OPTIONAL_FIGURES', '--figures' in sys.argv[2:])
if '--figures' in sys.argv[2:]:
 from importlib.metadata import version
 for package in ['numpy','matplotlib']: print('PACKAGE_VERSION',package,version(package))
for n in ['reassess_failure_causes.py','run_failure_causes.sh']:
 print('SOURCE_SHA256',n,hashlib.sha256((p/n).read_bytes()).hexdigest())
PY
  "$TASK_PYTHON" -u "$TASK_DIR/reassess_failure_causes.py" "$@"
)
run_failure_causes "$@" 2>&1 | tee -a "$TASK_DIR/logs/failure_cause_reassessment_${TASK_STAMP}.log"
