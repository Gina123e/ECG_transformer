#!/usr/bin/env bash
# Resources: 1 CPU, 4 GB RAM, 10 min/stage, no GPU.
# Python >=3.9 with NumPy; Matplotlib for render. Reuse existing environment.
# Inputs: frozen record_features/distributions plus metadata; extraction reads
# four examples; cohort-moments streams all 2,528 CD records (about 607 MB).
# Outputs: subgroup_analysis/{results,figures,logs}; no full-array memory mapping.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$TASK_DIR/logs/matplotlib_cache"
mkdir -p "$TASK_DIR/logs" "$MPLCONFIGDIR"
run_cd_waveforms() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$(hostname)" "$$"
  printf 'COMMAND='; printf '%q ' "$TASK_PYTHON" "$TASK_DIR/compare_cd_waveforms.py" "$@"; printf '\n'
  "$TASK_PYTHON" - "$TASK_DIR" <<'PY'
import hashlib,sys
from pathlib import Path
p=Path(sys.argv[1])
for n in ['compare_cd_waveforms.py','run_cd_waveforms.sh']:
 print('SOURCE_SHA256',n,hashlib.sha256((p/n).read_bytes()).hexdigest())
PY
  "$TASK_PYTHON" -u "$TASK_DIR/compare_cd_waveforms.py" "$@"
)
run_cd_waveforms "$@" 2>&1 | tee -a "$TASK_DIR/logs/cd_waveforms_${1:-missing}_${TASK_STAMP}.log"
