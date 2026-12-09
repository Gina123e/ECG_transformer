#!/usr/bin/env bash
# Presentation-only table rendering: 1 CPU, suggested 4 GB / 10 min, no GPU.
# Inputs: audited subgroup_analysis/results/table{1,2}_*.csv + frozen manifests.
# Outputs: figures/table{1,2}_*_paper.{png,pdf}, external captions and manifest.
# Python 3.9+, Matplotlib; Times New Roman font (recorded font SHA256).
# HPO_TABLE_FONT_FAMILY can explicitly select another installed serif font;
# use DejaVu Serif with Matplotlib on a host without Times New Roman.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$TASK_DIR/logs/matplotlib_cache"
mkdir -p "$TASK_DIR/logs" "$TASK_DIR/figures" "$MPLCONFIGDIR"
run_tables() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-none_local}" "$(hostname)" "$$"
  printf 'COMMAND='; printf '%q ' "$TASK_PYTHON" "$TASK_DIR/render_hyperparameter_tables.py"; printf '\n'
  "$TASK_PYTHON" --version
  shasum -a 256 "$TASK_DIR/render_hyperparameter_tables.py" "$TASK_DIR/run_hyperparameter_paper_tables.sh"
  "$TASK_PYTHON" -u "$TASK_DIR/render_hyperparameter_tables.py"
)
run_tables "$@" 2>&1 | tee -a "$TASK_DIR/logs/hyperparameter_paper_tables_${TASK_STAMP}.log"
