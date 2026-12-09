#!/usr/bin/env bash
#SBATCH --job-name=hypo1-gradcam
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
# On TACC gpu-a100-small, one node supplies one A100; do not request an unsupported GPU GRES.
# On other clusters, add the site-specific GPU request to sbatch explicitly.
# Submit from hypo1_ablation with HYPO1_PROJECT_ROOT set; account/partition are cluster-specific.
# Required for run: --data-dir /frozen/data --output /new/run/path.
# Python must have the original training environment plus scipy and matplotlib.
set -Eeuo pipefail
if [[ -n "${HYPO1_PROJECT_ROOT:-}" ]]; then
  GRADCAM_ROOT="$HYPO1_PROJECT_ROOT"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/gradcam/gradcam.py" ]]; then
  GRADCAM_ROOT="$SLURM_SUBMIT_DIR"
else
  GRADCAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
[[ -f "$GRADCAM_ROOT/gradcam/gradcam.py" ]] || { echo 'Set HYPO1_PROJECT_ROOT to hypo1_ablation'; exit 2; }
GRADCAM_PYTHON="${HYPO1_PYTHON:-python3}"
mkdir -p "$GRADCAM_ROOT/gradcam/logs"
GRADCAM_LOG="$GRADCAM_ROOT/gradcam/logs/command_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${TMPDIR:-/tmp}/hypo1-gradcam-mpl-${SLURM_JOB_ID:-local}-$$"
unset PYTHONPATH PYTHONHOME
set +e
{
  printf 'START_UTC=%s HOST=%s JOB_ID=%s STEP_ID=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}"
  printf 'COMMAND='; printf '%q ' "$GRADCAM_PYTHON" "$GRADCAM_ROOT/gradcam/gradcam.py" "$@"; printf '\n'
  "$GRADCAM_PYTHON" -u "$GRADCAM_ROOT/gradcam/gradcam.py" "$@"
  GRADCAM_RC=$?
  printf 'END_UTC=%s EXIT_STATUS=%s\n' "$(date -u +%FT%TZ)" "$GRADCAM_RC"
  exit "$GRADCAM_RC"
} 2>&1 | tee "$GRADCAM_LOG"
GRADCAM_STATUS=("${PIPESTATUS[@]}")
set -e
[[ "${GRADCAM_STATUS[0]}" == 0 ]] || exit "${GRADCAM_STATUS[0]}"
exit "${GRADCAM_STATUS[1]}"
