#!/usr/bin/env bash
#SBATCH --job-name=ecg-subgroup-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
# Local: PYTHON_BIN=/path/to/python bash subgroup_analysis/run_analysis.slurm
# Slurm: sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION subgroup_analysis/run_analysis.slurm
# Input: fixed V2 caches + metadata/labels; output: subgroup_analysis/{results,figures,logs}.
# No GPU, waveform loading, training or inference. Override metadata paths with CLI flags.
set -Eeuo pipefail
if [[ -n "${ECG_PROJECT_ROOT:-}" ]]; then
  TASK_PROJECT="$ECG_PROJECT_ROOT"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/subgroup_analysis/analyze.py" ]]; then
  TASK_PROJECT="$SLURM_SUBMIT_DIR"
else
  TASK_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
[[ -f "$TASK_PROJECT/subgroup_analysis/analyze.py" ]] || {
  printf 'Cannot find subgroup_analysis/analyze.py under project root: %s. Set ECG_PROJECT_ROOT to the project directory.\n' "$TASK_PROJECT" >&2
  exit 2
}
TASK_PROJECT="$(cd "$TASK_PROJECT" && pwd)"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$TASK_DIR/logs/matplotlib_cache"
mkdir -p "$TASK_DIR/logs" "$MPLCONFIGDIR"
run_analysis() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$(hostname)" "$$"
  printf 'INPUT=frozen_V2_prediction_caches_and_metadata OUTPUT=%s\nCOMMAND=' "$TASK_DIR"
  printf '%q ' "$TASK_PYTHON" "$TASK_DIR/analyze.py" "$@"
  printf '\n'
  "$TASK_PYTHON" -c 'import hashlib,pathlib,sys; print(sys.version); [print("SOURCE_SHA256",hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(),p) for p in sys.argv[1:]]' "$TASK_DIR/analyze.py" "$TASK_DIR/run_analysis.slurm" "$TASK_DIR/PLAN.md"
  "$TASK_PYTHON" -u "$TASK_DIR/analyze.py" "$@"
)
run_analysis "$@" 2>&1 | tee -a "$TASK_DIR/logs/analysis_${TASK_STAMP}.log"
