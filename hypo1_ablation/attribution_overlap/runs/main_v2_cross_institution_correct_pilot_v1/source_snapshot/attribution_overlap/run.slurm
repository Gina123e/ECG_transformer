#!/usr/bin/env bash
#SBATCH --job-name=ecg-ig-overlap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
# TACC gpu-a100-small supplies one A100/node; no unsupported GPU GRES or mem flag.
# Inputs: frozen hypo1 bundle, external normalized ECGs; no training.
# Outputs: new attribution_overlap/runs/RUN_ID plus command/error logs.
set -Eeuo pipefail
IG_ROOT="${HYPO1_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
IG_PYTHON="${HYPO1_PYTHON:-python3}"
[[ -f "$IG_ROOT/attribution_overlap/analyze.py" ]] || { echo 'Set HYPO1_PROJECT_ROOT to hypo1_ablation'; exit 2; }
mkdir -p "$IG_ROOT/attribution_overlap/logs"
IG_LOG="$IG_ROOT/attribution_overlap/logs/command_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ecg-ig-mpl-${SLURM_JOB_ID:-local}-$$"
unset PYTHONPATH PYTHONHOME
set +e
{
  printf 'START_UTC=%s HOST=%s JOB_ID=%s STEP_ID=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}"
  printf 'COMMAND='; printf '%q ' "$IG_PYTHON" "$IG_ROOT/attribution_overlap/analyze.py" "$@"; printf '\n'
  "$IG_PYTHON" -u "$IG_ROOT/attribution_overlap/analyze.py" "$@"
  IG_RC=$?
  printf 'END_UTC=%s EXIT_STATUS=%s\n' "$(date -u +%FT%TZ)" "$IG_RC"
  exit "$IG_RC"
} 2>&1 | tee "$IG_LOG"
IG_STATUS=("${PIPESTATUS[@]}")
set -e
[[ "${IG_STATUS[0]}" == 0 ]] || exit "${IG_STATUS[0]}"
exit "${IG_STATUS[1]}"
