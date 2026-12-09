#!/usr/bin/env bash
# Fixed-checkpoint sensitivity only. Resources: 1 allocated A100, 8 CPUs, ~20 GB RAM, 30 min.
# Inputs: best V2 epoch11, frozen three-cohort metadata, normalized500Hz ECGs.
# Output: baseline_bench/comparisons/main_v2_ablation_v1/sensitivity (maps, statistics, figures, provenance).
# Existing idle allocation: bash baseline_bench/run_patch_sensitivity.sh launch ALLOCATION NODE
set -Eeuo pipefail
ECG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ECG_ROOT"
ECG_PYTHON="${ECG_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
ECG_OUT="$ECG_ROOT/baseline_bench/comparisons/main_v2_ablation_v1/sensitivity"
if [[ "${1:-}" == launch ]]; then
  ECG_JOB="${2:?Allocation required}"; ECG_NODE="${3:?Node required}"
  [[ "$ECG_JOB" =~ ^[0-9]+$ && "$ECG_NODE" =~ ^v[0-9]+-[0-9]+$ ]] || exit 2
  [[ "$(squeue -h -j "$ECG_JOB" -o '%T|%N')" == "RUNNING|$ECG_NODE" ]] || exit 2
  [[ -z "$(squeue --steps -h -j "$ECG_JOB" -o '%i' | awk '/\.[0-9]+$/')" ]] || { echo 'Active step exists'; exit 2; }
  mkdir -p "$ECG_OUT"
  # Exclusive receipt; pending/unknown must be investigated, never deleted for blind retry.
  (set -o noclobber; printf 'TIME_CHICAGO=%s\nJOB=%s\nNODE=%s\n' "$(TZ=America/Chicago date -Iseconds)" "$ECG_JOB" "$ECG_NODE" > "$ECG_OUT/submission.receipt")
  printf -v ECG_CMD '%q ' bash "$ECG_ROOT/baseline_bench/run_patch_sensitivity.sh" step "$ECG_JOB" "$ECG_NODE"
  tmux new-session -d -s "ecg_patch_sensitivity_${ECG_JOB}" "$ECG_CMD"
  echo "LAUNCH_ACCEPTED JOB=$ECG_JOB NODE=$ECG_NODE"; exit 0
fi
mkdir -p "$ECG_OUT"
if [[ "${1:-}" == step ]]; then
  exec > >(tee -a "$ECG_OUT/launcher.log") 2>&1
  trap 'ECG_RC=$?; printf "END_CHICAGO=%s EXIT=%s\n" "$(TZ=America/Chicago date -Iseconds)" "$ECG_RC"' EXIT
  ECG_ARGS=(srun --jobid="$2" --nodelist="$3" --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=00:30:00 --job-name=ecg_sensitivity --chdir="$ECG_ROOT" --account=MCB25081 --partition=gpu-a100-small bash "$ECG_ROOT/baseline_bench/run_patch_sensitivity.sh" compute)
  printf 'COMMAND=';printf '%q ' "${ECG_ARGS[@]}";printf '\n'
  "${ECG_ARGS[@]}";exit 0
fi
[[ "${1:-}" == compute && -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use launch ALLOCATION NODE or compute inside Slurm';exit 2; }
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || { echo 'Refusing login-node compute';exit 2; }
[[ "${SLURM_CPUS_PER_TASK:-0}" == 8 ]] || exit 2
exec > >(tee -a "$ECG_OUT/console.log") 2>&1
trap 'ECG_RC=$?; printf "END_CHICAGO=%s EXIT=%s JOB=%s STEP=%s\n" "$(TZ=America/Chicago date -Iseconds)" "$ECG_RC" "$SLURM_JOB_ID" "$SLURM_STEP_ID"' EXIT
printf 'START_CHICAGO=%s JOB=%s STEP=%s HOST=%s\n' "$(TZ=America/Chicago date -Iseconds)" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$(hostname)"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum baseline_bench/patch_sensitivity.py baseline_bench/run_patch_sensitivity.sh
"$ECG_PYTHON" --version
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
printf 'COMMAND=%q -u baseline_bench/patch_sensitivity.py analyze --batch-size 32\n' "$ECG_PYTHON"
"$ECG_PYTHON" -u baseline_bench/patch_sensitivity.py analyze --batch-size 32
