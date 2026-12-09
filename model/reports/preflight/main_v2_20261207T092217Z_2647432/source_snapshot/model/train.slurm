#!/usr/bin/env bash
#SBATCH --job-name=ecg_matched
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --propagate=NONE
# One GPU / 8 CPUs. Supply site account/partition/GPU reservation when submitting.
# Inputs: explicit train.py mode/config/data/labels; outputs: model/runs + model/logs.
# sbatch --account=ACCOUNT --partition=GPU_PARTITION model/train.slurm train ...
# Existing idle allocation: ECG_ACCOUNT=... ECG_PARTITION=... ECG_PYTHON=... \
#   bash model/train.slurm --on-allocation JOB train --config ... --seeds 42 43 44 ...
set -Eeuo pipefail
ECG_ARGS=("$@")
if [[ -z "${ECG_PROJECT_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/model/train.py" ]]; then
    ECG_PROJECT_ROOT="$SLURM_SUBMIT_DIR"
  else
    ECG_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
[[ -f "$ECG_PROJECT_ROOT/model/train.py" ]] || { echo 'Set ECG_PROJECT_ROOT to the repository root'; exit 2; }
ECG_SCRIPT="$ECG_PROJECT_ROOT/model/train.slurm"
ECG_PYTHON="${ECG_PYTHON:-python3}"
ECG_MODE=compute
ECG_ALLOCATION=
if [[ "${1:-}" == --on-allocation || "${1:-}" == --launch-on-allocation ]]; then
  ECG_MODE="$1"; ECG_ALLOCATION="${2:?allocation ID required}"; shift 2
  [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ ]] || exit 2
fi
mkdir -p "$ECG_PROJECT_ROOT/model/logs"
ECG_LOG="$ECG_PROJECT_ROOT/model/logs/${ECG_MODE#--}_${ECG_ALLOCATION:-${SLURM_JOB_ID:-local}}_${SLURM_STEP_ID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$ECG_LOG") 2>&1
trap 'ECG_RC=$?; printf "END_UTC=%s EXIT_STATUS=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_RC" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"; exit "$ECG_RC"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s HOST=%s MODE=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_MODE"
printf 'COMMAND='; printf '%q ' bash "$ECG_SCRIPT" "${ECG_ARGS[@]}"; printf '\n'
if [[ "$ECG_MODE" != compute ]]; then
  [[ "$(squeue -h -j "$ECG_ALLOCATION" -o '%T')" == RUNNING ]] || { echo 'Allocation not running'; exit 2; }
  ECG_NODE="$(squeue -h -j "$ECG_ALLOCATION" -o '%N')"
  ECG_ACTIVE="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/ {print}')"
  [[ -z "$ECG_ACTIVE" ]] || { printf 'Allocation has active steps: %s\n' "$ECG_ACTIVE"; exit 2; }
  if [[ "$ECG_MODE" == --on-allocation ]]; then
    ECG_SESSION="ecg_matched_${ECG_ALLOCATION}"
    if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then echo 'Existing launcher; inspect instead of duplicating'; exit 2; fi
    printf -v ECG_LAUNCH '%q ' env "ECG_PROJECT_ROOT=$ECG_PROJECT_ROOT" "ECG_PYTHON=$ECG_PYTHON" \
      "ECG_ACCOUNT=${ECG_ACCOUNT:-}" "ECG_PARTITION=${ECG_PARTITION:-}" bash "$ECG_SCRIPT" --launch-on-allocation "$ECG_ALLOCATION" "$@"
    tmux new-session -d -s "$ECG_SESSION" "$ECG_LAUNCH"
    printf 'QUEUED_UTC=%s TMUX=%s ALLOCATION=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$ECG_SESSION" "$ECG_ALLOCATION" "$ECG_NODE"
    exit 0
  fi
  exec 8> "$ECG_PROJECT_ROOT/model/logs/allocation_${ECG_ALLOCATION}.lock"
  flock -n 8 || { echo 'Another ECG launcher owns this allocation'; exit 2; }
  ECG_SRUN=(srun --jobid="$ECG_ALLOCATION" --nodelist="$ECG_NODE" --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=12:00:00 --job-name=ecg_matched --chdir="$ECG_PROJECT_ROOT")
  [[ -z "${ECG_ACCOUNT:-}" ]] || ECG_SRUN+=(--account="$ECG_ACCOUNT")
  [[ -z "${ECG_PARTITION:-}" ]] || ECG_SRUN+=(--partition="$ECG_PARTITION")
  ECG_SRUN+=(bash "$ECG_SCRIPT" "$@")
  printf 'SRUN='; printf '%q ' "${ECG_SRUN[@]}"; printf '\n'
  "${ECG_SRUN[@]}"
  exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Training/preflight requires allocated GPU resources; use Slurm'; exit 2; }
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || { echo 'Refusing login-node compute'; exit 2; }
[[ "${SLURM_CPUS_PER_TASK:-8}" == 8 ]] || { echo 'Matched protocol requires 8 CPUs'; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$ECG_PROJECT_ROOT"
"$ECG_PYTHON" --version
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
sha256sum model/train.py model/train.slurm model/common/protocol.py
ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_PROJECT_ROOT/model/train.py" "$@")
printf 'PYTHON_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}"; printf '\n'
"${ECG_COMMAND[@]}"
