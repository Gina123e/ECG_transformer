#!/usr/bin/env bash
#SBATCH --job-name=ecg_v2_search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --propagate=NONE
# One GPU / 8 CPUs per worker. Supply the site's one-GPU account/partition
# reservation when submitting; existing-allocation launches reuse its GPU.
# Inputs: frozen campaign/configs + training/validation data referenced there.
# Outputs: hypersearch_bench/campaigns/<campaign>, model/runs, and both log dirs.
# Existing idle GPU allocation (run worker 1 on a different idle allocation):
# ECG_PROJECT_ROOT=/path/to/project ECG_PYTHON=/path/to/env/bin/python \
# ECG_ACCOUNT=ACCOUNT ECG_PARTITION=GPU_PARTITION \
#   bash hypersearch_bench/search.slurm --on-allocation JOB worker \
#     --campaign hypersearch_bench/campaigns/main_v2_optimizer_search --worker-index 0
# Standalone: sbatch --account=ACCOUNT --partition=GPU_PARTITION \
#   hypersearch_bench/search.slurm worker --campaign CAMPAIGN --worker-index 0
# The worker calls model/train.slurm in the current compute step, without srun.
set -Eeuo pipefail
ECG_ARGS=("$@")
if [[ -z "${ECG_PROJECT_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/hypersearch_bench/search.py" ]]; then
    ECG_PROJECT_ROOT="$SLURM_SUBMIT_DIR"
  else
    ECG_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
[[ -f "$ECG_PROJECT_ROOT/hypersearch_bench/search.py" && -f "$ECG_PROJECT_ROOT/model/train.py" ]] || {
  echo 'Set ECG_PROJECT_ROOT to the repository root containing search.py and model/train.py' >&2
  exit 2
}
ECG_SCRIPT="$ECG_PROJECT_ROOT/hypersearch_bench/search.slurm"
ECG_PYTHON="${ECG_PYTHON:-python3}"
ECG_ACCOUNT="${ECG_ACCOUNT:-}"
ECG_PARTITION="${ECG_PARTITION:-}"
export ECG_PROJECT_ROOT ECG_PYTHON ECG_ACCOUNT ECG_PARTITION
ECG_MODE=compute
ECG_ALLOCATION=
if [[ "${1:-}" == --on-allocation || "${1:-}" == --launch-on-allocation ]]; then
  ECG_MODE="$1"
  ECG_ALLOCATION="${2:-}"
fi
mkdir -p "$ECG_PROJECT_ROOT/hypersearch_bench/logs" "$ECG_PROJECT_ROOT/model/logs"
ECG_LOG="$ECG_PROJECT_ROOT/hypersearch_bench/logs/search_${ECG_MODE#--}_${ECG_ALLOCATION:-${SLURM_JOB_ID:-local}}_${SLURM_STEP_ID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$ECG_LOG") 2>&1
trap 'ECG_RC=$?; printf "END_UTC=%s EXIT_STATUS=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_RC" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"; exit "$ECG_RC"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s HOST=%s MODE=%s ALLOCATION=%s JOB_ID=%s STEP_ID=%s\n' \
  "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_MODE" "${ECG_ALLOCATION:-unset}" \
  "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"
printf 'COMMAND='; printf '%q ' bash "$ECG_SCRIPT" "${ECG_ARGS[@]}"; printf '\n'
printf 'PROJECT_ROOT=%s PYTHON=%s ACCOUNT=%s PARTITION=%s LOG=%s\n' \
  "$ECG_PROJECT_ROOT" "$ECG_PYTHON" "${ECG_ACCOUNT:-inherited}" "${ECG_PARTITION:-inherited}" "$ECG_LOG"
printf 'EXPECTED_RESOURCES=1_GPU_8_CPUs_12hours BASH_VERSION=%s\n' "$BASH_VERSION"
if [[ "$ECG_MODE" != compute ]]; then
  [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ ]] || { echo 'A numeric allocation ID is required' >&2; exit 2; }
  shift 2
fi
[[ "${1:-}" == worker ]] || { echo 'Expected: worker --campaign CAMPAIGN --worker-index N' >&2; exit 2; }
cd "$ECG_PROJECT_ROOT"
sha256sum hypersearch_bench/search.py hypersearch_bench/search.slurm \
  model/train.py model/train.slurm model/common/protocol.py \
  model/architectures/main_model_v2.py model/configs/main_v2.yaml

if [[ "$ECG_MODE" != compute ]]; then
  [[ "$(squeue -h -j "$ECG_ALLOCATION" -o '%T')" == RUNNING ]] || {
    echo 'Allocation is not running' >&2; exit 2;
  }
  ECG_NODE="$(squeue -h -j "$ECG_ALLOCATION" -o '%N')"
  [[ -n "$ECG_NODE" && "$ECG_NODE" != *','* && "$ECG_NODE" != *'['* && "$ECG_NODE" != *$'\n'* ]] || {
    printf 'Expected one compute node, got: %s\n' "$ECG_NODE" >&2; exit 2;
  }
  ECG_ACTIVE="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/ {print}')"
  [[ -z "$ECG_ACTIVE" ]] || { printf 'Allocation has active steps: %s\n' "$ECG_ACTIVE" >&2; exit 2; }
  if [[ "$ECG_MODE" == --on-allocation ]]; then
    ECG_SESSION="ecg_v2_search_${ECG_ALLOCATION}"
    if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then
      echo 'Existing search launcher; inspect it instead of duplicating' >&2
      exit 2
    fi
    printf -v ECG_LAUNCH '%q ' env "ECG_PROJECT_ROOT=$ECG_PROJECT_ROOT" "ECG_PYTHON=$ECG_PYTHON" \
      "ECG_ACCOUNT=$ECG_ACCOUNT" "ECG_PARTITION=$ECG_PARTITION" \
      bash "$ECG_SCRIPT" --launch-on-allocation "$ECG_ALLOCATION" "$@"
    tmux new-session -d -s "$ECG_SESSION" "$ECG_LAUNCH"
    printf 'QUEUED_UTC=%s TMUX=%s ALLOCATION=%s NODE=%s\n' \
      "$(date -u +%FT%TZ)" "$ECG_SESSION" "$ECG_ALLOCATION" "$ECG_NODE"
    exit 0
  fi
  # Same lock as model/train.slurm: search and individual-training launchers
  # cannot independently claim this allocation while the search step is alive.
  exec 8> "$ECG_PROJECT_ROOT/model/logs/allocation_${ECG_ALLOCATION}.lock"
  flock -n 8 || { echo 'Another ECG launcher owns this allocation' >&2; exit 2; }
  # Recheck after acquiring the shared lock, closing the launch-time race.
  ECG_ACTIVE="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/ {print}')"
  [[ -z "$ECG_ACTIVE" ]] || { printf 'Allocation acquired active steps: %s\n' "$ECG_ACTIVE" >&2; exit 2; }
  ECG_SRUN=(srun --jobid="$ECG_ALLOCATION" --nodelist="$ECG_NODE" --nodes=1 --ntasks=1 \
    --cpus-per-task=8 --exact --time=12:00:00 --job-name=ecg_v2_search --chdir="$ECG_PROJECT_ROOT")
  [[ -z "$ECG_ACCOUNT" ]] || ECG_SRUN+=(--account="$ECG_ACCOUNT")
  [[ -z "$ECG_PARTITION" ]] || ECG_SRUN+=(--partition="$ECG_PARTITION")
  ECG_SRUN+=(bash "$ECG_SCRIPT" "$@")
  printf 'SRUN='; printf '%q ' "${ECG_SRUN[@]}"; printf '\n'
  "${ECG_SRUN[@]}"
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || {
  echo 'Search requires allocated GPU resources; use Slurm' >&2; exit 2;
}
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || {
  echo 'Refusing login-node compute' >&2; exit 2;
}
[[ "${SLURM_CPUS_PER_TASK:-8}" == 8 ]] || { echo 'Search protocol requires 8 CPUs' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'THREADS=8 OPENBLAS_THREADS=1 NUMEXPR_THREADS=1 CUBLAS_WORKSPACE_CONFIG=%s CUDA_VISIBLE_DEVICES=%s\n' \
  "$CUBLAS_WORKSPACE_CONFIG" "${CUDA_VISIBLE_DEVICES:-unset}"
"$ECG_PYTHON" --version
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
"$ECG_PYTHON" - <<'PY'
import platform
import sys
import numpy
import torch
print(f"ENVIRONMENT={platform.platform()} PYTHON_EXECUTABLE={sys.executable}")
print(f"NUMPY={numpy.__version__} TORCH={torch.__version__} CUDA_RUNTIME={torch.version.cuda}")
print(f"CUDA_DEVICE_COUNT={torch.cuda.device_count()} CUDA_AVAILABLE={torch.cuda.is_available()}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Each search worker requires exactly one visible allocated GPU")
if not torch.cuda.is_bf16_supported():
    raise RuntimeError("The locked search protocol requires CUDA BF16 support")
print("PRECISION=bf16 BF16_SUPPORTED=True")
PY
ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_PROJECT_ROOT/hypersearch_bench/search.py" "$@")
printf 'PYTHON_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}"; printf '\n'
"${ECG_COMMAND[@]}"
