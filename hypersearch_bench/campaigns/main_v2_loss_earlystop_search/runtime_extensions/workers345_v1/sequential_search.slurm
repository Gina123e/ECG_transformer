#!/usr/bin/env bash
#SBATCH --job-name=ecg_v2_full_search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --propagate=NONE
# One allocated BF16-capable GPU and 8 CPUs per worker. A pinned runtime
# extension may add helper2 without replacing either canonical worker.
# Input: frozen V2 sequential campaign, frozen R1 references, folds1-8/train
# and fold9/validation in --data-dir specified during campaign preparation.
# Output: campaign metadata/logs and model/runs/main_v2/<unique config-seed>.
# Supply the site's GPU partition/account/reservation at submission time.
# ECG_PROJECT_ROOT=/path/to/repo ECG_PYTHON=/path/to/env/bin/python \
# ECG_ACCOUNT=ACCOUNT ECG_PARTITION=GPU_PARTITION \
# bash hypersearch_bench/sequential_search.slurm --on-allocation JOB worker \
#   --campaign hypersearch_bench/campaigns/main_v2_sequential_search --worker-index 0
# Run worker1 on a second idle allocation. Reissuing after interruption resumes
# committed checkpoints; completed referenced training is verified and reused.
set -Eeuo pipefail
ECG_ARGS=("$@")
if [[ -z "${ECG_PROJECT_ROOT:-}" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/hypersearch_bench/sequential_search.py" ]]; then
    ECG_PROJECT_ROOT="$SLURM_SUBMIT_DIR"
  else
    ECG_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  fi
fi
ECG_PYTHON="${ECG_PYTHON:-python3}"
ECG_ACCOUNT="${ECG_ACCOUNT:-}"
ECG_PARTITION="${ECG_PARTITION:-}"
ECG_SCHEDULER_SOURCE="${ECG_SCHEDULER_SOURCE:-$ECG_PROJECT_ROOT/hypersearch_bench/sequential_search.py}"
[[ "$ECG_SCHEDULER_SOURCE" == /* ]] || ECG_SCHEDULER_SOURCE="$ECG_PROJECT_ROOT/$ECG_SCHEDULER_SOURCE"
ECG_SCRIPT="${ECG_SCHEDULER_SOURCE%.py}.slurm"
ECG_RUNTIME_EXTENSION="${ECG_RUNTIME_EXTENSION:-}"
ECG_RUNTIME_EXTENSION_SHA256="${ECG_RUNTIME_EXTENSION_SHA256:-}"
ECG_SHARED_ALLOCATION="${ECG_SHARED_ALLOCATION:-0}"
[[ "$ECG_SHARED_ALLOCATION" =~ ^[01]$ ]] || { echo 'Invalid shared-allocation mode'; exit 2; }
[[ -f "$ECG_PROJECT_ROOT/hypersearch_bench/sequential_search.py" ]] || { echo 'Set ECG_PROJECT_ROOT to the repository'; exit 2; }
export ECG_PROJECT_ROOT ECG_PYTHON ECG_ACCOUNT ECG_PARTITION ECG_SCHEDULER_SOURCE ECG_RUNTIME_EXTENSION ECG_RUNTIME_EXTENSION_SHA256 ECG_SHARED_ALLOCATION
ECG_MODE=compute
ECG_ALLOCATION=
if [[ "${1:-}" == --on-allocation || "${1:-}" == --launch-on-allocation ]]; then
  ECG_MODE="$1"; ECG_ALLOCATION="${2:?allocation ID required}"; shift 2
  [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ ]] || exit 2
fi
mkdir -p "$ECG_PROJECT_ROOT/hypersearch_bench/logs" "$ECG_PROJECT_ROOT/model/logs"
ECG_LOG_NODE="$(hostname -s)"
ECG_LOG_WORKER=na
ECG_EXPECT_WORKER=0
ECG_CAMPAIGN=
ECG_EXPECT_CAMPAIGN=0
for ECG_ARGUMENT in "$@"; do
  if [[ "$ECG_EXPECT_WORKER" == 1 ]]; then ECG_LOG_WORKER="$ECG_ARGUMENT"; ECG_EXPECT_WORKER=0; fi
  if [[ "$ECG_EXPECT_CAMPAIGN" == 1 ]]; then ECG_CAMPAIGN="$ECG_ARGUMENT"; ECG_EXPECT_CAMPAIGN=0; fi
  if [[ "$ECG_ARGUMENT" == --worker-index ]]; then ECG_EXPECT_WORKER=1; fi
  if [[ "$ECG_ARGUMENT" == --campaign ]]; then ECG_EXPECT_CAMPAIGN=1; fi
done
[[ "$ECG_LOG_WORKER" =~ ^(0|1|2|3|4|5|na)$ ]] || { echo 'Invalid worker index'; exit 2; }
export ECG_LOG_WORKER
ECG_LOG="$ECG_PROJECT_ROOT/hypersearch_bench/logs/sequential_${ECG_MODE#--}_node_${ECG_LOG_NODE}_worker_${ECG_LOG_WORKER}_job_${ECG_ALLOCATION:-${SLURM_JOB_ID:-local}}_step_${SLURM_STEP_ID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$ECG_LOG") 2>&1
trap 'ECG_RC=$?; printf "END_UTC=%s EXIT_STATUS=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_RC" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"; exit "$ECG_RC"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s HOST=%s WORKER_INDEX=%s MODE=%s JOB_ID=%s STEP_ID=%s LOG=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_LOG_WORKER" "$ECG_MODE" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}" "$ECG_LOG"
printf 'COMMAND='; printf '%q ' bash "$ECG_SCRIPT" "${ECG_ARGS[@]}"; printf '\n'
printf 'RESOURCES=1_GPU_8_CPUs_12hours PROJECT_ROOT=%s PYTHON=%s ACCOUNT=%s PARTITION=%s\n' "$ECG_PROJECT_ROOT" "$ECG_PYTHON" "$ECG_ACCOUNT" "$ECG_PARTITION"
[[ "${1:-}" == worker ]] || { echo 'Expected worker --campaign CAMPAIGN --worker-index N'; exit 2; }
cd "$ECG_PROJECT_ROOT"
sha256sum hypersearch_bench/sequential_search.py hypersearch_bench/sequential_search.slurm model/train.py model/train.slurm model/common/protocol.py model/architectures/main_model_v2.py model/architectures/main_model_v2_search.py
if [[ -n "$ECG_RUNTIME_EXTENSION" ]]; then
  "$ECG_PYTHON" - <<'PY'
import hashlib,json,os,pathlib
root=pathlib.Path(os.environ['ECG_PROJECT_ROOT']).resolve()
resolve=lambda name:(root/name).resolve()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
manifest=resolve(os.environ['ECG_RUNTIME_EXTENSION'])
assert sha(manifest)==os.environ['ECG_RUNTIME_EXTENSION_SHA256'], 'Runtime extension manifest changed or unpinned'
value=json.loads(manifest.read_text())
assert value['allowed_worker_indices'] in ([2],[3,4,5]), 'Unsupported helper roster'
assert int(os.environ['ECG_LOG_WORKER']) in value['allowed_worker_indices'], 'Worker outside pinned helper roster'
assert (os.environ['ECG_SHARED_ALLOCATION']=='1')==(value.get('schema_version')==2), 'Shared mode requires helpers3/4/5 extension'
source=resolve(os.environ['ECG_SCHEDULER_SOURCE'])
assert source==resolve(value['scheduler_source']), 'Helper entry differs'
assert source.with_suffix('.slurm')==resolve(value['scheduler_wrapper']), 'Helper wrapper differs'
assert set(value['extension_sources'])=={value['scheduler_source'],value['scheduler_wrapper']}, 'Invalid extension source roster'
for name,digest in {**value['canonical_sources'],**value['extension_sources']}.items():
 assert sha(resolve(name))==digest, 'Source hash differs: '+name
 print('VERIFIED_RUNTIME_SOURCE_SHA256',digest,name,flush=True)
print('RUNTIME_EXTENSION_SHA256',sha(manifest),str(manifest),flush=True)
PY
else
  [[ "$ECG_LOG_WORKER" =~ ^(0|1)$ && "$ECG_SHARED_ALLOCATION" == 0 && "$ECG_SCHEDULER_SOURCE" == "$ECG_PROJECT_ROOT/hypersearch_bench/sequential_search.py" ]] || { echo 'Helper source/index/shared mode requires a pinned runtime extension'; exit 2; }
fi
ecg_check_allocation_steps() {
  ECG_ACTIVE="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j|%N' | awk -F'|' '$1 ~ /[.][0-9]+$/ {print}')"
  if [[ "$ECG_SHARED_ALLOCATION" == 1 ]]; then
    [[ -n "$ECG_CAMPAIGN" ]] || { echo 'Shared mode requires --campaign'; return 2; }
    ECG_PLACEMENT_CHECK=("$ECG_PYTHON" "$ECG_SCHEDULER_SOURCE" launch-check --campaign "$ECG_CAMPAIGN" --worker-index "$ECG_LOG_WORKER" --allocation-id "$ECG_ALLOCATION" --node "$ECG_NODE" --active-steps "$ECG_ACTIVE")
    [[ "$ECG_MODE" != compute ]] || ECG_PLACEMENT_CHECK+=(--current-step "${SLURM_STEP_ID:?shared compute requires a numbered step}" --check-affinity)
    "${ECG_PLACEMENT_CHECK[@]}"
  else
    [[ -z "$ECG_ACTIVE" ]] || { printf 'Allocation busy; wait for current tasks: %s\n' "$ECG_ACTIVE"; return 2; }
  fi
}
if [[ "$ECG_MODE" != compute ]]; then
  [[ "$(squeue -h -j "$ECG_ALLOCATION" -o '%T')" == RUNNING ]] || { echo 'Allocation is not running'; exit 2; }
  ECG_NODE="$(squeue -h -j "$ECG_ALLOCATION" -o '%N')"
  [[ -n "$ECG_NODE" && "$ECG_NODE" != *','* && "$ECG_NODE" != *'['* && "$ECG_NODE" != *$'\n'* ]] || { echo 'Expected one node'; exit 2; }
  ecg_check_allocation_steps
  if [[ "$ECG_MODE" == --on-allocation ]]; then
    ECG_SESSION="ecg_v2_sequential_${ECG_ALLOCATION}"
    [[ "$ECG_SHARED_ALLOCATION" == 0 ]] || ECG_SESSION+="_worker_${ECG_LOG_WORKER}"
    if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then echo 'Existing sequential launcher; inspect first'; exit 2; fi
    printf -v ECG_LAUNCH '%q ' env "ECG_PROJECT_ROOT=$ECG_PROJECT_ROOT" "ECG_PYTHON=$ECG_PYTHON" "ECG_ACCOUNT=$ECG_ACCOUNT" "ECG_PARTITION=$ECG_PARTITION" "ECG_SCHEDULER_SOURCE=$ECG_SCHEDULER_SOURCE" "ECG_RUNTIME_EXTENSION=$ECG_RUNTIME_EXTENSION" "ECG_RUNTIME_EXTENSION_SHA256=$ECG_RUNTIME_EXTENSION_SHA256" "ECG_SHARED_ALLOCATION=$ECG_SHARED_ALLOCATION" bash "$ECG_SCRIPT" --launch-on-allocation "$ECG_ALLOCATION" "$@"
    tmux new-session -d -s "$ECG_SESSION" "$ECG_LAUNCH"
    printf 'QUEUED_UTC=%s TMUX=%s ALLOCATION=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$ECG_SESSION" "$ECG_ALLOCATION" "$ECG_NODE"
    exit 0
  fi
  ECG_SLOT_LOCK="$ECG_PROJECT_ROOT/model/logs/allocation_${ECG_ALLOCATION}"
  [[ "$ECG_SHARED_ALLOCATION" == 0 ]] || ECG_SLOT_LOCK+="_worker_${ECG_LOG_WORKER}"
  exec 8> "${ECG_SLOT_LOCK}.lock"
  flock -n 8 || { echo 'Another launcher owns this allocation'; exit 2; }
  ecg_check_allocation_steps
  ECG_SRUN=(srun --jobid="$ECG_ALLOCATION" --nodelist="$ECG_NODE" --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=12:00:00 --job-name=ecg_v2_full_search --chdir="$ECG_PROJECT_ROOT")
  [[ "$ECG_SHARED_ALLOCATION" == 0 ]] || ECG_SRUN+=(--overlap)
  [[ -z "$ECG_ACCOUNT" ]] || ECG_SRUN+=(--account="$ECG_ACCOUNT")
  [[ -z "$ECG_PARTITION" ]] || ECG_SRUN+=(--partition="$ECG_PARTITION")
  ECG_SRUN+=(bash "$ECG_SCRIPT" "$@")
  printf 'SRUN='; printf '%q ' "${ECG_SRUN[@]}"; printf '\n'
  "${ECG_SRUN[@]}"
  exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || { echo 'Compute requires a Slurm GPU allocation'; exit 2; }
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || { echo 'Refusing login-node compute'; exit 2; }
[[ "${SLURM_CPUS_PER_TASK:-8}" == 8 ]] || { echo 'Requires 8 CPUs'; exit 2; }
if [[ "$ECG_SHARED_ALLOCATION" == 1 ]]; then
  ECG_ALLOCATION="$SLURM_JOB_ID"; ECG_NODE="$(hostname -s)"
  ecg_check_allocation_steps
fi
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$ECG_PYTHON" --version
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
"$ECG_PYTHON" - <<'PY'
import platform, sys, numpy, torch
print('ENVIRONMENT', platform.platform(), sys.version, 'numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, flush=True)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Each worker requires one allocated GPU'
assert torch.cuda.is_bf16_supported(), 'BF16 support required'
PY
ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_SCHEDULER_SOURCE" "$@")
printf 'PYTHON_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}"; printf '\n'
"${ECG_COMMAND[@]}"
