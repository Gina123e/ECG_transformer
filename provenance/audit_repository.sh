#!/usr/bin/env bash
#SBATCH --job-name=ecg_repository_audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
# 1 CPU / 0 GPU. Inputs: Git tracked/nonignored project files and installed
# package metadata. Outputs: provenance/reproducibility_audit/<UTC_PID>/ and
# provenance/logs/repository_audit_<UTC_PID>.log. No experiment fitting/inference.
# Local: PYTHON_BIN=python3 bash provenance/audit_repository.sh --checks standard
# Slurm: sbatch --account=ACCOUNT --partition=CPU_PARTITION this_script --checks standard
# --checks runtime also runs existing CPU synthetic model and normalization tests.
set -euo pipefail
audit_invoked_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
audit_root="${ECG_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$audit_invoked_script")/.." && pwd)}}"
audit_args=("$@")
for ((audit_index=0; audit_index<${#audit_args[@]}; audit_index++)); do
  if [[ "${audit_args[$audit_index]}" == --project-root ]]; then
    audit_root="${audit_args[$((audit_index+1))]:?--project-root requires a path}"
  elif [[ "${audit_args[$audit_index]}" == --project-root=* ]]; then
    audit_root="${audit_args[$audit_index]#--project-root=}"
  fi
done
audit_root="$(cd "$audit_root" && pwd)"
audit_script="$audit_root/provenance/audit_repository.sh"
[[ -f "$audit_script" && -f "${audit_script%.sh}.py" ]] || {
  printf 'Set --project-root or ECG_PROJECT_ROOT to the project containing provenance/audit_repository.{sh,py}.\n' >&2
  exit 2
}
audit_python="${ECG_PYTHON:-${PYTHON_BIN:-${ECG_METADATA_PYTHON:-python3}}}"
mkdir -p "$audit_root/provenance/logs"
if [[ "${ECG_AUDIT_WRAPPED:-0}" != 1 ]]; then
  audit_log="$audit_root/provenance/logs/repository_audit_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
  set +e
  ECG_AUDIT_WRAPPED=1 ECG_AUDIT_LOG="$audit_log" bash "$audit_script" "$@" 2>&1 | tee -a "$audit_log"
  audit_codes=("${PIPESTATUS[@]}")
  [[ "${audit_codes[0]}" == 0 ]] || exit "${audit_codes[0]}"
  exit "${audit_codes[1]}"
fi
trap 'audit_rc=$?; printf "END_UTC=%s EXIT_STATUS=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$audit_rc" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}"' EXIT
printf 'START_UTC=%s HOST=%s JOB_ID=%s STEP_ID=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}"
printf 'RESOURCES=1_CPU_0_GPU MEMORY=4GB TIME_LIMIT=30min PROJECT=%s PYTHON=%s LOG=%s\n' "$audit_root" "$audit_python" "$ECG_AUDIT_LOG"
printf 'WRAPPER_COMMAND='; printf '%q ' bash "$audit_script" "${audit_args[@]}"; printf '\n'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
cd "$audit_root"
"$audit_python" - "$audit_script" "${audit_script%.sh}.py" <<'PY'
import hashlib, platform, sys
from pathlib import Path
print('ENVIRONMENT python=' + sys.version.replace('\n', ' ') + ' platform=' + platform.platform())
for name in sys.argv[1:]:
    print('SOURCE_SHA256', hashlib.sha256(Path(name).read_bytes()).hexdigest(), name)
PY
git --version
git rev-parse --verify HEAD 2>/dev/null || printf 'GIT_REVISION=unborn; source SHA256 is authoritative\n'
audit_command=("$audit_python" "${audit_script%.sh}.py" --project-root "$audit_root" "${audit_args[@]}")
printf 'PYTHON_COMMAND='; printf '%q ' "${audit_command[@]}"; printf '\n'
"${audit_command[@]}"
