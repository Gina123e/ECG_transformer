#!/usr/bin/env bash
#SBATCH --job-name=hypo1-ablation-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=12:00:00
# Bash is the single submission/reproduction entry. The Slurm directives apply
# only when this file is submitted with sbatch for an explicit train command.
# verify/reports/figures/test run locally on one CPU; no GPU is used for them.
# Select an installed environment with HYPO1_PYTHON=/absolute/path/to/python.
# Training input paths and model/run ID must be explicit; see --help and README.
# Slurm may execute a spool copy of this script. Submit from the bundle with:
# sbatch --chdir="$PWD" --export=ALL,HYPO1_PROJECT_ROOT="$PWD" reproduce.sh train ...
# Project-root priority: explicit HYPO1_PROJECT_ROOT, valid SLURM_SUBMIT_DIR,
# then this script's directory. An invalid explicit root is an error.
set -Eeuo pipefail
if [[ -n "${HYPO1_PROJECT_ROOT:-}" ]]; then
  HYPO1_ROOT="${HYPO1_PROJECT_ROOT}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/reproduce.py" ]]; then
  HYPO1_ROOT="${SLURM_SUBMIT_DIR}"
else
  HYPO1_ROOT="$(dirname "${BASH_SOURCE[0]}")"
fi
[[ -f "${HYPO1_ROOT}/reproduce.py" ]] || {
  printf 'Cannot find reproduce.py in project root: %s. Set HYPO1_PROJECT_ROOT to the bundle directory.\n' "${HYPO1_ROOT}" >&2
  exit 2
}
HYPO1_ROOT="$(cd "${HYPO1_ROOT}" && pwd)"
HYPO1_PYTHON="${HYPO1_PYTHON:-python3}"
mkdir -p "${HYPO1_ROOT}/logs"
HYPO1_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
HYPO1_LOG_FILE="${HYPO1_ROOT}/logs/reproduce_${HYPO1_STAMP}.log"
export HYPO1_LOG_FILE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ "${1:-}" != train ]]; then
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  export CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg
fi
unset PYTHONPATH PYTHONHOME
set +e
{
  printf 'START_UTC=%s HOST=%s JOB_ID=%s STEP_ID=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}"
  printf 'PROJECT=%s LOG=%s\n' "${HYPO1_ROOT}" "${HYPO1_LOG_FILE}"
  printf 'COMMAND='
  printf '%q ' "${HYPO1_PYTHON}" "${HYPO1_ROOT}/reproduce.py" "$@"
  printf '\n'
  "${HYPO1_PYTHON}" -u "${HYPO1_ROOT}/reproduce.py" "$@"
  HYPO1_COMMAND_STATUS=$?
  printf 'END_UTC=%s EXIT_STATUS=%s\n' "$(date -u +%FT%TZ)" "${HYPO1_COMMAND_STATUS}"
  exit "${HYPO1_COMMAND_STATUS}"
} 2>&1 | tee "${HYPO1_LOG_FILE}"
HYPO1_PIPE_STATUS=("${PIPESTATUS[@]}")
set -e
[[ "${HYPO1_PIPE_STATUS[0]}" == 0 ]] || exit "${HYPO1_PIPE_STATUS[0]}"
exit "${HYPO1_PIPE_STATUS[1]}"
