#!/usr/bin/env bash
#SBATCH --job-name=ecg_hypersearch_report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
# CPU-only report reconstruction; this script never starts search training.
# Local: bash hypersearch_bench/benchmark.slurm --verify-checkpoints
# Slurm: sbatch --account=YOUR_ACCOUNT --partition=CPU_PARTITION \
#   --export=ALL,PROJECT_DIR="$PWD" hypersearch_bench/benchmark.slurm
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PROJECT_DIR:-}" ]]; then
  TASK_PROJECT_DIR="$PROJECT_DIR"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/hypersearch_bench/benchmark.py" ]]; then
  TASK_PROJECT_DIR="$SLURM_SUBMIT_DIR"
else
  TASK_PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
# A submitted spool copy uses the validated submission directory or PROJECT_DIR.
if [[ ! -f "${TASK_PROJECT_DIR}/hypersearch_bench/benchmark.py" ]]; then
  echo 'Set PROJECT_DIR to the repository root when submitting through Slurm.' >&2
  exit 2
fi
TASK_PYTHON="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${TASK_PROJECT_DIR}/hypersearch_bench/logs"
RUNSTAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
LOG="${TASK_PROJECT_DIR}/hypersearch_bench/logs/report_${RUNSTAMP}.log"
if [[ "${HP_REPORT_LOG_ACTIVE:-0}" != 1 ]]; then
  set +e
  HP_REPORT_LOG_ACTIVE=1 HP_REPORT_LOG_FILE="$LOG" bash "$0" "$@" 2>&1 | tee -a "$LOG"
  PIPE_CODES=("${PIPESTATUS[@]}")
  [[ "${PIPE_CODES[0]}" == 0 ]] || exit "${PIPE_CODES[0]}"
  exit "${PIPE_CODES[1]}"
fi
LOG="${HP_REPORT_LOG_FILE}"
trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=$rc"' EXIT
echo "START_UTC=$(date -u +%FT%TZ) JOB_ID=${SLURM_JOB_ID:-local} STEP_ID=${SLURM_STEP_ID:-none} CPU_THREADS=1 GPU=none"
echo "INPUTS=hypersearch_bench/campaigns + model/runs/d256_w2 OUTPUTS=hypersearch_bench/reports/current + run_index.csv"
echo "PROJECT_DIR=${TASK_PROJECT_DIR} PYTHON=${TASK_PYTHON} LOG=${LOG}"
"${TASK_PYTHON}" --version
"${TASK_PYTHON}" - "${TASK_PROJECT_DIR}" <<'PY'
import hashlib, pathlib, platform, sys
root = pathlib.Path(sys.argv[1])
print('ENVIRONMENT=' + platform.platform())
for name in ['benchmark.py', 'benchmark.slurm', 'protocol.yaml']:
    p = root / 'hypersearch_bench' / name
    print('SHA256=' + hashlib.sha256(p.read_bytes()).hexdigest() + ' FILE=' + str(p))
PY
set -x
"${TASK_PYTHON}" "${TASK_PROJECT_DIR}/hypersearch_bench/benchmark.py" --project-dir "${TASK_PROJECT_DIR}" "$@"
set +x
