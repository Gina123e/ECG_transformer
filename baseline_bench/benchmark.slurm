#!/usr/bin/env bash
#SBATCH --job-name=ecg-benchmark-statistics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
# CPU cache-only statistics. No GPUs, training, waveform reads, or inference.
# Local: PYTHON_BIN=/path/to/python bash baseline_bench/benchmark.slurm --runs ... --output ...
# Cluster: sbatch --account=... --partition=... baseline_bench/benchmark.slurm --runs ... --output ...
set -euo pipefail
TASK_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_PROJECT="${ECG_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "${TASK_SCRIPT_DIR}/.." && pwd)}}"
TASK_DIR="${TASK_PROJECT}/baseline_bench"
[[ -f "${TASK_DIR}/benchmark.py" ]] || { echo "Set ECG_PROJECT_ROOT to the repository root (benchmark.py not found)." >&2; exit 2; }
TASK_PYTHON="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${TASK_DIR}/logs"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
TASK_LOG="${TASK_DIR}/logs/statistics_${TASK_STAMP}.log"
if [[ "${ECG_BENCH_LOG_ACTIVE:-0}" != 1 ]]; then
  set +e
  ECG_BENCH_LOG_ACTIVE=1 bash "${TASK_DIR}/benchmark.slurm" "$@" 2>&1 | tee -a "${TASK_LOG}"
  TASK_CODES=("${PIPESTATUS[@]}")
  [[ "${TASK_CODES[0]}" == 0 ]] || exit "${TASK_CODES[0]}"
  exit "${TASK_CODES[1]}"
fi
trap 'TASK_RC=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=${TASK_RC}"' EXIT
printf 'START_UTC=%s JOB_ID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}"
printf 'PROJECT=%s INPUT=frozen_prediction_caches OUTPUT=explicit_output_argument\n' "${TASK_PROJECT}"
printf 'COMMAND='
printf '%q ' "${TASK_PYTHON}" "${TASK_DIR}/benchmark.py" --project-dir "${TASK_PROJECT}" "$@"
printf '\n'
"${TASK_PYTHON}" --version
"${TASK_PYTHON}" -c 'import hashlib,pathlib,sys,numpy; print("numpy="+numpy.__version__); [print("SOURCE_SHA256", hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(), p) for p in sys.argv[1:]]' "${TASK_DIR}/benchmark.py" "${TASK_DIR}/benchmark.slurm"
"${TASK_PYTHON}" "${TASK_DIR}/benchmark.py" --project-dir "${TASK_PROJECT}" "$@"
