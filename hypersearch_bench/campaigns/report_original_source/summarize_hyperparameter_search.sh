#!/usr/bin/env bash
# Local one-CPU read-only aggregation. No GPU, Slurm submission or waveform access.
set -euo pipefail
ORIGINAL_ARGS=("$@")
TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${TASK_DIR}/.." && pwd)"
MAKE_WORKBOOK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project-dir) PROJECT_DIR="$2"; shift 2 ;;
    --workbook) MAKE_WORKBOOK=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
RUNTIME_ROOT="/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies"
TASK_PYTHON="${PYTHON_BIN:-python3}"
if [[ -x "${RUNTIME_ROOT}/python/bin/python3" && -z "${PYTHON_BIN:-}" ]]; then
  TASK_PYTHON="${RUNTIME_ROOT}/python/bin/python3"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${PROJECT_DIR}/3_benchmarking/logs"
RUNSTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${PROJECT_DIR}/3_benchmarking/logs/d256_w2_hyperparameter_benchmark_${RUNSTAMP}.log"
if [[ "${HP_BENCH_LOG_ACTIVE:-0}" != 1 ]]; then
  set +e
  HP_BENCH_LOG_ACTIVE=1 bash "$0" "${ORIGINAL_ARGS[@]}" 2>&1 | tee -a "$LOG"
  PIPE_CODES=("${PIPESTATUS[@]}")
  [[ "${PIPE_CODES[0]}" == 0 ]] || exit "${PIPE_CODES[0]}"
  exit "${PIPE_CODES[1]}"
fi
trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=$rc"' EXIT
echo "START_UTC=$(date -u +%FT%TZ) JOB_ID=local CPU_THREADS=1 GPU=none"
echo "PROJECT_DIR=${PROJECT_DIR} PYTHON=${TASK_PYTHON} MAKE_WORKBOOK=${MAKE_WORKBOOK}"
echo "INPUTS=two frozen D256/W2 validation-only search directories"
echo "OUTPUT_PREFIX=${PROJECT_DIR}/3_benchmarking/d256_w2_hyperparameter_benchmark"
"${TASK_PYTHON}" --version
shasum -a 256 "${TASK_DIR}/summarize_hyperparameter_search.py" "${TASK_DIR}/summarize_hyperparameter_search.sh"
set -x
"${TASK_PYTHON}" "${TASK_DIR}/summarize_hyperparameter_search.py" --project-dir "${PROJECT_DIR}"
if [[ "$MAKE_WORKBOOK" == 1 ]]; then
  "${RUNTIME_ROOT}/node/bin/node" --version
  shasum -a 256 "${TASK_DIR}/build_hyperparameter_workbook.mjs"
  "${RUNTIME_ROOT}/node/bin/node" "${TASK_DIR}/build_hyperparameter_workbook.mjs" "${PROJECT_DIR}/3_benchmarking/d256_w2_hyperparameter_benchmark.json"
fi
set +x
