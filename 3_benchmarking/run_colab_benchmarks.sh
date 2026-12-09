#!/usr/bin/env bash
# Resources: one Colab GPU for train/selftest (or explicit --device cpu for tests),
# two CPU threads, zero loader workers. Inputs are read-only normalized exports.
# Environment: existing Colab PyTorch; extra packages installed by the notebook.
# Outputs: --output plus one persistent console log per attempt; never erase logs.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${COLAB_PYTHON:-python3}"
log_dir="${COLAB_LOG_DIR:-${script_dir}/logs/colab}"
mkdir -p "$log_dir"
attempt="$(date -u +%Y%m%dT%H%M%SZ)_$$"
log_file="${log_dir}/launch_${attempt}.log"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MPLCONFIGDIR="${script_dir}/.matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$MPLCONFIGDIR"
finish() {
  status=$?
  echo "END utc=$(date -u +%FT%TZ) exit_status=${status} job_id=${SLURM_JOB_ID:-colab-${attempt}}" >> "$log_file"
}
trap finish EXIT
{
  echo "START utc=$(date -u +%FT%TZ) job_id=${SLURM_JOB_ID:-colab-${attempt}}"
  printf 'COMMAND '; printf '%q ' "$python_bin" -u "${script_dir}/run_colab_benchmarks.py" "$@"; printf '\n'
  echo "RESOURCES one_requested_GPU_for_train CPU_threads=2 loader_workers=0"
  "$python_bin" --version
} >> "$log_file" 2>&1
"$python_bin" -u "${script_dir}/run_colab_benchmarks.py" "$@" 2>&1 | tee -a "$log_file"
