#!/bin/bash
# Official cached-prediction final report, inside an existing allocation.
# No submission, model loading, inference, installation, or allocation release.
# Called after the ResNet/BiLSTM training entry has completed successfully.
# Output: performance_table.csv and three final PNGs in the existing project.
# The caller directs stdout+stderr to the one official consolidated run log.
set -Eeuo pipefail
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
ECG_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
trap 'ECG_STATUS=$?; printf "FINALIZE_END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}"' EXIT
trap 'printf "FINALIZE_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'An existing Slurm allocation is required' >&2; exit 2; }
printf 'FINALIZE_START_UTC=%s JOB_ID=%s NODE=%s THREADS=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$(hostname)" "$ECG_THREADS"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="$ECG_THREADS" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$ECG_THREADS" NUMEXPR_NUM_THREADS=1
cd "$ECG_ROOT"
sha256sum "$ECG_SCRIPT_DIR/finalize_benchmark.py" "$ECG_SCRIPT_DIR/finalize_benchmark.sh"
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_SCRIPT_DIR/finalize_benchmark.py" --project-dir "$ECG_ROOT" --bootstrap 1000 --seed 42)
ECG_COMMAND+=("$@")
printf 'FINALIZE_COMMAND='
printf '%q ' "${ECG_COMMAND[@]}"
printf '\n'
"${ECG_COMMAND[@]}"
