#!/usr/bin/env bash
# Run on an allocated compute node, not a login node. Example (replace JOB/NODE/EVAL):
# srun --partition=gpu-a100-small --account=MCB25081 --jobid=JOB --nodelist=NODE \
#   --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=00:20:00 \
#   --job-name=ecg_macro_compare bash compare_token_scale.sh \
#   --project-dir /work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking \
#   --transformer-evaluation EVAL --bootstrap 1000 --seed 42
# CLS extension: use its completed EVAL above and append:
#   --variant cls --reference-transformer-evaluation ORIGINAL_MEAN_EVAL \
#   --transformer-label 'TASF + CLS' --output-prefix token_scale_cls_macro_f1
# This preserves the original report and adds the original TASF (mean) comparator.
# Current CLS / original V7 / original V0: use the current CLS EVAL above and append:
#   --variant current-v7-v0 \
#   --v7-results /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/patch25_v7_seed42 \
#   --v0-results /work/11260/jiafeng24/ML.course/transformer.EEG/models/results/cnn_transformer_nope_seed42/pe_control \
#   --output-prefix current_v7_v0_macro_f1
# This verifies original checkpoint/source provenance and reports all three paired differences.
# CPU-only comparison of saved predictions; no GPU, training or inference required.
set -Eeuo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$TASK_DIR/logs"
TASK_LOG="$TASK_DIR/logs/token_scale_comparison_${SLURM_JOB_ID:-nojob}_${SLURM_STEP_ID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$TASK_LOG") 2>&1
trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"; exit "$rc"' EXIT
trap 'rc=$?; printf "ERROR line=%s exit=%s command=%s\n" "$LINENO" "$rc" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s HOST=%s JOB_ID=%s STEP_ID=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"
printf 'COMMAND='; printf '%q ' bash "$TASK_DIR/compare_token_scale.sh" "$@"; printf '\n'
if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ]]; then
  printf 'ERROR: Run through srun on an allocated compute node.\n' >&2; exit 2
fi
if ! scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)"; then
  printf 'ERROR: Current host is outside the allocated compute nodes.\n' >&2; exit 2
fi
PYTHON_BIN=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
printf 'ENVIRONMENT_PYTHON=%s THREADS=8 RESOURCES=1_node_1_task_8_CPUs\n' "$PYTHON_BIN"
"$PYTHON_BIN" --version
sha256sum "$TASK_DIR/compare_token_scale.py" "$TASK_DIR/compare_token_scale.sh" "$TASK_DIR/finalize_benchmark.py"
"$PYTHON_BIN" "$TASK_DIR/compare_token_scale.py" "$@"
