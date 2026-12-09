#!/usr/bin/env bash
# One existing idle A100 allocation, 1 GPU / 8 CPUs, up to 12h per task.
# Reuses model/train.slurm for logging, environment pinning and busy-job checks.
# Usage: bash baseline_bench/run_main_v2_best_seed44.sh {main_v2|bilstm|resnet} ALLOCATION
set -Eeuo pipefail
export ECG_PROJECT_ROOT="${ECG_PROJECT_ROOT:-/work/11260/jiafeng24/ML.course/transformer.EEG}"
export ECG_PYTHON="${ECG_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
export ECG_ACCOUNT="${ECG_ACCOUNT:-MCB25081}"
export ECG_PARTITION="${ECG_PARTITION:-gpu-a100-small}"
cd "$ECG_PROJECT_ROOT"
ECG_TARGET="${1:?model required}"
ECG_ALLOC="${2:?existing idle allocation required}"
case "$ECG_TARGET" in
  main_v2)
    ECG_MODE=evaluate
    ECG_CONFIG=hypersearch_bench/campaigns/main_v2_sequential_search/configs/trial_640073218b9217635774.yaml
    ECG_RUN=model/runs/main_v2/main_v2_seq_v1_fb744004_trial_640073218b9217635774_seed44
    ECG_EXTRA=()
    ;;
  bilstm|resnet)
    ECG_MODE=train
    ECG_CONFIG="model/configs/baselines/${ECG_TARGET}_main_v2_best_seed44.yaml"
    ECG_RUN="model/runs/${ECG_TARGET}/matched_main_v2_best_seed44"
    ECG_EXTRA=(--evaluate-after)
    ;;
  *) echo 'Expected main_v2, bilstm, or resnet'; exit 2 ;;
esac
bash model/train.slurm --on-allocation "$ECG_ALLOC" "$ECG_MODE" \
  --config "$ECG_CONFIG" --seed 44 --device cuda --run-dir "$ECG_RUN" \
  --data-dir "$ECG_PROJECT_ROOT/data_normalized_500hz" \
  --label-dir "$ECG_PROJECT_ROOT/1_data_check/normalization_input_audit/benchmd_labels" \
  --evaluation-id frozen_test "${ECG_EXTRA[@]}"
