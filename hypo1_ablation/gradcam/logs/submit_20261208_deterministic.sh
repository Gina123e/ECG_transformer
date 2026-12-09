#!/usr/bin/env bash
set -Eeuo pipefail
cd /Users/s441944/Documents/ChatGPT/ML_code
exec > >(tee -a hypo1_ablation/gradcam/logs/submission_20261208_deterministic.log) 2>&1
trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"; exit "$rc"' EXIT
printf 'START_UTC=%s\n' "$(date -u +%FT%TZ)"
set -x
ssh -o BatchMode=yes TACC 'export HYPO1_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation; export HYPO1_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python; srun --jobid=3649318 --partition=gpu-a100-small --account=MCB25081 --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --exclusive --time=01:00:00 --job-name=hypo1_gradcam --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation bash gradcam/run.slurm run --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --output /work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic'
