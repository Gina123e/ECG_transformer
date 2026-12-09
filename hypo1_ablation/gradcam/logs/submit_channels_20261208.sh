#!/usr/bin/env bash
# Saved-array rendering only: existing allocation, eight CPUs, no GPU visibility.
set -Eeuo pipefail
cd /Users/s441944/Documents/ChatGPT/ML_code
exec >> hypo1_ablation/gradcam/logs/submission_channels_20261208.log 2>&1
trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"; exit "$rc"' EXIT
printf 'START_UTC=%s\n' "$(date -u +%FT%TZ)"
set -x
rsync -a hypo1_ablation/gradcam/gradcam.py hypo1_ablation/gradcam/plotting.py hypo1_ablation/gradcam/README.md TACC:/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/
ssh -o BatchMode=yes TACC 'export HYPO1_PROJECT_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation; export HYPO1_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python; srun --jobid=3649318 --partition=gpu-a100-small --account=MCB25081 --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=none --exact --exclusive --time=00:10:00 --job-name=gradcam_channels --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation env CUDA_VISIBLE_DEVICES= bash gradcam/run.slurm channels --output /work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/runs/main_v2_predicted_class_20261208_deterministic --figure-output /work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/channel_features'
rsync -a TACC:/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/channel_features/ hypo1_ablation/gradcam/channel_features/
rsync -a TACC:/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation/gradcam/logs/ hypo1_ablation/gradcam/logs/
