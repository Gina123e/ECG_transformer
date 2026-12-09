#!/usr/bin/env bash
set -euo pipefail
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.py train --config /work/11260/jiafeng24/ML.course/transformer.EEG/hypersearch_bench/campaigns/main_v2_loss_earlystop_search/configs/trial_018a0a18e822b4ba78b7.yaml --seed 43 --device cuda --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --run-dir /work/11260/jiafeng24/ML.course/transformer.EEG/model/runs/main_v2/main_v2_trainloss_v1_388e5b48_trial_018a0a18e822b4ba78b7_seed43
