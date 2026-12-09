#!/usr/bin/env bash
set -euo pipefail
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.py train --config /work/11260/jiafeng24/ML.course/transformer.EEG/hypersearch_bench/campaigns/main_v2_loss_earlystop_search/configs/trial_35e09c5b0ec0281268f0.yaml --seed 42 --device cuda --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --run-dir /work/11260/jiafeng24/ML.course/transformer.EEG/model/runs/main_v2/main_v2_trainloss_v1_388e5b48_trial_35e09c5b0ec0281268f0_seed42
