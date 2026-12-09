#!/usr/bin/env bash
set -euo pipefail
bash /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.slurm train --config /work/11260/jiafeng24/ML.course/transformer.EEG/hypersearch_bench/campaigns/main_v2_loss_earlystop_search/configs/trial_37d869889857c5fc628c.yaml --seed 42 --device cuda --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --run-dir /work/11260/jiafeng24/ML.course/transformer.EEG/model/runs/main_v2/main_v2_trainloss_v1_388e5b48_trial_37d869889857c5fc628c_seed42
