#!/usr/bin/env bash
set -euo pipefail
bash /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.slurm train --config /work/11260/jiafeng24/ML.course/transformer.EEG/hypersearch_bench/campaigns/main_v2_valf1_earlystop_search/configs/trial_90191e183ddbe44910a8.yaml --seed 42 --device cuda --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --run-dir /work/11260/jiafeng24/ML.course/transformer.EEG/model/runs/main_v2/main_v2_valf1_v1_db7e2d24_trial_90191e183ddbe44910a8_seed42
