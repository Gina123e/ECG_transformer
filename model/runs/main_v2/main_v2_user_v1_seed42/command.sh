#!/usr/bin/env bash
set -euo pipefail
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.py train --config model/configs/main_v2.yaml --seed 42 --device cuda --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --run-prefix main_v2_user_v1
