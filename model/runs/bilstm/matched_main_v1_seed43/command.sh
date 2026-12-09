#!/usr/bin/env bash
set -euo pipefail
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.py train --config model/configs/baselines/bilstm.yaml --seeds 42 43 44 --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --label-dir /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/benchmd_labels --run-prefix matched_main_v1 --evaluate-after
