#!/usr/bin/env bash
set -euo pipefail
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python /work/11260/jiafeng24/ML.course/transformer.EEG/model/train.py train --config model/configs/baselines/bilstm_best_hyperpara_valf1.yaml --seed 44 --device cuda --run-dir model/runs/bilstm/matched_best_hyperpara_valf1_seed44 --data-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz --label-dir /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/benchmd_labels --evaluation-id frozen_test --evaluate-after
