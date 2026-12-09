#!/bin/bash
# Lightweight rendering from saved statistics only; 1 CPU thread, no GPU.
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_OUTPUT="$ECG_PROJECT/1_data_check/signal_distributions_500hz/run_3646354"
ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
exec >> "$ECG_PROJECT/1_data_check/normalization_input_audit/focus_render_direct.log" 2>&1
trap 'ECG_EXIT=$?; printf "END_UTC=%s EXIT=%s\n" "$(date -u +%FT%TZ)" "$ECG_EXIT"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
printf 'START_UTC=%s CPU_THREADS=1 GPU=none INPUT=saved_time_bands_10s.npz JOB=direct_plot_only\n' "$(date -u +%FT%TZ)"
sha256sum "$0" "$ECG_PROJECT/1_data_check/4_plot_signal_distributions.py"
ECG_CMD=("$ECG_PYTHON" "$ECG_PROJECT/1_data_check/4_plot_signal_distributions.py" --project-root "$ECG_PROJECT" --output-dir "$ECG_OUTPUT" --focus-bands)
printf 'COMMAND: '; printf '%q ' "${ECG_CMD[@]}"; printf '\n'
"${ECG_CMD[@]}"
