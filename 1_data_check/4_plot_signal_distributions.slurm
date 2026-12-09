#!/bin/bash
#SBATCH --job-name=ecg_signal_distributions
#SBATCH --account=MCB25081
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/distributions_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/distributions_%j.err
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_PROGRAM="$ECG_PROJECT/1_data_check/4_plot_signal_distributions.py"
ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
ECG_OUTPUT="${ECG_DISTRIBUTION_OUTPUT:-$ECG_PROJECT/1_data_check/signal_distributions_500hz/run_${SLURM_JOB_ID}}"
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit through Slurm'; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$(hostname)"
printf 'RESOURCES=1_node_1_task_4_requested_CPUs_no_GPU THREADS=1 TIME_LIMIT=00:45:00\n'
printf 'INPUT=%s OUTPUT=%s\n' "$ECG_PROJECT/data_normalized_500hz" "$ECG_OUTPUT"
printf 'POLICY=existing_four_class_labels; all_eligible_records; all_stored_timepoints; equal_record_weights; no_repeat_normalization_or_waveform_hash_scan\n'
mkdir -p "$ECG_OUTPUT"
sha256sum "$ECG_PROGRAM" "$ECG_PROJECT/1_data_check/4_plot_signal_distributions.slurm" \
    "$ECG_PROJECT/data_normalized_500hz/training_npz_manifest.json"
cp "$ECG_PROGRAM" "$ECG_OUTPUT/4_plot_signal_distributions.py"
cp "$ECG_PROJECT/1_data_check/4_plot_signal_distributions.slurm" "$ECG_OUTPUT/4_plot_signal_distributions.slurm"
ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_PROGRAM" --project-root "$ECG_PROJECT" --output-dir "$ECG_OUTPUT" --bin-width 0.05)
printf 'COMMAND:'; printf ' %q' "${ECG_COMMAND[@]}"; printf '\n'
"${ECG_COMMAND[@]}" "$@"
