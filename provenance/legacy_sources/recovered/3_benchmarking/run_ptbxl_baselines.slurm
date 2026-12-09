#!/bin/bash
#SBATCH --job-name=ecg_resnet_bilstm
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/logs/job_%j.log
# One real GPU allocation: ResNet then BiLSTM; use existing normalized inputs directly.
# Resume only after old job terminates: sbatch run_ptbxl_baselines.slurm --resume
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/3_benchmarking"
ECG_DATA="$ECG_PROJECT/data_normalized_500hz"
ECG_LABELS="$ECG_PROJECT/1_data_check/normalization_input_audit/benchmd_labels"
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
ECG_RESUME=()
if [[ "${1:-}" == --resume ]]; then ECG_RESUME=(--resume); shift; fi
[[ $# -eq 0 ]] || { echo 'Only --resume supported' >&2; exit 2; }
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-none}" "$(hostname)"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit through Slurm' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="$ECG_THREADS" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$ECG_THREADS" NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set +u
source /work/11260/jiafeng24/miniconda3/etc/profile.d/conda.sh
conda activate "$ECG_PREFIX"
set -u
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
cd "$ECG_ROOT"
set -x
scontrol show job "$SLURM_JOB_ID"
sha256sum run_ptbxl_baselines.py baseline_models.py run_ptbxl_baselines.slurm "$ECG_DATA/training_npz_manifest.json" "$ECG_LABELS/ChapmanShaoxing_splits.csv" "$ECG_LABELS/Ga_splits.csv"
# Python/PyTorch versions are recorded by the real runner; no repeated environment snapshot.
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/run_ptbxl_baselines.py" --project-dir "$ECG_ROOT" --data-dir "$ECG_DATA" --label-dir "$ECG_LABELS" --models resnet bilstm --seed 42 --epochs 50 --batch-size 128 --threads "$ECG_THREADS" --bootstrap 1000)
"${ECG_COMMAND[@]}" "${ECG_RESUME[@]}"
