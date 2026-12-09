#!/bin/bash
#SBATCH --job-name=ecg_transformer
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/logs/job_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/logs/job_%j.log

# Real training only. Submit: sbatch run_transformer_benchmark.slurm [--resume]
set -Eeuo pipefail
ECG_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer
ECG_DATA=/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
ECG_RESUME=()
if [[ "${1:-}" == --resume ]]; then ECG_RESUME=(--resume); shift; fi
[[ $# -eq 0 ]] || { echo 'Only --resume is supported; this launcher runs real training directly.' >&2; exit 2; }
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-none}" "$(hostname)"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit training through Slurm.' >&2; exit 2; }
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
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
sha256sum run_transformer_benchmark.py run_transformer_benchmark.slurm reference/transformer.py "$ECG_DATA/training_npz_manifest.json"
"$ECG_PREFIX/bin/python" -m pip freeze --all
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/run_transformer_benchmark.py" --data-dir "$ECG_DATA" --reference "$ECG_ROOT/reference/transformer.py" --output-dir "$ECG_ROOT/results/seed42" --device cuda --precision bf16 --batch-size 64 --epochs 100 --lr 0.0003 --weight-decay 0.01 --patience 12 --min-delta 0.0001 --seed 42 --workers 0 --threads "$ECG_THREADS" --bootstrap 1000)
"${ECG_COMMAND[@]}" "${ECG_RESUME[@]}"
