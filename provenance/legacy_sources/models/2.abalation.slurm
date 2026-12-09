#!/bin/bash -l
#SBATCH --job-name=2.abalation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/assign3.p5/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/assign3.p5/log/2.abalation_%A_%a.out
#SBATCH --error=/work/11260/jiafeng24/ML.course/assign3.p5/log/2.abalation_%A_%a.err

set -e
eval "$(conda shell.bash hook)"
conda activate mosaic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PROJECT=/work/11260/jiafeng24/ML.course/assign3.p5
if [[ "${1:-}" == "summary" ]]; then
    MODE=(--summarize)
else
    MODE=(--task-id "$SLURM_ARRAY_TASK_ID")
fi
python -u "$PROJECT/models/2.abalation.py" \
    "$PROJECT/data/Breast.Cancer.Project.xlsx" \
    --out "$PROJECT/res/2.LR_ablation" "${MODE[@]}"
