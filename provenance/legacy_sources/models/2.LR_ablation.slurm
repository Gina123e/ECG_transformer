#!/bin/bash -l
#SBATCH --job-name=2.LR_ablation
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/assign3.p5/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/assign3.p5/log/2.LR_ablation_%j.out
#SBATCH --error=/work/11260/jiafeng24/ML.course/assign3.p5/log/2.LR_ablation_%j.err

set -e
echo "Job ${SLURM_JOB_ID}: starting baseline and 10 ablations"
eval "$(conda shell.bash hook)"
conda activate mosaic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u /work/11260/jiafeng24/ML.course/assign3.p5/models/2.LR_ablation.py \
    /work/11260/jiafeng24/ML.course/assign3.p5/data/Breast.Cancer.Project.xlsx \
    --out /work/11260/jiafeng24/ML.course/assign3.p5/res/2.LR_ablation \
    --workers 11
