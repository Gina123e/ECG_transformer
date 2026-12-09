#!/bin/bash -l
#SBATCH --job-name=1.LR
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/assign3.p5/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/assign3.p5/log/1.LR_%j.out
#SBATCH --error=/work/11260/jiafeng24/ML.course/assign3.p5/log/1.LR_%j.err

set -e

eval "$(conda shell.bash hook)"
conda activate mosaic
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u /work/11260/jiafeng24/ML.course/assign3.p5/models/1.LR.py \
    /work/11260/jiafeng24/ML.course/assign3.p5/data/Breast.Cancer.Project.xlsx \
    --out /work/11260/jiafeng24/ML.course/assign3.p5/res/1.LR
