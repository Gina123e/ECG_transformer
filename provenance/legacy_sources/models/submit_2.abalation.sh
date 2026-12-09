#!/usr/bin/env bash
set -e

base=/work/11260/jiafeng24/ML.course/assign3.p5
mkdir -p "$base/log"

array_job=$(sbatch --parsable --array=0-10 "$base/models/2.abalation.slurm")
array_job=${array_job%%;*}

summary_job=$(sbatch --parsable --dependency="afterok:${array_job}" \
    --output="$base/log/2.abalation_summary_%j.out" \
    --error="$base/log/2.abalation_summary_%j.err" \
    "$base/models/2.abalation.slurm" summary)
summary_job=${summary_job%%;*}

printf 'Array job: %s\nSummary job: %s\n' "$array_job" "$summary_job"
