#!/usr/bin/env bash
# Resource envelope: one CPU thread, no GPU, under 1 GB RAM, usually <30 seconds.
# Dependencies: Python >=3.11, matplotlib 3.11.2 and compatible NumPy.
# Inputs: frozen metrics.csv and paired_differences.csv in the bundle.
# Outputs: PNG/PDF, source contrast CSV, manifest and an immutable run log in figures/.
set -euo pipefail
figure_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
figure_python=${PYTHON_BIN:-python3}
figure_log="$figure_root/figures/render_$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-$$}.log"
printf 'Figure log: %s\n' "$figure_log"
exec > >(tee -a "$figure_log") 2>&1
trap 'figure_status=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$figure_status"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
printf 'START_UTC=%s JOB_ID=%s STEP_ID=%s HOST=%s RESOURCES=1_CPU_no_GPU\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}" "$(hostname)"
figure_command=("$figure_python" "$figure_root/figures/plot_results.py" --project-root "$figure_root" --output-dir "$figure_root/figures" "$@")
printf 'COMMAND='; printf '%q ' "${figure_command[@]}"; printf '\n'
"${figure_command[@]}"
