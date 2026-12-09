#!/bin/bash
#SBATCH --job-name=ecg_token_scale
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/logs/token_scale_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/2_transformer_implementation/logs/token_scale_%j.log
# One main program; train and held-out test are separate explicit commands.
# Train: sbatch run_token_scale_transformer.slurm train
# Test, after the selected configuration is frozen:
#   sbatch run_token_scale_transformer.slurm test
# Short CPU code/data check (no real-data fitting or held-out forward passes):
#   sbatch -p development -t 00:10:00 run_token_scale_transformer.slurm check --check-data
# Existing allocation, persistent tmux on the current login host:
#   bash run_token_scale_transformer.slurm --on-allocation 3642365 train
# CLS variant (use a distinct output directory for its frozen model):
#   bash run_token_scale_transformer.slurm --on-allocation 3642365 train --readout cls --output-dir /path/to/cls_run
# Request a separate 48-hour interactive allocation; keep its tmux session open:
#   bash run_token_scale_transformer.slurm --request-interactive
# Additional Python arguments are passed unchanged. Never install dependencies.
set -Eeuo pipefail
trap 'ECG_EXIT=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_EXIT" "${SLURM_JOB_ID:-none}" "${SLURM_STEP_ID:-none}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR

ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_TASK="$ECG_PROJECT/2_transformer_implementation"
ECG_SCRIPT="$ECG_TASK/run_token_scale_transformer.slurm"

if [[ "${1:-}" == --request-interactive ]]; then
    [[ "$(hostname -s)" == login* ]] || { echo 'Request interactive resources from a login host.' >&2; exit 2; }
    ECG_SESSION=eeg_a100_extra_48h
    ECG_IDEV_LOG="$ECG_TASK/logs/interactive_extra_48h_2026-12-05.log"
    if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then
        echo "Session $ECG_SESSION already exists; refusing a duplicate request." >&2; exit 2
    fi
    ECG_EXISTING="$(squeue -h -u "$USER" -n ecg_idev_extra48h -o '%i|%T')"
    [[ -z "$ECG_EXISTING" ]] || { echo "An extra interactive request already exists: $ECG_EXISTING" >&2; exit 2; }
    printf 'REQUEST_UTC=%s LOGIN_HOST=%s SESSION=%s DURATION=48:00:00\n' \
        "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_SESSION" >> "$ECG_IDEV_LOG"
    tmux new-session -d -s "$ECG_SESSION" -c "$ECG_TASK" bash
    printf -v ECG_PIPE_COMMAND 'cat >> %q' "$ECG_IDEV_LOG"
    tmux pipe-pane -o -t "$ECG_SESSION:0" "$ECG_PIPE_COMMAND"
    printf -v ECG_INTERACTIVE_COMMAND '%q ' bash "$ECG_SCRIPT" --interactive-shell
    tmux send-keys -t "$ECG_SESSION:0" -l "$ECG_INTERACTIVE_COMMAND"
    tmux send-keys -t "$ECG_SESSION:0" C-m
    printf 'Interactive request started in tmux %s on %s; log=%s\n' "$ECG_SESSION" "$(hostname -s)" "$ECG_IDEV_LOG"
    exit 0
fi

if [[ "${1:-}" == --interactive-shell ]]; then
    [[ "$(hostname -s)" == login* ]] || exit 2
    printf 'INTERACTIVE_START_UTC=%s HOST=%s\n' "$(date -u +%FT%TZ)" "$(hostname)"
    sha256sum "$ECG_SCRIPT"
    ECG_IDEV_COMMAND=(idev -A MCB25081 -p gpu-a100-small -N 1 -n 1 -t 48:00:00 -r none
        -- --cpus-per-task=8 --job-name=ecg_idev_extra48h --mail-type=NONE)
    printf 'COMMAND:'; printf ' %q' "${ECG_IDEV_COMMAND[@]}"; printf '\n'
    "${ECG_IDEV_COMMAND[@]}"
    exit 0
fi

if [[ "${1:-}" == --on-allocation || "${1:-}" == --run-allocation ]]; then
    ECG_CONTROL_MODE="$1"
    [[ $# -ge 3 && "$2" =~ ^[0-9]+$ ]] || { echo 'Expected --on-allocation JOBID train|test|check [arguments]' >&2; exit 2; }
    ECG_ALLOCATION="$2"
    shift 2
    [[ "$1" == train || "$1" == test || "$1" == check ]] || exit 2
    ECG_SESSION="eeg_token_scale_${ECG_ALLOCATION}"
    ECG_QUEUE_LOG="$ECG_TASK/logs/allocation_${ECG_ALLOCATION}.log"
    ECG_STEP_LOG="$ECG_TASK/logs/token_scale_${1}_${ECG_ALLOCATION}.log"
    [[ "$(squeue -h -j "$ECG_ALLOCATION" -o '%T')" == RUNNING ]] || { echo 'Allocation is not RUNNING.' >&2; exit 2; }
    [[ "$(squeue -h -j "$ECG_ALLOCATION" -o '%P')" == gpu-a100-small ]] || { echo 'Expected gpu-a100-small allocation.' >&2; exit 2; }
    if [[ "$ECG_CONTROL_MODE" == --on-allocation ]]; then
        if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then
            echo 'A persistent training launcher already exists.' >&2; exit 2
        fi
        printf 'LAUNCH_REQUEST_UTC=%s HOST=%s ALLOCATION=%s MODE=%s\n' \
            "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_ALLOCATION" "$1" >> "$ECG_QUEUE_LOG"
        printf -v ECG_TMUX_COMMAND '%q ' bash "$ECG_SCRIPT" --run-allocation "$ECG_ALLOCATION" "$@"
        tmux new-session -d -s "$ECG_SESSION" -c "$ECG_TASK" "$ECG_TMUX_COMMAND"
        printf 'Started persistent launcher %s on %s; allocation=%s\n' "$ECG_SESSION" "$(hostname -s)" "$ECG_ALLOCATION"
        exit 0
    fi
    exec >> "$ECG_QUEUE_LOG" 2>&1
    exec 9> "$ECG_TASK/logs/allocation_${ECG_ALLOCATION}.lock"
    flock -n 9 || { echo 'Another allocation launcher is active.' >&2; exit 2; }
    ECG_ACTIVE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/')"
    [[ -z "$ECG_ACTIVE_STEPS" ]] || { printf 'Active steps prevent launch: %s\n' "$ECG_ACTIVE_STEPS" >&2; exit 2; }
    ECG_NODELIST="$(squeue -h -j "$ECG_ALLOCATION" -o '%N')"
    printf 'STEP_REQUEST_UTC=%s ALLOCATION=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$ECG_ALLOCATION" "$ECG_NODELIST"
    ECG_SRUN_COMMAND=(srun --partition=gpu-a100-small --account=MCB25081
        --jobid="$ECG_ALLOCATION" --nodelist="$ECG_NODELIST"
        --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --kill-on-bad-exit=1
        --unbuffered --time=04:00:00 --job-name=ecg_token_scale
        --chdir="$ECG_TASK" --open-mode=append --output="$ECG_STEP_LOG" --error="$ECG_STEP_LOG"
        bash "$ECG_SCRIPT" "$@")
    printf 'COMMAND:'; printf ' %q' "${ECG_SRUN_COMMAND[@]}"; printf '\n'
    "${ECG_SRUN_COMMAND[@]}"
    printf 'ALLOCATION_STEP_COMPLETED_UTC=%s ALLOCATION=%s\n' "$(date -u +%FT%TZ)" "$ECG_ALLOCATION"
    exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || { echo 'Use sbatch or --on-allocation; do not compute on a login node.' >&2; exit 2; }
ECG_ALLOCATED_HOSTS="$(scontrol show hostnames "$SLURM_JOB_NODELIST")"
[[ "$(hostname -s)" != login* ]] && grep -Fxq "$(hostname -s)" <<< "$ECG_ALLOCATED_HOSTS" || {
    echo 'Current host is not a compute node in this allocation.' >&2; exit 2;
}
[[ $# -gt 0 ]] || { echo 'Required mode: train, test, or check.' >&2; exit 2; }
ECG_MODE="$1"
shift
case "$ECG_MODE" in
    train|test) ECG_DEVICE=cuda ;;
    check) ECG_DEVICE=cpu ;;
    *) echo "Unknown mode: $ECG_MODE" >&2; exit 2 ;;
esac

ECG_PROGRAM="$ECG_TASK/token_scale_transformer.py"
ECG_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
ECG_OUTPUT="$ECG_TASK/results/token_scale_seed42"
if [[ "$ECG_MODE" == check ]]; then
    ECG_OUTPUT="$ECG_TASK/results/check_${SLURM_JOB_ID}"
fi

unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$ECG_THREADS" MKL_NUM_THREADS="$ECG_THREADS"
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

printf 'START_UTC=%s JOB_ID=%s STEP_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "$(hostname)"
printf 'MODE=%s PARTITION=%s NODES=%s TASKS=%s CPUS_PER_TASK=%s DEFAULT_DEVICE=%s\n' \
    "$ECG_MODE" "${SLURM_JOB_PARTITION:-unknown}" "${SLURM_JOB_NUM_NODES:-1}" "${SLURM_NTASKS:-1}" "$ECG_THREADS" "$ECG_DEVICE"
printf 'INPUT=%s DEFAULT_OUTPUT=%s\n' "$ECG_PROJECT/data_normalized_500hz" "$ECG_OUTPUT"
printf 'POLICY=folds1-8_train; fold9_validation; fold10_internal_test; frozen_external_cohorts; no_repeat_normalization\n'
sha256sum "$ECG_PROGRAM" "$ECG_TASK/run_token_scale_transformer.slurm" \
    "$ECG_PROJECT/data_normalized_500hz/training_npz_manifest.json"
"$ECG_PYTHON" - <<'PY'
import importlib.metadata as m
import platform
import sys
print('ENVIRONMENT', {'python': sys.version, 'executable': sys.executable,
      'platform': platform.platform(),
      'packages': {name: m.version(name) for name in ('torch', 'numpy', 'scikit-learn')}})
PY

ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_PROGRAM" "$ECG_MODE"
    --project-root "$ECG_PROJECT" --output-dir "$ECG_OUTPUT"
    --device "$ECG_DEVICE" --threads "$ECG_THREADS" "$@")
printf 'COMMAND:'
printf ' %q' "${ECG_COMMAND[@]}"
printf '\n'
"${ECG_COMMAND[@]}"
