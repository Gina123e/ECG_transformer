#!/bin/bash
# Request an interactive allocation from an LS6 login host in persistent tmux.
# No training is started. Existing Mosaic environment is available after allocation.
set -Eeuo pipefail
ECG_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/models
ECG_JOB_NAME="${ECG_JOB_NAME:-ecg_idev_48h}"
ECG_SESSION="${ECG_SESSION:-eeg_a100_48h}"
ECG_REQUEST_LOG="${ECG_REQUEST_LOG:-$ECG_ROOT/logs/idev_a100_48h.log}"
ECG_MAIL_USER="${ECG_MAIL_USER:-}"
ECG_MOSAIC=/work/11260/jiafeng24/miniconda3/envs/mosaic
cd "$ECG_ROOT"
trap 'ECG_STATUS=$?; printf "IDEV_END_UTC=%s EXIT_CODE=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS"' EXIT
trap 'printf "IDEV_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
[[ -t 0 && -t 1 ]] || { echo 'Run inside a persistent tmux terminal.' >&2; exit 2; }
[[ "$(hostname -s)" == login* && -z "${SLURM_JOB_ID:-}" ]] || { echo 'Request from an LS6 login host, outside an allocation.' >&2; exit 2; }
[[ "$ECG_JOB_NAME" =~ ^[a-zA-Z0-9_-]+$ && "$ECG_SESSION" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ -z "$ECG_MAIL_USER" || "$ECG_MAIL_USER" =~ ^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$ ]] || { echo 'Invalid notification email.' >&2; exit 2; }
ECG_EXISTING=$(squeue -h -u "$USER" -n "$ECG_JOB_NAME" -o '%i|%T')
[[ -z "$ECG_EXISTING" ]] || { printf 'Existing request: %s; refusing duplicate.\n' "$ECG_EXISTING" >&2; exit 2; }
printf 'IDEV_REQUEST_UTC=%s HOST=%s ACCOUNT=MCB25081 PARTITION=gpu-a100-small NODES=1 TASKS=1 CPUS_PER_TASK=8 WALLTIME=48:00:00 JOB_NAME=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_JOB_NAME"
printf 'INPUT=none (allocation only) WORK_DIR=%s EXISTING_ENVIRONMENT=%s SESSION_LOG=%s\n' "$ECG_ROOT" "$ECG_MOSAIC" "$ECG_REQUEST_LOG"
printf 'BASH_VERSION=%s\n' "$BASH_VERSION"
srun --version
tmux -V
sha256sum "$ECG_ROOT/request_a100_idev.sh"
printf 'Reconnect from your computer: ssh -t jiafeng24@%s tmux attach -t %s\n' "$(hostname)" "$ECG_SESSION"
printf 'After allocation, activate the existing environment and run tasks. Ctrl-b then d detaches; exiting the compute shell releases the allocation.\n'
ECG_COMMAND=(idev -A MCB25081 -p gpu-a100-small -N 1 -n 1 -t 48:00:00 -r none)
if [[ -n "$ECG_MAIL_USER" ]]; then
    ECG_COMMAND+=(-e "$ECG_MAIL_USER")
fi
ECG_COMMAND+=(-- --job-name="$ECG_JOB_NAME" --cpus-per-task=8)
if [[ -z "$ECG_MAIL_USER" ]]; then
    ECG_COMMAND+=(--mail-type=NONE)
fi
printf 'COMMAND:'; printf ' %q' "${ECG_COMMAND[@]}"; printf '\n'
"${ECG_COMMAND[@]}"
