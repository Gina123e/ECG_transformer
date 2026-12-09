#!/bin/bash
# Run on login2.ls6.tacc.utexas.edu inside a persistent tmux terminal.
# One interactive A100 Small allocation; no training is launched automatically.
set -Eeuo pipefail
ECG_ROOT=/work/11260/jiafeng24/ML.course/transformer.EEG/models
ECG_JOB_NAME=ecg_idev_48h
ECG_MAIL=Jiafeng.Liao@UTSouthwestern.edu
ECG_MOSAIC=/work/11260/jiafeng24/miniconda3/envs/mosaic
cd "$ECG_ROOT"
trap 'ECG_STATUS=$?; printf "IDEV_END_UTC=%s EXIT_CODE=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS"' EXIT
trap 'printf "IDEV_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
[[ -t 0 && -t 1 ]] || { echo 'Start this script in a terminal, preferably the recorded tmux session.' >&2; exit 2; }
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Request idev from a login node, not inside another allocation.' >&2; exit 2; }
ECG_EXISTING=$(squeue -h -u "$USER" -n "$ECG_JOB_NAME" -o '%i')
[[ -z "$ECG_EXISTING" ]] || { printf 'Existing allocation request: %s; refusing duplicate.\n' "$ECG_EXISTING" >&2; exit 2; }
printf 'IDEV_REQUEST_UTC=%s ACCOUNT=MCB25081 PARTITION=gpu-a100-small NODES=1 TASKS=1 CPUS_PER_TASK=8 WALLTIME=48:00:00 MAIL_BEGIN=%s\n' "$(date -u +%FT%TZ)" "$ECG_MAIL"
printf 'WORK_DIR=%s MOSAIC_PREFIX=%s\n' "$ECG_ROOT" "$ECG_MOSAIC"
sha256sum "$ECG_ROOT/request_a100_idev.sh"
printf 'Session log: %s/logs/idev_a100_48h.log\n' "$ECG_ROOT"
printf 'After the compute-node prompt appears, activate Mosaic and run your tasks there.\n'
printf 'Detach tmux with Ctrl-b then d; reconnect on login2 with: tmux attach -t eeg_a100_48h\n'
printf 'When finished, exit the compute-node shell to release the allocation.\n'
set -x
idev -A MCB25081 -p gpu-a100-small -N 1 -n 1 -t 48:00:00 -r none \
  -e "$ECG_MAIL" -- --job-name="$ECG_JOB_NAME" --cpus-per-task=8
