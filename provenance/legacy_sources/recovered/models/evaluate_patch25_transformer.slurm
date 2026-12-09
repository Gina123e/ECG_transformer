#!/bin/bash
#SBATCH --job-name=ecg_patch25_eval
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v1_external_job_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v1_external_job_%j.log
# Frozen V1 checkpoint, existing internal predictions, two new external forwards.
# Queue behind the existing baseline step and CNN-noPE/V0 queue on its allocation:
# bash evaluate_patch25_transformer.slurm --on-allocation 3642365 --after-step 3642365.0 --after-window cnn_nope
# Resume only after the previous evaluation step has terminated: append --resume.
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/models"
ECG_SCRIPT="$ECG_ROOT/evaluate_patch25_transformer.slurm"
ECG_SOURCE="$ECG_ROOT/results/patch25_seed42"
ECG_OUTPUT="$ECG_SOURCE/external_evaluation"
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_MODE=compute
ECG_ALLOCATION=
ECG_AFTER_STEP=
ECG_AFTER_WINDOW=
ECG_RESUME=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume) ECG_RESUME=(--resume); shift ;;
        --on-allocation) [[ $# -ge 2 ]] || exit 2; ECG_MODE=queue; ECG_ALLOCATION="$2"; shift 2 ;;
        --wait-and-run) [[ $# -ge 2 ]] || exit 2; ECG_MODE=wait; ECG_ALLOCATION="$2"; shift 2 ;;
        --after-step) [[ $# -ge 2 ]] || exit 2; ECG_AFTER_STEP="$2"; shift 2 ;;
        --after-window) [[ $# -ge 2 ]] || exit 2; ECG_AFTER_WINDOW="$2"; shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
if [[ "$ECG_MODE" != compute ]]; then
    [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ && "$ECG_AFTER_STEP" =~ ^[0-9]+\.[0-9]+$ && "$ECG_AFTER_WINDOW" == cnn_nope ]] || {
        echo 'Require numeric parent/step and the existing cnn_nope prerequisite window' >&2; exit 2;
    }
    [[ "${ECG_AFTER_STEP%%.*}" == "$ECG_ALLOCATION" ]] || { echo 'Prerequisite step belongs to another allocation' >&2; exit 2; }
    ECG_LOG="$ECG_ROOT/logs/v1_external_job_${ECG_ALLOCATION}.log"
    ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"
    [[ "$ECG_PARENT_STATE" == RUNNING ]] || { echo 'Parent allocation is not running' >&2; exit 2; }
    [[ ! -e "$ECG_OUTPUT/config.json" || ${#ECG_RESUME[@]} -gt 0 ]] || {
        echo 'Evaluation already exists; resume only after its previous step ends' >&2; exit 2;
    }
    if [[ "$ECG_MODE" == queue ]]; then
        tmux has-session -t eeg_a100_48h
        if tmux list-windows -t eeg_a100_48h -F '#{window_name}' | grep -Fxq v1_external; then
            echo 'Existing v1_external queue/window; refusing duplicate' >&2; exit 2;
        fi
        if squeue --steps -h -j "$ECG_ALLOCATION" -o '%j' | grep -Fxq ecg_patch25_eval; then
            echo 'Existing V1 evaluation step; refusing duplicate' >&2; exit 2;
        fi
        tmux list-windows -t eeg_a100_48h -F '#{window_name}' | grep -Fxq "$ECG_AFTER_WINDOW" || {
            echo 'Prerequisite queue absent; inspect its completed step before changing execution order' >&2; exit 2;
        }
        printf 'QUEUED_UTC=%s ALLOCATION=%s AFTER_STEP=%s AFTER_WINDOW=%s RESUME=%s\n' \
            "$(date -u +%FT%TZ)" "$ECG_ALLOCATION" "$ECG_AFTER_STEP" "$ECG_AFTER_WINDOW" "${ECG_RESUME[*]:-false}" >> "$ECG_LOG"
        printf '%s\n' "$ECG_ALLOCATION" > "$ECG_ROOT/logs/patch25_external_evaluation_job_id.txt"
        printf -v ECG_TMUX_COMMAND '%q ' bash "$ECG_SCRIPT" --wait-and-run "$ECG_ALLOCATION" \
            --after-step "$ECG_AFTER_STEP" --after-window "$ECG_AFTER_WINDOW" "${ECG_RESUME[@]}"
        tmux new-window -d -t eeg_a100_48h -n v1_external "$ECG_TMUX_COMMAND"
        printf 'Queued in eeg_a100_48h:v1_external; log=%s\n' "$ECG_LOG"
        exit 0
    fi
    exec >> "$ECG_LOG" 2>&1
    trap 'ECG_STATUS=$?; printf "QUEUE_END_UTC=%s EXIT_CODE=%s ALLOCATION=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "$ECG_ALLOCATION"' EXIT
    trap 'printf "QUEUE_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
    ECG_LAST_STATE=
    while :; do
        if ! ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')" || [[ -z "$ECG_PARENT_STATE" ]]; then
            printf 'WAIT_QUERY_UNAVAILABLE_UTC=%s parent; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30; continue
        fi
        [[ "$ECG_PARENT_STATE" == RUNNING ]] || { echo 'Parent allocation stopped; evaluation not started' >&2; exit 2; }
        if ! ECG_STEP_STATE="$(sacct -n -P -j "$ECG_AFTER_STEP" --format=JobIDRaw,State,ExitCode | awk -F'|' -v wanted="$ECG_AFTER_STEP" '$1==wanted {print $2 "|" $3; exit}')" || [[ -z "$ECG_STEP_STATE" ]]; then
            printf 'WAIT_QUERY_UNAVAILABLE_UTC=%s prerequisite step; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30; continue
        fi
        if ! ECG_WINDOWS="$(tmux list-windows -t eeg_a100_48h -F '#{window_name}')"; then
            printf 'WAIT_QUERY_UNAVAILABLE_UTC=%s persistent session; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30; continue
        fi
        ECG_WINDOW_ACTIVE=false
        if grep -Fxq "$ECG_AFTER_WINDOW" <<< "$ECG_WINDOWS"; then
            if ! ECG_PANE_DEAD="$(tmux list-panes -t "eeg_a100_48h:$ECG_AFTER_WINDOW" -F '#{pane_dead}')"; then
                sleep 30; continue
            fi
            [[ "$ECG_PANE_DEAD" == 1 ]] || ECG_WINDOW_ACTIVE=true
        fi
        if ! ECG_ACTIVE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%j')"; then
            printf 'WAIT_QUERY_UNAVAILABLE_UTC=%s active steps; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30; continue
        fi
        ECG_CNN_ACTIVE=false
        if grep -Fxq ecg_cnn_nope <<< "$ECG_ACTIVE_STEPS"; then ECG_CNN_ACTIVE=true; fi
        ECG_STATE="$ECG_STEP_STATE|window_active=$ECG_WINDOW_ACTIVE|cnn_step_active=$ECG_CNN_ACTIVE"
        if [[ "$ECG_STATE" != "$ECG_LAST_STATE" ]]; then
            printf 'WAIT_UTC=%s STATE=%s\n' "$(date -u +%FT%TZ)" "$ECG_STATE"
            ECG_LAST_STATE="$ECG_STATE"
        fi
        case "${ECG_STEP_STATE%%|*}" in
            COMPLETED|FAILED|CANCELLED*|TIMEOUT|PREEMPTED|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|REVOKED)
                if [[ "$ECG_WINDOW_ACTIVE" == false && "$ECG_CNN_ACTIVE" == false ]]; then break; fi ;;
        esac
        sleep 30
    done
    if grep -Fxq ecg_patch25_eval <<< "$ECG_ACTIVE_STEPS"; then
        echo 'Another V1 evaluation step is active; refusing duplicate' >&2; exit 2;
    fi
    printf 'START_AFTER_QUEUE_UTC=%s STATE=%s\n' "$(date -u +%FT%TZ)" "$ECG_STATE"
    set -x
    srun -p gpu-a100-small -A MCB25081 -t 04:00:00 --jobid="$ECG_ALLOCATION" \
        --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --job-name=ecg_patch25_eval \
        --chdir="$ECG_ROOT" --open-mode=append --output="$ECG_LOG" --error="$ECG_LOG" \
        bash "$ECG_SCRIPT" "${ECG_RESUME[@]}"
    exit 0
fi
[[ -z "$ECG_AFTER_STEP" && -z "$ECG_AFTER_WINDOW" ]] || { echo 'Queue dependencies require --on-allocation' >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'A real Slurm allocation is required' >&2; exit 2; }
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s STEP_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "$(hostname)"
printf '%s\n' "$SLURM_JOB_ID" > "$ECG_ROOT/logs/patch25_external_evaluation_job_id.txt"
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
sha256sum evaluate_patch25_transformer.py evaluate_patch25_transformer.slurm patch25_transformer.py \
    train_cnn_transformer_nope.py "$ECG_PROJECT/3_benchmarking/finalize_benchmark.py" "$ECG_SOURCE/best.pt"
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/evaluate_patch25_transformer.py" \
    --data-dir "$ECG_PROJECT/data_normalized_500hz" \
    --label-dir "$ECG_PROJECT/1_data_check/normalization_input_audit/benchmd_labels" \
    --source-results "$ECG_SOURCE" --output-dir "$ECG_OUTPUT" \
    --protocol-dir "$ECG_PROJECT/3_benchmarking" --device cuda --precision bf16 \
    --seed 42 --batch-size 64 --workers 0 --threads "$ECG_THREADS" --bootstrap 1000)
"${ECG_COMMAND[@]}" "${ECG_RESUME[@]}"
