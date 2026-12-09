#!/bin/bash
#SBATCH --job-name=ecg_patch25_v7_gaussian
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v7_gaussian_job_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v7_gaussian_job_%j.log
# Real training, three test cohorts, read-only completed V7 comparison, final report.
# V7 architecture unchanged; independent mean-zero Gaussian noise in training batches only.
# All other V7 model/training settings remain; original V7 files are read-only.
# Standalone: sbatch train_patch25_transformer_v7_gaussian.slurm [--resume]
# Existing allocation, queue after its active real-training step:
# bash train_patch25_transformer_v7_gaussian.slurm --on-allocation 3642365 --after-step 3642365.11
# The queue lives in existing login2 tmux session eeg_a100_48h, window v7_gaussian.
# This script never cancels or releases an allocation, and never installs/checks GPUs.
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/models"
ECG_SCRIPT="$ECG_ROOT/train_patch25_transformer_v7_gaussian.slurm"
ECG_DATA="$ECG_PROJECT/data_normalized_500hz"
ECG_LABELS="$ECG_PROJECT/1_data_check/normalization_input_audit/benchmd_labels"
ECG_OUTPUT="$ECG_ROOT/results/patch25_v7_gaussian_seed42"
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_MODE=compute
ECG_ALLOCATION=
ECG_AFTER_STEP=
ECG_RESUME=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume) ECG_RESUME=(--resume); shift ;;
        --on-allocation) [[ $# -ge 2 ]] || exit 2; ECG_MODE=queue; ECG_ALLOCATION="$2"; shift 2 ;;
        --wait-and-run) [[ $# -ge 2 ]] || exit 2; ECG_MODE=wait; ECG_ALLOCATION="$2"; shift 2 ;;
        --after-step) [[ $# -ge 2 ]] || exit 2; ECG_AFTER_STEP="$2"; shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ "$ECG_MODE" != compute ]]; then
    [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ && "$ECG_AFTER_STEP" =~ ^[0-9]+\.[0-9]+$ ]] || {
        echo 'An existing numeric allocation and numeric training step are required' >&2; exit 2;
    }
    [[ "${ECG_AFTER_STEP%%.*}" == "$ECG_ALLOCATION" ]] || {
        echo 'The prerequisite training step must belong to the supplied allocation' >&2; exit 2;
    }
    ECG_LOG="$ECG_ROOT/logs/v7_gaussian_job_${ECG_ALLOCATION}.log"
    ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"
    [[ "$ECG_PARENT_STATE" == RUNNING ]] || {
        printf 'Existing allocation is not running: %s %s\n' "$ECG_ALLOCATION" "$ECG_PARENT_STATE" >&2; exit 2;
    }
    [[ ! -e "$ECG_OUTPUT/config.json" || ${#ECG_RESUME[@]} -gt 0 ]] || {
        echo 'Experiment output already exists; do not duplicate it. Resume only after its previous step ends.' >&2; exit 2;
    }
    if [[ "$ECG_MODE" == queue ]]; then
        tmux has-session -t eeg_a100_48h
        ECG_WINDOWS="$(tmux list-windows -t eeg_a100_48h -F '#{window_name}')"
        if grep -Fxq v7_gaussian <<< "$ECG_WINDOWS"; then
            echo 'Existing v7_gaussian queue/window found; refusing duplicate launch' >&2; exit 2;
        fi
        ECG_QUEUE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%j')" || {
            echo 'Step status query failed; refusing to create a new queue' >&2; exit 2;
        }
        if grep -Fxq ecg_patch25_v7_gaussian <<< "$ECG_QUEUE_STEPS"; then
            echo 'Existing ecg_patch25_v7_gaussian step found; refusing duplicate launch' >&2; exit 2;
        fi
        printf 'QUEUED_UTC=%s ALLOCATION=%s AFTER_STEP=%s RESUME=%s\n' \
            "$(date -u +%FT%TZ)" "$ECG_ALLOCATION" "$ECG_AFTER_STEP" "${ECG_RESUME[*]:-false}" >> "$ECG_LOG"
        printf '%s\n' "$ECG_ALLOCATION" > "$ECG_ROOT/logs/patch25_v7_gaussian_training_job_id.txt"
        printf -v ECG_TMUX_COMMAND '%q ' bash "$ECG_SCRIPT" --wait-and-run "$ECG_ALLOCATION" --after-step "$ECG_AFTER_STEP" "${ECG_RESUME[@]}"
        tmux new-window -d -t eeg_a100_48h -n v7_gaussian "$ECG_TMUX_COMMAND"
        printf 'Queued in tmux eeg_a100_48h:v7_gaussian; log=%s\n' "$ECG_LOG"
        exit 0
    fi
    exec >> "$ECG_LOG" 2>&1
    trap 'ECG_STATUS=$?; printf "QUEUE_END_UTC=%s EXIT_CODE=%s ALLOCATION=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "$ECG_ALLOCATION"' EXIT
    trap 'printf "QUEUE_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
    # Keep a lock on this launcher throughout waiting and the real experiment.
    exec 9< "$ECG_SCRIPT"
    flock -n 9 || { echo 'Another V7 Gaussian runner holds the launcher lock' >&2; exit 2; }
    ECG_LAST_STATE=
    while :; do
        if ! ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"; then
            printf 'WAIT_QUERY_ERROR_UTC=%s Parent state unavailable; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30
            continue
        fi
        if [[ -z "$ECG_PARENT_STATE" ]]; then
            printf 'WAIT_QUERY_EMPTY_UTC=%s Parent state unknown; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30
            continue
        fi
        [[ "$ECG_PARENT_STATE" == RUNNING ]] || {
            printf 'Parent allocation stopped before this experiment: %s\n' "$ECG_PARENT_STATE" >&2; exit 2;
        }
        if ! ECG_STEP_STATE="$(sacct -n -P -j "$ECG_AFTER_STEP" --format=JobIDRaw,State,ExitCode | awk -F'|' -v wanted="$ECG_AFTER_STEP" '$1==wanted {print $2 "|" $3; exit}')"; then
            printf 'WAIT_QUERY_ERROR_UTC=%s Step accounting unavailable; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30
            continue
        fi
        if [[ -z "$ECG_STEP_STATE" ]]; then
            printf 'WAIT_QUERY_EMPTY_UTC=%s Step accounting unknown; no new step will start\n' "$(date -u +%FT%TZ)"
            sleep 30
            continue
        fi
        if [[ "$ECG_STEP_STATE" != "$ECG_LAST_STATE" ]]; then
            printf 'WAIT_UTC=%s AFTER_STEP=%s STATE=%s\n' "$(date -u +%FT%TZ)" "$ECG_AFTER_STEP" "$ECG_STEP_STATE"
            ECG_LAST_STATE="$ECG_STEP_STATE"
        fi
        case "${ECG_STEP_STATE%%|*}" in
            COMPLETED|FAILED|CANCELLED*|TIMEOUT|PREEMPTED|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|REVOKED) break ;;
        esac
        sleep 30
    done
    if squeue --steps -h -j "$ECG_ALLOCATION" -o '%j' | grep -Fxq ecg_patch25_v7_gaussian; then
        echo 'Another matching experiment step is already active; refusing duplicate launch' >&2; exit 2;
    fi
    # The idev allocation's persistent .batch/.extern holders are not model steps.
    ECG_ACTIVE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/')"
    [[ -z "$ECG_ACTIVE_STEPS" ]] || {
        printf 'Other active steps exist; inspect before starting V7_GAUSSIAN: %s\n' "$ECG_ACTIVE_STEPS" >&2; exit 2;
    }
    printf 'START_AFTER_STEP_UTC=%s PREREQUISITE=%s FINAL_STATE=%s\n' "$(date -u +%FT%TZ)" "$ECG_AFTER_STEP" "$ECG_STEP_STATE"
    set -x
    srun -p gpu-a100-small -A MCB25081 -t 04:00:00 --jobid="$ECG_ALLOCATION" \
        --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --job-name=ecg_patch25_v7_gaussian \
        --chdir="$ECG_ROOT" --open-mode=append --output="$ECG_LOG" --error="$ECG_LOG" \
        bash "$ECG_SCRIPT" "${ECG_RESUME[@]}"
    exit 0
fi

[[ -z "$ECG_AFTER_STEP" ]] || { echo '--after-step requires --on-allocation' >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit through Slurm or use --on-allocation' >&2; exit 2; }
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}" "${SLURM_STEP_ID:-batch}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s STEP_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "$(hostname)"
printf '%s\n' "$SLURM_JOB_ID" > "$ECG_ROOT/logs/patch25_v7_gaussian_training_job_id.txt"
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
sha256sum patch25_transformer_v7.py train_patch25_transformer_v7_gaussian.py train_patch25_transformer_v7_gaussian.slurm \
    train_cnn_transformer_nope.py cnn_transformer_nope.py \
    "$ECG_PROJECT/3_benchmarking/finalize_benchmark.py" "$ECG_DATA/training_npz_manifest.json" \
    "$ECG_LABELS/ChapmanShaoxing_splits.csv" "$ECG_LABELS/Ga_splits.csv"
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/train_patch25_transformer_v7_gaussian.py" \
    --data-dir "$ECG_DATA" --label-dir "$ECG_LABELS" --output-dir "$ECG_OUTPUT" \
    --source-results "$ECG_ROOT/results/patch25_v7_seed42" \
    --protocol-dir "$ECG_PROJECT/3_benchmarking" --device cuda --precision bf16 \
    --seed 42 --epochs 100 --batch-size 64 --lr 0.0003 --weight-decay 0.01 \
    --patience 12 --min-delta 0.0001 --workers 0 --threads "$ECG_THREADS" --bootstrap 1000 --noise-std 0.05)
"${ECG_COMMAND[@]}" "${ECG_RESUME[@]}"
