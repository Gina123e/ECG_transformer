#!/usr/bin/env bash
#SBATCH --job-name=ecg_v11_w2_cap5
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v11_w2_cap5_batch_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v11_w2_cap5_batch_%j.log
# One A100 task: D128 window2 model, train-frequency CE weights capped at 5.
# Existing allocation: bash train_patch25_transformer_v11_w2_cap5.slurm --on-allocation JOB
# Standalone: sbatch train_patch25_transformer_v11_w2_cap5.slurm
# Additional Python options: --stage all --resume
# D128 synthetic/model-loss check + training-label audit (no ECG waveforms): srun ... bash train_patch25_transformer_v11_w2_cap5.slurm --check-only
# Logs, model source/checksums, environment, selections and predictions are retained.
set -Eeuo pipefail
ECG_ORIGINAL_ARGS=("$@")
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/models"
ECG_SCRIPT="$ECG_ROOT/train_patch25_transformer_v11_w2_cap5.slurm"
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_MODE=compute
ECG_ALLOCATION=
ECG_ARGUMENTS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --on-allocation|--launch-on-allocation)
            [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || exit 2
            [[ "$ECG_MODE" == compute ]] || exit 2
            ECG_MODE="$1"; ECG_ALLOCATION="$2"; shift 2 ;;
        *) ECG_ARGUMENTS+=("$1"); shift ;;
    esac
done
mkdir -p "$ECG_ROOT/logs"
ECG_LOG="$ECG_ROOT/logs/v11_w2_cap5_${ECG_MODE#--}_${ECG_ALLOCATION:-${SLURM_JOB_ID:-nojob}}_${SLURM_STEP_ID:-nostep}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$ECG_LOG") 2>&1
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_STATUS=%s JOB_ID=%s STEP_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-unset}" "${SLURM_STEP_ID:-unset}"; exit "$ECG_STATUS"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s HOST=%s MODE=%s ALLOCATION=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$ECG_MODE" "${ECG_ALLOCATION:-unset}"
printf 'COMMAND='; printf '%q ' bash "$ECG_SCRIPT" "${ECG_ORIGINAL_ARGS[@]}"; printf '\n'

if [[ "$ECG_MODE" != compute ]]; then
    ECG_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"
    [[ "$ECG_STATE" == RUNNING ]] || { printf 'ERROR: allocation is not RUNNING: %s\n' "$ECG_STATE" >&2; exit 2; }
    ECG_NODE="$(squeue -h -j "$ECG_ALLOCATION" -o '%N')"
    [[ "$ECG_NODE" =~ ^v[0-9]+-[0-9]+$ ]] || { printf 'ERROR: expected one compute node: %s\n' "$ECG_NODE" >&2; exit 2; }
    ECG_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j')"
    ECG_ACTIVE="$(awk -F'|' '$1 ~ /[.][0-9]+$/ {print}' <<< "$ECG_STEPS")"
    [[ -z "$ECG_ACTIVE" ]] || { printf 'ERROR: active model steps exist: %s\n' "$ECG_ACTIVE" >&2; exit 2; }
    if [[ "$ECG_MODE" == --on-allocation ]]; then
        ECG_SESSION="eeg_v11_w2_cap5_${ECG_ALLOCATION}"
        if tmux has-session -t "$ECG_SESSION" 2>/dev/null; then
            printf 'ERROR: existing launcher session %s; inspect/resume rather than duplicate\n' "$ECG_SESSION" >&2
            exit 2
        fi
        printf -v ECG_TMUX_COMMAND '%q ' bash "$ECG_SCRIPT" --launch-on-allocation "$ECG_ALLOCATION" "${ECG_ARGUMENTS[@]}"
        tmux new-session -d -s "$ECG_SESSION" "$ECG_TMUX_COMMAND"
        printf 'QUEUED_UTC=%s TMUX=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$ECG_SESSION" "$ECG_NODE"
        printf '%s\n' "$ECG_ALLOCATION" > "$ECG_ROOT/logs/v11_w2_cap5_training_allocation.txt"
        exit 0
    fi
    # Shared-path locks also protect launches from another login host/allocation.
    exec 8> "$ECG_ROOT/logs/v11_w2_cap5_queue.lock"
    flock -n 8 || { echo 'ERROR: another V11 capped-weight launcher holds the shared queue lock' >&2; exit 2; }
    ECG_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j')"
    ECG_ACTIVE="$(awk -F'|' '$1 ~ /[.][0-9]+$/ {print}' <<< "$ECG_STEPS")"
    [[ -z "$ECG_ACTIVE" ]] || { printf 'ERROR: active model steps appeared: %s\n' "$ECG_ACTIVE" >&2; exit 2; }
    ECG_RUN=(srun --partition=gpu-a100-small --account=MCB25081 --jobid="$ECG_ALLOCATION"
        --nodelist="$ECG_NODE" --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --time=04:00:00
        --job-name=ecg_v11_w2_cap5 --chdir="$ECG_ROOT" bash "$ECG_SCRIPT" "${ECG_ARGUMENTS[@]}")
    printf 'SRUN_COMMAND='; printf '%q ' "${ECG_RUN[@]}"; printf '\n'
    "${ECG_RUN[@]}"
    exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]] || { echo 'ERROR: use Slurm or --on-allocation JOB' >&2; exit 2; }
scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -Fxq "$(hostname -s)" || { echo 'ERROR: refusing to run on a login host' >&2; exit 2; }
exec 9> "$ECG_ROOT/logs/v11_w2_cap5_experiment.lock"
flock -n 9 || { echo 'ERROR: another V11 capped-weight compute task owns the shared output' >&2; exit 2; }
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
[[ "$ECG_THREADS" == 8 ]] || { echo 'ERROR: protocol requires 8 CPUs' >&2; exit 2; }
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
printf 'RESOURCES=1_A100_GPU_8_CPUs_4hours ENVIRONMENT=%s JOB_ID=%s STEP_ID=%s\n' "$ECG_PREFIX" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}"
"$ECG_PREFIX/bin/python" --version
sha256sum patch25_transformer_v7.py patch25_transformer_v10.py train_patch25_transformer_v10.py \
    train_patch25_transformer_v10_w2_weighted.py train_patch25_transformer_v11_w2_cap5.py train_patch25_transformer_v11_w2_cap5.slurm \
    train_cnn_transformer_nope.py cnn_transformer_nope.py "$ECG_PROJECT/3_benchmarking/finalize_benchmark.py" \
    "$ECG_PROJECT/3_benchmarking/compare_token_scale.py"
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/train_patch25_transformer_v11_w2_cap5.py"
    --data-dir "$ECG_PROJECT/data_normalized_500hz"
    --label-dir "$ECG_PROJECT/1_data_check/normalization_input_audit/benchmd_labels"
    --output-dir "$ECG_ROOT/results/patch25_v11_w2_cap5_seed42"
    --source-results "$ECG_ROOT/results/patch25_v7_seed42"
    --unweighted-results "$ECG_ROOT/results/patch25_v10_seed42/w2_seed42"
    --weighted-results "$ECG_ROOT/results/patch25_v10_w2_weighted_seed42/w2_seed42"
    --v0-results "$ECG_ROOT/results/cnn_transformer_nope_seed42/pe_control"
    --protocol-dir "$ECG_PROJECT/3_benchmarking"
    --device cuda --precision bf16 --seed 42 --epochs 100 --batch-size 64
    --lr 0.0003 --weight-decay 0.01 --patience 12 --min-delta 0.0001
    --workers 0 --threads 8 --bootstrap 1000)
printf 'PYTHON_COMMAND='; printf '%q ' "${ECG_COMMAND[@]}" "${ECG_ARGUMENTS[@]}"; printf '\n'
"${ECG_COMMAND[@]}" "${ECG_ARGUMENTS[@]}"
