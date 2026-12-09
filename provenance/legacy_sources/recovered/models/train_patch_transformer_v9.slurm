#!/bin/bash
#SBATCH --job-name=ecg_patch_v9
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/models
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v9_batch_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/models/logs/v9_batch_%j.log
# Authorized V9: P30/k61/p30, P40/k81/p40 or P50/k101/p50; four encoder layers,
# D128/4heads/FFN2048, conv2 k7, CLS+max. V8.20tp is a read-only reference.
# Existing allocation (single persistent v9 window, 30 then 40 then 50):
# bash train_patch_transformer_v9.slurm --patch-points all --on-allocation 3642365 --after-step 3642365.8
# Single version: --patch-points 30, 40 or 50. Add --resume only after prior steps end.
# Standalone: sbatch train_patch_transformer_v9.slurm --patch-points 30
# No installation, waveform scans, trial runs or allocation release.
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/models"
ECG_SCRIPT="$ECG_ROOT/train_patch_transformer_v9.slurm"
ECG_DATA="$ECG_PROJECT/data_normalized_500hz"
ECG_LABELS="$ECG_PROJECT/1_data_check/normalization_input_audit/benchmd_labels"
ECG_PREFIX=/work/11260/jiafeng24/miniconda3/envs/mosaic
ECG_MODE=compute
ECG_ALLOCATION=
ECG_AFTER_STEP=
ECG_PATCH=
ECG_RESUME=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --patch-points) [[ $# -ge 2 ]] || exit 2; ECG_PATCH="$2"; shift 2 ;;
        --resume) ECG_RESUME=true; shift ;;
        --on-allocation) [[ $# -ge 2 ]] || exit 2; ECG_MODE=queue; ECG_ALLOCATION="$2"; shift 2 ;;
        --wait-and-run) [[ $# -ge 2 ]] || exit 2; ECG_MODE=wait; ECG_ALLOCATION="$2"; shift 2 ;;
        --after-step) [[ $# -ge 2 ]] || exit 2; ECG_AFTER_STEP="$2"; shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
case "$ECG_PATCH" in
    30|40|50) ECG_VARIANTS=("$ECG_PATCH") ;;
    all) [[ "$ECG_MODE" != compute ]] || { echo 'all requires an existing allocation queue' >&2; exit 2; }; ECG_VARIANTS=(30 40 50) ;;
    *) echo '--patch-points 30, 40, 50 or all is required' >&2; exit 2 ;;
esac
ECG_RESUME_ARGS=()
[[ "$ECG_RESUME" == false ]] || ECG_RESUME_ARGS=(--resume)

# Read only committed result metadata and small source files; never load signals,
# predictions, checkpoints, torch or a model. 1 means unfinished, 2 identity error.
ecg_report_complete() {
    "$ECG_PREFIX/bin/python" - "$ECG_ROOT" "$1" <<'PY'
import csv, hashlib, json, pathlib, sys
root, points = pathlib.Path(sys.argv[1]), int(sys.argv[2])
out = root / ('results/patch%d_v9_seed42' % points)
mp = out / 'metrics.json'
if not mp.is_file(): sys.exit(1)
m = json.loads(mp.read_text())
if m.get('complete') is not True or m.get('model_stage_complete') is not True: sys.exit(1)
c = json.loads((out / 'config.json').read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
expected = {'code_sha256': root / 'train_patch_transformer_v9.py',
            'model_code_sha256': root / 'patch_transformer_v9.py',
            'launcher_sha256': root / 'train_patch_transformer_v9.slurm',
            'helper_sha256': root / 'train_cnn_transformer_nope.py',
            'helper_model_dependency_sha256': root / 'cnn_transformer_nope.py',
            'statistical_source_sha256': root.parent / '3_benchmarking/finalize_benchmark.py'}
if any(c.get(k) != digest(p) for k, p in expected.items()):
    print('Completed V9 source identity differs; refusing silent reuse', file=sys.stderr); sys.exit(2)
if m.get('model') != 'patch%d_v9' % points or c['run_fingerprint'] != m['run_fingerprint']:
    print('Completed V9 model identity differs', file=sys.stderr); sys.exit(2)
table = out / 'performance_table.csv'
if not table.is_file(): sys.exit(1)
rows = list(csv.DictReader(table.open()))
if len(rows) != 268 or any(r.get('report_status') != 'complete' or r.get('report_row_count') != '268' or r.get('report_fingerprint') != m.get('report_fingerprint') for r in rows): sys.exit(1)
if digest(table) != m.get('performance_table_sha256'): sys.exit(2)
for name in ('training_curves.png', 'macro_f1_comparison.png', 'external_confusion_matrices.png', 'calibration.png'):
    if not (out / name).is_file() or not (out / name).stat().st_size: sys.exit(1)
sys.exit(0)
PY
}

if [[ "$ECG_MODE" != compute ]]; then
    [[ "$ECG_ALLOCATION" =~ ^[0-9]+$ && "$ECG_AFTER_STEP" =~ ^[0-9]+\.[0-9]+$ ]] || {
        echo 'Numeric allocation and prerequisite step are required' >&2; exit 2;
    }
    [[ "${ECG_AFTER_STEP%%.*}" == "$ECG_ALLOCATION" ]] || exit 2
    ECG_QUEUE_LOG="$ECG_ROOT/logs/v9_30tp_job_${ECG_ALLOCATION}.log"
    ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"
    [[ "$ECG_PARENT_STATE" == RUNNING ]] || { echo 'Existing allocation is not RUNNING' >&2; exit 2; }
    for ECG_P in "${ECG_VARIANTS[@]}"; do
        [[ ! -e "$ECG_ROOT/results/patch${ECG_P}_v9_seed42/config.json" || "$ECG_RESUME" == true ]] || {
            echo 'Existing V9 output; use --resume only after the prior step ends' >&2; exit 2;
        }
    done
    if [[ "$ECG_MODE" == queue ]]; then
        tmux has-session -t eeg_a100_48h
        ECG_WINDOWS="$(tmux list-windows -t eeg_a100_48h -F '#{window_name}')"
        if grep -Fxq v9 <<< "$ECG_WINDOWS"; then
            echo 'Existing v9 queue found; refusing duplicate launch' >&2; exit 2;
        fi
        ECG_QUEUE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%j')"
        if grep -Eq '^ecg_patch(30|40|50)_v9$' <<< "$ECG_QUEUE_STEPS"; then
            echo 'Existing V9 step found; refusing duplicate launch' >&2; exit 2;
        fi
        for ECG_P in "${ECG_VARIANTS[@]}"; do
            printf 'QUEUED_V9_UTC=%s PATCH_POINTS=%s ALLOCATION=%s AFTER_STEP=%s ORDER=%s RESUME=%s\n' \
                "$(date -u +%FT%TZ)" "$ECG_P" "$ECG_ALLOCATION" "$ECG_AFTER_STEP" "$ECG_PATCH" "$ECG_RESUME" \
                >> "$ECG_ROOT/logs/v9_${ECG_P}tp_job_${ECG_ALLOCATION}.log"
            printf '%s\n' "$ECG_ALLOCATION" > "$ECG_ROOT/logs/patch${ECG_P}_v9_training_job_id.txt"
        done
        printf -v ECG_TMUX_COMMAND '%q ' bash "$ECG_SCRIPT" --patch-points "$ECG_PATCH" --wait-and-run "$ECG_ALLOCATION" --after-step "$ECG_AFTER_STEP" "${ECG_RESUME_ARGS[@]}"
        tmux new-window -d -t eeg_a100_48h -n v9 "$ECG_TMUX_COMMAND"
        printf 'Queued V9=%s in tmux eeg_a100_48h:v9; parent=%s\n' "$ECG_PATCH" "$ECG_ALLOCATION"
        exit 0
    fi
    exec >> "$ECG_QUEUE_LOG" 2>&1
    ECG_CURRENT=waiting
    ECG_DONE=
    trap 'ECG_STATUS=$?; printf "V9_QUEUE_END_UTC=%s EXIT_CODE=%s ALLOCATION=%s CURRENT=%s COMPLETED=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "$ECG_ALLOCATION" "$ECG_CURRENT" "$ECG_DONE"' EXIT
    trap 'printf "V9_QUEUE_ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
    # One lock on the existing launcher prevents concurrent V9 queue runners.
    exec 9< "$ECG_SCRIPT"
    flock -n 9 || { echo 'Another V9 queue runner holds the launcher lock' >&2; exit 2; }
    ECG_LAST_STATE=
    while :; do
        if ! ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"; then
            printf 'WAIT_QUERY_ERROR_UTC=%s parent unavailable\n' "$(date -u +%FT%TZ)"; sleep 30; continue
        fi
        if [[ -z "$ECG_PARENT_STATE" ]]; then
            printf 'WAIT_QUERY_EMPTY_UTC=%s parent unknown; no step started\n' "$(date -u +%FT%TZ)"; sleep 30; continue
        fi
        [[ "$ECG_PARENT_STATE" == RUNNING ]] || exit 2
        if ! ECG_STEP_STATE="$(sacct -n -P -j "$ECG_AFTER_STEP" --format=JobIDRaw,State,ExitCode | awk -F'|' -v wanted="$ECG_AFTER_STEP" '$1==wanted {print $2 "|" $3; exit}')"; then
            printf 'WAIT_QUERY_ERROR_UTC=%s prerequisite unavailable\n' "$(date -u +%FT%TZ)"; sleep 30; continue
        fi
        if [[ -z "$ECG_STEP_STATE" ]]; then
            printf 'WAIT_QUERY_EMPTY_UTC=%s prerequisite unknown\n' "$(date -u +%FT%TZ)"; sleep 30; continue
        fi
        if [[ "$ECG_STEP_STATE" != "$ECG_LAST_STATE" ]]; then
            printf 'WAIT_UTC=%s AFTER_STEP=%s STATE=%s\n' "$(date -u +%FT%TZ)" "$ECG_AFTER_STEP" "$ECG_STEP_STATE"
            ECG_LAST_STATE="$ECG_STEP_STATE"
        fi
        case "${ECG_STEP_STATE%%|*}" in
            COMPLETED) [[ "$ECG_STEP_STATE" == 'COMPLETED|0:0' ]] || exit 2; break ;;
            FAILED|CANCELLED*|TIMEOUT|PREEMPTED|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|REVOKED) echo 'Prerequisite failed; stop V9 queue' >&2; exit 2 ;;
        esac
        sleep 30
    done
    for ECG_P in "${ECG_VARIANTS[@]}"; do
        ECG_CURRENT="$ECG_P"
        ECG_LOG="$ECG_ROOT/logs/v9_${ECG_P}tp_job_${ECG_ALLOCATION}.log"
        ECG_PARENT_STATE="$(squeue -h -j "$ECG_ALLOCATION" -o '%T')"
        [[ "$ECG_PARENT_STATE" == RUNNING ]] || { echo 'Parent no longer RUNNING' >&2; exit 2; }
        ECG_ACTIVE_STEPS="$(squeue --steps -h -j "$ECG_ALLOCATION" -o '%i|%j' | awk -F'|' '$1 ~ /[.][0-9]+$/')"
        [[ -z "$ECG_ACTIVE_STEPS" ]] || { printf 'Active numeric steps prevent V9 start: %s\n' "$ECG_ACTIVE_STEPS" >&2; exit 2; }
        if ecg_report_complete "$ECG_P"; then
            printf 'SKIP_COMPLETE_V9_UTC=%s PATCH_POINTS=%s no_inference_or_statistics=true\n' "$(date -u +%FT%TZ)" "$ECG_P" >> "$ECG_LOG"
        else
            ECG_CHECK_STATUS=$?
            [[ "$ECG_CHECK_STATUS" -eq 1 ]] || exit "$ECG_CHECK_STATUS"
            ECG_RUN_RESUME=()
            if [[ -e "$ECG_ROOT/results/patch${ECG_P}_v9_seed42/config.json" ]]; then
                [[ "$ECG_RESUME" == true ]] || exit 2
                ECG_RUN_RESUME=(--resume)
            fi
            printf 'START_V9_STEP_REQUEST_UTC=%s PATCH_POINTS=%s RESUME=%s\n' "$(date -u +%FT%TZ)" "$ECG_P" "${ECG_RUN_RESUME[*]:-false}" >> "$ECG_LOG"
            set -x
            srun -p gpu-a100-small -A MCB25081 -t 04:00:00 --jobid="$ECG_ALLOCATION" \
                --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --job-name="ecg_patch${ECG_P}_v9" \
                --chdir="$ECG_ROOT" --open-mode=append --output="$ECG_LOG" --error="$ECG_LOG" \
                bash "$ECG_SCRIPT" --patch-points "$ECG_P" "${ECG_RUN_RESUME[@]}"
            set +x
            ecg_report_complete "$ECG_P" || { echo 'V9 step exited without a complete report; stop queue' >&2; exit 2; }
            printf 'V9_VARIANT_END_UTC=%s PATCH_POINTS=%s EXIT_CODE=0\n' "$(date -u +%FT%TZ)" "$ECG_P" >> "$ECG_LOG"
        fi
        ECG_DONE="${ECG_DONE:+$ECG_DONE,}$ECG_P"
    done
    ECG_CURRENT=complete
    exit 0
fi

[[ -z "$ECG_AFTER_STEP" ]] || { echo '--after-step requires --on-allocation' >&2; exit 2; }
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use Slurm or --on-allocation' >&2; exit 2; }
ECG_OUTPUT="$ECG_ROOT/results/patch${ECG_PATCH}_v9_seed42"
ECG_LOG="$ECG_ROOT/logs/v9_${ECG_PATCH}tp_job_${SLURM_JOB_ID}.log"
exec >> "$ECG_LOG" 2>&1
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s STEP_ID=%s PATCH_POINTS=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "${SLURM_JOB_ID:-none}" "${SLURM_STEP_ID:-batch}" "$ECG_PATCH"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s STEP_ID=%s NODE=%s PATCH_POINTS=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "${SLURM_STEP_ID:-batch}" "$(hostname)" "$ECG_PATCH"
printf '%s\n' "$SLURM_JOB_ID" > "$ECG_ROOT/logs/patch${ECG_PATCH}_v9_training_job_id.txt"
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
sha256sum patch_transformer_v9.py train_patch_transformer_v9.py train_patch_transformer_v9.slurm \
    train_cnn_transformer_nope.py cnn_transformer_nope.py \
    "$ECG_PROJECT/3_benchmarking/finalize_benchmark.py" "$ECG_DATA/training_npz_manifest.json" \
    "$ECG_LABELS/ChapmanShaoxing_splits.csv" "$ECG_LABELS/Ga_splits.csv"
ECG_COMMAND=("$ECG_PREFIX/bin/python" -u "$ECG_ROOT/train_patch_transformer_v9.py" \
    --patch-points "$ECG_PATCH" --data-dir "$ECG_DATA" --label-dir "$ECG_LABELS" --output-dir "$ECG_OUTPUT" \
    --source-results "$ECG_ROOT/results/patch20_v8_seed42" \
    --protocol-dir "$ECG_PROJECT/3_benchmarking" --device cuda --precision bf16 \
    --seed 42 --epochs 100 --batch-size 64 --lr 0.0003 --weight-decay 0.01 \
    --patience 12 --min-delta 0.0001 --workers 0 --threads "$ECG_THREADS" --bootstrap 1000)
"${ECG_COMMAND[@]}" "${ECG_RESUME_ARGS[@]}"
