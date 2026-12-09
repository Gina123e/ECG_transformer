#!/bin/bash
#SBATCH --job-name=ecg_training_npz
#SBATCH --account=MCB25081
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/training_npz_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/training_npz_%j.err

set -Eeuo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

NPZ_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
NPZ_AUDIT="$NPZ_PROJECT/1_data_check/normalization_input_audit"
NPZ_SOURCE="$NPZ_PROJECT/data_normalized_500hz"
NPZ_OUTPUT="$NPZ_SOURCE"
NPZ_PROGRAM="$NPZ_PROJECT/1_data_check/3_export_training_npz.py"
NPZ_LABELS="$NPZ_AUDIT/benchmd_labels/ptbxl_splits.csv"
NPZ_PYTHON=/opt/apps/intel19/python3/3.9.7/bin/python3
NPZ_COMPRESSION="${TRAINING_NPZ_COMPRESSION:-stored}"
NPZ_JOB="${SLURM_JOB_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)-$$}"

trap 'NPZ_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$NPZ_STATUS" "$NPZ_JOB"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR

printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$(date -u +%FT%TZ)" "$NPZ_JOB" "$(hostname)"
printf 'RESOURCE=1_node_1_task_4_requested_CPUs_no_GPU; THREADS=1; TIME_LIMIT=00:30:00\n'
printf 'INPUT=%s OUTPUT=%s LABELS=%s COMPRESSION=%s\n' "$NPZ_SOURCE" "$NPZ_OUTPUT" "$NPZ_LABELS" "$NPZ_COMPRESSION"
printf 'POLICY=existing_train_only_zscore; first_2500; 12_leads; saved_BenchMD_0_1_3_6_to_0_1_2_3; official_folds\n'
uname -a
ulimit -a
if type module >/dev/null 2>&1; then module list 2>&1; fi
"$NPZ_PYTHON" - <<'PY'
import json, os, platform, sys
import numpy, scipy
keys = ('SLURM_JOB_ID', 'SLURM_JOB_NODELIST', 'SLURM_JOB_ACCOUNT', 'SLURM_JOB_PARTITION',
        'SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE', 'SLURM_JOB_CPUS_PER_NODE',
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
print('ENVIRONMENT=' + json.dumps({'python': sys.version, 'executable': sys.executable,
    'platform': platform.platform(), 'numpy': numpy.__version__, 'scipy': scipy.__version__,
    'resources': {k: os.environ.get(k) for k in keys}}, sort_keys=True), flush=True)
PY

NPZ_SNAPSHOT="$NPZ_AUDIT/training_npz_code_${NPZ_JOB}.tar.gz"
test ! -e "$NPZ_SNAPSHOT"
tar -czf "$NPZ_SNAPSHOT" -C "$NPZ_PROJECT" \
    1_data_check/3_export_training_npz.py 1_data_check/3_export_training_npz.slurm \
    scripts/normalization/load_normalized.py scripts/normalization/test_normalize_ecg.py \
    scripts/normalization/normalize_ecg.py 1_data_check/1_extract_ptbxl.py \
    1_data_check/normalization_input_audit/benchmd_labels/ptbxl_splits.csv \
    1_data_check/normalization_input_audit/benchmd_labels/provenance_manifest.json
sha256sum "$NPZ_SNAPSHOT" "$NPZ_PROGRAM" "$NPZ_PROJECT/1_data_check/3_export_training_npz.slurm" \
    "$NPZ_PROJECT/scripts/normalization/test_normalize_ecg.py" \
    "$NPZ_PROJECT/scripts/normalization/load_normalized.py" "$NPZ_LABELS" \
    "$NPZ_SOURCE/manifest.json" "$NPZ_SOURCE/normalization_stats.json"

printf 'TEST_COMMAND: cd scripts/normalization && %q -m unittest -v test_normalize_ecg\n' "$NPZ_PYTHON"
(
    cd "$NPZ_PROJECT/scripts/normalization"
    "$NPZ_PYTHON" -m unittest -v test_normalize_ecg 2>&1
)

NPZ_COMMAND=("$NPZ_PYTHON" -u "$NPZ_PROGRAM" --project-root "$NPZ_PROJECT" \
    --source-root "$NPZ_SOURCE" --output-dir "$NPZ_OUTPUT" \
    --label-csv "$NPZ_LABELS" --compression "$NPZ_COMPRESSION")
if [[ "${TRAINING_NPZ_VERIFY:-0}" == 1 ]]; then NPZ_COMMAND+=(--verify); fi
printf 'COMMAND:'
printf ' %q' "${NPZ_COMMAND[@]}"
printf '\n'
"${NPZ_COMMAND[@]}"
