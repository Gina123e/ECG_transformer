#!/bin/bash
#SBATCH --job-name=ptbxl_extract
#SBATCH --account=MCB25081
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/ptbxl_extract_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/ptbxl_extract_%j.err

set -Eeuo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

EXTRACT_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
EXTRACT_PROGRAM="$EXTRACT_PROJECT/1_data_check/1_extract_ptbxl.py"
EXTRACT_LAUNCHER="$EXTRACT_PROJECT/1_data_check/1_extract_ptbxl.slurm"
EXTRACT_READER="$EXTRACT_PROJECT/scripts/normalization/normalize_ecg.py"
EXTRACT_AUDIT="$EXTRACT_PROJECT/1_data_check/normalization_input_audit"
EXTRACT_OUTPUT="$EXTRACT_PROJECT/1_data_check/ptbxl_splits_500hz"
EXTRACT_PYTHON=/opt/apps/intel19/python3/3.9.7/bin/python3
EXTRACT_COMPRESSION="${PTBXL_EXTRACT_COMPRESSION:-stored}"
EXTRACT_SNAPSHOT_TEMP=""

trap 'EXTRACT_EXIT_STATUS=$?; if [[ -n "$EXTRACT_SNAPSHOT_TEMP" && -f "$EXTRACT_SNAPSHOT_TEMP" ]]; then rm -- "$EXTRACT_SNAPSHOT_TEMP"; fi; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$EXTRACT_EXIT_STATUS" "${SLURM_JOB_ID:-manual}"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR

printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SLURM_JOB_ID:-manual}" "$(hostname)"
printf 'PROJECT=%s OUTPUT=%s CPU_COUNT=%s COMPRESSION=%s\n' "$EXTRACT_PROJECT" "$EXTRACT_OUTPUT" "${SLURM_CPUS_PER_TASK:-4}" "$EXTRACT_COMPRESSION"
printf 'POLICY=original_physical_mV; float64_N_12_5000; folds1-8_train_9_validation_10_test; no_normalization\n'
printf 'WORKING_DIRECTORY=%s\n' "$PWD"

EXTRACT_SNAPSHOT_ID="${SLURM_JOB_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
EXTRACT_SNAPSHOT="$EXTRACT_AUDIT/ptbxl_extract_code_${EXTRACT_SNAPSHOT_ID}.tar.gz"
if [[ -e "$EXTRACT_SNAPSHOT" || -L "$EXTRACT_SNAPSHOT" ]]; then
    printf 'Refusing to overwrite existing code snapshot: %s\n' "$EXTRACT_SNAPSHOT" >&2
    exit 1
fi
EXTRACT_SNAPSHOT_TEMP=$(mktemp "$EXTRACT_AUDIT/.ptbxl_extract_code_${EXTRACT_SNAPSHOT_ID}.XXXXXX.tar.gz")
tar -czf "$EXTRACT_SNAPSHOT_TEMP" \
    -C "$EXTRACT_PROJECT/1_data_check" 1_extract_ptbxl.py 1_extract_ptbxl.slurm \
    -C "$EXTRACT_PROJECT/scripts/normalization" normalize_ecg.py test_normalize_ecg.py load_normalized.py
# Hard-link publication is atomic and fails if the final name already exists.
ln "$EXTRACT_SNAPSHOT_TEMP" "$EXTRACT_SNAPSHOT"
rm -- "$EXTRACT_SNAPSHOT_TEMP"
EXTRACT_SNAPSHOT_TEMP=""
printf 'CODE_SNAPSHOT=%s\n' "$EXTRACT_SNAPSHOT"
sha256sum "$EXTRACT_SNAPSHOT"

uname -a
ulimit -a
if type module >/dev/null 2>&1; then
    module list 2>&1
fi

sha256sum "$EXTRACT_PROGRAM" "$EXTRACT_LAUNCHER" "$EXTRACT_READER" "$EXTRACT_PYTHON" \
    "$EXTRACT_PROJECT/scripts/normalization/test_normalize_ecg.py" \
    "$EXTRACT_PROJECT/scripts/normalization/load_normalized.py" \
    "$EXTRACT_AUDIT/official_manifests/ptbxl.SHA256SUMS.txt" \
    "$EXTRACT_PROJECT/data/1.data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"

"$EXTRACT_PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import numpy
import scipy

print("RUNTIME=" + json.dumps({"python": sys.version, "executable": sys.executable,
    "platform": platform.platform(), "numpy": numpy.__version__, "scipy": scipy.__version__,
    "sys_path": sys.path}, sort_keys=True), flush=True)
# Record computational and scheduler settings, without dumping unrelated secrets.
names = {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "LOADEDMODULES", "MODULEPATH", "LANG", "LC_ALL",
    "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_NODELIST", "SLURM_NNODES", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
    "SLURM_JOB_CPUS_PER_NODE", "SLURM_CLUSTER_NAME", "SLURM_SUBMIT_DIR", "SLURM_SUBMIT_HOST",
    "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"}
prefixes = ("OMP_", "OPENBLAS_", "MKL_", "NUMEXPR_")
print("COMPUTE_ENVIRONMENT=" + json.dumps({key: value for key, value in os.environ.items()
    if key in names or key.startswith(prefixes)}, sort_keys=True), flush=True)
for package in (numpy, scipy):
    path = Path(package.__file__)
    print("DEPENDENCY_FILE=" + json.dumps({"package": package.__name__, "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, sort_keys=True), flush=True)
print("NUMPY_BUILD_CONFIGURATION", flush=True)
numpy.show_config()
print("SCIPY_BUILD_CONFIGURATION", flush=True)
scipy.show_config()
PY

EXTRACT_COMMAND=("$EXTRACT_PYTHON" -u "$EXTRACT_PROGRAM" \
    --project-root "$EXTRACT_PROJECT" --output-dir "$EXTRACT_OUTPUT" \
    --source-manifest-dir "$EXTRACT_AUDIT/official_manifests" \
    --compression "$EXTRACT_COMPRESSION")
if [[ "${PTBXL_EXTRACT_VERIFY:-0}" == "1" ]]; then
    EXTRACT_COMMAND+=(--verify)
fi
printf 'COMMAND:'
printf ' %q' "${EXTRACT_COMMAND[@]}"
printf '\n'
"${EXTRACT_COMMAND[@]}"
