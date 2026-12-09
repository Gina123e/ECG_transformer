#!/bin/bash
#SBATCH --job-name=ecg_normalize
#SBATCH --account=MCB25081
#SBATCH --partition=development
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/normalization_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/normalization_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_CODE="$ECG_PROJECT/scripts/normalization"
ECG_AUDIT="$ECG_PROJECT/1_data_check/normalization_input_audit"
ECG_PYTHON=/opt/apps/intel19/python3/3.9.7/bin/python3
ECG_RATE="${ECG_SAMPLING_RATE:-500}"
ECG_OUTPUT="$ECG_PROJECT/data_normalized_${ECG_RATE}hz"
ECG_RUN_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# Slurm keeps stdout and stderr in the audit folder, including failed runs.
trap 'ECG_EXIT_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ECG_EXIT_STATUS" "${SLURM_JOB_ID:-manual}"' EXIT
printf 'START_UTC=%s JOB_ID=%s NODE=%s\n' "$ECG_RUN_START" "${SLURM_JOB_ID:-manual}" "$(hostname)"
printf 'PROJECT=%s OUTPUT=%s SAMPLING_RATE=%s CPU_COUNT=%s\n' "$ECG_PROJECT" "$ECG_OUTPUT" "$ECG_RATE" "${SLURM_CPUS_PER_TASK:-1}"
printf 'POLICY=PTB-XL_train_only_per_lead_zscore; external_quarantine_103_user_approved\n'
"$ECG_PYTHON" -c 'import sys,numpy,scipy; print("PYTHON="+sys.version.split()[0]+" NUMPY="+numpy.__version__+" SCIPY="+scipy.__version__)'
sha256sum "$ECG_CODE/normalize_ecg.py" "$ECG_CODE/run_normalization.slurm" \
    "$ECG_AUDIT/quarantine_plan.json" "$ECG_AUDIT/header_repairs/header_repairs.json"

if [[ "${ECG_REUSE_VERIFIED_AUDIT:-1}" == "1" ]]; then
    "$ECG_PYTHON" - "$ECG_AUDIT/report.json" "$ECG_RATE" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
assert report.get("complete") is True, "Source audit is incomplete"
assert report.get("full_checksum_verified") is True, "Full source checksum audit required"
assert report.get("sampling_rate") == int(sys.argv[2]), "Source audit rate differs"
assert report.get("challenge_sources") == ["georgia"], "Source audit selection differs"
assert len(report.get("datasets", [])) == 3, "All three source audits required"
assert all(d.get("complete") is True and d.get("full_checksum_verified") is True
           for d in report["datasets"]), "A source audit is incomplete"
print("Reusing completed source audit; normalization still verifies source hashes on read.", flush=True)
PY
else
    "$ECG_PYTHON" -u "$ECG_CODE/prepare_sources.py" \
        --project-root "$ECG_PROJECT" --audit-dir "$ECG_AUDIT" \
        --sampling-rate "$ECG_RATE" --challenge-sources georgia \
        --offline-manifests --repair --workers 4
fi

ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_CODE/normalize_ecg.py" \
    --project-root "$ECG_PROJECT" --output-dir "$ECG_OUTPUT" \
    --sampling-rate "$ECG_RATE" --challenge-sources georgia \
    --source-manifest-dir "$ECG_AUDIT/official_manifests" \
    --header-repairs "$ECG_AUDIT/header_repairs/header_repairs.json" \
    --quarantine-plan "$ECG_AUDIT/quarantine_plan.json")
printf 'COMMAND:'
printf ' %q' "${ECG_COMMAND[@]}"
printf '\n'
"${ECG_COMMAND[@]}"

cp "$ECG_CODE/README.md" "$ECG_OUTPUT/README.md"
cp "$ECG_CODE/load_normalized.py" "$ECG_OUTPUT/load_normalized.py"
mkdir -p "$ECG_OUTPUT/metadata" "$ECG_OUTPUT/licenses"
cp "$ECG_AUDIT/report.json" "$ECG_OUTPUT/metadata/source_integrity_report.json"
cp "$ECG_AUDIT/waveform_quality_audit.json" "$ECG_OUTPUT/metadata/waveform_quality_audit.json"
cp -R "$ECG_AUDIT/header_repairs" "$ECG_OUTPUT/metadata/"
cp "$ECG_PROJECT/data/1.data/physionet.org/files/ptb-xl/1.0.3/scp_statements.csv" \
    "$ECG_OUTPUT/metadata/ptbxl_scp_statements.csv"
cp "$ECG_PROJECT/data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv" \
    "$ECG_OUTPUT/metadata/ecg_arrhythmia_condition_names.csv"
cp "$ECG_PROJECT/data/1.data/physionet.org/files/ptb-xl/1.0.3/LICENSE.txt" \
    "$ECG_OUTPUT/licenses/ptbxl.txt"
cp "$ECG_PROJECT/data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/LICENSE.txt" \
    "$ECG_OUTPUT/licenses/ecg_arrhythmia.txt"
cp "$ECG_PROJECT/data/3.data/LICENSE.txt" "$ECG_OUTPUT/licenses/challenge2021_georgia.txt"
