#!/usr/bin/env bash
# Presentation export: one CPU process; allow 4 GB RAM and 10 minutes; no GPU.
# Inputs: completed subgroup_analysis/results/*.csv and 9 existing figure pairs.
# Outputs: results/subgroup_tables.xlsx, FIGURES_AND_TABLES.html,
#          results/subgroup_figures_and_tables.zip, export manifest and logs.
# Environment: Node.js with @oai/artifact-tool, Python 3 standard library.
# ARTIFACT_MODULE_PATH must identify the supported artifact-tool import location.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_NODE="${NODE_BIN:-node}"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TASK_DIR/logs"
run_export() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$(hostname)" "$$"
  printf 'INPUT=completed_statistics_and_figures OUTPUT=%s\n' "$TASK_DIR"
  : "${ARTIFACT_MODULE_PATH:?Set ARTIFACT_MODULE_PATH to the installed @oai/artifact-tool import path}"
  printf 'NODE_VERSION='; "$TASK_NODE" --version
  printf 'ARTIFACT_MODULE_PATH=%s\nCOMMAND=' "$ARTIFACT_MODULE_PATH"
  printf '%q ' "$TASK_NODE" "$TASK_DIR/export_tables.mjs" "$@"
  printf '\n'
  "$TASK_PYTHON" - "$TASK_DIR" <<'PY'
from pathlib import Path
import hashlib,json,sys,platform
root=Path(sys.argv[1])
print('PYTHON_VERSION',sys.version.replace('\n',' '),'PLATFORM',platform.platform())
for rel in ['export_tables.mjs','run_export.sh']:
    print('SOURCE_SHA256',rel,hashlib.sha256((root/rel).read_bytes()).hexdigest())
manifest=json.loads((root/'results/manifest.json').read_text())
assert manifest['status']=='complete'
for rel,want in manifest['outputs'].items():
    assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==want,rel
print('FROZEN_OUTPUT_HASHES_PASS',len(manifest['outputs']))
PY
  "$TASK_NODE" "$TASK_DIR/export_tables.mjs" "$@"
  "$TASK_PYTHON" - "$TASK_DIR" <<'PY'
from pathlib import Path
import datetime,hashlib,json,sys,zipfile
root=Path(sys.argv[1])
required=['FIGURES_AND_TABLES.html','results/subgroup_tables.xlsx','README.md','REPORT.md',
          'export_tables.mjs','run_export.sh','results/manifest.json',
          'results/subgroup_metrics.csv','results/subgroup_support.csv',
          'results/subgroup_differences.csv','results/confusion_rates.csv',
          'results/label_difference_summary.csv','results/training_metadata_coverage.csv',
          'results/class_distribution.csv','results/confusion_matrices.json']
original=json.loads((root/'results/manifest.json').read_text())
required += [rel for rel in original['outputs'] if rel.startswith('figures/') and Path(rel).suffix in {'.png','.pdf'}]
files={rel:hashlib.sha256((root/rel).read_bytes()).hexdigest() for rel in required}
assert sum(rel.endswith('.png') for rel in files)==9
assert sum(rel.endswith('.pdf') for rel in files)==9
manifest={'status':'complete','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'purpose':'Presentation export of completed frozen-model statistics; no new model evaluation or bootstrap.',
          'files':files,'bundle':'results/subgroup_figures_and_tables.zip'}
mp=root/'results/presentation_manifest.json'
mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
bundle=root/manifest['bundle']
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for rel in required+['results/presentation_manifest.json']:
        z.write(root/rel,arcname=rel)
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    for rel,want in files.items():assert hashlib.sha256(z.read(rel)).hexdigest()==want,rel
print('PACKAGE_VALIDATION_PASS',len(files),'files plus manifest')
print('BUNDLE_SHA256',hashlib.sha256(bundle.read_bytes()).hexdigest(),str(bundle))
PY
)
run_export "$@" 2>&1 | tee -a "$TASK_DIR/logs/export_${TASK_STAMP}.log"
