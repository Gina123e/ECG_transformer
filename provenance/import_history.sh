#!/usr/bin/env bash
# Local CPU metadata-only migration. One process; no GPU, training, or inference.
# Inputs: original models/, 2_transformer_implementation/, 3_benchmarking/.
# Outputs: model/runs, model/reports, provenance manifests/snapshots.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p model/reports/import_logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="model/reports/import_logs/import_${STAMP}_$$.log"
export OMP_NUM_THREADS=1
set +e
{ printf 'SUBMISSION_COMMAND bash provenance/import_history.sh\n'; python3 provenance/import_history.py; } 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
printf 'WRAPPER_END_UTC %s EXIT_CODE %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$STATUS" | tee -a "$LOG"
exit "$STATUS"
