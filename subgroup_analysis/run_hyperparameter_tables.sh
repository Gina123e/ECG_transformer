#!/usr/bin/env bash
# Frozen V2 HPO table export: 1 CPU process, suggested 4 GB RAM / 10 min; no GPU.
# Inputs: hypersearch_bench/campaigns/main_v2_valf1_43_runs frozen metadata.
# Outputs: subgroup_analysis/results/{hyperparameter_tables.xlsx,table1_model_macro_f1.csv,
#          table2_model_hyperparameters.csv,hyperparameter_tables_manifest.json},
#          subgroup_analysis/HYPERPARAMETER_TABLES.md and timestamped logs/previews.
# Environment: bundled Node + @oai/artifact-tool and Python 3 standard library.
# No training, checkpoint loading, subgroup recomputation or source-data mutation.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_RUNTIME="${CODEX_DEPENDENCIES:-$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies}"
TASK_NODE="${NODE_BIN:-$TASK_RUNTIME/node/bin/node}"
TASK_PYTHON="${PYTHON_BIN:-$TASK_RUNTIME/python/bin/python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export HPO_ARCHIVE="${HPO_ARCHIVE:-$TASK_PROJECT/hypersearch_bench/campaigns/main_v2_valf1_43_runs}"
export ARTIFACT_MODULE_PATH="${ARTIFACT_MODULE_PATH:-$TASK_RUNTIME/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TASK_DIR/logs"
run_hyperparameter_tables() (
  TASK_TEMP="$(mktemp -d "${TMPDIR:-/tmp}/hyperparameter_tables.XXXXXX")"
  trap 'rc=$?; rm -f "$TASK_TEMP/node_modules"; rmdir "$TASK_TEMP"; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_PROCESSES=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-none_local}" "$(hostname)" "$$"
  printf 'INPUT=%s OUTPUT=%s/results\n' "$HPO_ARCHIVE" "$TASK_DIR"
  printf 'NODE='; "$TASK_NODE" --version
  printf 'PYTHON='; "$TASK_PYTHON" --version
  printf 'ARTIFACT_MODULE_PATH=%s\n' "$ARTIFACT_MODULE_PATH"
  test -f "$ARTIFACT_MODULE_PATH"
  ln -s "$TASK_RUNTIME/node/node_modules" "$TASK_TEMP/node_modules"
  shasum -a 256 "$TASK_DIR/export_hyperparameter_tables.mjs" "$TASK_DIR/run_hyperparameter_tables.sh" "$TASK_PROJECT/hypersearch_bench/v2_training_archive.py"
  printf 'COMMAND='; printf '%q ' "$TASK_PYTHON" "$TASK_PROJECT/hypersearch_bench/v2_training_archive.py" --archive "$HPO_ARCHIVE" verify --checkpoints none; printf '\n'
  "$TASK_PYTHON" "$TASK_PROJECT/hypersearch_bench/v2_training_archive.py" --archive "$HPO_ARCHIVE" verify --checkpoints none
  printf 'COMMAND='; printf '%q ' "$TASK_NODE" "$TASK_DIR/export_hyperparameter_tables.mjs" "$@"; printf '\n'
  "$TASK_NODE" "$TASK_DIR/export_hyperparameter_tables.mjs" "$@"
)
run_hyperparameter_tables "$@" 2>&1 | tee -a "$TASK_DIR/logs/hyperparameter_tables_run_${TASK_STAMP}.log"
