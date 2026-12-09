#!/usr/bin/env bash
# Local image rendering: 1 CPU thread, no GPU, expected memory below 256 MB.
# Python 3 + Pillow; existing bundled environment is reused.
# Input: Markdown table, or authenticated best-model CSV with --layout best-metrics.
# Output: PNG and validation metadata; best-metrics also exports SVG/title/caption.
set -euo pipefail
task_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task_python=${ECG_TABLE_PYTHON:-/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3}
cd "$task_root"
task_log="model/logs/model_comparison_table_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
printf 'Render log: %s\n' "$task_log"
exec >> "$task_log" 2>&1
trap 'task_status=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$task_status"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
printf 'START_UTC=%s\nRESOURCES=1_CPU_no_GPU\nJOB_ID=local_PID_%s\n' "$(date -u +%FT%TZ)" "$$"
task_args=("$task_python" model/render_model_comparison_table.py
  --input "$task_root/model/reports/model_comparison_table_source.md"
  --output "$task_root/model/reports/model_comparison_table.png" --dpi 300)
printf 'COMMAND='
printf '%q ' "${task_args[@]}" "$@"
printf '\n'
"${task_args[@]}" "$@"
