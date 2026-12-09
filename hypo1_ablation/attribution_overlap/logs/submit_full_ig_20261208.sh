#!/usr/bin/env bash
# Reproduce authorized full-main_v2 input IG using an existing idle A100 allocation.
# Resources: one A100 node, 8 CPU threads, FP32; pilot/test <=1h, main <=4h.
# Environment: existing mosaic Python; input: frozen normalized ECG and hypo1 bundle.
# Output: attribution_overlap/runs/main_v2_input_ig_{pilot_,}RUN_TAG and persisted logs.
# Usage: bash attribution_overlap/logs/submit_full_ig_20261208.sh test|pilot|main [RUN_TAG]
set -Eeuo pipefail
IG_ROOT="${HYPO1_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
IG_PHASE="${1:-pilot}"
IG_TAG="${2:-v1}"
[[ "$IG_PHASE" =~ ^(test|pilot|main)$ ]] || { echo 'Expected test, pilot or main'; exit 2; }
[[ "$IG_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Unsafe run tag'; exit 2; }
IG_REMOTE="${IG_REMOTE_ROOT:-/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation}"
IG_DATA="${IG_DATA_ROOT:-/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz}"
IG_PYTHON="${IG_REMOTE_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
IG_JOB="${IG_ALLOCATION:-3649318}"
IG_TARGET="${IG_SSH_TARGET:-tacc}"
IG_CONTROL="${IG_SSH_CONTROL:-/Users/s441944/.ssh/tacc-recovery-jiafeng24@login2.ls6.tacc.utexas.edu-22}"
IG_SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -T)
[[ -S "$IG_CONTROL" ]] && IG_SSH+=(-S "$IG_CONTROL")
IG_LOG="$IG_ROOT/attribution_overlap/logs/full_ig_${IG_PHASE}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
mkdir -p "$(dirname "$IG_LOG")"
printf 'Execution log: %s\n' "$IG_LOG"
exec 3>&1
exec >> "$IG_LOG" 2>&1
trap 'IG_RC=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$IG_RC"; printf "Finished: exit=%s log=%s\n" "$IG_RC" "$IG_LOG" >&3; exit "$IG_RC"' EXIT
printf 'START_UTC=%s LOCAL_HOST=%s PHASE=%s RUN_TAG=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$IG_PHASE" "$IG_TAG"
printf 'LOCAL_COMMAND='; printf '%q ' bash "$0" "$@"; printf '\n'
shasum -a 256 "$0" "$IG_ROOT/attribution_overlap/analyze.py" "$IG_ROOT/attribution_overlap/run.slurm" "$IG_ROOT/tests/test_attribution_overlap.py"
printf 'SSH_COMMAND='; printf '%q ' "${IG_SSH[@]}" "$IG_TARGET" bash -s -- "$IG_REMOTE" "$IG_DATA" "$IG_PYTHON" "$IG_JOB" "$IG_PHASE" "$IG_TAG"; printf '\n'
"${IG_SSH[@]}" "$IG_TARGET" bash -s -- "$IG_REMOTE" "$IG_DATA" "$IG_PYTHON" "$IG_JOB" "$IG_PHASE" "$IG_TAG" <<'REMOTE'
set -Eeuo pipefail
export HYPO1_PROJECT_ROOT="$1" HYPO1_PYTHON="$3"
IG_DATA="$2" IG_JOB="$4" IG_PHASE="$5" IG_TAG="$6"
cd "$HYPO1_PROJECT_ROOT"
printf 'REMOTE_START_UTC=%s HOST=%s ALLOCATION=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$IG_JOB"
sha256sum attribution_overlap/analyze.py attribution_overlap/run.slurm tests/test_attribution_overlap.py
scontrol show job "$IG_JOB"
IG_STEPS=$(squeue --steps -h -j "$IG_JOB" -o '%i' | awk '!/\.batch$/ && !/\.extern$/ {print}')
[[ -z "$IG_STEPS" ]] || { printf 'Allocation has active steps; refusing overlap: %s\n' "$IG_STEPS"; exit 3; }
IG_LIMIT=01:00:00
IG_ARGS=(test --device cpu)
if [[ "$IG_PHASE" != test ]]; then
  IG_RUN="main_v2_input_ig_${IG_TAG}"
  [[ "$IG_PHASE" != pilot ]] || IG_RUN="main_v2_input_ig_pilot_${IG_TAG}"
  IG_OUT="$HYPO1_PROJECT_ROOT/attribution_overlap/runs/$IG_RUN"
  [[ ! -e "$IG_OUT" ]] || { echo "Output already exists: $IG_OUT"; exit 4; }
  IG_ARGS=(full-ig --data-dir "$IG_DATA" --output "$IG_OUT" --device cuda
    --per-stratum 50 --steps 128 --max-steps 1024 --record-batch 4
    --internal-batch 64 --threads 8 --seed 20261208)
  if [[ "$IG_PHASE" == pilot ]]; then IG_ARGS+=(--pilot-only); else IG_LIMIT=04:00:00; fi
fi
IG_CMD=(srun --jobid="$IG_JOB" --partition=gpu-a100-small --account=MCB25081
  --nodes=1 --ntasks=1 --cpus-per-task=8 --exact --exclusive --time="$IG_LIMIT"
  --job-name="full_ig_$IG_PHASE" --chdir="$HYPO1_PROJECT_ROOT"
  bash attribution_overlap/run.slurm "${IG_ARGS[@]}")
printf 'COMPUTE_COMMAND='; printf '%q ' "${IG_CMD[@]}"; printf '\n'
"${IG_CMD[@]}"
printf 'REMOTE_END_UTC=%s EXIT_STATUS=0\n' "$(date -u +%FT%TZ)"
REMOTE
