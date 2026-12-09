#!/usr/bin/env bash
# Canonical entry for the internal patch/Transformer-input IG task.
# Reuses the project's single analysis implementation; no copied model/code.
set -Eeuo pipefail
IG_TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IG_PROJECT_DIR="$(cd "$IG_TASK_DIR/.." && pwd)"
IG_BUNDLE_DIR="$IG_PROJECT_DIR/hypo1_ablation"
IG_SHARED_DIR="$IG_BUNDLE_DIR/attribution_overlap"
IG_ACTION="${1:-help}"
if [[ "$IG_ACTION" == help || "$IG_ACTION" == --help || "$IG_ACTION" == -h ]]; then
  cat <<'HELP'
Usage, from the workspace root:
  bash IG/run.sh verify
  bash IG/run.sh figure [NEW_REPORT_NAME]
  IG_DEVICE=cpu IG_THREADS=4 bash IG/run.sh compute [pilot|main] [NEW_RUN_TAG]
  bash IG/run.sh cross [pilot|main] [NEW_RUN_TAG]

figure: redraw the four-class 4x2 sheet from saved main_v2_internal_ig_v1 maps;
        one CPU, no GPU/inference. Results stay in IG/runs/<run>/<report>.
compute: recompute both 256x100 boundaries, true-class targets, mean/zero
         induced references; default CPU/four threads, or explicit IG_DEVICE=mps.
         Pilot uses24 existing records; main uses1200. Existing outputs refused.
verify: check moved-file hashes, old-path aliases and all internal-IG manifests.
cross: all correctly classified test ECGs, PTB-XL fold10 reference versus both
       external cohorts, at both IG boundaries. Default: existing idle remote
       allocation 3649318, one A100, eight CPU threads, at most four hours.
       Pilot uses --pilot-only and no bootstrap; main uses 1,000 bootstrap draws.
       IG_CROSS_MODE=local IG_DATA_DIR=/path/to/data enables local computation.
       Recomputes all selected maps using the same numerical execution settings.
       Existing result paths are refused.

All executions log command, resources, environment, checksums and exit in IG/logs.
IG_PYTHON overrides the existing local attention environment. Detailed numerical
settings (IG_STEPS, IG_MAX_STEPS, etc.) are inherited by the existing launcher.
HELP
  exit 0
fi
IG_PYTHON="${IG_PYTHON:-/private/tmp/ecg-attention-venv/bin/python}"
[[ -x "$IG_PYTHON" ]] || { echo "Python unavailable: $IG_PYTHON"; exit 2; }
IG_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
IG_LOG="$IG_TASK_DIR/logs/task_${IG_ACTION}_${IG_STAMP}.log"
mkdir -p "$IG_TASK_DIR/logs"
printf 'Execution log: %s\n' "$IG_LOG"
exec 3>&1
exec >> "$IG_LOG" 2>&1
trap 'IG_EXIT=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$IG_EXIT"; printf "Finished: exit=%s log=%s\n" "$IG_EXIT" "$IG_LOG" >&3; exit "$IG_EXIT"' EXIT
printf 'START_UTC=%s JOB_ID=local GPU=%s CPU_THREADS=%s\n' "$(date -u +%FT%TZ)" "${IG_DEVICE:-none}" "${IG_THREADS:-1}"
printf 'COMMAND='; printf '%q ' bash "$0" "$@"; printf '\n'
printf 'ENV IG_DEVICE=%s IG_THREADS=%s IG_PYTHON=%s\n' "${IG_DEVICE:-cpu}" "${IG_THREADS:-4}" "$IG_PYTHON"
shasum -a 256 "$IG_TASK_DIR/run.sh" "$IG_TASK_DIR/analyze.py" "$IG_SHARED_DIR/run_internal_ig.sh" "$IG_SHARED_DIR/render_full_ig.sh"
"$IG_PYTHON" --version
cd "$IG_PROJECT_DIR"
case "$IG_ACTION" in
  figure)
    [[ $# -le 2 ]] || { echo 'Expected figure [NEW_REPORT_NAME]'; exit 2; }
    IG_REPORT="${2:-class_examples_sheet_${IG_STAMP}}"
    REPORT_PYTHON="$IG_PYTHON" REPORT_MODE=internal-ig-class-sheet BOOTSTRAP=0 \
      REPORT_LOG_DIR="$IG_TASK_DIR/logs" \
      bash "$IG_SHARED_DIR/render_full_ig.sh" "$IG_TASK_DIR/runs/main_v2_internal_ig_v1" "$IG_REPORT"
    ;;
  compute)
    [[ $# -le 3 ]] || { echo 'Expected compute [pilot|main] [NEW_RUN_TAG]'; exit 2; }
    IG_PHASE="${2:-pilot}"; IG_TAG="${3:-$IG_STAMP}"
    printf 'COMPUTE_RESOURCES=device:%s torch_threads:%s\n' "${IG_DEVICE:-cpu}" "${IG_THREADS:-4}"
    HYPO1_PROJECT_ROOT="$IG_BUNDLE_DIR" IG_LOCAL_PYTHON="$IG_PYTHON" \
      IG_OUTPUT_ROOT="$IG_TASK_DIR/runs" IG_LOG_ROOT="$IG_TASK_DIR/logs" \
      IG_INPUT_RUN="$IG_SHARED_DIR/runs/main_v2_input_ig_v1" \
      bash "$IG_SHARED_DIR/run_internal_ig.sh" local "$IG_PHASE" "$IG_TAG"
    ;;
  cross)
    [[ $# -le 3 ]] || { echo 'Expected cross [pilot|main] [NEW_RUN_TAG]'; exit 2; }
    IG_PHASE="${2:-pilot}"; IG_TAG="${3:-$IG_STAMP}"
    IG_MODE="${IG_CROSS_MODE:-remote}"
    [[ "$IG_PHASE" =~ ^(pilot|main)$ ]] || { echo 'Expected phase pilot or main'; exit 2; }
    [[ "$IG_MODE" =~ ^(local|remote)$ ]] || { echo 'Expected IG_CROSS_MODE=local or remote'; exit 2; }
    [[ "$IG_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Unsafe run tag'; exit 2; }
    IG_RUN="main_v2_cross_institution_correct_${IG_TAG}"
    [[ "$IG_PHASE" != pilot ]] || IG_RUN="main_v2_cross_institution_correct_pilot_${IG_TAG}"
    IG_OUTPUT="$IG_TASK_DIR/runs/$IG_RUN"
    [[ ! -e "$IG_OUTPUT" ]] || { echo "Output already exists: $IG_OUTPUT"; exit 4; }
    IG_STEPS="${IG_STEPS:-128}"; IG_MAX_STEPS="${IG_MAX_STEPS:-2048}"
    IG_RECORD_BATCH="${IG_RECORD_BATCH:-4}"; IG_INTERNAL_BATCH="${IG_INTERNAL_BATCH:-64}"
    IG_BOOTSTRAP="${IG_BOOTSTRAP:-1000}"; IG_SEED="${IG_SEED:-20261208}"
    [[ "$IG_PHASE" != pilot ]] || IG_BOOTSTRAP=0
    for IG_NUMBER in "$IG_STEPS" "$IG_MAX_STEPS" "$IG_RECORD_BATCH" "$IG_INTERNAL_BATCH" "$IG_SEED"; do
      [[ "$IG_NUMBER" =~ ^[1-9][0-9]*$ ]] || { echo 'Numerical settings must be positive integers'; exit 2; }
    done
    [[ "$IG_BOOTSTRAP" =~ ^[0-9]+$ ]] || { echo 'Bootstrap count must be a nonnegative integer'; exit 2; }
    IG_ARGS=(cross-institution-ig --cohorts test chapman_shaoxing georgia
      --steps "$IG_STEPS" --max-steps "$IG_MAX_STEPS"
      --record-batch "$IG_RECORD_BATCH" --internal-batch "$IG_INTERNAL_BATCH"
      --bootstrap "$IG_BOOTSTRAP" --seed "$IG_SEED")
    [[ "$IG_PHASE" != pilot ]] || IG_ARGS+=(--pilot-only)
    [[ -z "${IG_REUSE_IG_RUN:-}" ]] || { echo 'Cached IG reuse is unsupported for this task; unset IG_REUSE_IG_RUN to recompute all selected maps.'; exit 2; }
    printf 'RECOMPUTE_ALL_SELECTED_MAPS=true\n'
    printf 'CROSS_MODE=%s PHASE=%s OUTPUT=%s STEPS=%s MAX_STEPS=%s RECORD_BATCH=%s INTERNAL_BATCH=%s BOOTSTRAP=%s SEED=%s\n' \
      "$IG_MODE" "$IG_PHASE" "$IG_OUTPUT" "$IG_STEPS" "$IG_MAX_STEPS" "$IG_RECORD_BATCH" "$IG_INTERNAL_BATCH" "$IG_BOOTSTRAP" "$IG_SEED"
    cd "$IG_BUNDLE_DIR"
    IG_DEPLOY=(attribution_overlap/analyze.py attribution_overlap/run.slurm tests/test_attribution_overlap.py)
    shasum -a 256 "${IG_DEPLOY[@]}" model/configs/best_hyperpara.yaml \
      model/runs/main_v2/main_v2_valf1_earlystop_seed44/selection.json \
      model/runs/main_v2/main_v2_valf1_earlystop_seed44/checkpoints/best.pt
    "$IG_PYTHON" - <<'HASHES'
import hashlib, json
from pathlib import Path
root = Path('model/runs/main_v2/main_v2_valf1_earlystop_seed44/source_snapshot')
print('FROZEN_SOURCE_SHA256=' + json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(root.rglob('*')) if p.is_file()}, sort_keys=True))
HASHES
    if [[ "$IG_MODE" == local ]]; then
      IG_DEVICE="${IG_DEVICE:-cpu}"; IG_THREADS="${IG_THREADS:-4}"
      IG_DATA_DIR="${IG_DATA_DIR:?Set IG_DATA_DIR to the normalized 500 Hz waveform directory}"
      [[ "$IG_DEVICE" =~ ^(cpu|mps|cuda)$ && "$IG_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid device or threads'; exit 2; }
      [[ -d "$IG_DATA_DIR" ]] || { echo "Missing data directory: $IG_DATA_DIR"; exit 2; }
      printf 'RESOURCES=nodes:1 device:%s torch_threads:%s JOB_ID=%s STEP_ID=%s DATA_DIR=%s\n' \
        "$IG_DEVICE" "$IG_THREADS" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-none}" "$IG_DATA_DIR"
      PYTHONDONTWRITEBYTECODE=1 "$IG_PYTHON" -c 'import sys,platform,torch,numpy,scipy,matplotlib; print("VERSIONS",sys.version,platform.platform(),"torch",torch.__version__,"numpy",numpy.__version__,"scipy",scipy.__version__,"matplotlib",matplotlib.__version__); print("DEVICES","CUDA",torch.cuda.is_available(),"MPS",torch.backends.mps.is_available())'
      IG_ARGS+=(--data-dir "$IG_DATA_DIR" --output "$IG_OUTPUT" --device "$IG_DEVICE" --threads "$IG_THREADS")
      printf 'COMPUTE_COMMAND='; printf '%q ' env "HYPO1_PROJECT_ROOT=$IG_BUNDLE_DIR" "HYPO1_PYTHON=$IG_PYTHON" bash attribution_overlap/run.slurm "${IG_ARGS[@]}"; printf '\n'
      HYPO1_PROJECT_ROOT="$IG_BUNDLE_DIR" HYPO1_PYTHON="$IG_PYTHON" bash attribution_overlap/run.slurm "${IG_ARGS[@]}"
    else
      IG_REMOTE="${IG_REMOTE_ROOT:-/work/11260/jiafeng24/ML.course/transformer.EEG/hypo1_ablation}"
      IG_DATA_DIR="${IG_DATA_DIR:-/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz}"
      IG_REMOTE_PYTHON="${IG_REMOTE_PYTHON:-/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python}"
      IG_JOB="${IG_ALLOCATION:-3649318}"; IG_THREADS="${IG_THREADS:-8}"
      IG_TARGET="${IG_SSH_TARGET:-TACC}"
      IG_CONTROL="${IG_SSH_CONTROL:-/Users/s441944/.ssh/tacc-jiafeng24@login1.ls6.tacc.utexas.edu-22}"
      [[ "$IG_JOB" =~ ^[0-9]+$ && "$IG_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid allocation or threads'; exit 2; }
      [[ -S "$IG_CONTROL" ]] || { echo "Existing authenticated SSH master unavailable: $IG_CONTROL"; exit 2; }
      IG_SSH=(ssh -S "$IG_CONTROL" -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -T)
      printf -v IG_RSYNC_SSH '%q ' "${IG_SSH[@]}"
      IG_REMOTE_OUTPUT="$IG_REMOTE/attribution_overlap/runs/$IG_RUN"
      IG_REMOTE_LOG="$IG_REMOTE/attribution_overlap/logs/cross_institution_${IG_PHASE}_${IG_STAMP}.log"
      IG_REMOTE_LAUNCHER="$IG_REMOTE/attribution_overlap/logs/source_before_cross_institution_${IG_STAMP}/submitted_IG_run.sh"
      printf 'RESOURCES=existing_allocation:%s nodes:1 device:cuda torch_threads:%s time_limit:04:00:00 DATA_DIR=%s REMOTE_OUTPUT=%s\n' \
        "$IG_JOB" "$IG_THREADS" "$IG_DATA_DIR" "$IG_REMOTE_OUTPUT"
      printf -v IG_REMOTE_COMMAND '%q ' bash -s -- "$IG_REMOTE" "$IG_DATA_DIR" "$IG_REMOTE_PYTHON" "$IG_JOB" "$IG_REMOTE_OUTPUT"
      printf 'REMOTE_PREFLIGHT_COMMAND='; printf '%q ' "${IG_SSH[@]}" "$IG_TARGET" "$IG_REMOTE_COMMAND"; printf '\n'
      "${IG_SSH[@]}" "$IG_TARGET" "$IG_REMOTE_COMMAND" <<'PREFLIGHT'
set -Eeuo pipefail
cd "$1"
test -d "$2"
test -x "$3"
test ! -e "$5"
scontrol show job "$4"
test "$(squeue -h -j "$4" -o '%T')" = RUNNING
IG_ACTIVE=$(squeue --steps -h -j "$4" -o '%i' | awk '!/\.batch$/ && !/\.extern$/ {print}')
test -z "$IG_ACTIVE" || { printf 'Allocation has active steps: %s\n' "$IG_ACTIVE"; exit 3; }
PREFLIGHT
      printf -v IG_REMOTE_COMMAND '%q ' bash -s -- "$IG_REMOTE" "$IG_STAMP" "${IG_DEPLOY[@]}"
      "${IG_SSH[@]}" "$IG_TARGET" "$IG_REMOTE_COMMAND" <<'BACKUP'
set -Eeuo pipefail
cd "$1"
IG_BACKUP="attribution_overlap/logs/source_before_cross_institution_$2"
test ! -e "$IG_BACKUP"
shift 2
for IG_FILE in "$@"; do
  if [[ -f "$IG_FILE" ]]; then
    mkdir -p "$IG_BACKUP/$(dirname "$IG_FILE")"
    cp -p "$IG_FILE" "$IG_BACKUP/$IG_FILE"
    sha256sum "$IG_BACKUP/$IG_FILE"
  fi
done
BACKUP
      printf 'DEPLOY_COMMAND='; printf '%q ' rsync -avR -e "$IG_RSYNC_SSH" "${IG_DEPLOY[@]}" "$IG_TARGET:$IG_REMOTE/"; printf '\n'
      rsync -avR -e "$IG_RSYNC_SSH" "${IG_DEPLOY[@]}" "$IG_TARGET:$IG_REMOTE/"
      printf 'LAUNCHER_SNAPSHOT_COMMAND='; printf '%q ' rsync -av --ignore-existing -e "$IG_RSYNC_SSH" "$IG_TASK_DIR/run.sh" "$IG_TARGET:$IG_REMOTE_LAUNCHER"; printf '\n'
      rsync -av --ignore-existing -e "$IG_RSYNC_SSH" "$IG_TASK_DIR/run.sh" "$IG_TARGET:$IG_REMOTE_LAUNCHER"
      IG_ARGS+=(--data-dir "$IG_DATA_DIR" --output "$IG_REMOTE_OUTPUT" --device cuda --threads "$IG_THREADS")
      printf -v IG_REMOTE_COMMAND '%q ' bash -s -- "$IG_REMOTE" "$IG_REMOTE_PYTHON" "$IG_JOB" "$IG_THREADS" "$IG_REMOTE_LOG" "$IG_REMOTE_LAUNCHER" "${IG_ARGS[@]}"
      printf 'REMOTE_COMPUTE_COMMAND='; printf '%q ' "${IG_SSH[@]}" "$IG_TARGET" "$IG_REMOTE_COMMAND"; printf '\n'
      set +e
      "${IG_SSH[@]}" "$IG_TARGET" "$IG_REMOTE_COMMAND" <<'COMPUTE'
set -Eeuo pipefail
export HYPO1_PROJECT_ROOT="$1" HYPO1_PYTHON="$2"
IG_JOB="$3" IG_THREADS="$4" IG_REMOTE_LOG="$5" IG_REMOTE_LAUNCHER="$6"
shift 6
mkdir -p "$(dirname "$IG_REMOTE_LOG")"
test ! -e "$IG_REMOTE_LOG"
exec > >(tee "$IG_REMOTE_LOG") 2>&1
trap 'IG_REMOTE_RC=$?; printf "REMOTE_END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$IG_REMOTE_RC"; exit "$IG_REMOTE_RC"' EXIT
cd "$HYPO1_PROJECT_ROOT"
printf 'REMOTE_START_UTC=%s HOST=%s ALLOCATION=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$IG_JOB"
sha256sum "$IG_REMOTE_LAUNCHER"
sha256sum attribution_overlap/analyze.py attribution_overlap/run.slurm tests/test_attribution_overlap.py \
  model/configs/best_hyperpara.yaml model/runs/main_v2/main_v2_valf1_earlystop_seed44/selection.json \
  model/runs/main_v2/main_v2_valf1_earlystop_seed44/checkpoints/best.pt
PYTHONDONTWRITEBYTECODE=1 "$HYPO1_PYTHON" - <<'VERSIONS'
import hashlib, json, platform, sys
from importlib import metadata
from pathlib import Path
# Inspect installed distributions without importing numerical libraries on the
# login node. The compute-node plan records loaded packages and GPU details.
versions = {}
for package in ('torch', 'numpy', 'scipy', 'matplotlib'):
    try:
        versions[package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        versions[package] = 'not-installed'
print('INSTALLED_VERSIONS', sys.version, platform.platform(), json.dumps(versions, sort_keys=True))
root = Path('model/runs/main_v2/main_v2_valf1_earlystop_seed44/source_snapshot')
print('FROZEN_SOURCE_SHA256=' + json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(root.rglob('*')) if p.is_file()}, sort_keys=True))
VERSIONS
IG_ACTIVE=$(squeue --steps -h -j "$IG_JOB" -o '%i' | awk '!/\.batch$/ && !/\.extern$/ {print}')
test -z "$IG_ACTIVE" || { printf 'Allocation became busy: %s\n' "$IG_ACTIVE"; exit 3; }
IG_CMD=(srun --jobid="$IG_JOB" --partition=gpu-a100-small --account=MCB25081
  --nodes=1 --ntasks=1 --cpus-per-task="$IG_THREADS" --exact --exclusive
  --time=04:00:00 --job-name=cross_ig --chdir="$HYPO1_PROJECT_ROOT"
  bash attribution_overlap/run.slurm "$@")
printf 'COMPUTE_COMMAND='; printf '%q ' "${IG_CMD[@]}"; printf '\n'
"${IG_CMD[@]}"
COMPUTE
      IG_COMPUTE_RC=$?
      set -e
      # Copy partial outputs as well as completed runs into a previously absent
      # local directory. The original logs and results remain on the remote host.
      [[ ! -e "$IG_OUTPUT" ]] || { echo 'Local result path appeared; refusing to merge'; exit 4; }
      mkdir -p "$IG_TASK_DIR/runs"
      printf 'SYNC_COMMAND='; printf '%q ' rsync -av -e "$IG_RSYNC_SSH" "$IG_TARGET:$IG_REMOTE_OUTPUT" "$IG_TASK_DIR/runs/"; printf '\n'
      set +e
      rsync -av -e "$IG_RSYNC_SSH" "$IG_TARGET:$IG_REMOTE_OUTPUT" "$IG_TASK_DIR/runs/"
      IG_SYNC_RC=$?
      rsync -av -e "$IG_RSYNC_SSH" "$IG_TARGET:$IG_REMOTE_LOG" "$IG_TASK_DIR/logs/"
      IG_LOG_SYNC_RC=$?
      set -e
      printf 'COMPUTE_EXIT_STATUS=%s RESULT_SYNC_EXIT_STATUS=%s LOG_SYNC_EXIT_STATUS=%s\n' "$IG_COMPUTE_RC" "$IG_SYNC_RC" "$IG_LOG_SYNC_RC"
      [[ "$IG_COMPUTE_RC" == 0 ]] || exit "$IG_COMPUTE_RC"
      [[ "$IG_SYNC_RC" == 0 ]] || exit "$IG_SYNC_RC"
      [[ "$IG_LOG_SYNC_RC" == 0 ]] || exit "$IG_LOG_SYNC_RC"
    fi
    ;;
  verify)
    [[ $# -eq 1 ]] || { echo 'verify takes no arguments'; exit 2; }
    "$IG_PYTHON" - "$IG_TASK_DIR" <<'PY'
import datetime, hashlib, json, sys
from pathlib import Path
task=Path(sys.argv[1]).resolve(); root=task.parent
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024), b''): digest.update(block)
    return digest.hexdigest()
migration=json.loads((task/'MIGRATION.json').read_text())
for relative, info in migration['moved_files'].items():
    path=root/relative
    assert path.stat().st_size==info['bytes'] and sha(path)==info['sha256'], relative
for item in migration['moves']:
    old=root/item['old']; new=root/item['new']
    assert old.is_symlink() and old.resolve()==new.resolve(), item
counts={}
for run in sorted((task/'runs').glob('main_v2_internal_ig*')):
    for name in ('manifest.json','report_manifest.json'):
        for manifest_path in sorted(run.rglob(name)):
            manifest=json.loads(manifest_path.read_text())
            for relative, info in manifest['files'].items():
                path=manifest_path.parent/relative
                assert path.stat().st_size==info['bytes'] and sha(path)==info['sha256'], str(path)
            counts[str(manifest_path.relative_to(task))]=len(manifest['files'])
print(json.dumps({'status':'passed','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'moved_files':len(migration['moved_files']),'legacy_aliases':len(migration['moves']),
                  'manifests':counts,'manifest_entries':sum(counts.values())},indent=2))
PY
    ;;
  *) echo "Unknown action: $IG_ACTION"; exit 2 ;;
esac
