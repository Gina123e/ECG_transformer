#!/usr/bin/env bash
# Revalidate and inventory the completed delivery; no model inference.
set -Eeuo pipefail
cd /Users/s441944/Documents/ChatGPT/ML_code
exec >> hypo1_ablation/gradcam/logs/delivery_validation.log 2>&1
trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"; exit "$rc"' EXIT
printf 'START_UTC=%s COMMAND=bash hypo1_ablation/gradcam/logs/finalize_delivery.sh\n' "$(date -u +%FT%TZ)"
python3 - <<'PY'
import datetime, hashlib, json, platform, sys
from pathlib import Path
root = Path('hypo1_ablation').resolve()
task = root / 'gradcam'
run = task / 'runs/main_v2_predicted_class_20261208_deterministic'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(base, manifest):
    entries = json.loads(manifest.read_text())['files']
    for item in entries:
        path = base / item['path']
        assert sha(path) == item['sha256'], str(path)
        assert path.stat().st_size == item.get('bytes', item.get('size_bytes')), str(path)
    return len(entries)
checks = {'original_bundle': check(root, root / 'provenance/bundle_manifest.json'),
          'frozen_successful_run': check(run, run / 'manifest.json'),
          'final_figures_and_sources': check(task / 'figures', task / 'figures/render_manifest.json'),
          'channel_features': check(task / 'channel_features', task / 'channel_features/manifest.json')}
assert json.loads((run / 'status.json').read_text())['status'] == 'completed'
assert json.loads((task / 'figures/render_manifest.json').read_text())['status'] == 'completed'
audit = json.loads((task / 'logs/independent_result_audit.json').read_text())
assert audit['status'] == 'passed' and audit['n_records'] == 19079
channel_audit = json.loads((task / 'logs/channel_result_audit.json').read_text())
assert channel_audit['status'] == 'passed'
assert json.loads((task / 'channel_features/status.json').read_text())['status'] == 'completed'
validation = {'status': 'passed', 'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'python': sys.version, 'platform': platform.platform(), 'files_checked': checks,
              'independent_result_audit': 'logs/independent_result_audit.json',
              'independent_channel_audit': 'logs/channel_result_audit.json',
              'visual_qa': 'Original figures reviewed. One channel figure from each cohort reviewed: 256 rows and 100 columns, signed scale, ECG and labels fully visible.',
              'successful_steps': ['3649318.14', '3649318.15', '3649318.16'],
              'failed_step_preserved': '3649318.13',
              'allocation_action': 'No allocation cancelled.'}
(task / 'logs/delivery_validation.json').write_text(json.dumps(validation, indent=2) + '\n')
excluded = {'delivery_manifest.json', 'logs/delivery_validation.log', 'logs/delivery_sync.log'}
files = []
for path in sorted(task.rglob('*')):
    relative = path.relative_to(task).as_posix()
    if path.is_file() and relative not in excluded and '__pycache__' not in path.parts and '.matplotlib' not in path.parts:
        files.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)})
manifest = {'complete': True, 'created_at_utc': validation['created_at_utc'], 'files': files,
            'excluded': sorted(excluded), 'exclusion_reason': 'Manifest itself and logs still receiving sealing/synchronization messages.'}
(task / 'delivery_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
assert check(task, task / 'delivery_manifest.json') == len(files)
print(json.dumps({'status': 'passed', 'component_files': checks, 'delivery_files': len(files),
                  'delivery_bytes': sum(item['bytes'] for item in files),
                  'delivery_manifest_sha256': sha(task / 'delivery_manifest.json')}))
PY
