#!/usr/bin/env bash
# Metadata-only audit: local CPU, one process, no GPU and no waveform reads.
# Requires Python >=3.9 and NumPy. Inputs are existing metadata + prediction caches.
# Reproduce: PYTHON_BIN=/path/to/python bash subgroup_analysis/audit_subgroup_metadata.sh
set -Eeuo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
TASK_PYTHON="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PTBXL_METADATA_CSV="${PTBXL_METADATA_CSV:-$TASK_ROOT/data/manifests/ptbxl_database.csv}"
export ECG_METADATA_ROOT="${ECG_METADATA_ROOT:-$TASK_ROOT/data/manifests/original/data_normalized_500hz}"
export ECG_PREDICTION_DIR="${ECG_PREDICTION_DIR:-$TASK_ROOT/model/runs/main_v2/main_v2_valf1_earlystop_seed44/evaluations/frozen_test/predictions}"
TASK_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export ECG_AUDIT_OUTPUT="${ECG_AUDIT_OUTPUT:-$TASK_ROOT/subgroup_analysis/results/subgroup_metadata_audit_${TASK_RUN_ID}.json}"
TASK_LOG="$TASK_ROOT/subgroup_analysis/logs/subgroup_metadata_audit_${TASK_RUN_ID}.log"
run_audit() (
trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
printf 'START_UTC=%s JOB_ID=%s RESOURCES=1_CPU_NO_GPU\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}"
printf 'COMMAND: PYTHON_BIN=%q bash %q\n' "$TASK_PYTHON" "$0"
printf 'PTBXL_METADATA_CSV=%s\nECG_METADATA_ROOT=%s\nECG_PREDICTION_DIR=%s\nECG_AUDIT_OUTPUT=%s\n' "$PTBXL_METADATA_CSV" "$ECG_METADATA_ROOT" "$ECG_PREDICTION_DIR" "$ECG_AUDIT_OUTPUT"
"$TASK_PYTHON" - "$0" <<'PY'
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
import numpy as np

QUALITY = ('baseline_drift', 'static_noise', 'burst_noise', 'electrodes_problems')
MISSING = {'', 'nan', 'unknown', 'none', 'na', 'n/a'}
PTB_SHA = '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b'
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

inputs = {}
def identify(path, expected=None):
    path = Path(path)
    checksum = digest(path)
    if expected is not None and checksum != expected:
        raise ValueError('Input checksum mismatch: ' + str(path))
    inputs[str(path)] = {'sha256': checksum, 'bytes': path.stat().st_size}
    print('INPUT', path, checksum, flush=True)

def summarize(rows, ptb=False):
    rows = list(rows)
    ages = []
    for row in rows:
        try:
            value = float(row.get('age', ''))
            ages.append(value if math.isfinite(value) and value >= 0 else None)
        except (ValueError, TypeError):
            ages.append(None)
    sex = collections.Counter(str(r.get('sex', '')).strip() for r in rows)
    valid_sexes = {'0', '1'} if ptb else {'Male', 'Female'}
    result = {
        'n': len(rows), 'age_available': sum(v is not None for v in ages),
        'age_missing_or_invalid': sum(v is None for v in ages),
        'age_privacy_censored_300_range': sum(v is not None and 300 <= v < 400 for v in ages) if ptb else 0,
        'sex_available': sum(v for k, v in sex.items() if k in valid_sexes),
        'sex_unknown_or_missing': sum(v for k, v in sex.items() if k not in valid_sexes),
        'sex_raw_counts': dict(sex),
    }
    for field in ('site', 'device'):
        values = collections.Counter(str(r.get(field, '')).strip() for r in rows)
        result[field] = {'available': sum(v for k, v in values.items() if k.lower() not in MISSING),
                         'raw_counts': dict(values)}
    result['quality_fields_present'] = [key for key in QUALITY if any(key in r for r in rows)]
    result['quality_nonempty_annotation_counts'] = {
        key: sum(str(r.get(key, '')).strip().lower() not in MISSING for r in rows)
        for key in result['quality_fields_present']}
    result['any_quality_annotation'] = sum(any(str(r.get(k, '')).strip().lower() not in MISSING for k in QUALITY) for r in rows)
    return result

print('ENVIRONMENT', sys.version, platform.platform(), 'numpy', np.__version__)
identify(sys.argv[1])
ptb_path = Path(os.environ['PTBXL_METADATA_CSV'])
identify(ptb_path, PTB_SHA)
with ptb_path.open() as f:
    rows = list(csv.DictReader(f))
metadata = {'test': {'ptbxl/' + str(int(r['ecg_id'])): r for r in rows}}
if len(metadata['test']) != len(rows):
    raise ValueError('Duplicate PTB ECG IDs')
full = {'ptbxl': summarize(rows, ptb=True)}
schema = {'ptbxl': sorted(rows[0])}
root = Path(os.environ['ECG_METADATA_ROOT'])
for cohort, folder in [('chapman_shaoxing', 'external1_ecg_arrhythmia'), ('georgia', 'external2_georgia')]:
    path = root / folder / 'records.jsonl'
    manifest = root / folder / 'manifest.json'
    identify(manifest)
    identify(path, json.loads(manifest.read_text())['sha256']['records.jsonl'])
    lookup = {}
    comment_keys = set()
    top_keys = set()
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            top_keys.update(record)
            row = {}
            for comment in record['header_comments']:
                key, sep, value = comment.partition(':')
                if sep:
                    key = key.strip().lower()
                    comment_keys.add(key)
                    row[key] = value.strip()
            rid = record['record_id']
            if rid in lookup:
                raise ValueError('Duplicate normalized record ID: ' + rid)
            lookup[rid] = row
    metadata[cohort] = lookup
    full[folder] = summarize(lookup.values())
    schema[folder] = {'top_level_keys': sorted(top_keys), 'comment_keys': sorted(comment_keys)}

cohorts = {}
for cohort in ('test', 'chapman_shaoxing', 'georgia'):
    path = Path(os.environ['ECG_PREDICTION_DIR']) / (cohort + '_predictions.npz')
    identify(path)
    with np.load(path, allow_pickle=False) as cache:
        ids, y, primary = cache['record_id'].astype(str), cache['y'], cache['primary']
        if len(set(ids)) != len(ids) or y.shape != ids.shape or primary.shape != ids.shape or primary.dtype != bool:
            raise ValueError('Invalid cache IDs or mask: ' + cohort)
        if not np.isin(y, [0, 1, 2, 3]).all():
            raise ValueError('Unexpected four-class labels')
        joined = [metadata[cohort][rid] for rid in ids]  # Missing IDs fail loudly.
        if cohort == 'test' and any(int(r['strat_fold']) != 10 for r in joined):
            raise ValueError('Test prediction joined outside fold10')
        subsets = {}
        for name, mask in [('all_cached', np.ones(len(ids), dtype=bool)), ('primary', primary)]:
            selected = [r for r, keep in zip(joined, mask) if keep]
            subsets[name] = summarize(selected, ptb=(cohort == 'test'))
            subsets[name]['class_counts'] = dict(zip(['Normal', 'CD', 'STTC', 'HYP'], np.bincount(y[mask], minlength=4).tolist()))
        cohorts[cohort] = {'join_matched': len(joined), 'join_missing': 0,
                           'checkpoint_sha256': str(cache['checkpoint_sha256'].item()),
                           'subsets': subsets}
        print('COHORT', cohort, json.dumps(subsets['primary'], sort_keys=True), flush=True)
report = {'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'purpose': 'Metadata availability and join audit; no model errors or subgroup performance computed.',
          'environment': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform()},
          'inputs': inputs, 'schemas': schema, 'full_metadata_collections': full, 'prediction_cohorts': cohorts,
          'interpretation': [
              'PTB sex 0=Male, 1=Female; external headers use Male/Female/Unknown.',
              'PTB ages in 300 range are privacy-censored ages >89, not literal ages or missing ages.',
              'Blank PTB noise fields mean no recorded annotation, not independently verified clean ECG.',
              'External metadata contains no explicit quality/site/device fields; source is a dataset identifier.',
              'Georgia primary mask excludes 58 zero-positive-indicator label records; retain cached all-row sensitivity separately.',
              'No waveform data read; no training, inference, label changes, or age imputation performed.'
          ],
          'documentation_sources': ['https://physionet.org/content/ptb-xl/1.0.3/',
                                    'https://pmc.ncbi.nlm.nih.gov/articles/PMC7248071/']}
output = Path(os.environ['ECG_AUDIT_OUTPUT'])
output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print('OUTPUT', output, digest(output))
PY
)
run_audit 2>&1 | tee -a "$TASK_LOG"
