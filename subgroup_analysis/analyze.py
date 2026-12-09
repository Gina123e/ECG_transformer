#!/usr/bin/env python3
"""Frozen-cache subgroup analysis; one CPU, no waveforms, training or inference."""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'subgroup_analysis'
spec = importlib.util.spec_from_file_location('existing_benchmark', ROOT / 'baseline_bench/benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
CLASSES = benchmark.CLASSES
COHORTS = ('test', 'chapman_shaoxing', 'georgia')
NAMES = {'test': 'PTB-XL', 'chapman_shaoxing': 'Chapman/Shaoxing', 'georgia': 'Georgia'}
COUNTS = {'test': 1798, 'chapman_shaoxing': 8795, 'georgia': 8486}
QUALITY = ('baseline_drift', 'static_noise', 'burst_noise', 'electrodes_problems')
AGES = ('<40', '40-59', '60-79', '>=80', 'Unknown')
TARGETS = ('normal', 'cd', 'sttc', 'hyp')
ALL_LABELS = ('normal', 'cd', 'mi', 'sttc', 'other', 'afib', 'hyp')
CLASS_MAP = {0: 0, 1: 1, 3: 2, 6: 3}
KEYS = [('all', x) for x in ('accuracy', 'error_rate', 'balanced_accuracy', 'macro_f1')]
KEYS += [(c, m) for c in CLASSES for m in ('precision', 'recall', 'f1', 'fnr')]
LOG = logging.getLogger('subgroup_analysis')
require = benchmark.require
sha256 = benchmark.sha256


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path, value):
    benchmark.write_json(path, plain(value))


def save_csv(path, rows):
    require(bool(rows), 'Refuse empty CSV without schema: ' + str(path))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: '' if plain(v) is None else plain(v) for k, v in row.items()})


def age_group(value):
    try:
        a = float(value)
    except (TypeError, ValueError):
        return 'Unknown'
    if not math.isfinite(a) or a < 0:
        return 'Unknown'
    return '<40' if a < 40 else '40-59' if a < 60 else '60-79' if a < 80 else '>=80'


def pid(value):
    return str(int(float(value)))


def marked(value):
    return str(value).strip().lower() not in ('', 'nan', 'none', 'unknown', 'na', 'n/a')


def metrics_from_cm(cm, bootstrap=False):
    """Vectorized existing CM definitions, with explicit sparse subgroup guards."""
    cm = np.asarray(cm, dtype=float)
    support, predicted = cm.sum(-1), cm.sum(-2)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    n = support.sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = tp / support
        precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
        f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=(support + predicted) > 0)
        accuracy = tp.sum(-1) / n
        balanced = np.where((support > 0).all(-1), np.nan_to_num(recall).mean(-1), np.nan)
        macro = f1.mean(-1)
    if bootstrap:
        precision = np.where(predicted > 0, precision, np.nan)
        f1 = np.where(support > 0, f1, np.nan)
        macro = np.where((support > 0).all(-1), macro, np.nan)
    vals = [accuracy, 1 - accuracy, balanced, macro]
    for i in range(4):
        vals.extend([precision[..., i], recall[..., i], f1[..., i], 1 - recall[..., i]])
    return np.where((n > 0)[..., None], np.stack(vals, axis=-1), np.nan)


def interval(samples, repetitions):
    valid = np.asarray(samples)[np.isfinite(samples)]
    count = len(valid)
    if count < max(2, math.ceil(0.95 * repetitions)):
        return {'ci_low': None, 'ci_high': None, 'n_valid_bootstrap': count, 'ci_status': 'unstable_or_undefined'}
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {'ci_low': float(lo), 'ci_high': float(hi), 'n_valid_bootstrap': count, 'ci_status': 'stable'}


def validate_math():
    # Cross-check optimized CM metrics against the repository engine using weights.
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    pred = np.array([0, 1, 1, 2, 2, 0, 3, 1])
    prob = np.eye(4)[pred] * .8 + .05
    weights = np.array([2, 2, 0, 0, 3, 3, 1, 1])
    old, cm = benchmark.MetricEngine(y, prob).evaluate(weights)
    new = metrics_from_cm(cm)
    for k, key in enumerate(KEYS):
        if key in benchmark.METRIC_KEYS and np.isfinite(new[k]):
            require(np.isclose(new[k], old[benchmark.METRIC_KEYS.index(key)]), 'Metric regression: ' + str(key))
    require(np.isnan(new[KEYS.index(('CD', 'recall'))]), 'Absent-class recall must be NA')
    require(np.isnan(metrics_from_cm(cm, True)[KEYS.index(('all', 'macro_f1'))]), 'Absent-class macro CI invalid')
    require(np.isnan(metrics_from_cm(np.zeros((4, 4)))).all(), 'Empty group metrics must be NA')
    repeated = np.repeat(np.arange(len(y)), weights)
    direct = np.zeros((4, 4)); np.add.at(direct, (y[repeated], pred[repeated]), 1)
    require(np.array_equal(direct, cm), 'Multiplicity weights differ from duplicated records')
    require(interval([1., np.nan], 2)['ci_low'] is None, 'Unstable CI must be omitted')
    require(age_group('300.0') == '>=80' and age_group('NaN') == 'Unknown', 'Age coding regression')
    LOG.info('VALIDATION weighted metrics, absent classes, empty groups, duplicate weights, CI and age coding passed')


def load_data(args):
    inputs = {}
    def track(path, expected=None):
        p = Path(path); digest = sha256(p)
        require(expected is None or digest == expected, 'Checksum mismatch: ' + str(p))
        inputs[str(p)] = {'sha256': digest, 'bytes': p.stat().st_size}
        LOG.info('INPUT_SHA256 %s %s', digest, p)
        return p
    audit = json.loads(track(TASK / 'results/subgroup_metadata_audit_20261208.json').read_text())
    pinned = {Path(k).name: v['sha256'] for k, v in audit['inputs'].items() if k.endswith('_predictions.npz')}
    selection = json.loads(track(ROOT / 'model/configs/best_hyperpara.selection.json').read_text())
    require(selection['checkpoint_sha256'] == '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7', 'Designated model changed')
    pred_dir = ROOT / selection['source_run_dir'] / 'evaluations/frozen_test/predictions'
    frozen = json.loads(track(pred_dir.parent / 'metrics.json').read_text())['cohorts']
    meta_root = Path(args.metadata_root)
    label_root = Path(args.label_root)
    prov = json.loads(track(label_root / 'provenance_manifest.json').read_text())
    label_hashes = {r['file']: r['sha256'] for r in prov['files']}
    labels = {}
    for cohort, filename in zip(COHORTS, ('ptbxl_splits.csv', 'ChapmanShaoxing_splits.csv', 'Ga_splits.csv')):
        with track(label_root / filename, label_hashes[filename]).open() as f:
            rows = list(csv.DictReader(f))
        lookup = {r['patient']: r for r in rows}
        require(len(lookup) == len(rows), 'Duplicate reference label key')
        labels[cohort] = lookup
    with track(args.ptbxl_csv, '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b').open() as f:
        ptb = list(csv.DictReader(f))
    metadata = {'test': {'ptbxl/' + str(int(r['ecg_id'])): r for r in ptb}}
    require(len(metadata['test']) == len(ptb), 'Duplicate PTB metadata IDs')
    for cohort, folder in [('chapman_shaoxing', 'external1_ecg_arrhythmia'), ('georgia', 'external2_georgia')]:
        manifest = json.loads(track(meta_root / folder / 'manifest.json').read_text())
        lookup = {}
        with track(meta_root / folder / 'records.jsonl', manifest['sha256']['records.jsonl']).open() as f:
            for line in f:
                record = json.loads(line)
                rid = record['record_id']; require(rid not in lookup, 'Duplicate external record ID')
                fields = {}
                for comment in record['header_comments']:
                    key, sep, value = comment.partition(':')
                    if sep: fields[key.strip().lower()] = value.strip()
                lookup[rid] = fields
        metadata[cohort] = lookup
    train = []
    splits = {'train': [], 'validation': [], 'test': []}
    for r in ptb:
        key = 'HR' + str(int(r['ecg_id'])).zfill(5)
        require(key in labels['test'], 'Unmatched official PTB record')
        label = labels['test'][key]
        if int(label['label']) not in CLASS_MAP: continue
        split = 'train' if int(r['strat_fold']) <= 8 else 'validation' if int(r['strat_fold']) == 9 else 'test'
        row = dict(r, y=CLASS_MAP[int(label['label'])], age_group=age_group(r['age']),
                   sex={'0': 'Male', '1': 'Female'}.get(r['sex'], 'Unknown'),
                   site=r['site'].strip() or 'Unknown', device=r['device'].strip() or 'Unknown')
        splits[split].append(row)
    train_manifest = json.loads(track(ROOT / 'data/manifests/original/data_normalized_500hz/training_npz_manifest.json').read_text())
    for expected in train_manifest['splits']:
        rows = splits[expected['split']]
        require(len(rows) == expected['n_records'], 'PTB split reconstruction count differs')
        counts = collections.Counter(CLASSES[r['y']] for r in rows)
        require(dict(counts) == expected['class_counts'], 'PTB class counts differ from frozen export')
    patients = {s: {pid(r['patient_id']) for r in rows} for s, rows in splits.items()}
    require(not (patients['train'] & patients['validation'] or patients['train'] & patients['test'] or patients['validation'] & patients['test']), 'PTB patient split leakage')
    bundles = {}
    joined_all = []
    for cohort in COHORTS:
        file = pred_dir / (cohort + '_predictions.npz')
        with np.load(track(file, pinned[file.name]), allow_pickle=False) as f:
            bundle = {k: f[k].copy() for k in f.files}
        ids = bundle['record_id'].astype(str); y = bundle['y']; prob = bundle['probabilities']; primary = bundle['primary']
        require(len(set(ids)) == len(ids) and y.shape == primary.shape == ids.shape, 'Invalid IDs or shapes')
        require(primary.dtype == bool and primary.sum() == COUNTS[cohort], 'Primary mask count changed')
        require(prob.shape == (len(ids), 4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)), 'Invalid probabilities')
        require(np.allclose(prob.sum(1), 1, atol=1e-5) and np.isin(y, range(4)).all(), 'Invalid probabilities or labels')
        require(str(bundle['checkpoint_sha256'].item()) == selection['checkpoint_sha256'], 'Checkpoint identity differs')
        require(str(bundle['run_fingerprint'].item()) == selection['source_run_fingerprint'], 'Run identity differs')
        pred = prob.argmax(1)
        rows = []
        for i, rid in enumerate(ids):
            meta = metadata[cohort][rid]
            key = 'HR' + rid.split('/')[-1].zfill(5) if cohort == 'test' else rid.split('/')[-1].upper()
            label = labels[cohort][key]
            indicators = [int(label[c]) for c in TARGETS]
            all_flags = [int(label[c]) for c in ALL_LABELS]
            require(all(v in (0, 1) for v in all_flags), 'Nonbinary reference indicators')
            require(CLASS_MAP.get(int(label['label'])) == int(y[i]), 'Prediction label differs from frozen CSV')
            require(bool(primary[i]) == (sum(all_flags) > 0 if cohort == 'georgia' else True), 'Primary eligibility differs from reference labels')
            if cohort == 'test':
                require(int(meta['strat_fold']) == 10 and pid(bundle['groups'][i]) == pid(meta['patient_id']), 'PTB fold/patient mismatch')
            row = {'dataset': cohort, 'record_id': rid, 'group_id': pid(meta['patient_id']) if cohort == 'test' else rid,
                   'primary': bool(primary[i]), 'y_true': int(y[i]), 'y_pred': int(pred[i]), 'error': int(y[i] != pred[i]),
                   'true_class': CLASSES[y[i]], 'predicted_class': CLASSES[pred[i]], 'age_raw': meta.get('age', ''),
                   'age_group': age_group(meta.get('age')), 'age_censored': cohort == 'test' and marked(meta.get('age')) and 300 <= float(meta['age']) < 400,
                   'sex': {'0': 'Male', '1': 'Female'}.get(meta.get('sex'), 'Unknown') if cohort == 'test' else meta.get('sex') if meta.get('sex') in ('Male','Female') else 'Unknown',
                   'site': meta.get('site', '').strip() or 'Unknown', 'device': meta.get('device', '').strip() or 'Unknown',
                   'metadata_quality_available': cohort == 'test',
                   'positive_target_count': sum(indicators), 'positive_all7_count': sum(all_flags),
                   'label_multiplicity': 'multiple_targets' if sum(indicators) >= 2 else 'single_target' if sum(indicators) == 1 else 'zero_targets',
                   'alternate_positive_error': int(y[i] != pred[i] and indicators[pred[i]] == 1)}
            for k in QUALITY: row[k] = meta.get(k, '')
            row['quality'] = ('artifact_annotated' if any(marked(row[k]) for k in QUALITY) else 'no_artifact_annotation') if cohort == 'test' else 'Unavailable'
            row.update({'prob_' + c: float(prob[i, j]) for j, c in enumerate(CLASSES)})
            row.update({'indicator_' + c: indicators[j] for j, c in enumerate(CLASSES)})
            rows.append(row)
        bundle.update(rows=rows, prediction=pred)
        require(len(set(r['group_id'] for r in rows)) == (1604 if cohort == 'test' else len(rows)), 'Resampling units differ')
        bundles[cohort] = bundle; joined_all.extend(rows)
        LOG.info('JOIN %s full=%d primary=%d matched=%d zero_unmatched', cohort, len(rows), primary.sum(), len(rows))
    return bundles, splits, joined_all, inputs, frozen, selection


def make_groups(rows, primary):
    def values(key): return np.asarray([r[key] for r in rows])
    groups = [('overall', 'All', primary.copy())]
    for dimension, cats in [('age_group', AGES), ('sex', ('Male','Female','Unknown')),
                            ('label_multiplicity', ('single_target','multiple_targets','zero_targets'))]:
        v = values(dimension)
        groups.extend((dimension, g, primary & (v == g)) for g in cats)
    if rows[0]['dataset'] == 'test':
        for dimension, cats in [('quality', ('no_artifact_annotation','artifact_annotated')),
                                ('site', sorted(set(values('site')))), ('device', sorted(set(values('device'))))]:
            v = values(dimension)
            groups.extend((dimension, g, primary & (v == g)) for g in cats)
        for field in QUALITY:
            v = np.asarray([marked(r[field]) for r in rows])
            groups.extend([('quality_' + field, 'not_annotated', primary & ~v), ('quality_' + field, 'annotated', primary & v)])
    for dimension in set(d for d, _, _ in groups) - {'overall'}:
        require(np.array_equal(np.sum([m for d, _, m in groups if d == dimension], axis=0), primary.astype(int)), 'Subgroup partition does not recover cohort: ' + dimension)
    return groups


def analyze_cohort(cohort, bundle, repetitions, seed, analysis='primary'):
    rows, y, pred = bundle['rows'], bundle['y'], bundle['prediction']
    base = bundle['primary'] if analysis == 'primary' else np.ones(len(rows), dtype=bool)
    groups = make_groups(rows, base) if analysis == 'primary' else [('overall','All',base)]
    records = np.concatenate([np.flatnonzero(m) for _, _, m in groups])
    group_idx = np.concatenate([np.full(int(m.sum()), i, dtype=int) for i, (_, _, m) in enumerate(groups)])
    bins = group_idx * 16 + y[records] * 4 + pred[records]
    cm = np.bincount(bins, minlength=len(groups) * 16).reshape(len(groups),4,4)
    values = metrics_from_cm(cm)
    # Sampling is from the entire eligible cohort before applying subgroup masks.
    units, inverse = np.unique([r['group_id'] for r, keep in zip(rows,base) if keep], return_inverse=True)
    n_units = len(units)
    weight = np.zeros(len(rows))
    boot_cm = np.empty((repetitions,len(groups),4,4),dtype=float)
    label_boot = np.full((repetitions,2),np.nan)
    error = np.asarray([r['error'] for r in rows]); alternate = np.asarray([r['alternate_positive_error'] for r in rows])
    rng = np.random.default_rng(seed)
    for b in range(repetitions):
        multiplicity = np.bincount(rng.integers(0,n_units,size=n_units),minlength=n_units)
        weight[base] = multiplicity[inverse]
        boot_cm[b] = np.bincount(bins,weights=weight[records],minlength=len(groups)*16).reshape(len(groups),4,4)
        den = np.dot(weight,error)
        label_boot[b] = [np.dot(weight,alternate)/den if den else np.nan, np.dot(weight,alternate)/weight.sum()]
        if (b + 1) % 200 == 0: LOG.info('BOOTSTRAP %s %s %d/%d',cohort,analysis,b+1,repetitions)
    boot = metrics_from_cm(boot_cm,bootstrap=True)
    metrics, supports, cms, rates, diffs = [], [], [], [], []
    bootstrap_unit = 'patient' if cohort == 'test' else 'record'
    for g, (dimension, group, mask) in enumerate(groups):
        support = cm[g].sum(1); predicted = cm[g].sum(0); n = int(mask.sum())
        require(cm[g].sum() == n, 'Confusion count differs from subgroup N')
        selected = [r for r, keep in zip(rows,mask) if keep]
        common = dict(dataset=cohort,analysis=analysis,dimension=dimension,group=group,n_records=n,
                      n_bootstrap_units=len(set(r['group_id'] for r in selected)),bootstrap_unit=bootstrap_unit,
                      all_four_classes_present=bool(np.all(support>0)),sparse=n<50)
        sr = dict(common,n_errors=int(n-np.trace(cm[g])),n_age_unknown=sum(r['age_group']=='Unknown' for r in selected),
                  n_age_censored=sum(r['age_censored'] for r in selected),n_female=sum(r['sex']=='Female' for r in selected),
                  n_male=sum(r['sex']=='Male' for r in selected),n_sex_unknown=sum(r['sex']=='Unknown' for r in selected),
                  n_artifact_annotated=sum(r['quality']=='artifact_annotated' for r in selected) if cohort=='test' else None,
                  main_plot_eligible=dimension not in ('site','device') or n>=100)
        sr.update({'n_'+c:int(support[i]) for i,c in enumerate(CLASSES)})
        sr.update({'age_'+a:sum(r['age_group']==a for r in selected) for a in AGES})
        supports.append(sr)
        if n:
            ref, _ = benchmark.MetricEngine(y[mask],bundle['probabilities'][mask]).evaluate(np.ones(n))
            for k, key in enumerate(KEYS):
                if key in benchmark.METRIC_KEYS and np.isfinite(values[g,k]):
                    require(np.isclose(values[g,k],ref[benchmark.METRIC_KEYS.index(key)],atol=1e-12,rtol=0), 'MetricEngine mismatch '+str(key))
        for k,(label,metric) in enumerate(KEYS):
            count = n if label=='all' else int(support[CLASSES.index(label)])
            metrics.append(dict(common,**{'class':label},metric=metric,estimate=values[g,k],
                                class_support=count,class_predicted=None if label=='all' else int(predicted[CLASSES.index(label)]),
                                class_sparse=label!='all' and count<20,**interval(boot[:,g,k],repetitions)))
        with np.errstate(divide='ignore',invalid='ignore'):
            norm = cm[g] / support[:,None]
            norm_boot = boot_cm[:,g] / boot_cm[:,g].sum(-1)[...,None]
        cms.append(dict(common,counts=cm[g],row_normalized=norm))
        for a in range(4):
            for b in range(4):
                rates.append(dict(common,true_class=CLASSES[a],predicted_class=CLASSES[b],count=int(cm[g,a,b]),
                                  class_support=int(support[a]),rate=norm[a,b],class_sparse=support[a]<20,
                                  **interval(norm_boot[:,a,b],repetitions)))
        ref_group = None
        if dimension=='age_group' and group not in ('40-59','Unknown'): ref_group=('age_group','40-59')
        elif dimension=='sex' and group=='Female': ref_group=('sex','Male')
        elif dimension=='quality' and group=='artifact_annotated': ref_group=('quality','no_artifact_annotation')
        elif dimension.startswith('quality_') and group=='annotated': ref_group=(dimension,'not_annotated')
        elif dimension in ('site','device') and group!='Unknown': ref_group=('overall','All')
        elif dimension=='label_multiplicity' and group=='multiple_targets': ref_group=('label_multiplicity','single_target')
        if ref_group is not None:
            j = next(i for i,(d,s,_) in enumerate(groups) if (d,s)==ref_group)
            for k,(label,metric) in enumerate(KEYS):
                diffs.append(dict(common,reference_dimension=ref_group[0],reference_group=ref_group[1],
                                  reference_n_records=int(groups[j][2].sum()),**{'class':label},metric=metric,
                                  estimate=values[g,k]-values[j,k],difference_definition='group minus reference',
                                  **interval(boot[:,g,k]-boot[:,j,k],repetitions)))
    errors = int(error[base].sum()); alternatives = int(alternate[base].sum())
    label_summary = []
    for index,den in enumerate((errors,int(base.sum()))):
        label_summary.append(dict(dataset=cohort,analysis=analysis,metric=('alternate_positive_among_errors','alternate_positive_among_records')[index],
                                  numerator=alternatives,denominator=den,estimate=alternatives/den if den else np.nan,
                                  bootstrap_unit=bootstrap_unit,**interval(label_boot[:,index],repetitions)))
    return dict(metrics=metrics,supports=supports,cms=cms,rates=rates,diffs=diffs,label_summary=label_summary,
                group_specs=[{'dimension':d,'group':g,'n':int(m.sum())} for d,g,m in groups],seed=seed)


def training_coverage(splits, bundles):
    coverage, distributions = [], []
    for split, rows in splits.items():
        counts = np.bincount([r['y'] for r in rows],minlength=4)
        for i,c in enumerate(CLASSES): distributions.append(dict(dataset='ptbxl_'+split,**{'class':c},n=int(counts[i]),fraction=float(counts[i]/len(rows))))
    for cohort in ('chapman_shaoxing','georgia'):
        b=bundles[cohort]; yy=b['y'][b['primary']]
        for i,c in enumerate(CLASSES): distributions.append(dict(dataset=cohort,**{'class':c},n=int((yy==i).sum()),fraction=float((yy==i).mean())))
    for dim in ('age_group','sex','site','device'):
        cats=sorted({r[dim] for r in splits['train']} | {r[dim] for r in splits['test']})
        for group in cats:
            train=[r for r in splits['train'] if r[dim]==group]
            test=[r for r in splits['test'] if r[dim]==group]
            row=dict(dimension=dim,group=group,n_train=len(train),n_test=len(test),unseen_in_training=not train and bool(test))
            row.update({'train_'+c:sum(r['y']==i for r in train) for i,c in enumerate(CLASSES)})
            coverage.append(row)
    return coverage,distributions


def render_figures(results_dir: Path, figures_dir: Path):
    """Render the prespecified primary subgroup figures from auditable tables.

    CSV percentages are stored as fractions. Hollow points denote small groups
    (N < 50) or, for class recall, true-class support < 20. Missing estimates
    and unstable or nonfinite intervals are never replaced with zero.
    """
    import csv
    import json
    import math
    import textwrap
    import numpy as np
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figures_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "subgroup_metrics.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["analysis"] == "primary"]
    with (results_dir / "confusion_matrices.json").open() as handle:
        matrices = [r for r in json.load(handle) if r["analysis"] == "primary"]

    names = {"test": "PTB-XL", "chapman_shaoxing": "Chapman/Shaoxing", "georgia": "Georgia"}
    cohorts = [d for d in names if any(r["dataset"] == d for r in rows)]
    classes = ("Normal", "CD", "STTC", "HYP")
    colors = {"Normal": "#0072B2", "CD": "#D55E00", "STTC": "#009E73", "HYP": "#CC79A7"}
    error_color = "#3B526A"
    age_order = ["<40", "40-59", "60-79", ">=80", "Unknown"]
    sex_order = ["Male", "Female", "Unknown"]
    quality_order = ["no_artifact_annotation", "artifact_annotated"]
    multiplicity_order = ["single_target", "multiple_targets", "zero_targets", "Unknown"]
    labels = {
        "40-59": "40–59", "60-79": "60–79", ">=80": "≥80",
        "no_artifact_annotation": "No artifact annotation",
        "artifact_annotated": "Artifact annotated",
        "single_target": "One target label", "multiple_targets": "Multiple target labels",
        "zero_targets": "No target labels", "Unknown": "Unknown / missing",
    }
    notes = (
        "Points: estimates; bars: 95% bootstrap CIs. Hollow points: N < 50 or class support < 20. "
        "Unstable / undefined CIs are omitted."
    )
    index = {(r["dataset"], r["dimension"], r["group"], r["class"], r["metric"]): r for r in rows}
    matrix_index = {(r["dataset"], r["dimension"], r["group"]): r for r in matrices}
    rendered = []

    def number(value):
        try:
            answer = float(value)
            return answer if math.isfinite(answer) else None
        except (TypeError, ValueError):
            return None

    def truth(value):
        return str(value).lower() in {"true", "1", "yes"}

    def get_row(dataset, dimension, group, cls="all", metric="error_rate"):
        return index.get((dataset, dimension, group, cls, metric))

    def count(dataset, dimension, group):
        row = get_row(dataset, dimension, group)
        return int(float(row["n_records"])) if row else 0

    def groups(dataset, dimension, preferred=None, minimum=0):
        values = {
            r["group"] for r in rows
            if r["dataset"] == dataset and r["dimension"] == dimension
            and r["class"] == "all" and r["metric"] == "error_rate"
            and int(float(r["n_records"])) >= minimum
        }
        if preferred is not None:
            return [g for g in preferred if g in values] + sorted(values.difference(preferred))
        return sorted(values, key=lambda g: (-count(dataset, dimension, g), g))

    def group_label(dataset, dimension, group, width=26):
        display = labels.get(group, str(group).strip())
        wrapped = textwrap.fill(display, width=width, break_long_words=True, break_on_hyphens=False)
        return f"{wrapped}\n(n={count(dataset, dimension, group):,})"

    def point(ax, row, y, color, cls="all"):
        if row is None:
            return
        estimate = number(row.get("estimate"))
        if estimate is None:
            return
        sparse = truth(row.get("sparse")) or (number(row.get("n_records")) or 0) < 50
        if cls != "all":
            sparse = sparse or (number(row.get("class_support")) or 0) < 20
        lo, hi = number(row.get("ci_low")), number(row.get("ci_high"))
        ci_status = str(row.get("ci_status", "")).lower()
        stable = not any(word in ci_status for word in ("unstable", "insufficient", "undefined", "invalid"))
        if stable and lo is not None and hi is not None and lo <= hi:
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, linewidth=1.15, zorder=2)
            ax.plot([100 * lo, 100 * lo], [y - .035, y + .035], color=color, linewidth=.9)
            ax.plot([100 * hi, 100 * hi], [y - .035, y + .035], color=color, linewidth=.9)
        ax.plot(100 * estimate, y, marker="o", markersize=5.2, linestyle="none",
                color=color, markerfacecolor="white" if sparse else color,
                markeredgewidth=1.1, zorder=3)

    def style_axis(ax, n_groups, xlabel):
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(n_groups - .5, -.5)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#DCE1E5", linewidth=.6, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)

    def legend(fig, position=(.5, .89)):
        handles = [Line2D([0], [0], marker="o", linestyle="none", color=colors[c], label=c, markersize=5) for c in classes]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=position, ncol=4, frameon=False,
                   handletextpad=.4, columnspacing=1.6)

    def save(fig, stem, footer=notes):
        if footer:
            fig.text(.5, .025, footer, ha="center", va="bottom", fontsize=8.1, color="#4C5661")
        for extension in ("png", "pdf"):
            path = figures_dir / f"{stem}.{extension}"
            fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.14)
            rendered.append(str(path))
        plt.close(fig)

    def draw_matrix(ax, record, title):
        if record is None:
            ax.text(.5, .5, "No confusion matrix available", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            return None
        counts = np.asarray(record["counts"], dtype=int)
        norm = np.asarray([[np.nan if v is None else v for v in row]
                           for row in record["row_normalized"]], dtype=float)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#F0F0F0")
        im = ax.imshow(norm * 100, vmin=0, vmax=100, cmap=cmap, aspect="equal")
        for i in range(4):
            for j in range(4):
                value = norm[i, j]
                text = f"{counts[i, j]:,}\n({100 * value:.1f}%)" if np.isfinite(value) else f"{counts[i, j]:,}\n(NA)"
                ax.text(j, i, text, ha="center", va="center", fontsize=8.4,
                        color="white" if np.isfinite(value) and value > .58 else "#182733")
        ax.set_xticks(range(4), classes, rotation=0)
        ax.set_yticks(range(4), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{title}\n(n={int(record['n_records']):,})", pad=10, fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return im

    def panel_figure(dimension, title, stem, preferred, recall=False):
        active = [d for d in cohorts if groups(d, dimension, preferred)]
        if not active:
            return
        max_groups = max(len(groups(d, dimension, preferred)) for d in active)
        fig, axes = plt.subplots(1, len(active), figsize=(4.6 * len(active), max(4.6, 1.0 * max_groups + 1.9)), squeeze=False)
        fig.suptitle(title, y=.98, fontsize=13)
        fig.subplots_adjust(left=.105, right=.985, top=.80 if recall else .84, bottom=.18, wspace=.78)
        for ax, dataset in zip(axes.flat, active):
            subgroup_names = groups(dataset, dimension, preferred)
            for i, group in enumerate(subgroup_names):
                if recall:
                    for j, cls in enumerate(classes):
                        point(ax, get_row(dataset, dimension, group, cls, "recall"), i + (j - 1.5) * .13, colors[cls], cls)
                else:
                    point(ax, get_row(dataset, dimension, group), i, error_color)
            ax.set_yticks(range(len(subgroup_names)), [group_label(dataset, dimension, g) for g in subgroup_names])
            style_axis(ax, len(subgroup_names), "Recall (%)" if recall else "Error rate (%)")
            ax.set_title(names[dataset], pad=10, fontsize=10.5)
        if recall:
            legend(fig, (.5, .90))
        extra = " PTB-XL age code 300 is included in ≥80." if dimension == "age_group" else ""
        save(fig, stem, notes + extra)

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.labelsize": 10, "axes.titlesize": 11,
        "xtick.labelsize": 8.7, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.transparent": False,
    }):
        if cohorts:
            fig, axes = plt.subplots(1, len(cohorts), figsize=(4.4 * len(cohorts) + .5, 4.8), squeeze=False)
            fig.suptitle("Frozen model: class errors by evaluation cohort", y=.98, fontsize=13)
            fig.subplots_adjust(left=.055, right=.93, top=.78, bottom=.18, wspace=.32)
            im = None
            for ax, dataset in zip(axes.flat, cohorts):
                candidates = [m for m in matrices if m["dataset"] == dataset and m["dimension"] == "overall"]
                record = candidates[0] if candidates else None
                candidate_im = draw_matrix(ax, record, names[dataset])
                if candidate_im is not None:
                    im = candidate_im
            if im is not None:
                cax = fig.add_axes([.95, .25, .012, .49])
                fig.colorbar(im, cax=cax, label="Within true class (%)")
            save(fig, "01_cohort_confusion", "Cells show counts and row percentages. Georgia uses the frozen primary cohort; undefined rows are marked NA.")

        panel_figure("age_group", "Error rate by age group", "02_age_error", age_order)
        panel_figure("age_group", "Class recall by age group", "03_age_recall", age_order, recall=True)
        panel_figure("sex", "Error rate by recorded sex", "04_sex_error", sex_order)
        panel_figure("sex", "Class recall by recorded sex", "05_sex_recall", sex_order, recall=True)

        quality_groups = groups("test", "quality", quality_order)
        if quality_groups:
            fig = plt.figure(figsize=(12.2, 8.6))
            grid = fig.add_gridspec(2, 2, height_ratios=[.85, 1.3], left=.18, right=.97, top=.84, bottom=.15, hspace=.70, wspace=.72)
            ax_error, ax_recall = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
            fig.suptitle("PTB-XL: record-level signal-quality annotations", y=.98, fontsize=13)
            for i, group in enumerate(quality_groups):
                point(ax_error, get_row("test", "quality", group), i, error_color)
                for j, cls in enumerate(classes):
                    point(ax_recall, get_row("test", "quality", group, cls, "recall"), i + (j - 1.5) * .13, colors[cls], cls)
            for ax, xlabel in ((ax_error, "Error rate (%)"), (ax_recall, "Recall (%)")):
                ax.set_yticks(range(len(quality_groups)), [group_label("test", "quality", g) for g in quality_groups])
                style_axis(ax, len(quality_groups), xlabel)
            legend(fig, (.5, .91))
            for column, group in enumerate(quality_order):
                draw_matrix(fig.add_subplot(grid[1, column]), matrix_index.get(("test", "quality", group)), labels[group])
            save(fig, "06_quality_annotations", notes + "\nNo artifact annotation does not establish clean signal. Record-level annotations may fall outside the model's 5-second input.")

        for dimension, stem in (("site", "07_site"), ("device", "08_device")):
            subgroup_names = groups("test", dimension, minimum=100)
            if not subgroup_names:
                continue
            max_label_lines = max(len(group_label("test", dimension, g, width=24).splitlines()) for g in subgroup_names)
            fig, axes = plt.subplots(1, 2, figsize=(13.0, max(5.0, len(subgroup_names) * (.32 + .19 * max_label_lines) + 2.0)))
            fig.suptitle(f"PTB-XL: performance by {dimension} (groups with n ≥ 100)", y=.98, fontsize=13)
            fig.subplots_adjust(left=.22 if dimension == "device" else .14, right=.98, top=.81, bottom=.19, wspace=1.15 if dimension == "device" else .70)
            overall_groups = groups("test", "overall")
            overall = get_row("test", "overall", overall_groups[0]) if overall_groups else None
            if overall and number(overall["estimate"]) is not None:
                axes[0].axvline(100 * number(overall["estimate"]), color="#7E8D99", linestyle="--", linewidth=1,
                               label="PTB-XL overall (includes each group)")
            for i, group in enumerate(subgroup_names):
                point(axes[0], get_row("test", dimension, group), i, error_color)
                for j, cls in enumerate(classes):
                    point(axes[1], get_row("test", dimension, group, cls, "recall"), i + (j - 1.5) * .13, colors[cls], cls)
            for ax, xlabel in zip(axes, ("Error rate (%)", "Recall (%)")):
                ax.set_yticks(range(len(subgroup_names)), [group_label("test", dimension, g, width=24) for g in subgroup_names])
                style_axis(ax, len(subgroup_names), xlabel)
            if overall:
                axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.02), frameon=False, fontsize=8)
            legend(fig, (.72, .90))
            save(fig, stem, notes + "\nGroups are sorted by sample size, then code. Dashed line: PTB-XL overall error rate; smaller groups remain in the result tables.")

        panel_figure("label_multiplicity", "Error rate by number of original target labels", "09_label_multiplicity", multiplicity_order)

    with (figures_dir / "plot_manifest.json").open("w") as handle:
        json.dump({
            "input_metrics": str(results_dir / "subgroup_metrics.csv"),
            "input_confusion_matrices": str(results_dir / "confusion_matrices.json"),
            "analysis": "primary", "percent_scale": True,
            "point_estimates": "frozen-model subgroup estimates",
            "intervals": "95% bootstrap CI from subgroup_metrics.csv; undefined or unstable intervals omitted",
            "hollow_markers": "N < 50 or class recall support < 20",
            "site_device_main_plot_minimum_n": 100,
            "files": rendered,
        }, handle, indent=2)
        handle.write("\n")
    return rendered



def write_report(results, coverage, distributions, joined, repetitions, output_root):
    metrics=results['metrics']; differences=results['diffs']; rates=results['rates']
    def cell(row, key='estimate'):
        if row is None or not np.isfinite(row.get(key, np.nan)): return 'NA'
        value=100*row[key]
        lo,hi=row.get('ci_low'),row.get('ci_high')
        return f'{value:.2f}%' + (f' [{100*lo:.2f}, {100*hi:.2f}]' if lo is not None and hi is not None else ' [CI unavailable]')
    def m(cohort,dimension,group,metric='error_rate',label='all',analysis='primary'):
        return next((r for r in metrics if (r['dataset'],r['analysis'],r['dimension'],r['group'],r['class'],r['metric'])==(cohort,analysis,dimension,group,label,metric)),None)
    lines=['# ECG error and subgroup analysis', '',
           '分析对象：用户指定V2 seed44、epoch11固定checkpoint；Normal / CD / STTC / HYP单标签分类。所有指标来自冻结预测缓存；没有重新训练、推理或改标签。', '',
           '## 方法与分母', '',
           f'PTB-XL fold10内部测试N=1,798，Chapman/Shaoxing外部测试N=8,795，Georgia primary外部测试N=8,486。Georgia全部8,544条另列敏感性分析。使用{repetitions:,}次bootstrap及95%百分位区间；PTB按真实患者整簇重采样，外部按记录。每次从完整分析队列抽样后应用分组mask，同一次权重用于组间差值。随机种子基数42、各队列偏移保存在results/manifest.json。', '',
           '以下区间描述固定模型的测试抽样不确定性；未对多组探索比较作多重性校正。对差异的解释限于关联。年龄组和小组规则见PLAN.md：N<50及每类support<20标记稀疏；缺类recall为NA，缺类组固定四类Macro-F1不排名；有效bootstrap不足95%的CI不显示。', '',
           '## 总体和逐类错误', '',
           '| 队列 | N | 错误率 [95% CI] | Macro-F1 [95% CI] | Balanced accuracy [95% CI] |',
           '|---|---:|---|---|---|']
    for d in COHORTS:
        row=m(d,'overall','All')
        lines.append(f"| {NAMES[d]} | {row['n_records']:,} | {cell(row)} | {cell(m(d,'overall','All','macro_f1'))} | {cell(m(d,'overall','All','balanced_accuracy'))} |")
    lines += ['', '| 队列 | Normal recall | CD recall | STTC recall | HYP recall |', '|---|---|---|---|---|']
    for d in COHORTS: lines.append('| '+NAMES[d]+' | '+' | '.join(cell(m(d,'overall','All','recall',c)) for c in CLASSES)+' |')
    lines += ['', '图：[总体混淆矩阵](figures/01_cohort_confusion.png)。全量原始计数、行比例和CI分别在 `results/confusion_matrices.json` 与 `results/confusion_rates.csv`。', '',
              '## Plan 1：年龄和性别', '',
              '| 队列 | 年龄组 | N | 错误率 [95% CI] | Macro-F1 [95% CI] |', '|---|---|---:|---|---|']
    for d in COHORTS:
        for g in AGES:
            row=m(d,'age_group',g)
            if row['n_records']: lines.append(f"| {NAMES[d]} | {g} | {row['n_records']:,} | {cell(row)} | {cell(m(d,'age_group',g,'macro_f1'))} |")
    lines += ['', 'PTB测试22条年龄隐私编码表示>89岁，归入≥80；Georgia主队列58条年龄缺失单列Unknown。各年龄段的类构成不同，需结合逐类recall解释，不能将总体错误差异直接归因于年龄。', '',
              '| 队列 | Male错误率 [95% CI] | Female错误率 [95% CI] | Female − Male错误率差（百分点）[95% CI] |', '|---|---|---|---|']
    for d in COHORTS:
        diff=next(r for r in differences if r['dataset']==d and r['dimension']=='sex' and r['group']=='Female' and r['class']=='all' and r['metric']=='error_rate')
        diffstr=cell(diff).replace('%',' pp')
        lines.append(f"| {NAMES[d]} | {cell(m(d,'sex','Male'))} | {cell(m(d,'sex','Female'))} | {diffstr} |")
    lines += ['', '年龄与性别分别分析，未计算稀疏的age×sex交叉比较。图：[年龄错误率](figures/02_age_error.png)、[年龄逐类recall](figures/03_age_recall.png)、[性别错误率](figures/04_sex_error.png)、[性别逐类recall](figures/05_sex_recall.png)。', '',
              '## Plan 2：记录级信号质量标注', '',
              '| PTB质量组 | N | 错误率 [95% CI] | Macro-F1 [95% CI] |', '|---|---:|---|---|']
    for g in ('no_artifact_annotation','artifact_annotated'):
        row=m('test','quality',g)
        lines.append(f"| {g} | {row['n_records']:,} | {cell(row)} | {cell(m('test','quality',g,'macro_f1'))} |")
    diff=next(r for r in differences if r['dimension']=='quality' and r['class']=='all' and r['metric']=='error_rate')
    lines += ['', '有标注减无标注的错误率差：'+cell(diff).replace('%',' pp')+'。这只是记录级标注关联；“无相关标注”不代表已证实干净，且原记录伪迹可能位于模型前5秒输入之外。', '',
              '四项质量标签可重叠；baseline drift191条、static noise239条、burst noise27条、电极问题2条。小组保留在附表并标记稀疏，尤其2条电极问题不作组间可靠推断。两个外部队列没有相应逐记录质量字段，未构造未经验证的SQI。图：[质量对比及混淆矩阵](figures/06_quality_annotations.png)。', '',
              '## Plan 3：站点和设备', '',
              '以下主表只展示预定N≥100的PTB站点/设备；其他原始组、未知site和小组指标均保留在CSV，不重新合并成“other”。总体基准包含该组，因此组−总体区间使用同一重采样权重。', '',
              '| 维度 | 原始代码 | 测试N | 训练N | 错误率 [95% CI] | Macro-F1 [95% CI] |', '|---|---|---:|---:|---|---|']
    for dim in ('site','device'):
        relevant=sorted([r for r in metrics if r['dataset']=='test' and r['dimension']==dim and r['class']=='all' and r['metric']=='error_rate' and r['n_records']>=100],key=lambda r:(-r['n_records'],r['group']))
        for r in relevant:
            tr=next(v for v in coverage if v['dimension']==dim and v['group']==r['group'])
            lines.append(f"| {dim} | {r['group']} | {r['n_records']} | {tr['n_train']} | {cell(r)} | {cell(m('test',dim,r['group'],'macro_f1'))} |")
    unseen=[r for r in coverage if r['dimension'] in ('site','device') and r['unseen_in_training'] and r['group']!='Unknown']
    lines += ['', '测试中出现而训练中未见的非缺失site/device代码：'+(', '.join(r['dimension']+'='+r['group'] for r in unseen) if unseen else '无')+'。完整训练覆盖见 `results/training_metadata_coverage.csv`。', '',
              'site/device与类别、人口学和质量构成可能相关；图表与结果不能证明设备造成错误。站点代码是伪匿名值；外部只能比较dataset/source，不能从文件夹推断医院。图：[site](figures/07_site.png)、[device](figures/08_device.png)。', '',
              '## 两种可重复的错误模式及标签解释', '',
              '以下两种错判方向在三个独立来源队列均有重复实例。选择依据为完整混淆矩阵的探索性检查，未据此调整模型、分组或标签。分母是对应的冻结真实类别记录数。', '']
    for number,(truth,predicted) in enumerate((('Normal','STTC'),('HYP','STTC')),1):
        lines += [f'### 模式{number}：冻结 {truth} 标签被预测为 {predicted}', '',
                  '| 队列 | 错误数 / 该真类N | 该定向错误比例 [95% CI] | 此类错误中预测类别也是原始阳性目标 |', '|---|---:|---|---:|']
        for d in COHORTS:
            r=next(r for r in rates if r['dataset']==d and r['analysis']=='primary' and r['dimension']=='overall' and r['true_class']==truth and r['predicted_class']==predicted)
            same=[v for v in joined if v['dataset']==d and v['primary'] and v['true_class']==truth and v['predicted_class']==predicted]
            n_alt=sum(v['alternate_positive_error'] for v in same)
            ratio=n_alt/len(same) if same else 0
            r=dict(r,estimate=r['rate'])
            lines.append(f"| {NAMES[d]} | {r['count']}/{r['class_support']} | {cell(r)} | {n_alt}/{len(same)} ({ratio:.1%}) |")
        if number==1:
            lines += ['', '这是“按冻结单标签评估的Normal→STTC”混淆，不等同于临床正常ECG被判异常。外部队列比例变化与来源/病例及标签分布变化相容，但不能由本分析单独定位原因。其存在也说明不能把全部错误简化为“向多数类Normal塌缩”。', '']
        else:
            lines += ['', 'HYP与STTC的持续混淆应结合原始多诊断阳性指示解释；单标签要求模型只输出一个类别，会将另一阳性诊断记为错误。HYP训练support较少，属于需讨论的类别不平衡背景，但没有受控重训练实验，不能断言不平衡造成该混淆。', '']
    lines += ['### 单标签压缩的量化背景', '',
              '| 队列 | 单目标阳性组N / 错误率 [95% CI] | 多目标阳性组N / 错误率 [95% CI] | 全部错误中另一阳性目标类比例 [95% CI] |', '|---|---|---|---|']
    for d in COHORTS:
        a=m(d,'label_multiplicity','single_target'); b=m(d,'label_multiplicity','multiple_targets')
        v=next(r for r in results['label_summary'] if r['dataset']==d and r['analysis']=='primary' and r['metric']=='alternate_positive_among_errors')
        lines.append(f"| {NAMES[d]} | {a['n_records']} / {cell(a)} | {b['n_records']} / {cell(b)} | {v['numerator']}/{v['denominator']}; {cell(v)} |")
    lines += ['', '“多目标”专指Normal/CD/STTC/HYP四个目标中的至少两个阳性，不是原七类任意两个。该现象支持标签定义/单标签压缩是部分表面错误的解释之一；同时多目标组的疾病构成和难度不同，因此不能把错误率差解释为纯标签因果效应。保持原始y及所有主指标不变，不将这些病例自动改判正确或称为错误标注。图：[标签多重性](figures/09_label_multiplicity.png)。', '',
              '训练集四类计数：Normal9,249、CD1,383、STTC1,630、HYP1,942（N=14,204；12,685名患者）。训练Normal比例65.12%；Georgia primary的Normal比例42.91%，说明类先验存在变化，但类先验改变本身不证明条件分布变化。完整比例见 `results/class_distribution.csv`。', '',
              '## 敏感性分析、交付与限制', '',
              'Georgia全部8,544条（包括原协议排除的58条七类指标全零记录）：错误率 '+cell(m('georgia','overall','All',analysis='secondary_all'))+'；Macro-F1 '+cell(m('georgia','overall','All','macro_f1',analysis='secondary_all'))+'。它与primary分析独立列示，不替代主结果。58条缺失年龄仍在primary内，与这58条标签排除记录不是同一组。', '',
              '- 全部统计表：`results/subgroup_metrics.csv`、`subgroup_support.csv`、`subgroup_differences.csv`、`confusion_rates.csv`、`label_difference_summary.csv`。',
              '- 连接表：`results/joined_records.csv`；每个错误方向按record_id排序取前三条的可复核记录：`results/representative_errors.csv`。未读取波形，未声称完成形态学复核。',
              '- 所有图同时有PNG与PDF。正式分析输入/代码/输出hash、模型身份、种子及验证结果：`results/manifest.json`；完整命令、环境、起止和退出状态：`logs/analysis_*.log`。',
              '- 分析是既有固定模型的事后错误审查，不是新盲测，不用于选模型或调参。没有外部真实跨记录患者映射，外部记录级CI可能无法涵盖患者相关性。',
              '- 复现入口：从项目根目录运行 `PYTHON_BIN=/path/to/python bash subgroup_analysis/run_analysis.slurm`。完整输入路径和不可覆盖规则见README。', '']
    (output_root/'REPORT.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap-repetitions',type=int,default=1000)
    parser.add_argument('--bootstrap-seed',type=int,default=42)
    parser.add_argument('--ptbxl-csv',default=str(ROOT/'data/manifests/ptbxl_database.csv'))
    parser.add_argument('--metadata-root',default=str(ROOT/'data/manifests/original/data_normalized_500hz'))
    parser.add_argument('--label-root',default=str(ROOT/'data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels'))
    parser.add_argument('--output-root',default=str(TASK),help='Fresh reproduction directory within subgroup_analysis; completed outputs are never overwritten')
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args()
    require(args.bootstrap_repetitions>=1000,'Production CI requires at least 1000 bootstrap draws')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',stream=sys.stdout)
    started=now(); LOG.info('START %s Python=%s NumPy=%s platform=%s',started,sys.version,np.__version__,platform.platform())
    validate_math()
    bundles,splits,joined,inputs,frozen,selection=load_data(args)
    if args.validate_only:
        LOG.info('PREFLIGHT passed; production statistics not executed')
        return
    output_root=Path(args.output_root).resolve()
    require(output_root==TASK or TASK in output_root.parents,'All task outputs must remain inside subgroup_analysis')
    results=output_root/'results'; figures=output_root/'figures'
    results.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    require(not (results/'manifest.json').exists(),'Existing production manifest; preserve completed analysis')
    save_csv(results/'joined_records.csv',joined)
    all_results={key:[] for key in ('metrics','supports','cms','rates','diffs','label_summary')}
    group_specs={}
    for index,cohort in enumerate(COHORTS):
        analyses=['primary','secondary_all'] if cohort=='georgia' else ['primary']
        for analysis in analyses:
            seed=args.bootstrap_seed+index*10000+(100000 if analysis!='primary' else 0)
            result=analyze_cohort(cohort,bundles[cohort],args.bootstrap_repetitions,seed,analysis)
            for key in all_results: all_results[key].extend(result[key])
            group_specs[cohort+'/'+analysis]={'bootstrap_seed':seed,'groups':result['group_specs']}
            if analysis=='primary':
                overall={r['metric']:r['estimate'] for r in result['metrics'] if r['dimension']=='overall' and r['class']=='all'}
                for key in ('accuracy','balanced_accuracy','macro_f1'):
                    require(np.isclose(overall[key],frozen[cohort][key],atol=1e-12,rtol=0),'Frozen metric mismatch '+cohort+'/'+key)
                LOG.info('FROZEN_METRICS_MATCH %s %s',cohort,overall)
    for key,filename in [('metrics','subgroup_metrics.csv'),('supports','subgroup_support.csv'),('rates','confusion_rates.csv'),('diffs','subgroup_differences.csv'),('label_summary','label_difference_summary.csv')]:
        save_csv(results/filename,all_results[key])
    write_json(results/'confusion_matrices.json',all_results['cms'])
    coverage,distributions=training_coverage(splits,bundles)
    save_csv(results/'training_metadata_coverage.csv',coverage)
    save_csv(results/'class_distribution.csv',distributions)
    # Select reproducible representative error IDs by lexicographic ID, never visual appearance.
    examples=[]
    for cohort in COHORTS:
        rows=[r for r in bundles[cohort]['rows'] if r['primary'] and r['error']]
        for a in range(4):
            for b in range(4):
                if a==b: continue
                examples.extend(sorted([r for r in rows if r['y_true']==a and r['y_pred']==b],key=lambda r:r['record_id'])[:3])
    save_csv(results/'representative_errors.csv',examples)
    generated=render_figures(results,figures)
    write_report(all_results,coverage,distributions,joined,args.bootstrap_repetitions,output_root)
    manifest={'status':'complete','started_at_utc':started,'ended_at_utc':now(),'arguments':vars(args),
              'model_selection':selection,'inputs':inputs,'groups':group_specs,'bootstrap':'whole-cohort patient clusters for PTB; records for external cohorts; shared weights for subgroup differences',
              'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},
              'sources':{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),TASK/'run_analysis.slurm',TASK/'PLAN.md',ROOT/'baseline_bench/benchmark.py')},
              'validation':['frozen input hashes','unique exact ID joins','reference labels/primary masks','true PTB patient ID and fold','training class count reconstruction','subgroup partition sums','engine metric crosschecks','frozen overall metrics','synthetic absent-class/weighted tests'],
              'outputs':{str(p.relative_to(output_root)):sha256(p) for p in list(results.glob('*.csv'))+[results/'confusion_matrices.json',output_root/'REPORT.md',figures/'plot_manifest.json']+[Path(p) for p in generated]}}
    write_json(results/'manifest.json',manifest)
    LOG.info('COMPLETE outputs=%d END_UTC=%s',len(manifest['outputs']),manifest['ended_at_utc'])


if __name__=='__main__':
    main()
