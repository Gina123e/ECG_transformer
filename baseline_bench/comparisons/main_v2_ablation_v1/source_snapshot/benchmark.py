#!/usr/bin/env python3
"""Rebuild matched ECG statistics from frozen prediction caches only.

The MetricEngine below is preserved from 3_benchmarking/finalize_benchmark.py
(original source SHA256: ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690).
It computes exact weighted score-tie AUROC/AP, not histogram approximations.
No model imports, waveform access, training or inference occur in this program.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import time

import numpy as np

CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
COUNTS = {"test": 1798, "chapman_shaoxing": 8795, "georgia": 8486}
MODELS = ("d256_w2", "bilstm", "resnet")
SEEDS = (42, 43, 44)
GLOBAL_METRICS = ("accuracy", "micro_f1", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auroc", "macro_auprc_ap", "ece")
CLASS_METRICS = ("precision", "recall", "f1", "auroc", "auprc_ap")
METRIC_KEYS = tuple(("all", name) for name in GLOBAL_METRICS) + tuple((label, name) for label in CLASSES for name in CLASS_METRICS)
PRIMARY_KEYS = {( "all", "macro_f1"), ("all", "macro_auroc"), ("CD", "recall"), ("STTC", "recall"), ("HYP", "recall")}
LOG = logging.getLogger("matched_ecg_benchmark")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if len(valid) < 2:
        return "", "", len(valid)
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), len(valid)


def numeric(value):
    return float(value) if np.isfinite(value) else ""


class MetricEngine:
    """Weighted metrics with precomputed score ordering for cluster resamples.

    Multiplicity weights exactly represent repeating all records of a sampled
    patient. AUROC and AP use score-tied thresholds, not histogram approximations.
    """
    def __init__(self, y, probabilities):
        self.y = np.asarray(y, dtype=np.int64)
        original_prob = np.asarray(probabilities)
        self.prob = np.asarray(original_prob, dtype=np.float64)
        self.prediction = self.prob.argmax(1)
        self.confidence = self.prob.max(1)
        # Preserve the frozen trainer's probability dtype when assigning bins:
        # converting float32 first can move a value exactly at a bin boundary.
        self.bucket = np.minimum((original_prob.max(1) * 15).astype(np.int64), 14)
        self.correct = (self.prediction == self.y).astype(float)
        self.cm_index = 4 * self.y + self.prediction
        self.ranks = []
        for index in range(4):
            order = np.argsort(-self.prob[:, index], kind="mergesort")
            scores = self.prob[order, index]
            ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(order) - 1]
            self.ranks.append((order, ends, (self.y[order] == index).astype(float)))

    def evaluate(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        total = weights.sum()
        require(total > 0, "Empty bootstrap replicate")
        cm = np.bincount(self.cm_index, weights=weights, minlength=16).reshape(4, 4)
        support, predicted, diagonal = cm.sum(1), cm.sum(0), cm.diagonal()
        recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
        precision = np.divide(diagonal, predicted, out=np.zeros(4), where=predicted > 0)
        f1 = np.divide(2 * diagonal, support + predicted, out=np.zeros(4), where=(support + predicted) > 0)
        auc, ap = np.full(4, np.nan), np.full(4, np.nan)
        for index, (order, ends, target) in enumerate(self.ranks):
            ranked = weights[order]
            positive = np.cumsum(ranked * target)[ends]
            negative = np.cumsum(ranked * (1 - target))[ends]
            n_positive, n_negative = positive[-1], negative[-1]
            if n_positive <= 0 or n_negative <= 0:
                continue
            previous_positive = np.r_[0., positive[:-1]]
            delta_negative = np.diff(np.r_[0., negative])
            auc[index] = np.sum(delta_negative * (previous_positive + positive)) / (2 * n_positive * n_negative)
            threshold_precision = np.divide(positive, positive + negative, out=np.zeros_like(positive), where=(positive + negative) > 0)
            ap[index] = np.sum((positive - previous_positive) * threshold_precision) / n_positive
        # Sum(n_bin/N * abs(accuracy_bin - mean_confidence_bin)); empty bins add 0.
        correct_sum = np.bincount(self.bucket, weights=weights * self.correct, minlength=15)
        confidence_sum = np.bincount(self.bucket, weights=weights * self.confidence, minlength=15)
        ece = np.abs(correct_sum - confidence_sum).sum() / total
        accuracy = cm.trace() / total
        global_values = (accuracy, accuracy, recall.mean(), precision.mean(), recall.mean(), f1.mean(),
                         auc.mean() if np.isfinite(auc).all() else np.nan,
                         ap.mean() if np.isfinite(ap).all() else np.nan, ece)
        per_class = [(precision[i], recall[i], f1[i], auc[i], ap[i]) for i in range(4)]
        return np.asarray(tuple(global_values) + tuple(value for row in per_class for value in row)), cm

    def calibration(self):
        count = np.bincount(self.bucket, minlength=15)
        correct = np.bincount(self.bucket, weights=self.correct, minlength=15)
        confidence = np.bincount(self.bucket, weights=self.confidence, minlength=15)
        present = count > 0
        return confidence[present] / count[present], correct[present] / count[present], count[present]

def strings(values, name):
    values = np.asarray(values).astype(str)
    require(values.ndim == 1 and all(value.strip() and value.lower() not in
            ('nan', 'none', 'null') for value in values), 'Invalid ' + name)
    return values


def resolve(path, project):
    result = Path(path).expanduser()
    return result.resolve() if result.is_absolute() else (project / result).resolve()


def relative(path, project):
    try:
        return str(Path(path).relative_to(project))
    except ValueError:
        return str(path)


def training_settings(config):
    body = config.get('identity', config)
    settings = dict(body.get('training', {}))
    # Canonical trainer configurations keep architecture fields separately.
    settings.update({key: value for key, value in body.get('training_profile', {}).items()
                     if key not in settings})
    if 'loss_weights' not in settings and 'loss_weights' in body:
        settings['loss_weights'] = body['loss_weights']
    return settings, body.get('data', {})


def expected_runs(protocol):
    """Use the declared comparison roster; preserve the historical defaults."""
    models = tuple(protocol.get('models', MODELS))
    seeds = tuple(protocol.get('expected_seeds', protocol.get('seeds', SEEDS)))
    require(models and all(isinstance(model, str) and model.strip() for model in models)
            and len(set(models)) == len(models), 'Invalid or duplicate protocol models')
    require(seeds and all(type(seed) is int and seed >= 0 for seed in seeds)
            and len(set(seeds)) == len(seeds), 'Invalid or duplicate protocol seeds')
    return models, seeds


def find_metadata(evaluation, name):
    candidates = [evaluation / name, evaluation.parent / name, evaluation.parent.parent / name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def check_protocol(config, model, seed, protocol):
    settings, data = training_settings(config)
    require(settings.get('seed') == seed, 'Training seed disagrees with run reference')
    mismatches = {}
    if 'eps' in settings and settings['eps'] != 1e-8:
        mismatches['eps'] = {'expected':1e-8,'actual':settings['eps']}
    for key, expected in protocol.get('training', {}).items():
        actual = settings.get(key, '<missing>')
        if actual != expected:
            mismatches[key] = {'expected': expected, 'actual': actual}
    for key, expected in protocol.get('data', {}).items():
        if data.get(key) != expected:
            mismatches['data.' + key] = {'expected': expected, 'actual': data.get(key)}
    if protocol.get('comparison_type') == 'matched_training_conditions':
        require(not mismatches, 'Protocol mismatch for %s seed%d: %s' % (model, seed, mismatches))
    return {'matched': not mismatches, 'mismatches': mismatches,
            'architecture_specific_fields_excluded': ['dropout', 'feedforward', 'hidden_size', 'layers'],
            'settings_checked': protocol.get('training', {}),
            'data_checked': protocol.get('data', {}), 'seed': seed}


def load_runs(refs, project, protocol):
    bundles, input_hashes, evidence = {}, {}, []
    models, seeds = expected_runs(protocol)
    for ref in refs:
        model, seed = ref['model'], int(ref['seed'])
        require(model in models and seed in seeds, 'Model/seed outside protocol roster: %s/%s' % (model, seed))
        key = (model, seed)
        require(key not in bundles, 'Duplicate model/seed run reference')
        evaluation = resolve(ref['evaluation_dir'], project)
        require(evaluation.is_dir(), 'Missing evaluation directory: ' + str(evaluation))
        if evaluation.name == 'predictions' and (evaluation.parent / 'metrics.json').is_file():
            evaluation = evaluation.parent
        prediction_root = evaluation / 'predictions' if (evaluation / 'predictions').is_dir() else evaluation
        config_path = resolve(ref['training_config'], project) if ref.get('training_config') else find_metadata(evaluation, 'config.resolved.yaml')
        if config_path is None:
            config_path = find_metadata(evaluation, 'config.json')
        selection_path = resolve(ref['selection'], project) if ref.get('selection') else find_metadata(evaluation, 'selection.json')
        require(config_path and config_path.is_file(), 'Training configuration required for ' + str(key))
        require(selection_path and selection_path.is_file(), 'Frozen checkpoint selection required for ' + str(key))
        config, selection = read_json(config_path), read_json(selection_path)
        # YAML files are intentionally written as the JSON subset for stdlib-only configuration parsing.
        if 'selection' in selection:
            selection = selection['selection']
        selected_hash = selection.get('best_checkpoint_sha256', selection.get('checkpoint_sha256'))
        run_identity = selection.get('run_fingerprint', selection.get('config_fingerprint'))
        require(isinstance(selected_hash, str) and len(selected_hash) == 64, 'Missing selected checkpoint SHA256')
        require(isinstance(run_identity, str) and run_identity, 'Missing training run fingerprint')
        require(selection.get('seed', seed) == seed, 'Selection seed differs')
        config_identity = config.get('run_fingerprint', config.get('config_fingerprint'))
        if config_identity is not None:
            require(config_identity == run_identity, 'Configuration and selection run identities differ')
        protocol_check = check_protocol(config, model, seed, protocol)
        hashes = {relative(path, project): sha256(path) for path in (config_path, selection_path)}
        if ref.get('checkpoint'):
            checkpoint = resolve(ref['checkpoint'], project)
            require(checkpoint.is_file() and sha256(checkpoint) == selected_hash, 'Checkpoint SHA256 differs')
            hashes[relative(checkpoint, project)] = selected_hash
        metrics_path = evaluation / 'metrics.json'
        metrics = read_json(metrics_path) if metrics_path.is_file() else {}
        if metrics:
            require(metrics.get('complete') is True, 'Evaluation metrics not marked complete: ' + str(evaluation))
            hashes[relative(metrics_path, project)] = sha256(metrics_path)
        audit_path = evaluation / 'evaluation.json'
        if not audit_path.is_file():
            audit_path = prediction_root / 'evaluation.json'
        eval_manifest_path = evaluation / 'manifest.json'
        if eval_manifest_path.is_file():
            eval_manifest = read_json(eval_manifest_path)
            require(eval_manifest.get('status') == 'completed' and eval_manifest.get('checkpoint_sha256') == selected_hash, 'Evaluation manifest incomplete or checkpoint differs')
            require(eval_manifest.get('seed', seed) == seed and eval_manifest.get('model_id', model) == model, 'Evaluation manifest model or seed differs')
            hashes[relative(eval_manifest_path, project)] = sha256(eval_manifest_path)
        eval_plan_path = evaluation / 'evaluation_plan.json'
        if eval_plan_path.is_file():
            eval_plan = read_json(eval_plan_path)
            require(eval_plan.get('run_fingerprint') == run_identity and eval_plan.get('checkpoint_sha256') == selected_hash, 'Evaluation plan identity differs')
            if eval_plan.get('config'):
                check_protocol(eval_plan['config'], model, seed, protocol)
            hashes[relative(eval_plan_path, project)] = sha256(eval_plan_path)
        audit = read_json(audit_path) if audit_path.is_file() else None
        require(audit is not None, 'Completed evaluation.json required: ' + str(evaluation))
        hashes[relative(audit_path, project)] = sha256(audit_path)
        result = {}
        for cohort in COHORTS:
            path = prediction_root / (cohort + '_predictions.npz')
            require(path.is_file(), 'Missing frozen predictions: ' + str(path))
            cache_hash = sha256(path)
            hashes[relative(path, project)] = cache_hash
            with np.load(path, allow_pickle=False) as cache:
                require({'y','probabilities','record_id','groups','primary','checkpoint_sha256','run_fingerprint'}.issubset(cache.files), 'Missing cache identity or arrays')
                require(str(cache['checkpoint_sha256'].item()) == selected_hash and
                        str(cache['run_fingerprint'].item()) == run_identity, 'Prediction/selection identity mismatch')
                if 'class_names' in cache:
                    require(tuple(cache['class_names'].astype(str)) == CLASSES, 'Prediction class order differs')
                item = {name: cache[name].copy() for name in ('y','probabilities','record_id','groups','primary')}
            y, prob, primary = item['y'], item['probabilities'], item['primary']
            n = len(y)
            require(y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.all((y >= 0) & (y < 4)), 'Invalid target labels')
            require(prob.shape == (n,4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
                    and np.allclose(prob.sum(1), 1, atol=1e-5), 'Invalid four-class probabilities')
            require(primary.shape == (n,) and primary.dtype == np.bool_ and primary.sum() == COUNTS[cohort], 'Invalid primary cohort')
            require(n == (8544 if cohort == 'georgia' else COUNTS[cohort]), 'Full cohort size differs')
            item['record_id'] = strings(item['record_id'], 'record identifiers')
            item['groups'] = strings(item['groups'], 'bootstrap groups')
            require(item['record_id'].shape == item['groups'].shape == (n,), 'ID/group sizes differ')
            require(len(np.unique(item['record_id'])) == n, 'Duplicate record identifiers')
            if cohort == 'test':
                require(primary.all() and len(np.unique(item['groups'])) == 1604, 'PTB test patient provenance differs')
            elif cohort == 'chapman_shaoxing':
                require(primary.all() and len(np.unique(item['groups'])) == n, 'Chapman patient provenance differs')
            else:
                require(np.array_equal(item['record_id'], item['groups']), 'Georgia expected record-level bootstrap IDs')
            entry = audit.get('cohorts', audit).get(cohort, {})
            require(entry.get('status') == 'completed' and entry.get('checkpoint_sha256') == selected_hash, 'Evaluation audit is incomplete or refers to different checkpoint')
            prior = metrics.get('cohorts', metrics).get(cohort, {})
            if prior.get('prediction_sha256'):
                require(prior['prediction_sha256'] == cache_hash, 'Prediction hash differs from frozen metrics')
            if 'macro_f1' in prior:
                values, _ = MetricEngine(y[primary], prob[primary]).evaluate(np.ones(int(primary.sum())))
                require(np.isclose(values[METRIC_KEYS.index(('all','macro_f1'))], prior['macro_f1'], rtol=0, atol=1e-12), 'Recomputed F1 differs from frozen metrics')
            result[cohort] = item
        bundles[key] = result
        input_hashes.update(hashes)
        evidence.append({'model':model,'seed':seed,'evaluation_dir':relative(evaluation,project),
                         'training_config':relative(config_path,project),'selection':relative(selection_path,project),
                         'run_fingerprint':run_identity,'checkpoint_sha256':selected_hash,'protocol':protocol_check,
                         'checkpoint_file_verified':bool(ref.get('checkpoint')), 'input_sha256':hashes})
    require(bundles, 'No prediction runs supplied')
    return bundles, input_hashes, evidence


def align_cohorts(bundles):
    first_key = sorted(bundles)[0]
    alignment = {}
    for cohort in COHORTS:
        first = bundles[first_key][cohort]
        # Canonical lexical record ordering makes the report independent of supplied model order.
        order = np.argsort(first['record_id'], kind='stable')
        reference = {name:values[order] for name,values in first.items()}
        for key, value in bundles.items():
            item = value[cohort]
            order = np.argsort(item['record_id'], kind='stable')
            aligned = {name:values[order] for name,values in item.items()}
            for name in ('record_id','groups','primary','y'):
                require(np.array_equal(aligned[name], reference[name]), '%s differs for %s/%s after exact ID alignment' % (name,key,cohort))
            value[cohort] = aligned
        primary = reference['primary']
        alignment[cohort] = {'alignment':'exact unique record IDs; labels, bootstrap groups and primary masks identical',
                            'full_records':len(primary),'primary_records':int(primary.sum()),
                            'excluded_nonprimary':int((~primary).sum()),
                            'n_bootstrap_units':len(np.unique(reference['groups'][primary])),
                            'bootstrap_unit':'record' if cohort == 'georgia' else 'patient',
                            'patient_level_ci_requirement_complete':cohort != 'georgia',
                            'record_id_sha256':fingerprint(reference['record_id'].tolist()),
                            'groups_sha256':fingerprint(reference['groups'].tolist()),
                            'labels_sha256':fingerprint(reference['y'].tolist()),
                            'primary_mask_sha256':fingerprint(primary.tolist())}
    return alignment


def metric_rows(common, model, aggregation, seed, estimates, samples, seed_sd=None):
    result = []
    for index, (label, name) in enumerate(METRIC_KEYS):
        low, high, valid = interval(samples[:,index])
        result.append({**common,'model':model,'aggregation':aggregation,'seed':seed,
                       'class':label,'metric':name,'estimate':numeric(estimates[index]),
                       'ci_low':low,'ci_high':high,'seed_sd':numeric(seed_sd[index]) if seed_sd is not None else '',
                       'n_valid_bootstrap':valid})
        if valid < len(samples):
            LOG.warning('UNDEFINED_REPLICATES model=%s seed=%s cohort=%s class=%s metric=%s valid=%d/%d',model,seed,common['dataset'],label,name,valid,len(samples))
    return result


def analyze(bundles, cohort, analysis, mask, repetitions, bootstrap_seed,
            models=MODELS, seeds=SEEDS):
    first = bundles[sorted(bundles)[0]][cohort]
    y, groups = first['y'][mask], first['groups'][mask]
    unique, inverse = np.unique(groups, return_inverse=True)
    engines = {key:MetricEngine(y,items[cohort]['probabilities'][mask]) for key,items in bundles.items()}
    estimates, confusions, samples = {}, {}, {}
    for key,engine in engines.items():
        estimates[key], confusions[key] = engine.evaluate(np.ones(len(y)))
        samples[key] = np.empty((repetitions,len(METRIC_KEYS)))
    rng = np.random.default_rng(bootstrap_seed)
    started = time.monotonic()
    LOG.info('BOOTSTRAP_START cohort=%s analysis=%s records=%d groups=%d runs=%d repetitions=%d seed=%d',cohort,analysis,len(y),len(unique),len(engines),repetitions,bootstrap_seed)
    for draw in range(repetitions):
        multiplicity = np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique))
        weights = multiplicity[inverse]
        for key,engine in engines.items():
            samples[key][draw], _ = engine.evaluate(weights)
        if (draw+1) % 100 == 0 or draw+1 == repetitions:
            LOG.info('BOOTSTRAP_PROGRESS cohort=%s analysis=%s draw=%d/%d seconds=%.1f',cohort,analysis,draw+1,repetitions,time.monotonic()-started)
    unit = 'record (patient mapping unavailable; NOT patient-level)' if cohort == 'georgia' else 'patient'
    common = {'dataset':cohort,'analysis':analysis,'bootstrap_unit':unit,'n_records':len(y),
              'n_bootstrap_units':len(unique),'bootstrap_seed':bootstrap_seed,'bootstrap_repetitions':repetitions,
              'ci_level':.95 if repetitions else '',
              'ci_method':'cluster percentile; shared draws across every model and seed' if repetitions else 'not computed; descriptive point estimate',
              'ci_scope':'test sampling conditional on the fixed fitted checkpoint(s); excludes training variability' if repetitions else 'not computed'}
    rows, cms = [], []
    for key in sorted(engines):
        model, seed = key
        rows.extend(metric_rows(common,model,'single_seed',seed,estimates[key],samples[key]))
        for index,label in enumerate(CLASSES):
            rows.append({**common,'model':model,'aggregation':'single_seed','seed':seed,'class':label,
                         'metric':'support','estimate':int(confusions[key][index].sum()),'ci_low':'','ci_high':'','seed_sd':'','n_valid_bootstrap':'','ci_method':'descriptive count'})
        cms.append({'dataset':cohort,'analysis':analysis,'model':model,'seed':seed,'class_order':CLASSES,
                    'matrix':confusions[key].astype(int).tolist()})
    aggregates = {}
    seed_label = ','.join(map(str,seeds))
    for model in models:
        keys = [(model,seed) for seed in seeds if (model,seed) in bundles]
        if len(keys) != len(seeds):
            continue
        points = np.stack([estimates[key] for key in keys])
        mean_points = points.mean(0)
        # Average metrics from the same cluster draw, not probabilities and not CI endpoints.
        mean_samples = np.stack([samples[key] for key in keys]).mean(0)
        aggregates[model] = (mean_points,mean_samples)
        if len(seeds) > 1:
            rows.extend(metric_rows(common,model,'mean_fixed_%d_seeds'%len(seeds),seed_label,
                                    mean_points,mean_samples,points.std(0,ddof=1)))
    # Paired differences are useful without implying model selection or significance filtering.
    for first_model,second_model in itertools.combinations(aggregates,2):
        a, b = aggregates[first_model], aggregates[second_model]
        difference_method = ('paired cluster percentile; identical draws; difference of fixed-seed estimates'
                             if repetitions else 'not computed; descriptive difference of fixed-seed estimates')
        rows.extend(metric_rows({**common,'ci_method':difference_method},
                                first_model+'_minus_'+second_model,'paired_mean_difference',seed_label,a[0]-b[0],a[1]-b[1]))
    return rows, cms


def save_csv(path, rows):
    require(rows, 'Cannot save empty table')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, rows, complete, missing, seeds=SEEDS, repetitions=1000):
    aggregation = 'single_seed' if len(seeds) == 1 else 'mean_fixed_%d_seeds'%len(seeds)
    primary = [row for row in rows if row['analysis'] == 'primary' and
               row['aggregation'] == aggregation and (row['class'],row['metric']) in PRIMARY_KEYS]
    if primary:
        save_csv(output/'reports'/'primary_metrics.csv', primary)
    else:
        (output/'reports'/'primary_metrics.csv').write_text('dataset,model,class,metric,estimate,ci_low,ci_high,seed_sd\n')
    seed_description = ('This comparison uses one fitted checkpoint per model, seed %d; no training-seed standard deviation is estimable.'%seeds[0]
                        if len(seeds) == 1 else
                        'Means average the metrics from fixed seeds %s. Sample seed SD is reported separately. These are not ensembled predictions.'%', '.join(map(str,seeds)))
    uncertainty = ('The 95% intervals resample test clusters using shared draws across all fixed checkpoints, then average metrics across the declared seeds. They do not describe training-seed uncertainty. PTB-XL and Chapman-Shaoxing use patient resampling; Georgia uses record resampling because a patient mapping is unavailable.'
                   if repetitions else
                   'This report contains descriptive point estimates and paired point differences. No confidence intervals or statistical significance tests were computed.')
    lines = ['# Matched ECG benchmark', '', 'Status: '+('COMPLETE' if complete else 'INTERIM — baseline comparison incomplete'), '',
             seed_description, '', uncertainty, '',
             'Test sets have been inspected in earlier model development; they are not fresh blinded holdouts.', '',
             'All metrics use argmax predictions, four fixed classes, and the stored continuous class probabilities for one-versus-rest ROC-AUC/AP. No thresholds are tuned on tests.', '',
             '| Dataset | Model | Class | Metric | Estimate | 95% CI | Seed SD |',
             '|---|---|---|---|---:|---|---:|']
    for row in primary:
        ci = '[%.6f, %.6f]'%(row['ci_low'],row['ci_high']) if row['ci_low'] != '' else '—'
        sd = '%.6f'%row['seed_sd'] if row['seed_sd'] != '' else '—'
        estimate = '%.6f'%row['estimate'] if row['estimate'] != '' else 'undefined'
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' %
                     (row['dataset'],row['model'],row['class'],row['metric'],estimate,ci,sd))
    lines += ['', 'Complete per-seed and supplemental metrics: `metrics.csv`; paired model differences: `paired_differences.csv`; confusion matrices: `confusion_matrices.json`.', '',
              'Missing runs: '+(', '.join('%s seed%d'%tuple(item) for item in missing) if missing else 'none')+'.', '',
              'This comparison aligns the main model’s selected training hyperparameters across architectures. It does not give the three architectures equal hyperparameter-search budgets. Architecture-specific layers and dropout remain part of their model definitions.', '']
    (output/'reports'/'README.md').write_text('\n'.join(lines))
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--runs', type=Path, help='JSON object with runs:[{model,seed,evaluation_dir,training_config,selection,checkpoint?}]; paths relative to project root')
    parser.add_argument('--run-ref', action='append', default=[], metavar='MODEL:SEED:EVALUATION_DIR')
    parser.add_argument('--protocol', type=Path, default=Path(__file__).resolve().parent/'protocols'/'matched.yaml')
    parser.add_argument('--output', type=Path, required=True, help='Unique comparison output directory; completed outputs never overwritten')
    parser.add_argument('--bootstrap-repetitions', type=int, default=1000,
                        help='0 for descriptive point estimates only; otherwise >=100 (default: 1000)')
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--allow-incomplete', action='store_true', help='Explicitly produce INTERIM report while awaited baselines are missing')
    parser.add_argument('--skip-secondary-georgia', action='store_true')
    args = parser.parse_args(argv)
    require(args.bootstrap_repetitions == 0 or args.bootstrap_repetitions >= 100,
            'Use 0 for point estimates only or >=100 bootstrap repetitions (official interval reports: 1000)')
    project, output = args.project_dir.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output/'logs').mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    log_path = output/'logs'/('statistics_'+stamp+'.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)sZ %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(log_path),logging.StreamHandler(sys.stdout)],force=True)
    logging.Formatter.converter = time.gmtime
    command = shlex.join([sys.executable,str(Path(__file__).resolve()),*(argv if argv is not None else sys.argv[1:])])
    LOG.info('START command=%s job_id=%s threads=%s python=%s numpy=%s platform=%s',command,os.environ.get('SLURM_JOB_ID','local'),os.environ.get('OMP_NUM_THREADS','unspecified'),platform.python_version(),np.__version__,platform.platform())
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest = None
    owns_output = False
    try:
        protocol_path = args.protocol.resolve()
        protocol = read_json(protocol_path)
        require(protocol.get('comparison_type') == 'matched_training_conditions', 'This entry validates matched protocol only; historical artifacts are preserved separately')
        models, seeds = expected_runs(protocol)
        refs = read_json(args.runs).get('runs',[]) if args.runs else []
        refs += [dict(zip(('model','seed','evaluation_dir'), value.split(':',2))) for value in args.run_ref]
        bundles, input_hashes, evidence = load_runs(refs,project,protocol)
        input_hashes[relative(protocol_path,project)] = sha256(protocol_path)
        if args.runs:
            input_hashes[relative(args.runs.resolve(),project)] = sha256(args.runs)
        missing = sorted(set(itertools.product(models,seeds))-set(bundles))
        require(args.allow_incomplete or not missing, 'Missing matched runs %s; use --allow-incomplete only for a clearly labelled interim report'%missing)
        alignment = align_cohorts(bundles)
        inputs = {'files':input_hashes,'report_code_sha256':sha256(__file__),
                  'protocol':protocol,'bootstrap_repetitions':args.bootstrap_repetitions,
                  'bootstrap_seed':args.bootstrap_seed,'secondary_georgia':not args.skip_secondary_georgia,
                  'run_keys':[list(key) for key in sorted(bundles)],'cohort_alignment':alignment}
        report_fingerprint = fingerprint(inputs)
        manifest_path = output/'manifest.json'
        if manifest_path.exists():
            old = read_json(manifest_path)
            require(old.get('report_fingerprint') == report_fingerprint, 'Existing comparison has different inputs/code/parameters; choose a new --output')
            require(old.get('execution_status') == 'completed', 'Existing attempt incomplete/failed; choose a new --output and retain old failure logs')
            for path,digest in old['output_sha256'].items():
                require((output/path).is_file() and sha256(output/path) == digest, 'Existing completed output changed: '+path)
            LOG.info('REUSED verified completed output fingerprint=%s status=%s',report_fingerprint,old['comparison_status'])
            return 0
        owns_output = True
        (output/'reports').mkdir(exist_ok=True)
        source_snapshot = output/'source_snapshot'
        source_snapshot.mkdir(exist_ok=True)
        shutil.copy2(__file__,source_snapshot/'benchmark.py')
        (output/'command.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+command+'\n')
        write_json(output/'environment.json',{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),
                   'job_id':os.environ.get('SLURM_JOB_ID','local'),'thread_environment':{key:os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}})
        write_json(output/'run_refs.json',{'runs':refs,'verified_runs':evidence})
        write_json(output/'cohort_alignment.json',alignment)
        write_json(output/'protocol.resolved.yaml',protocol)
        manifest = {'execution_status':'running','comparison_status':'complete' if not missing else 'interim',
                    'report_fingerprint':report_fingerprint,'started_at_utc':started,'missing_runs':missing,
                    'command':command,'job_id':os.environ.get('SLURM_JOB_ID','local'),'inputs':inputs,
                    'log':relative(log_path,output),'no_training_or_inference':True}
        write_json(manifest_path,manifest)
        for path,digest in sorted(input_hashes.items()):
            LOG.info('INPUT_SHA256 %s %s',digest,path)
        rows, confusions = [], []
        for index,cohort in enumerate(COHORTS):
            first = bundles[sorted(bundles)[0]][cohort]
            result,cms = analyze(bundles,cohort,'primary',first['primary'],args.bootstrap_repetitions,args.bootstrap_seed+10000+index,models,seeds)
            rows.extend(result); confusions.extend(cms)
            if cohort == 'georgia' and not args.skip_secondary_georgia:
                result,cms = analyze(bundles,cohort,'secondary_all_records',np.ones(len(first['y']),dtype=bool),args.bootstrap_repetitions,args.bootstrap_seed+20000+index,models,seeds)
                rows.extend(result); confusions.extend(cms)
        for row in rows:
            row.update(report_fingerprint=report_fingerprint,comparison_status=manifest['comparison_status'])
        save_csv(output/'reports'/'metrics.csv',[row for row in rows if row['aggregation'] != 'paired_mean_difference'])
        differences = [row for row in rows if row['aggregation'] == 'paired_mean_difference']
        if differences:
            save_csv(output/'reports'/'paired_differences.csv',differences)
        else:
            (output/'reports'/'paired_differences.csv').write_text('model,dataset,analysis,class,metric,estimate,ci_low,ci_high\n')
        write_json(output/'reports'/'confusion_matrices.json',confusions)
        write_report(output,rows,not missing,missing,seeds,args.bootstrap_repetitions)
        manifest.update(execution_status='completed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        exit_status=0,rows=len(rows),output_sha256={relative(path,output):sha256(path) for path in
                            sorted((output/'reports').glob('*'))})
        write_json(manifest_path,manifest)
        LOG.info('END exit_status=0 comparison_status=%s rows=%d fingerprint=%s',manifest['comparison_status'],len(rows),report_fingerprint)
        return 0
    except BaseException as exc:
        LOG.exception('FAILED exit_status=1')
        if owns_output and manifest is not None:
            manifest.update(execution_status='failed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_status=1,error=repr(exc))
            write_json(output/'manifest.json',manifest)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
