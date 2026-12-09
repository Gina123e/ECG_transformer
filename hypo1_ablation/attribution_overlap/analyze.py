#!/usr/bin/env python3
"""Input IG of frozen full/ablation ECG models and saved-attribution analyses."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace


def plot_occlusion_curves(curve_rows, figures, stem='reciprocal_occlusion', cohort=None, recipient=None,
                          selectors=('C', 'T', 'random', 'amplitude')):
    """Render saved curve means; labels name both the patch selector and predictor."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in curve_rows if r['stratum'] == 'class_balanced'
            and r['replacement'] == 'interpolate' and r['score'] == 'probability']
    cohorts = sorted({r['cohort'] for r in rows}) if cohort is None else [cohort]
    recipients = ('C', 'T') if recipient is None else (recipient,)
    model_names = {'C': 'CNN', 'T': 'Transformer'}
    cohort_names = {'test': 'PTB-XL test', 'chapman_shaoxing': 'Chapman-Shaoxing', 'georgia': 'Georgia'}
    selector_colors = {'C': '#245a9b', 'T': '#b35228', 'random': '#68747b', 'amplitude': '#7b5b9d'}
    fig, axes = plt.subplots(len(cohorts), len(recipients),
                             figsize=(7 * len(recipients), 4.8 * len(cohorts)),
                             squeeze=False, constrained_layout=True)
    for ri, cohort_name in enumerate(cohorts):
        for ci, model in enumerate(recipients):
            ax = axes[ri, ci]
            # Consistent selector colors in both panels: blue=CNN, orange=Transformer.
            for selector in selectors:
                policy = ('own' if selector == model else 'cross') if selector in model_names else selector
                points = sorted((float(r['fraction']), float(r['mean_drop'])) for r in rows
                                if r['cohort'] == cohort_name and r['recipient'] == model and r['policy'] == policy)
                if len(points) != 6 or len({x for x, _ in points}) != 6:
                    raise ValueError(f'Expected six distinct saved curve points: {cohort_name}/{model}/{policy}')
                label = (f'Mask patches ranked by {model_names[selector]} IG' if selector in model_names
                         else 'Mask randomly selected patches (10 repeats)' if selector == 'random'
                         else 'Mask highest-amplitude patches')
                ax.plot([100 * x for x, _ in points], [y for _, y in points], marker='o',
                        label=label, color=selector_colors[selector])
            ax.axhline(0, color='.7', linewidth=.7)
            ax.set_title(f'{cohort_names.get(cohort_name, cohort_name)} | Predictions from {model_names[model]} model', fontsize=12)
            ax.set(xlabel='Masked ECG time patches (%)',
                   ylabel='Mean decrease in true-class probability\n(original ECG minus masked ECG)')
            ax.set_xticks([0, 5, 10, 20, 30, 40])
            ax.legend(frameon=False, fontsize=9, loc='upper left')
    if recipient == 'C' and tuple(selectors) == ('C', 'T'):
        fig.suptitle('One fixed CNN model, two patch-selection strategies\n'
                     'Same masked count and interpolation; mean true-class probability decrease', fontsize=11)
    else:
        fig.suptitle('Each panel tests one fixed model; curves differ only in which patches are masked.\n'
                     'All 12 leads masked together; linear interpolation; equal weighting of the four classes.', fontsize=11)
    figures = Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(figures / f'{stem}.{suffix}', dpi=180)
    plt.close(fig)


def plot_saved_attribution_overlap(output, cohort='test'):
    """Display four previously selected lead×patch IG pairs; no model/statistical rerun."""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    output = Path(output).expanduser().resolve()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    classes = ('Normal', 'CD', 'STTC', 'HYP')
    leads = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
    def digest(path):
        with Path(path).open('rb') as stream:
            value = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                value.update(block)
        return value.hexdigest()
    source_sha, manifest_sha = digest(__file__), digest(output / 'manifest.json')
    manifest = json.loads((output / 'manifest.json').read_text())
    inputs = {}
    for name in ('summary.json', 'per_record.csv', f'cohorts/{cohort}/numerical.npz'):
        path, expected = output / name, manifest['files'][name]
        inputs[name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        if inputs[name] != expected:
            raise ValueError('Original manifest mismatch: ' + name)
    summary = json.loads((output / 'summary.json').read_text())
    examples = summary['cohorts'][cohort]['examples']
    with (output / 'per_record.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['cohort'] == cohort]
    saved_rows = {row['record_id']: row for row in rows}
    if len(saved_rows) != len(rows) or len(examples['records']) != 4:
        raise ValueError('Expected unique CSV records and four existing class examples')
    with np.load(output / f'cohorts/{cohort}/numerical.npz', allow_pickle=False) as archive:
        ids, y = archive['record_id'].astype(str), archive['y']
        if archive['baseline_names'].astype(str).tolist() != ['mean', 'zero']:
            raise ValueError('Unexpected baseline axis')
        absolute, logits = archive['attribution_abs_patch'][0], archive['original_logits']
    if absolute.shape != (2, len(y), 12, 100) or logits.shape != (2, len(y), 4):
        raise ValueError('Unexpected model/record/lead/patch axes')
    if len(np.unique(ids)) != len(ids) or set(saved_rows) != set(ids):
        raise ValueError('Numerical and CSV record IDs differ')
    selected, maps, ranks, joint, normalized = [], [], [], [], []
    for cls, item in enumerate(examples['records']):
        index = item['source_index']
        first = min(np.flatnonzero(y == cls), key=lambda i: hashlib.sha256(
            f"{examples['selection_seed']}:{cohort}:{ids[i]}".encode()).digest())
        if index != first or item['true_class'] != cls or y[index] != cls or ids[index] != item['record_id']:
            raise ValueError('Example is not the original first hash in its true class')
        prediction = logits[:, index].argmax(axis=1)
        row = saved_rows[ids[index]]
        if prediction.tolist() != [item['C_predicted'], item['T_predicted']] or row['true_class'] != classes[cls]:
            raise ValueError('Example target/prediction mismatch')
        pair = absolute[:, index].astype(np.float64)
        flat = pair.reshape(2, 1200)
        if not np.isfinite(flat).all() or np.any(flat < 0) or np.any(flat.sum(1) <= 0):
            raise ValueError('Examples require finite nonzero absolute IG maps')
        rank = pd.DataFrame(flat).rank(axis=1, method='average').to_numpy(dtype=float)
        rho = float(np.corrcoef(rank)[0, 1])
        mask = np.zeros((2, 1200), dtype=bool)
        for model in range(2):
            mask[model, np.argsort(-flat[model], kind='stable')[:120]] = True
        common = np.flatnonzero(mask[0] & mask[1])
        np.testing.assert_allclose([rho, len(common) / 120],
                                   [float(row['mean_leadpatch_spearman']), float(row['mean_leadpatch_top10'])],
                                   atol=1e-12, rtol=0)
        maps.append(pair); ranks.append((100 * (rank - 1) / 1199).reshape(2, 12, 100))
        joint.append((mask[0].astype(int) + 2 * mask[1]).reshape(12, 100))
        normalized.append(100 * pair / pair.sum(axis=(1, 2), keepdims=True))
        selected.append(dict(item, target_class=classes[cls], CNN_prediction=classes[prediction[0]],
                             Transformer_prediction=classes[prediction[1]], spearman=rho,
                             top10_common_count=len(common), top10_overlap=len(common) / 120,
                             top10_common_flat_indices=common.tolist(), per_record_metrics_verified=True))
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    colors = ('#e3e6e8', '#245a9b', '#e18136', '#8c59ac')
    names = ('Neither', 'CNN only', 'Transformer only', 'Both')
    model_titles = ('CNN model (Transformer encoder removed)', 'Transformer model (CNN fusion removed)')
    cohort_title = {'test': 'PTB-XL test', 'chapman_shaoxing': 'Chapman-Shaoxing', 'georgia': 'Georgia'}[cohort]
    outputs = {}
    for kind, columns in (('rank', 3), ('magnitude', 2)):
        fig, axes = plt.subplots(4, columns, figsize=(16 if columns == 3 else 12, 12.8))
        fig.subplots_adjust(left=.055, right=.98, top=.89, bottom=.14, hspace=.78, wspace=.22)
        maximum = 100 if kind == 'rank' else max(float(a.max()) for a in normalized)
        for ri, item in enumerate(selected):
            for mi in range(columns):
                ax = axes[ri, mi]
                values = joint[ri] if mi == 2 else (ranks[ri][mi] if kind == 'rank' else normalized[ri][mi])
                image = ax.imshow(values, aspect='auto', interpolation='nearest', origin='upper',
                                  extent=(0, 5, 11.5, -.5), cmap=ListedColormap(colors) if mi == 2 else 'viridis',
                                  vmin=-.5 if mi == 2 else 0, vmax=3.5 if mi == 2 else maximum)
                if mi == 0:
                    continuous_image = image
                ax.set_yticks(np.arange(12), leads, fontsize=9)
                ax.set_xticks(np.arange(6)); ax.tick_params(axis='x', labelsize=9)
                ax.set_xlabel('Time (s)', fontsize=10)
                if mi < 2:
                    prediction = item['CNN_prediction'] if mi == 0 else item['Transformer_prediction']
                    title = f"{model_titles[mi]}\nTrue / IG target: {classes[ri]} | Prediction: {prediction}\n{item['record_id']}"
                else:
                    title = (f"Top 10%: exactly 120 cells per model\nSpearman rho = {item['spearman']:.3f}\n"
                             f"Shared: {item['top10_common_count']}/120 = {item['top10_overlap']:.1%}")
                ax.set_title(title, fontsize=10, pad=7)
        label = ('Importance rank percentile within all 1200 cells (average ties)' if kind == 'rank'
                 else 'Cell share of total absolute IG in its own map (%)')
        color_axis = fig.add_axes([.075, .077, .50 if kind == 'rank' else .82, .015])
        fig.colorbar(continuous_image, cax=color_axis, orientation='horizontal', label=label)
        if kind == 'rank':
            fig.legend([Patch(facecolor=c) for c in colors], names, loc='lower right',
                       bbox_to_anchor=(.98, .065), ncol=2, frameon=False, fontsize=10)
        note = ('Ranks compare ordering, not original IG magnitude; each entire 12 x 100 map is ranked jointly.'
                if kind == 'rank' else 'Each map is L1 normalized independently; colors show percentages, not raw IG magnitudes.')
        fig.suptitle(f'{cohort_title} | mean-baseline absolute input IG | four fixed first-hash examples\n'
                     'Two independently retrained ablations; both retain the same patch-encoder architecture.', fontsize=14, y=.97)
        fig.text(.5, .018, note, ha='center', fontsize=11)
        for suffix in ('png', 'pdf'):
            path = figures / f'attribution_overlap_{kind}_{cohort}.{suffix}'
            fig.savefig(path, dpi=180)
            outputs[str(path.relative_to(output))] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        plt.close(fig)
    if digest(__file__) != source_sha or digest(output / 'manifest.json') != manifest_sha:
        raise RuntimeError('Source or manifest changed during visualization')
    provenance = {'started_at_utc': started, 'ended_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'command': shlex.join(sys.argv), 'source_sha256': source_sha, 'manifest_sha256': manifest_sha,
                  'inputs_verified_against_original_manifest': inputs, 'cohort': cohort, 'baseline': 'mean',
                  'models': {'CNN': 'main_v2_no_transformer_fusion', 'Transformer': 'main_v2_no_cnn_fusion'},
                  'examples': selected, 'selection': summary['example_selection'],
                  'rank_definition': '100*(average_tied_rank-1)/1199 over each full flattened 12x100 map; not per-lead ranks.',
                  'top10_definition': 'Exactly 120 cells per model by descending absolute IG; stable ascending flattened lead-major cell index breaks ties. Overlap=intersection/120.',
                  'normalized_absolute_definition': '100*cell_absolute_IG/sum(all1200 cells_absolute_IG), independently per model and ECG; shared color limits across eight maps.',
                  'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__},
                  'outputs': outputs, 'exit_status': 0}
    (output / f'attribution_overlap_visualization_{cohort}.json').write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + '\n')
    print(f'ATTRIBUTION_VISUALIZATION_COMPLETE cohort={cohort} examples=4 outputs={len(outputs)}', flush=True)


def correlate_saved_timestamps(output, bootstrap=1000, seed=20261208):
    """NumPy/Pandas-only, per-ECG timestamp and patch correlations of saved IG."""
    import io
    import numpy as np
    import pandas as pd

    output = Path(output).expanduser().resolve()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    classes = ('Normal', 'CD', 'STTC', 'HYP')
    expected_models = {'C': 'main_v2_no_transformer_fusion', 'T': 'main_v2_no_cnn_fusion'}
    destinations = {key: output / name for key, name in (
        ('json', 'timestamp_correlations_summary.json'),
        ('csv', 'timestamp_correlations_per_record.csv'),
        ('markdown', 'TIMESTAMP_CORRELATIONS_ZH.md'))}
    if bootstrap < 1:
        raise ValueError('bootstrap must be positive')
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError('Correlation outputs already exist; preserve them before a deliberate rerun.')

    def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    manifest_path = output / 'manifest.json'
    manifest_sha = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    verified_inputs = {}

    def verify_input(relative):
        item = manifest['files'].get(relative)
        if item is None:
            raise ValueError('Input is not bound by the original manifest: ' + relative)
        path = output / relative
        actual = sha256(path)
        if path.stat().st_size != item['bytes'] or actual != item['sha256']:
            raise ValueError('Input does not match original manifest: ' + relative)
        verified_inputs[relative] = {'sha256': actual, 'bytes': path.stat().st_size}
        return path

    plan = json.loads(verify_input('plan.json').read_text())
    previous = json.loads(verify_input('summary.json').read_text())
    if list(plan['models']) != ['C', 'T'] or any(
            plan['models'][key]['name'] != name for key, name in expected_models.items()):
        raise ValueError('Expected saved model axis C=no_transformer, T=no_cnn')
    if 'true class' not in plan.get('target', ''):
        raise ValueError('Original attribution target is not the fixed true class')
    cohorts = list(previous['cohorts'])
    if not cohorts or set(cohorts) != set(plan['args']['cohorts']):
        raise ValueError('Original plan and completed summary cohorts differ')
    source_sha = sha256(Path(__file__))

    def pearson_rows(a, b):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if a.shape != b.shape or a.ndim != 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError('Correlation requires aligned finite N by D arrays')
        ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        denominator = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
        values = np.divide(np.sum(ac * bc, axis=1), denominator,
                           out=np.full(len(a), np.nan), where=denominator > 0)
        return np.clip(values, -1., 1.)

    def coefficients(a, b):
        # Average tied ranks, independently within each ECG; never pool ECGs first.
        ar = pd.DataFrame(a).rank(axis=1, method='average').to_numpy(dtype=np.float64)
        br = pd.DataFrame(b).rank(axis=1, method='average').to_numpy(dtype=np.float64)
        return {'pearson': pearson_rows(a, b), 'spearman': pearson_rows(ar, br)}

    # An explicit tied-rank example: ranks (1.5,1.5,3,4) and (1,2.5,2.5,4)
    # have centered dot product3.75 and norm product4.5, hence rho=5/6.
    tied = coefficients(np.array([[1., 1., 3., 4.]]), np.array([[1., 2., 2., 4.]]))
    np.testing.assert_allclose(tied['spearman'], [5 / 6], atol=1e-14, rtol=0)
    constant = coefficients(np.ones((1, 4)), np.arange(4.)[None])
    if not all(np.isnan(value).all() for value in constant.values()):
        raise AssertionError('Constant-vector correlations must remain undefined')

    def bootstrap_scheme(y, groups, cohort, eligible, repetitions, random_seed):
        rows = np.flatnonzero(eligible)
        yy, gg = y[rows], groups[rows]
        unique, inverse = np.unique(gg, return_inverse=True)
        strata = {}
        for group in range(len(unique)):
            signature = tuple(np.unique(yy[inverse == group]).tolist())
            strata.setdefault(signature, []).append(group)
        salt = int.from_bytes(hashlib.sha256(f'{random_seed}:{cohort}:bootstrap'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(salt)
        cluster_weights = np.zeros((repetitions, len(unique)), dtype=np.int32)
        for members in strata.values():
            members = np.asarray(members)
            draws = members[rng.integers(len(members), size=(repetitions, len(members)))]
            np.add.at(cluster_weights, (np.arange(repetitions)[:, None], draws), 1)
        weights = np.zeros((repetitions, len(y)), dtype=float)
        weights[:, rows] = cluster_weights[:, inverse]
        return {'eligible': eligible, 'weights': weights,
                'strata': {','.join(map(str, key)): len(value) for key, value in strata.items()}}

    def summarize(values, y, groups, scheme, class_id=None):
        mask = np.ones(len(y), dtype=bool) if class_id is None else y == class_id
        population = mask & scheme['eligible']
        valid = population & np.isfinite(values)
        labels = sorted(np.unique(y).tolist()) if class_id is None else [class_id]
        means, draws = [], []
        weights = scheme['weights']
        for cls in labels:
            take = valid & (y == cls)
            if not take.any():
                continue
            means.append(float(values[take].mean()))
            denominator = weights[:, take].sum(1)
            draws.append(np.divide(weights[:, take] @ values[take], denominator,
                                   out=np.full(len(weights), np.nan), where=denominator > 0))
        samples = np.mean(np.stack(draws), axis=0) if draws else np.full(len(weights), np.nan)
        samples = samples[np.isfinite(samples)]
        return {'mean': float(np.mean(means)) if means else None,
                'ci95': np.quantile(samples, [.025, .975]).tolist() if len(samples) else [None, None],
                'n_total': int(population.sum()), 'n_valid': int(valid.sum()),
                'n_missing': int(population.sum() - valid.sum()),
                'n_excluded_completeness': int((mask & ~scheme['eligible']).sum()),
                'n_groups_valid': int(len(np.unique(groups[valid]))),
                'n_classes_valid': len(means), 'n_bootstrap_valid': len(samples)}

    result = {'status': 'running', 'started_at_utc': started, 'command': shlex.join(sys.argv),
              'source': {'path': str(Path(__file__).resolve()), 'sha256': source_sha},
              'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__,
                              'platform': platform.platform()},
              'input_manifest': {'path': str(manifest_path), 'sha256': manifest_sha},
              'models': {key: {'name': name, 'checkpoint_sha256': plan['models'][key]['checkpoint_sha256']}
                         for key, name in expected_models.items()},
              'baseline': 'mean: original ECG per-lead temporal mean, fixed along the saved IG path',
              'target': plan['target'], 'bootstrap_repetitions': bootstrap, 'seed': seed,
              'unit': 'One coefficient per ECG, then per-class and equal-weight class means; timestamps are not independent samples.',
              'bootstrap': 'Same class-signature-stratified paired cluster bootstrap as the original report; PTB/Chapman patient groups, Georgia records. Sensitivity rebuilds strata after removing either-model mean-baseline completeness failures.',
              'definitions': {
                  'signed_timestamp': 'For each model and ECG: sum IG across12 leads at each of2500 timestamps; float64 accumulation.',
                  'absolute_timestamp': 'For each model and ECG: sum abs(IG) across12 leads at each of2500 timestamps; float64 accumulation; not abs(sum IG).',
                  'signed_patch': 'Sum saved attribution_signed_patch[mean] over12 leads,100 patches; preserve saved float32 aggregation order to match masking rankings, then correlate in float64.',
                  'absolute_patch': 'Sum saved attribution_abs_patch[mean] over12 leads,100 patches; preserve saved float32 aggregation order to exactly reproduce mean_patch_spearman, then correlate in float64.',
                  'pearson': 'Centered product-moment correlation of the paired vectors for one ECG.',
                  'spearman': 'Pearson correlation of within-ECG average tied ranks (pandas.DataFrame.rank(axis=1,method=average)).'},
              'validation': {'ties_spearman_expected': 5 / 6, 'ties_spearman_observed': float(tied['spearman'][0]),
                             'constant_correlations_undefined': True, 'pearson_corrcoef_checks': 0,
                             'pearson_corrcoef_max_abs_error': 0.},
              'cohorts': {}}
    per_record = []
    strata_names = [('class_balanced', None)] + [(name, index) for index, name in enumerate(classes)]
    for cohort in cohorts:
        print(f'CORRELATE_COHORT_START cohort={cohort}', flush=True)
        raw_path = verify_input(f'cohorts/{cohort}/input_ig.npy')
        numerical_path = verify_input(f'cohorts/{cohort}/numerical.npz')
        with np.load(numerical_path, allow_pickle=False) as archive:
            needed = ('record_id', 'groups', 'y', 'baseline_names', 'attribution_signed_patch',
                      'attribution_abs_patch', 'completeness_error', 'completeness_tolerance')
            data = {name: archive[name] for name in needed}
        y, ids, groups = data['y'], data['record_id'].astype(str), data['groups'].astype(str)
        n = len(y)
        if not n or len(np.unique(ids)) != n or not np.array_equal(np.unique(y), np.arange(4)):
            raise ValueError(f'{cohort}: expected unique records and all four true classes')
        if len(groups) != n or data['baseline_names'].astype(str).tolist() != ['mean', 'zero']:
            raise ValueError(f'{cohort}: unexpected metadata/baseline axes')
        raw = np.load(raw_path, mmap_mode='r', allow_pickle=False)
        if raw.shape != (2, 2, n, 12, 2500):
            raise ValueError(f'{cohort}: raw IG axes do not match baseline/model/record/lead/time')
        timestamp_signed = np.empty((2, n, 2500), dtype=np.float64)
        timestamp_absolute = np.empty_like(timestamp_signed)
        for start in range(0, n, 32):
            end = min(start + 32, n)
            block = np.asarray(raw[0, :, start:end], dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f'{cohort}: nonfinite saved input IG')
            timestamp_signed[:, start:end] = block.sum(axis=2, dtype=np.float64)
            timestamp_absolute[:, start:end] = np.abs(block).sum(axis=2, dtype=np.float64)
        del raw
        maps = {'signed_timestamp': timestamp_signed, 'absolute_timestamp': timestamp_absolute,
                'signed_patch': data['attribution_signed_patch'][0].sum(axis=2).astype(np.float64),
                'absolute_patch': data['attribution_abs_patch'][0].sum(axis=2).astype(np.float64)}
        for name in ('signed_patch', 'absolute_patch'):
            if maps[name].shape != (2, n, 100):
                raise ValueError(f'{cohort}: malformed saved {name}')
        failure = data['completeness_error'][0] > data['completeness_tolerance'][0]
        if failure.shape != (2, n):
            raise ValueError(f'{cohort}: malformed completeness axes')
        eligible = ~failure.any(axis=0)
        full = bootstrap_scheme(y, groups, cohort, np.ones(n, bool), bootstrap, seed)
        complete = bootstrap_scheme(y, groups, cohort, eligible, bootstrap, seed)
        reference_repetitions = previous['bootstrap_repetitions']
        reference_seed = previous['report_seed']
        reference_scheme = (full if (bootstrap, seed) == (reference_repetitions, reference_seed)
                            else bootstrap_scheme(y, groups, cohort, np.ones(n, bool),
                                                  reference_repetitions, reference_seed))
        cohort_result = {'n_records': n, 'n_groups': len(np.unique(groups)),
                         'class_counts': {name: int((y == i).sum()) for i, name in enumerate(classes)},
                         'bootstrap_unit': 'record' if cohort == 'georgia' else 'patient',
                         'class_signature_strata': full['strata'],
                         'mean_baseline_completeness_failures': {'C': int(failure[0].sum()), 'T': int(failure[1].sum()),
                                                                'either_model_records': int((~eligible).sum())},
                         'metrics': {}}
        rows = [{'cohort': cohort, 'record_id': ids[i], 'group': groups[i], 'true_class': classes[int(y[i])],
                 'target_class': classes[int(y[i])], 'C_mean_completeness_failed': bool(failure[0, i]),
                 'T_mean_completeness_failed': bool(failure[1, i]), 'either_mean_completeness_failed': bool(not eligible[i])}
                for i in range(n)]
        for representation, pair in maps.items():
            values = coefficients(pair[0], pair[1])
            for i in range(min(4, n)):
                if np.ptp(pair[0, i]) == 0 or np.ptp(pair[1, i]) == 0:
                    expected = np.nan
                else:
                    expected = float(np.corrcoef(pair[0, i], pair[1, i])[0, 1])
                np.testing.assert_allclose(values['pearson'][i], expected, atol=1e-12, rtol=0, equal_nan=True)
                result['validation']['pearson_corrcoef_checks'] += 1
                if np.isfinite(expected):
                    result['validation']['pearson_corrcoef_max_abs_error'] = max(
                        result['validation']['pearson_corrcoef_max_abs_error'], abs(float(values['pearson'][i]) - expected))
            for coefficient, vector in values.items():
                key = representation + '_' + coefficient
                cohort_result['metrics'][key] = {
                    'primary': {name: summarize(vector, y, groups, full, cls) for name, cls in strata_names},
                    'exclude_failed_mean_ig': {name: summarize(vector, y, groups, complete, cls) for name, cls in strata_names}}
                for i, value in enumerate(vector):
                    rows[i][key] = float(value) if np.isfinite(value) else ''
            if representation == 'absolute_patch':
                max_error = 0.
                reference = previous['cohorts'][cohort]['metrics']['mean_patch_spearman']['strata']
                for name, cls in strata_names:
                    recomputed = summarize(values['spearman'], y, groups, reference_scheme, cls)
                    for field in ('mean', 'ci95'):
                        actual, expected = recomputed[field], reference[name][field]
                        if actual is None or expected is None:
                            if actual != expected:
                                raise AssertionError(f'{cohort}/{name}/{field}: missing reference mismatch')
                        else:
                            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
                            max_error = max(max_error, float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))))
                    for field in ('n_total', 'n_valid', 'n_groups_valid', 'n_classes_valid', 'n_bootstrap_valid'):
                        if recomputed[field] != reference[name][field]:
                            raise AssertionError(f'{cohort}/{name}/{field}: reference count mismatch')
                cohort_result['saved_absolute_patch_spearman_crosscheck'] = {
                    'status': 'passed', 'max_absolute_error': max_error,
                    'reference_metric': 'summary.json/mean_patch_spearman',
                    'reference_seed': reference_seed, 'reference_bootstrap_repetitions': reference_repetitions}
        result['cohorts'][cohort] = cohort_result
        per_record.extend(rows)
        print(f'CORRELATE_COHORT_COMPLETE cohort={cohort} records={n} mean_ig_failed_records={int((~eligible).sum())}', flush=True)

    def display(stats):
        if stats['mean'] is None:
            return '未定义'
        if stats['ci95'][0] is None:
            return f"{stats['mean']:.4f} [CI未定义]"
        return f"{stats['mean']:.4f} [{stats['ci95'][0]:.4f}, {stats['ci95'][1]:.4f}]"

    labels = {'test': 'PTB-XL', 'chapman_shaoxing': 'Chapman', 'georgia': 'Georgia'}
    lines = ['# 每条ECG的IG时间相关性', '',
             '比较两个独立重训且冻结的模型：CNN模型=`main_v2_no_transformer_fusion`（删除整个Transformer encoder）；Transformer模型=`main_v2_no_cnn_fusion`（删除CNN融合块）。两者都保留独立卷积patch encoder。仅复用mean-baseline IG，目标始终是该ECG的真实类别log-odds。', '',
             '先对每条ECG计算两模型对应向量的Pearson和Spearman，再汇总每类均值及四类等权均值。下表为均值 [95% CI]，不是先对不同ECG取平均再求相关。', '']
    for scale, title in [('timestamp', '原始时间：2500个采样点（500 Hz，5秒）'), ('patch', 'Patch：100个25点窗口（每个50 ms）')]:
        lines += ['## ' + title, '', '| 队列 | Signed Pearson | Absolute Pearson | Signed Spearman | Absolute Spearman |',
                  '|---|---:|---:|---:|---:|']
        for cohort, item in result['cohorts'].items():
            keys = [f'{sign}_{scale}_{metric}' for metric in ('pearson', 'spearman') for sign in ('signed', 'absolute')]
            lines.append('| ' + ' | '.join([labels.get(cohort, cohort)] + [display(item['metrics'][key]['primary']['class_balanced']) for key in keys]) + ' |')
        lines += ['', '各真实类别：', '', '| 队列 / 类别 | Signed Pearson | Absolute Pearson | Signed Spearman | Absolute Spearman |',
                  '|---|---:|---:|---:|---:|']
        for cohort, item in result['cohorts'].items():
            for cls in classes:
                lines.append('| ' + ' | '.join([labels.get(cohort, cohort) + ' / ' + cls] + [display(item['metrics'][key]['primary'][cls]) for key in keys]) + ' |')
        lines.append('')
    lines += ['## 定义、验证及范围', '',
              '- Signed timestamp：每个时刻将12导联的IG相加；不同导联正负贡献可能抵消。Absolute timestamp：先对每个导联IG取绝对值，再对12导联求和，不能解释作用方向。时间聚合使用float64。',
              '- Patch统计从原numerical.npz的signed/absolute patch数组按原精度对导联求和，以复现既有mask排名；Absolute patch Spearman的均值和CI已逐类核对原summary，误差小于1e-10。',
              f'- Spearman使用平均并列秩；常量向量记未定义，不当作零相关。Pearson与np.corrcoef核验{result["validation"]["pearson_corrcoef_checks"]}个固定记录/表示组合；内置ties示例的Spearman为5/6。各指标有效数、缺失数与患者数见JSON。',
              f'- {bootstrap}次配对cluster bootstrap，seed={seed}：PTB/Chapman按患者、Georgia按record，在患者真实类别组合内分层，并保留跨类患者整体。没有把2500个时刻当作独立样本计算p值。CI条件于这些固定seed44模型和所选记录，不包括训练或抽样方案的不确定性；未作多重比较校正。',
              '- 主结果保留mean-baseline completeness失败记录；CSV标记两模型状态，JSON另列排除任一模型失败记录后的敏感性结果。',
              '- 共同输入的波形或振幅结构可能造成Absolute相关；这两个重训模型的相关性不能证明原串联模型内部模块冗余。', '',
              '敏感性（排除相关IG失败后的四类等权timestamp Spearman）：', '',
              '| 队列 | 排除记录 | Signed Spearman | Absolute Spearman |', '|---|---:|---:|---:|']
    for cohort, item in result['cohorts'].items():
        lines.append('| ' + ' | '.join([labels.get(cohort, cohort), str(item['mean_baseline_completeness_failures']['either_model_records'])] +
                     [display(item['metrics'][f'{sign}_timestamp_spearman']['exclude_failed_mean_ig']['class_balanced']) for sign in ('signed', 'absolute')]) + ' |')
    lines += ['', '数值定义参考：[SciPy Pearson相关文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html)；[SciPy Spearman相关文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)。本次计算使用NumPy/Pandas，未调用SciPy、Torch或模型推理。', '',
              '逐记录结果：timestamp_correlations_per_record.csv。全部类别、CI、缺失计数、排除敏感性及输入/源码哈希：timestamp_correlations_summary.json。原manifest、summary、curves与IG数组保持不变。', '']
    csv_buffer = io.StringIO(newline='')
    writer = csv.DictWriter(csv_buffer, fieldnames=list(per_record[0]))
    writer.writeheader()
    writer.writerows(per_record)
    payloads = {'csv': csv_buffer.getvalue(), 'markdown': '\n'.join(lines)}
    # Check bytes again after reading so provenance describes an unchanged input set.
    for relative, expected in verified_inputs.items():
        if sha256(output / relative) != expected['sha256']:
            raise RuntimeError('Input changed during correlation: ' + relative)
    if sha256(manifest_path) != manifest_sha or sha256(Path(__file__)) != source_sha:
        raise RuntimeError('Manifest or analysis source changed during correlation')
    result.update(status='completed', ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  exit_status=0, n_total_records=len(per_record), verified_inputs=verified_inputs,
                  output_files={key: {'name': destinations[key].name,
                                      'sha256': hashlib.sha256(text.encode()).hexdigest()}
                                for key, text in payloads.items()})
    payloads['json'] = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    for key in ('csv', 'markdown', 'json'):
        path = destinations[key]
        temporary = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
        temporary.write_text(payloads[key], encoding='utf-8')
        os.replace(temporary, path)
    print(f'CORRELATE_COMPLETE records={len(per_record)} cohorts={len(cohorts)} summary={destinations["json"]}', flush=True)
    return result


def report_full_input_ig(run, report_name='interpretation_v1', bootstrap=1000, seed=20261208):
    """Saved full-model IG: frozen-case plots and patient-cluster descriptive summaries."""
    import itertools
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize, LinearSegmentedColormap

    run = Path(run).expanduser().resolve()
    out = run / report_name
    if out.exists():
        raise FileExistsError(f'Report output exists; use a new --report-name: {out}')
    if Path(report_name).name != report_name:
        raise ValueError('--report-name must be a single directory name')
    out.mkdir()
    (out / 'figures').mkdir()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    log = logging.getLogger('full_ig_report')
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(out / 'execution.log')
    log.addHandler(handler)
    log.addHandler(logging.StreamHandler(sys.stdout))
    source = Path(__file__).resolve()
    def digest(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    source_sha = digest(source)
    manifest_sha = digest(run / 'manifest.json')
    frozen = json.loads((run / 'manifest.json').read_text())
    def verify():
        for relative, expected in frozen['files'].items():
            path = run / relative
            if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
                raise ValueError('Frozen input mismatch: ' + relative)
        if digest(run / 'manifest.json') != manifest_sha:
            raise ValueError('Original manifest changed')
        log.info('PASS all %s original manifest files', len(frozen['files']))
    status = {'started_at_utc': started, 'status': 'running', 'command': shlex.join(sys.argv),
              'source_sha256': source_sha, 'input_manifest_sha256': manifest_sha,
              'cpu': 1, 'gpu': 0, 'job_id': None, 'bootstrap': bootstrap, 'seed': seed,
              'environment': {'python': sys.version, 'platform': platform.platform(),
                              'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__}}
    (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    try:
        verify()
        shutil.copyfile(source, out / 'analyze_source.py')
        wrapper = source.parent / 'render_full_ig.sh'
        if wrapper.exists():
            shutil.copyfile(wrapper, out / wrapper.name)
        classes = ['Normal', 'CD', 'STTC', 'HYP']
        leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        cohorts = ['test', 'chapman_shaoxing', 'georgia']
        names = {'test': 'PTB-XL test', 'chapman_shaoxing': 'Chapman-Shaoxing', 'georgia': 'Georgia'}
        colors = {'test': '#2366a8', 'chapman_shaoxing': '#d77b24', 'georgia': '#2c8b63'}
        stats = json.loads((run / 'normalization_stats.json').read_text())
        if stats['configuration']['canonical_leads'] != leads or stats['physical_unit_before_normalization'] != 'mV':
            raise ValueError('Unexpected lead order or physical unit')
        frozen_summary = json.loads((run / 'summary.json').read_text())
        datasets, per_record, examples, fine_failed = {}, [], [], []
        def correlation(a, b, rank=False):
            a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
            if rank:
                a, b = pd.Series(a).rank(method='average').to_numpy(), pd.Series(b).rank(method='average').to_numpy()
            a, b = a - a.mean(), b - b.mean()
            d = np.linalg.norm(a) * np.linalg.norm(b)
            return float(a @ b / d) if d else float('nan')
        def cosine(a, b):
            a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
            d = np.linalg.norm(a) * np.linalg.norm(b)
            return float(a @ b / d) if d else float('nan')
        def top_indices(a):
            return np.argsort(np.asarray(a).ravel(), kind='stable')[-120:]
        for cohort in cohorts:
            p = run / 'cohorts' / cohort
            data = {k: v for k, v in np.load(p / 'numerical.npz', allow_pickle=False).items()}
            pred = {k: v for k, v in np.load(p / 'predictions.npz', allow_pickle=False).items()}
            selected = {k: v for k, v in np.load(p / 'selected_inputs.npz', allow_pickle=False).items()}
            records = pd.read_csv(p / 'selected_records.csv', dtype={'group': str, 'record_id': str})
            audit = json.loads((p / 'audit.json').read_text())
            bad = [dict(item, cohort=cohort) for item in audit['map_convergence']
                   if item['fine_completeness_error'] > item['fine_completeness_tolerance']]
            fine_failed.extend(bad)
            datasets[cohort] = {'data': data, 'pred': pred, 'selected': selected, 'records': records, 'bad': bad}
            if list(data['baseline_names']) != ['mean', 'zero'] or list(data['target_names']) != classes:
                raise ValueError('Unexpected axes')
            for idx in np.flatnonzero(data['quantitative']):
                target = int(data['y'][idx])
                if not (data['target_valid'][:, target, idx].all() and data['converged'][:, target, idx].all()):
                    raise ValueError('Invalid requested quantitative true-target map')
                absolute = data['attribution_absolute_patch'][0, target, idx].astype(float)
                signed = data['attribution_signed_patch'][0, target, idx].astype(float)
                positive = data['attribution_positive_patch'][0, target, idx].astype(float)
                zero_absolute = data['attribution_absolute_patch'][1, target, idx].astype(float)
                zero_signed = data['attribution_signed_patch'][1, target, idx].astype(float)
                denom = absolute.sum()
                if not denom > 0:
                    raise ValueError('Zero total absolute attribution')
                lead = absolute.sum(axis=1) / denom
                correct = bool(pred['cached_predicted_class'][idx] == target)
                row = dict(cohort=cohort, record_id=str(data['record_id'][idx]), group=str(data['groups'][idx]),
                           true_class=classes[target], cached_correct=correct,
                           cached_predicted_class=classes[int(pred['cached_predicted_class'][idx])],
                           fp32_predicted_class=classes[int(pred['fp32_predicted_class'][idx])],
                           prediction_precision_changed=bool(pred['cached_predicted_class'][idx] != pred['fp32_predicted_class'][idx]),
                           record_axis_index=int(idx), total_absolute_ig=float(denom),
                           top10_absolute_mass=float(absolute.ravel()[top_indices(absolute)].sum() / denom),
                           positive_absolute_mass=float(positive.sum() / denom),
                           first_edge_absolute_mass=float(absolute[:, :5].sum() / denom),
                           last_edge_absolute_mass=float(absolute[:, -5:].sum() / denom),
                           edge_absolute_mass=float((absolute[:, :5].sum() + absolute[:, -5:].sum()) / denom),
                           baseline_absolute_patch_spearman=correlation(absolute, zero_absolute, True),
                           baseline_top10_overlap=float(len(set(top_indices(absolute)) & set(top_indices(zero_absolute))) / 120),
                           baseline_signed_patch_cosine=cosine(signed, zero_signed))
                row.update({f'lead_share_{name}': float(value) for name, value in zip(leads, lead)})
                per_record.append(row)
            for idx in np.flatnonzero(data['showcase']):
                y, pred_class = int(data['y'][idx]), int(pred['cached_predicted_class'][idx])
                if pred_class != int(pred['fp32_predicted_class'][idx]):
                    raise ValueError('Showcase prediction precision changed; exclude from predicted-class figure')
                record_id = str(data['record_id'][idx])
                targets = [y] if y == pred_class else [y, pred_class]
                slug = f"{cohort}_{classes[y]}_{'correct' if y == pred_class else 'error'}"
                examples.append({'cohort': cohort, 'record_id': record_id, 'record_axis_index': int(idx),
                                 'true_class': classes[y], 'cached_predicted_class': classes[pred_class],
                                 'targets': [classes[t] for t in targets], 'stem': slug,
                                 'heatmap_file': f'figures/{slug}_heatmap.png',
                                 'overlay_file': f'figures/{slug}_ecg_overlay.png',
                                 'fine_audit_failures_all_targets_baselines': [b for b in bad if b['record_id'] == record_id]})
            log.info('Loaded %s: quantitative=%s showcases=%s', cohort, int(data['quantitative'].sum()), int(data['showcase'].sum()))
        frame = pd.DataFrame(per_record)
        if len(frame) != 1200 or len(examples) != 24:
            raise ValueError('Unexpected quantitative/showcase count')
        frame.to_csv(out / 'per_record_metrics.csv', index=False)
        pd.DataFrame(fine_failed).to_csv(out / 'fine_audit_failures.csv', index=False)
        metric_names = ['top10_absolute_mass', 'positive_absolute_mass', 'first_edge_absolute_mass',
                        'last_edge_absolute_mass', 'edge_absolute_mass', 'baseline_absolute_patch_spearman',
                        'baseline_top10_overlap', 'baseline_signed_patch_cosine']
        all_metrics = metric_names + [f'lead_share_{lead}' for lead in leads]
        stratum_rows, lead_rows = [], []
        rng = np.random.default_rng(seed)
        profiles = {}
        for cohort in cohorts:
            df = frame.loc[frame.cohort == cohort].reset_index(drop=True)
            groups, inverse = np.unique(df.group.astype(str), return_inverse=True)
            # Each draw samples patients from the whole cohort; same patient weight applies to all strata.
            counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=bootstrap)
            weights = counts[:, inverse]
            for target, correct in itertools.product(classes, [True, False]):
                mask = (df.true_class.eq(target) & df.cached_correct.eq(correct)).to_numpy()
                if mask.sum() != 50:
                    raise ValueError('Expected exactly 50 records per fixed stratum')
                values = df.loc[mask, all_metrics].to_numpy(float)
                sums = weights[:, mask].sum(axis=1)
                valid = sums > 0
                boot = (weights[valid][:, mask] @ values) / sums[valid, None]
                lower, upper = np.percentile(boot, [2.5, 97.5], axis=0)
                means = values.mean(axis=0)
                base = dict(cohort=cohort, true_class=target, cached_correct=correct, n_records=int(mask.sum()),
                            n_groups=int(df.loc[mask, 'group'].nunique()), bootstrap_valid=int(valid.sum()))
                for m, mean, lo, hi in zip(all_metrics, means, lower, upper):
                    row = dict(base, metric=m, mean=float(mean), ci_low=float(lo), ci_high=float(hi))
                    if m.startswith('lead_share_'):
                        row['lead'] = m[len('lead_share_'):]
                        lead_rows.append(row)
                    else:
                        stratum_rows.append(row)
                profile = means[len(metric_names):]
                profiles[(cohort, target, correct)] = profile
            log.info('Cluster bootstrap completed %s: %s groups, %s draws', cohort, len(groups), bootstrap)
        pd.DataFrame(stratum_rows).to_csv(out / 'stratum_summary.csv', index=False)
        pd.DataFrame(lead_rows).to_csv(out / 'lead_share_summary.csv', index=False)
        cross = []
        for target, correct in itertools.product(classes, [True, False]):
            for a, b in itertools.combinations(cohorts, 2):
                pa, pb = profiles[(a, target, correct)], profiles[(b, target, correct)]
                cross.append(dict(true_class=target, cached_correct=correct, cohort_a=a, cohort_b=b,
                                  lead_profile_spearman=correlation(pa, pb, True),
                                  lead_profile_total_variation=float(np.abs(pa - pb).sum() / 2)))
        pd.DataFrame(cross).to_csv(out / 'cross_institution_profiles.csv', index=False)
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                             'savefig.facecolor': 'white'})
        def save(fig, stem):
            for ext in ['png', 'pdf']:
                fig.savefig(out / 'figures' / f'{stem}.{ext}', dpi=180, bbox_inches='tight')
            plt.close(fig)
        def normalized_map(cohort, idx, target):
            data = datasets[cohort]['data']
            denominator = data['attribution_absolute_patch'][0, target, idx].sum(dtype=np.float64)
            return data['attribution_signed_patch'][0, target, idx].astype(float) / denominator * 100
        def plot_map(ax, matrix, limit, title, compact=False):
            im = ax.imshow(matrix, aspect='auto', origin='upper', extent=[0, 5, 11.5, -.5],
                           interpolation='nearest', cmap='RdBu_r', vmin=-limit, vmax=limit)
            ax.set_yticks(range(12), leads, fontsize=7 if compact else 10)
            ax.set_xticks(range(6)); ax.set_xlabel('Time (s)', fontsize=8 if compact else 10)
            ax.set_title(title, fontsize=9 if compact else 12)
            return im
        units = 'Signed IG (% of target-specific total pointwise |IG| per 50 ms cell)'
        for ex in examples:
            cohort, idx = ex['cohort'], ex['record_axis_index']
            ds = datasets[cohort]
            targets = [classes.index(t) for t in ex['targets']]
            matrices = [normalized_map(cohort, idx, t) for t in targets]
            limit = max(float(np.abs(m).max()) for m in matrices)
            qc_display = [b for b in ex['fine_audit_failures_all_targets_baselines']
                          if b['baseline'] == 'mean' and b['target_class'] in ex['targets']]
            fine_note = ('Displayed map doubled-node completeness: FAIL (primary pass).' if qc_display
                         else 'Displayed map doubled-node completeness: pass (primary pass).')
            title = f"{names[cohort]} | {ex['record_id']}\nTrue: {ex['true_class']} | predicted: {ex['cached_predicted_class']} | mean baseline"
            footer = ('Red raises the target log-odds relative to baseline; blue lowers it. Each target uses its own total |IG| denominator.\n'
                      'Shared color scale across targets in this record; sums within 50 ms can cancel. ' + fine_note)
            fig, axes = plt.subplots(1, len(targets), figsize=(8 * len(targets), 4.9), squeeze=False, layout='constrained')
            for j, (target, matrix) in enumerate(zip(targets, matrices)):
                role = 'true / predicted target' if len(targets) == 1 else ('true target' if j == 0 else 'predicted target')
                im = plot_map(axes[0, j], matrix, limit, f'{role}: {classes[target]}')
            fig.colorbar(im, ax=axes.ravel().tolist(), label=units, shrink=.85)
            fig.suptitle(title, fontsize=14)
            fig.supxlabel(footer, fontsize=8)
            save(fig, ex['stem'] + '_heatmap')
            # The mV trace is reconstructed using the saved training-population lead mean/std.
            ecg = ds['selected']['x'][idx].astype(float) * np.asarray(stats['std'])[:, None] + np.asarray(stats['mean'])[:, None]
            time_axis = np.arange(2500) / 500
            fig, axes = plt.subplots(12, len(targets), figsize=(8 * len(targets), 15), squeeze=False, sharex=True, layout='constrained')
            norm = Normalize(-limit, limit)
            trace_cmap = LinearSegmentedColormap.from_list('trace_ig', ['#2166ac', '#777777', '#b2182b'])
            for j, (target, matrix) in enumerate(zip(targets, matrices)):
                for lead_index, lead in enumerate(leads):
                    ax = axes[lead_index, j]
                    points = np.column_stack([time_axis, ecg[lead_index]])
                    segments = np.stack([points[:-1], points[1:]], axis=1)
                    lc = LineCollection(segments, cmap=trace_cmap, norm=norm, linewidths=1.15)
                    lc.set_array(matrix[lead_index, np.minimum(np.arange(2499) // 25, 99)])
                    ax.add_collection(lc)
                    ax.set_xlim(0, 5)
                    lo, hi = float(ecg[lead_index].min()), float(ecg[lead_index].max())
                    margin = max(.03, (hi - lo) * .12)
                    ax.set_ylim(lo - margin, hi + margin)
                    ax.set_ylabel(f'{lead}\nmV', rotation=0, ha='right', va='center', fontsize=9)
                    ax.grid(alpha=.18, linewidth=.5)
                    ax.tick_params(labelsize=8)
                    if lead_index == 0:
                        ax.set_title(f"{'True / predicted' if len(targets) == 1 else 'True' if j == 0 else 'Predicted'} target: {classes[target]}", fontsize=12)
                    if lead_index == 11:
                        ax.set_xlabel('Time (s)')
            fig.colorbar(lc, ax=axes.ravel().tolist(), label=units, shrink=.6, pad=.015)
            fig.suptitle(title, fontsize=14)
            fig.supxlabel(footer + '\nGray traces indicate near-zero IG. Trace y-limits vary by lead; the same lead has identical limits across target panels.', fontsize=8)
            save(fig, ex['stem'] + '_ecg_overlay')
            log.info('Rendered %s', ex['stem'])
        for cohort in cohorts:
            chosen = [ex for ex in examples if ex['cohort'] == cohort]
            maps = []
            for target in classes:
                correct = next(ex for ex in chosen if ex['true_class'] == target and ex['cached_predicted_class'] == target)
                error = next(ex for ex in chosen if ex['true_class'] == target and ex['cached_predicted_class'] != target)
                maps.append([(correct, target), (error, target), (error, error['cached_predicted_class'])])
            lim = max(float(np.abs(normalized_map(cohort, ex['record_axis_index'], classes.index(t))).max()) for row in maps for ex, t in row)
            fig, axes = plt.subplots(4, 3, figsize=(17, 12), layout='constrained')
            for i, row in enumerate(maps):
                for j, (ex, target) in enumerate(row):
                    title = f"{'Correct / true target' if j == 0 else 'Error / true target' if j == 1 else 'Error / predicted target'}: {target}\n{ex['record_id'].split('/')[-1]} (true {ex['true_class']}, predicted {ex['cached_predicted_class']})"
                    failed = [b for b in ex['fine_audit_failures_all_targets_baselines'] if b['baseline'] == 'mean' and b['target_class'] == target]
                    if failed:
                        title += ' [fine QC FAIL]'
                    im = plot_map(axes[i, j], normalized_map(cohort, ex['record_axis_index'], classes.index(target)), lim, title, True)
            fig.colorbar(im, ax=axes.ravel().tolist(), label=units, shrink=.7)
            fig.suptitle(f'{names[cohort]} | Fixed examples across all four true classes\nMean-baseline input IG; all 12 leads and all 5 seconds', fontsize=15)
            fig.supxlabel('Each map is normalized separately by its target-specific total pointwise |IG|; one color scale for this overview.\nExamples were hash-selected before viewing attribution. Absolute time across different ECGs is not beat-aligned.', fontsize=9)
            save(fig, f'showcase_overview_{cohort}')
        lead_frame = pd.DataFrame(lead_rows)
        fig, axes = plt.subplots(4, 2, figsize=(15, 15), sharex=True, layout='constrained')
        for i, target in enumerate(classes):
            for j, correct in enumerate([True, False]):
                ax = axes[i, j]
                for offset, cohort in enumerate(cohorts):
                    part = lead_frame[(lead_frame.cohort == cohort) & (lead_frame.true_class == target) & (lead_frame.cached_correct == correct)].set_index('lead').loc[leads]
                    means = part['mean'].to_numpy() * 100
                    ax.errorbar(np.arange(12) + (offset - 1) * .15, means,
                                yerr=np.stack([means - part.ci_low.to_numpy() * 100, part.ci_high.to_numpy() * 100 - means]),
                                fmt='o-', markersize=3, linewidth=.9, capsize=2, color=colors[cohort], label=names[cohort])
                ax.set_xticks(range(12), leads, rotation=40)
                ax.tick_params(axis='x', labelbottom=True)
                ax.set_ylabel('Mean absolute IG share (%)')
                ax.set_title(f"{target} | {'correct' if correct else 'error'} | true-class target")
                ax.grid(axis='y', alpha=.2)
                if i == 0 and j == 0:
                    ax.legend(fontsize=8)
        fig.suptitle('Lead-level attribution distributions across institutions\n50 ECGs per institution × true class × correctness; mean baseline', fontsize=15)
        fig.supxlabel('Per-record pointwise |IG| normalized to sum to 1; record-weighted means.\n95% percentile CIs: 1,000 cohort-wide patient/group cluster bootstrap draws, applied jointly to all strata.', fontsize=10)
        save(fig, 'lead_share_cross_institution')
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
        baseline_metrics = [('baseline_absolute_patch_spearman', 'Absolute 12 × 100 cell Spearman'),
                            ('baseline_top10_overlap', 'Top 10% cell overlap'), ('baseline_signed_patch_cosine', 'Signed 12 × 100 cell cosine')]
        for ax, (metric, label) in zip(axes, baseline_metrics):
            arrays = [frame.loc[frame.cohort == c, metric].to_numpy() for c in cohorts]
            ax.boxplot(arrays, tick_labels=[names[c] for c in cohorts], showfliers=True,
                       flierprops={'markersize': 2, 'marker': '.'}, medianprops={'color': '#ad2c24'})
            ax.set_title(label); ax.tick_params(axis='x', labelrotation=15)
            ax.set_ylim(-.05, 1.03); ax.grid(axis='y', alpha=.2)
        fig.suptitle('Sensitivity to mean vs zero baseline | 1,200 true-target maps', fontsize=15)
        fig.supxlabel('Each institution: 400 class/correctness-balanced records. Boxes: median, IQR, 1.5×IQR whiskers.\nThese are baseline-sensitivity comparisons; they do not establish cross-institution clinical equivalence.', fontsize=10)
        save(fig, 'baseline_sensitivity')
        top_leads = []
        for (cohort, target, correct), profile in profiles.items():
            order = np.argsort(-profile, kind='stable')[:3]
            top_leads.append(dict(cohort=cohort, true_class=target, cached_correct=correct,
                                  top3=[{'lead': leads[int(i)], 'share': float(profile[i])} for i in order]))
        result = dict(status='completed', n_quantitative=1200, n_showcase=24, n_showcase_only_excluded=21,
                      n_fine_audit_failures=len(fine_failed), primary_completeness_failures=frozen_summary['n_completeness_failed_total'],
                      prediction_precision_changed_records=frame.loc[frame.prediction_precision_changed, ['cohort', 'record_id', 'true_class', 'cached_predicted_class', 'fp32_predicted_class']].to_dict('records'),
                      baseline_sensitivity={m: {'median': float(frame[m].median()), 'p05': float(frame[m].quantile(.05)),
                                               'p95': float(frame[m].quantile(.95)), 'min': float(frame[m].min()),
                                               'n_valid': int(frame[m].notna().sum())} for m, _ in baseline_metrics},
                      pooled_descriptive={m: {'mean': float(frame[m].mean()), 'median': float(frame[m].median()),
                                             'p05': float(frame[m].quantile(.05)), 'p95': float(frame[m].quantile(.95))} for m in metric_names[:5]},
                      cross_institution=cross, top_leads=top_leads, examples=examples,
                      definitions={'primary_target': 'true class; frozen cached correctness strata',
                                   'score': 'class log odds: logit[target] - logsumexp(logits[other classes])',
                                   'baseline': 'per-lead temporal mean; standardized zero for sensitivity',
                                   'lead_share': 'sum pointwise abs(IG) in lead / sum pointwise abs(IG) in record',
                                   'heatmap': '100 * sum signed IG in each lead-by-25-sample cell / total pointwise abs(IG); 50ms at 500Hz',
                                   'top10_mass': '120 largest absolute attribution sums among 1200 lead-time cells / total abs(IG)',
                                   'edge_mass': 'sum abs(IG) in first 0.25s plus last 0.25s / total abs(IG); 10% of duration',
                                   'bootstrap': '1000 cohort-wide group resamples; same multiplicity applied jointly to every stratum; record-weighted means',
                                   'limitations': 'Balanced subset is not prevalence-weighted. Different records are not beat aligned. Lead profiles are descriptive, not clinical equivalence or causal mechanism.'})
        (out / 'report_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        lines = ['# Full-model ECG input IG: saved-result visualization and descriptive analysis', '',
                 'All figures use the frozen main_v2 input IG. No model inference or training was run.', '',
                 '## Scope and interpretation', '',
                 '- Quantitative sample: 1,200 records, 50 per institution × true class × cached correctness. The 21 showcase-only extras are excluded.',
                 '- Primary quantitative target: true class. Two baselines are compared on the same requested true-target maps.',
                 '- A positive signed IG supports the target log-odds relative to the baseline; a negative IG opposes it. This is not a percentage of disease probability or a causal effect.',
                 '- Heatmaps show signed sums in 50 ms cells as % of that target’s total pointwise absolute IG. Each target is normalized separately; color limits are shared within each example. Cancellation is possible within a cell.',
                 '- Trace overlays reconstruct mV using the saved training-population per-lead mean/std. All 12 leads and all 5 seconds are preserved.',
                 '- The 24 showcases were hash-selected before attribution viewing: one correct and one error per class/institution. Errors show true-target and frozen predicted-target panels.', '',
                 '## Overview figures', '']
        for cohort in cohorts:
            lines.append(f'- [{names[cohort]}: 4 classes × correct/error](figures/showcase_overview_{cohort}.png) · [PDF](figures/showcase_overview_{cohort}.pdf)')
        lines += ['', '- [Cross-institution lead profiles with patient-cluster CIs](figures/lead_share_cross_institution.png)',
                  '- [Mean-vs-zero baseline sensitivity](figures/baseline_sensitivity.png)', '', '## Numerical observations', '',
                  f"- Primary completeness: {frozen_summary['n_completeness_failed_total']} failures among 3,786 maps. Doubled-node audits retain {len(fine_failed)} failures among 192 audited maps (see fine_audit_failures.csv). Displayed failures are flagged in captions.",
                  '- Georgia E09770 changes argmax between cached precision and FP32. It remains in the frozen correctness stratum for the primary true-target analysis, is explicitly flagged in per_record_metrics.csv, and is not a predicted-class showcase.', '']
        for metric, label in baseline_metrics:
            item = result['baseline_sensitivity'][metric]
            lines.append(f"- Mean-vs-zero {label}: median {item['median']:.4f}; 5th–95th percentile {item['p05']:.4f}–{item['p95']:.4f}; n={item['n_valid']}.")
        lines += ['', '| True class | Correctness | Institution pair | 12-lead Spearman | Total variation |', '|---|---|---|---:|---:|']
        for row in cross:
            lines.append(f"| {row['true_class']} | {'correct' if row['cached_correct'] else 'error'} | {names[row['cohort_a']]} / {names[row['cohort_b']]} | {row['lead_profile_spearman']:.3f} | {row['lead_profile_total_variation']:.3f} |")
        lines += ['', '## All fixed examples', '', '| Institution | True | Predicted | Record | Heatmap | ECG overlay |', '|---|---|---|---|---|---|']
        for ex in examples:
            lines.append(f"| {names[ex['cohort']]} | {ex['true_class']} | {ex['cached_predicted_class']} | {ex['record_id']} | [PNG]({ex['heatmap_file']}) | [PNG]({ex['overlay_file']}) |")
        lines += ['', '## Definitions and reproducibility', '',
                  'Top-10% mass ranks all 1,200 lead × time cells by sums of pointwise |IG| and reports the mass of the highest 120. Positive share sums positive pointwise IG divided by total |IG|. Edge mass covers the first and last 0.25 seconds (10% of the input duration); an elevated value alone is not evidence of an artifact.', '',
                  'CIs use 1,000 percentile bootstrap draws with seed 20261208, resampling all patient/group IDs in each institution jointly and applying each patient multiplicity to every class/correctness stratum. Means remain record-weighted. Counts and valid bootstrap draws are in the CSV tables. Institution profile Spearman and total variation are descriptive (12-lead mean distributions), with no statistical equivalence claim.', '',
                  'Absolute clock time across different ECGs is not beat-aligned. These summaries cannot establish whether P waves, QRS, ST segments, or T waves are consistently highlighted. Clinical plausibility needs waveform/beat annotation and expert review; neither clinical correctness nor causal mechanism is established by these maps.', '',
                  'Reproduce with `bash attribution_overlap/render_full_ig.sh RUN_PATH NEW_REPORT_NAME`; the script logs environment, hashes, exact commands, start/end/progress/errors/exit. Original 242-file manifest is verified before and after analysis. New files have a separate report_manifest.json.', '']
        (out / 'REPORT.md').write_text('\n'.join(lines))
        verify()
        if digest(source) != source_sha:
            raise ValueError('Analysis source changed during execution')
        status.update(status='completed', finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), exit_status=0,
                      figures_png=len(list((out / 'figures').glob('*.png'))), figures_pdf=len(list((out / 'figures').glob('*.pdf'))),
                      original_manifest_files_verified=len(frozen['files']))
        (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
        log.info('REPORT_COMPLETE figures=%s out=%s', status['figures_png'], out)
        handler.flush()
        report_manifest = {str(path.relative_to(out)): {'bytes': path.stat().st_size, 'sha256': digest(path)}
                           for path in sorted(out.rglob('*')) if path.is_file() and path.name != 'report_manifest.json'}
        (out / 'report_manifest.json').write_text(json.dumps({'files': report_manifest, 'original_manifest_sha256': manifest_sha}, indent=2) + '\n')
        return result
    except BaseException:
        status.update(status='failed', finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), exit_status=1,
                      error=traceback.format_exc())
        (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
        log.exception('FULL_IG_REPORT_FAILED')
        raise


def report_full_ig_tasks(run, report_name='task_analysis_v1', bootstrap=1000, seed=20261208):
    """Assignment tasks 1–3 from frozen input IG; waveform anchors are exploratory."""
    import itertools
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize, LinearSegmentedColormap

    run = Path(run).expanduser().resolve()
    if Path(report_name).name != report_name:
        raise ValueError('Report name must be one directory component')
    out = run / report_name
    out.mkdir(exist_ok=False)
    figures = out / 'figures'
    figures.mkdir()
    source = Path(__file__).resolve()
    def digest(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()
    source_sha = digest(source)
    manifest_sha = digest(run / 'manifest.json')
    frozen = json.loads((run / 'manifest.json').read_text())
    previous = run / 'interpretation_v2'
    previous_sha = digest(previous / 'report_manifest.json')
    previous_manifest = json.loads((previous / 'report_manifest.json').read_text())
    log = logging.getLogger('full_ig_tasks')
    log.setLevel(logging.INFO)
    file_handler = logging.FileHandler(out / 'execution.log')
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(file_handler)
    log.addHandler(logging.StreamHandler(sys.stdout))
    status = dict(status='running', started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  command=shlex.join(sys.argv), source_sha256=source_sha,
                  input_manifest_sha256=manifest_sha, previous_report_manifest_sha256=previous_sha,
                  cpu=1, gpu=0, job_id=None, bootstrap=bootstrap, seed=seed,
                  environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                                   pandas=pd.__version__, matplotlib=matplotlib.__version__))
    def write_status():
        (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    write_status()
    def verify():
        for parent, inventory in [(run, frozen), (previous, previous_manifest)]:
            for rel, expected in inventory['files'].items():
                path = parent / rel
                if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
                    raise ValueError(f'Frozen file mismatch: {path}')
        if digest(run / 'manifest.json') != manifest_sha or digest(previous / 'report_manifest.json') != previous_sha:
            raise ValueError('Frozen manifest changed')
        log.info('Verified %s original files and %s prior report files', len(frozen['files']), len(previous_manifest['files']))
    try:
        verify()
        shutil.copyfile(source, out / 'analyze_source.py')
        shutil.copyfile(source.parent / 'render_full_ig.sh', out / 'render_full_ig.sh')
        classes = ['Normal', 'CD', 'STTC', 'HYP']
        leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        cohorts = ['test', 'chapman_shaoxing', 'georgia']
        names = {'test': 'PTB-XL', 'chapman_shaoxing': 'Chapman-Shaoxing', 'georgia': 'Georgia'}
        colors = dict(zip(cohorts, ['#2366a8', '#d77b24', '#2c8b63']))
        stats = json.loads((run / 'normalization_stats.json').read_text())
        if stats['configuration']['canonical_leads'] != leads:
            raise ValueError('Lead order mismatch')
        old = json.loads((previous / 'report_summary.json').read_text())
        examples = old['examples']
        fs, length, edge = 500, 2500, 125
        valid_domain = np.zeros(length, bool)
        valid_domain[edge:-edge] = True
        lags = np.arange(-100, 201)
        region_rows, hotspot_rows, top_cell_rows, detector_rows = [], [], [], []
        record_rows, error_rows, anchor_rows = [], [], []
        datasets, aligned_curves, aligned_record_keys = {}, [], []
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                             'savefig.facecolor': 'white'})
        def save(fig, stem):
            for ext in ['png', 'pdf']:
                fig.savefig(figures / f'{stem}.{ext}', dpi=160, bbox_inches='tight')
            plt.close(fig)
        def cos(a, b):
            a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            return float(a @ b / denom) if denom > 0 else np.nan
        def corr(a, b, rank=False):
            a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
            if rank:
                a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
            return cos(a - a.mean(), b - b.mean())
        def top(a, n=120):
            return np.argsort(np.asarray(a).ravel(), kind='stable')[-n:]
        def detect(ecg):
            # Waveform-only heuristic. Reflect padding avoids circular FFT edge discontinuities.
            padded = np.pad(ecg, ((0, 0), (250, 250)), mode='reflect')
            freq = np.fft.rfftfreq(padded.shape[1], 1 / fs)
            response = np.zeros_like(freq)
            rise = (freq > 2) & (freq < 5)
            response[rise] = .5 - .5 * np.cos(np.pi * (freq[rise] - 2) / 3)
            response[(freq >= 5) & (freq <= 25)] = 1
            fall = (freq > 25) & (freq < 35)
            response[fall] = .5 + .5 * np.cos(np.pi * (freq[fall] - 25) / 10)
            filtered = np.fft.irfft(np.fft.rfft(padded, axis=1) * response[None], n=padded.shape[1], axis=1)[:, 250:-250]
            energy = np.median(np.gradient(filtered, axis=1) ** 2, axis=0)
            energy = np.convolve(energy, np.ones(41) / 41, mode='same')
            reference = energy[valid_domain]
            threshold = max(float(np.quantile(reference, .99)) * .25, float(np.median(reference)) * 4)
            candidates = np.flatnonzero((energy[1:-1] >= energy[:-2]) & (energy[1:-1] > energy[2:])) + 1
            candidates = candidates[(candidates >= edge) & (candidates < length - edge) & (energy[candidates] >= threshold)]
            selected = []
            for p in sorted(candidates, key=lambda j: (-energy[j], j)):
                if all(abs(int(p) - q) >= 140 for q in selected):
                    selected.append(int(p))
            amplitude = np.median(np.abs(filtered), axis=0)
            refined = []
            for p in selected:
                lo, hi = max(edge, p - 30), min(length - edge, p + 31)
                q = lo + int(np.argmax(amplitude[lo:hi]))
                refined.append(q)
            peaks = np.array(sorted(set(refined)), dtype=int)
            rr = np.diff(peaks) / fs
            complete = peaks[(peaks - 100 >= edge) & (peaks + 200 < length - edge)]
            reasons = []
            if not 3 <= len(peaks) <= 12:
                reasons.append('peak_count_outside_3_12')
            if len(rr) and (rr.min() < .25 or rr.max() > 2):
                reasons.append('RR_outside_0.25_2s')
            cv = float(rr.std() / rr.mean()) if len(rr) > 1 else np.nan
            if not np.isfinite(cv) or cv > .5:
                reasons.append('RR_CV_above_0.5_or_missing')
            if len(complete) < 2:
                reasons.append('fewer_than_two_complete_windows')
            if not np.isfinite(ecg).all() or float(reference.max()) <= 1e-12:
                reasons.append('nonfinite_or_flat_energy')
            return dict(peaks=peaks, complete=complete, energy=energy, threshold=threshold,
                        rr_cv=cv, passed=not reasons, reasons=';'.join(reasons))
        def norm_map(ds, idx, target):
            d = ds['d']
            return 100 * d['attribution_signed_patch'][0, target, idx].astype(float) / d['attribution_absolute_patch'][0, target, idx].sum(dtype=float)
        def hot_info(ds, idx, target, base):
            raw = np.asarray(ds['raw'][base, target, idx], dtype=float)
            absolute = np.abs(raw)
            patch = absolute.reshape(12, 100, 25).sum(axis=2)
            # Fixed before viewing: select among every 300 ms window at 2 ms resolution, all leads jointly.
            temporal = absolute.sum(axis=0)
            integral = np.concatenate([[0.], np.cumsum(temporal)])
            totals = integral[150:] - integral[:-150]
            start = int(np.argmax(totals))
            return raw, absolute, patch, start, float(totals[start] / temporal.sum())
        for cohort in cohorts:
            p = run / 'cohorts' / cohort
            d = dict(np.load(p / 'numerical.npz', allow_pickle=False))
            pred = dict(np.load(p / 'predictions.npz', allow_pickle=False))
            x = dict(np.load(p / 'selected_inputs.npz', allow_pickle=False))
            ds = dict(d=d, pred=pred, x=x, raw=np.load(p / 'input_ig.npy', mmap_mode='r'), detections={})
            datasets[cohort] = ds
            for idx in range(len(d['y'])):
                target = int(d['y'][idx]); predicted = int(pred['cached_predicted_class'][idx])
                quantitative, showcase = bool(d['quantitative'][idx]), bool(d['showcase'][idx])
                base = dict(cohort=cohort, record_id=str(d['record_id'][idx]), group=str(d['groups'][idx]),
                            record_axis_index=idx, source_index=int(d['source_indices'][idx]), true_class=classes[target],
                            cached_predicted_class=classes[predicted], cached_correct=target == predicted,
                            quantitative=quantitative, showcase=showcase,
                            precision_changed=bool(predicted != int(pred['fp32_predicted_class'][idx])))
                ecg = x['x'][idx].astype(float) * np.asarray(stats['std'])[:, None] + np.asarray(stats['mean'])[:, None]
                detection = detect(ecg)
                ds['detections'][idx] = detection
                detector_rows.append(dict(base, detector_pass=detection['passed'], failure_reason=detection['reasons'],
                                          n_peaks=len(detection['peaks']), n_complete_windows=len(detection['complete']),
                                          RR_cv=detection['rr_cv'], peaks_seconds=';'.join(f'{q/fs:.3f}' for q in detection['peaks'])))
                for anchor in detection['peaks']:
                    anchor_rows.append(dict(base, time_s=float(anchor / fs), sample=int(anchor),
                                            complete_window=bool(anchor in detection['complete']), detector_pass=detection['passed']))
                raw, absolute, patch, start, win_mass = hot_info(ds, idx, target, 0)
                zero_raw, zero_abs, zero_patch, zero_start, zero_mass = hot_info(ds, idx, target, 1)
                denom = absolute.sum()
                positive = np.maximum(raw, 0).sum() / denom
                normalized = absolute / denom
                signed = d['attribution_signed_patch'][0, target, idx].astype(float)
                row = dict(base, positive_share=float(positive), negative_share=float(1 - positive),
                           signed_balance=float(2 * positive - 1), total_absolute_ig=float(denom),
                           signed_sum=float(raw.sum()), score_delta=float(d['endpoint_score_delta'][0, target, idx]),
                           top10_mass=float(patch.ravel()[top(patch)].sum() / denom),
                           hot300ms_mass=win_mass, hot300ms_start_s=start / fs,
                           hot300ms_baseline_same_window_mass=float(zero_abs[:, start:start+150].sum() / zero_abs.sum()),
                           hot300ms_baseline_interval_overlap=max(0, 150 - abs(start-zero_start)) / 150,
                           top10_baseline_overlap=len(set(top(patch)) & set(top(zero_patch))) / 120,
                           detector_pass=detection['passed'])
                for ms in [40, 60, 80]:
                    half = int(ms * fs / 1000)
                    mask = np.zeros(length, bool)
                    for peak in detection['peaks']:
                        mask[max(0, peak-half):min(length, peak+half)] = True
                    mask &= valid_domain
                    duration_share = mask.sum() / valid_domain.sum()
                    mass = float(absolute[:, mask].sum() / absolute[:, valid_domain].sum())
                    enrich = mass / duration_share if duration_share else np.nan
                    row[f'anchor_enrichment_{ms}ms'] = enrich if detection['passed'] else np.nan
                    region_rows.append(dict(base, detector_pass=detection['passed'], half_window_ms=ms,
                                            domain_start_s=.25, domain_end_s=4.75, anchor_union_duration_s=mask.sum()/fs,
                                            duration_fraction=duration_share, absolute_ig_fraction=mass,
                                            duration_adjusted_enrichment=enrich if detection['passed'] else np.nan))
                if quantitative:
                    record_rows.append(row)
                    if detection['passed']:
                        curve = np.stack([normalized[:, q+lags].sum(axis=0) for q in detection['complete']]).mean(axis=0) * length
                        aligned_curves.append(curve)
                        aligned_record_keys.append(base)
                if target != predicted and quantitative and not base['precision_changed']:
                    pr = np.asarray(ds['raw'][0, predicted, idx], float)
                    pa = np.abs(pr).reshape(12, 100, 25).sum(axis=2)
                    ps = d['attribution_signed_patch'][0, predicted, idx].astype(float)
                    error_rows.append(dict(base, true_positive_share=float(positive),
                                           predicted_positive_share=float(np.maximum(pr, 0).sum()/np.abs(pr).sum()),
                                           true_signed_sum=float(raw.sum()), predicted_signed_sum=float(pr.sum()),
                                           signed_patch_cosine=cos(signed, ps), absolute_patch_spearman=corr(patch, pa, True),
                                           top10_true_pred_overlap=len(set(top(patch)) & set(top(pa))) / 120))
                if showcase:
                    for t in ([target] if target == predicted else [target, predicted]):
                        rr, aa, pp, ss, ww = hot_info(ds, idx, t, 0)
                        zr, za, zp, zs, zw = hot_info(ds, idx, t, 1)
                        window = rr[:, ss:ss+150]
                        perlead = np.abs(window).sum(axis=1)
                        lead_order = np.argsort(-perlead, kind='stable')
                        hs = dict(base, target=classes[t], target_role='true_and_predicted' if target==predicted else ('true' if t==target else 'predicted'),
                                  window_start_s=ss/fs, window_end_s=(ss+150)/fs, window_samples=150,
                                  absolute_ig_fraction=ww, signed_ig_sum=float(window.sum()),
                                  positive_ig_sum=float(np.maximum(window, 0).sum()), negative_ig_sum=float(np.minimum(window, 0).sum()),
                                  leading_lead=leads[int(lead_order[0])], leading_lead_window_fraction=float(perlead[lead_order[0]]/perlead.sum()),
                                  top3_leads=';'.join(leads[int(j)] for j in lead_order[:3]),
                                  zero_baseline_window_start_s=zs/fs, zero_baseline_window_mass=zw,
                                  same_window_zero_baseline_mass=float(za[:,ss:ss+150].sum()/za.sum()),
                                  baseline_interval_overlap=max(0,150-abs(ss-zs))/150,
                                  detector_pass=detection['passed'])
                        hotspot_rows.append(hs)
                        for rank, flat in enumerate(np.argsort(-pp.ravel(), kind='stable')[:10], 1):
                            lead, cell = np.unravel_index(flat, pp.shape)
                            cell_raw = rr[lead, cell*25:(cell+1)*25]
                            top_cell_rows.append(dict(base, target=classes[t], rank=rank, lead=leads[lead],
                                                      start_s=cell*.05, end_s=(cell+1)*.05,
                                                      absolute_ig_fraction=float(np.abs(cell_raw).sum()/aa.sum()),
                                                      signed_ig_sum=float(cell_raw.sum()), positive_ig_sum=float(np.maximum(cell_raw,0).sum()),
                                                      negative_ig_sum=float(np.minimum(cell_raw,0).sum()),
                                                      zero_baseline_top10_cell=bool(flat in set(top(zp)))))
            log.info('Analyzed %s records=%s', cohort, len(d['y']))
        frame, errors, detectors = pd.DataFrame(record_rows), pd.DataFrame(error_rows), pd.DataFrame(detector_rows)
        hotspots = pd.DataFrame(hotspot_rows)
        frame.to_csv(out / 'per_record_task_metrics.csv', index=False)
        errors.to_csv(out / 'error_true_vs_predicted.csv', index=False)
        detectors.to_csv(out / 'deflection_detector_qc.csv', index=False)
        pd.DataFrame(anchor_rows).to_csv(out / 'deflection_anchors.csv', index=False)
        pd.DataFrame(region_rows).to_csv(out / 'deflection_region_metrics.csv', index=False)
        hotspots.to_csv(out / 'showcase_hotspots_300ms.csv', index=False)
        pd.DataFrame(top_cell_rows).to_csv(out / 'showcase_top10_cells.csv', index=False)
        curves = np.stack(aligned_curves)
        curve_keys = pd.DataFrame(aligned_record_keys)
        np.savez_compressed(out / 'aligned_per_record_curves.npz', curves=curves.astype('float32'),
                            lag_ms=lags*2, cohort=curve_keys.cohort.to_numpy(dtype=str),
                            record_id=curve_keys.record_id.to_numpy(dtype=str), groups=curve_keys.group.to_numpy(dtype=str),
                            true_class=curve_keys.true_class.to_numpy(dtype=str), cached_correct=curve_keys.cached_correct.to_numpy(bool))
        # Render markers early so a human can audit the waveform-only heuristic while the remaining plots run.
        for ex in examples:
            cohort, idx = ex['cohort'], ex['record_axis_index']
            ds = datasets[cohort]; det = ds['detections'][idx]
            ecg = ds['x']['x'][idx].astype(float) * np.asarray(stats['std'])[:,None] + np.asarray(stats['mean'])[:,None]
            t = np.arange(length)/fs
            fig, axes = plt.subplots(7, 1, figsize=(13, 11), sharex=True, layout='constrained', gridspec_kw={'height_ratios':[1,1,1,1,1,1,.8]})
            # Fixed six representative leads for compact QC; full 12-lead traces remain in the source report.
            for ax, li in zip(axes[:6], [1, 2, 5, 6, 8, 10]):
                ax.plot(t, ecg[li], color='#222222', linewidth=.75)
                for q in det['peaks']:
                    ax.axvline(q/fs, color='#b02a57', linewidth=.8, alpha=.75)
                    ax.axvspan(q/fs-.06,q/fs+.06,color='#b02a57',alpha=.06)
                ax.axvspan(0,.25,color='gray',alpha=.15); ax.axvspan(4.75,5,color='gray',alpha=.15)
                ax.set_ylabel(leads[li]+'\nmV', rotation=0, ha='right', va='center')
                ax.grid(alpha=.15)
            axes[-1].plot(t,det['energy'],color='#2366a8',linewidth=.9)
            axes[-1].axhline(det['threshold'],color='#d77b24',linestyle='--',linewidth=.8)
            axes[-1].set_ylabel('Envelope');axes[-1].set_xlabel('Time (s)');axes[-1].set_xlim(0,5)
            fig.suptitle(f"{names[cohort]} | {ex['record_id']} | true {ex['true_class']} / predicted {ex['cached_predicted_class']}\nExploratory ventricular-deflection anchors: {'QC pass' if det['passed'] else 'QC FAIL: '+det['reasons']} | {len(det['peaks'])} anchors",fontsize=13)
            fig.supxlabel('Waveform-only, unvalidated heuristic; pink lines are detected deflections, NOT annotated QRS/ST/T boundaries.\nFixed leads II, III, aVF, V1, V3, V5; all 12 leads drive detection. Shading excludes input edges from quantitative alignment.',fontsize=8)
            save(fig,ex['stem']+'_deflection_qc')
        log.info('ALL_24_MARKER_PLOTS_READY %s', figures)
        metric_names=['positive_share','top10_mass','hot300ms_mass','top10_baseline_overlap','hot300ms_baseline_interval_overlap',
                      'anchor_enrichment_40ms','anchor_enrichment_60ms','anchor_enrichment_80ms']
        summary_rows, contrast_rows, error_summary, curve_summary, cross_curve = [], [], [], [], []
        rng=np.random.default_rng(seed)
        profile_curves={}
        for cohort in cohorts:
            df=frame[frame.cohort.eq(cohort)].reset_index(drop=True)
            groups,inverse=np.unique(df.group.astype(str),return_inverse=True)
            counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=bootstrap)
            weights=counts[:,inverse]
            group_lookup={g:i for i,g in enumerate(groups)}
            def summarize(values,w):
                values=np.asarray(values,float)
                good=np.isfinite(values)
                denominator=w[:,good].sum(axis=1)
                valid=denominator>0
                boot=(w[valid][:,good]@values[good])/denominator[valid]
                if not good.any():
                    return dict(n=0,mean=np.nan,ci_low=np.nan,ci_high=np.nan,bootstrap_valid=0),np.full(bootstrap,np.nan)
                lo,hi=np.quantile(boot,[.025,.975])
                full=np.full(bootstrap,np.nan);full[valid]=boot
                return dict(n=int(good.sum()),mean=float(values[good].mean()),ci_low=float(lo),ci_high=float(hi),bootstrap_valid=int(valid.sum())),full
            saved_boot={}
            for target,correct in itertools.product(classes,[True,False]):
                mask=(df.true_class.eq(target)&df.cached_correct.eq(correct)).to_numpy()
                for metric in metric_names:
                    estimate,draws=summarize(df.loc[mask,metric],weights[:,mask])
                    summary_rows.append(dict(cohort=cohort,true_class=target,cached_correct=correct,metric=metric,**estimate))
                    saved_boot[(target,correct,metric)]=draws
                csel=(curve_keys.cohort.eq(cohort)&curve_keys.true_class.eq(target)&curve_keys.cached_correct.eq(correct)).to_numpy()
                cvalues=curves[csel]
                cweights=counts[:,[group_lookup[g] for g in curve_keys.loc[csel,'group']]]
                sums=cweights.sum(axis=1); good=sums>0
                cboot=cweights[good]@cvalues/sums[good,None]
                mean=cvalues.mean(axis=0);lo,hi=np.percentile(cboot,[2.5,97.5],axis=0)
                profile_curves[(cohort,target,correct)]=mean
                for lag,m,l,h in zip(lags,mean,lo,hi):
                    curve_summary.append(dict(cohort=cohort,true_class=target,cached_correct=correct,lag_ms=int(lag*2),
                                              n_records=len(cvalues),mean=float(m),ci_low=float(l),ci_high=float(h)))
                if not correct:
                    e=errors[errors.cohort.eq(cohort)&errors.true_class.eq(target)]
                    ew=counts[:,[group_lookup[g] for g in e.group]]
                    for metric in ['true_positive_share','predicted_positive_share','signed_patch_cosine','absolute_patch_spearman','top10_true_pred_overlap']:
                        estimate,_=summarize(e[metric],ew)
                        error_summary.append(dict(cohort=cohort,true_class=target,metric=metric,**estimate))
            for target,metric in itertools.product(classes,metric_names):
                a=saved_boot[(target,True,metric)];b=saved_boot[(target,False,metric)]
                delta=a-b;good=np.isfinite(delta)
                lo,hi=np.quantile(delta[good],[.025,.975])
                real=float(df.loc[df.true_class.eq(target)&df.cached_correct,metric].mean()-df.loc[df.true_class.eq(target)&~df.cached_correct,metric].mean())
                contrast_rows.append(dict(cohort=cohort,true_class=target,metric=metric,correct_minus_error=real,
                                          ci_low=float(lo),ci_high=float(hi),bootstrap_valid=int(good.sum())))
            log.info('Shared patient bootstrap complete %s groups=%s',cohort,len(groups))
        sf=pd.DataFrame(summary_rows);sf.to_csv(out/'task_stratum_summary.csv',index=False)
        pd.DataFrame(contrast_rows).to_csv(out/'correct_minus_error_contrasts.csv',index=False)
        ef=pd.DataFrame(error_summary);ef.to_csv(out/'error_comparison_summary.csv',index=False)
        cf=pd.DataFrame(curve_summary);cf.to_csv(out/'aligned_curve_summary.csv',index=False)
        for target,correct in itertools.product(classes,[True,False]):
            for a,b in itertools.combinations(cohorts,2):
                ca,cb=profile_curves[(a,target,correct)],profile_curves[(b,target,correct)]
                cross_curve.append(dict(true_class=target,cached_correct=correct,cohort_a=a,cohort_b=b,
                                        aligned_profile_pearson=corr(ca,cb),aligned_profile_spearman=corr(ca,cb,True),
                                        aligned_profile_mean_absolute_difference=float(np.mean(np.abs(ca-cb)))))
        pd.DataFrame(cross_curve).to_csv(out/'cross_institution_aligned_profiles.csv',index=False)
        # Task 1: one class per figure, same three institutions and correct/error/alternative target panels.
        for target in classes:
            chosen=[]
            for cohort in cohorts:
                correct=next(e for e in examples if e['cohort']==cohort and e['true_class']==target and e['cached_predicted_class']==target)
                error=next(e for e in examples if e['cohort']==cohort and e['true_class']==target and e['cached_predicted_class']!=target)
                chosen.append([(correct,target),(error,target),(error,error['cached_predicted_class'])])
            matrices=[[norm_map(datasets[e['cohort']],e['record_axis_index'],classes.index(t)) for e,t in row] for row in chosen]
            limit=max(np.abs(m).max() for row in matrices for m in row)
            fig,axes=plt.subplots(3,3,figsize=(17,10),layout='constrained')
            for i,row in enumerate(chosen):
                for j,(ex,t) in enumerate(row):
                    ax=axes[i,j];im=ax.imshow(matrices[i][j],extent=[0,5,11.5,-.5],aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
                    ax.set_yticks(range(12),leads,fontsize=7);ax.set_xlabel('Time (s)')
                    note='Correct: true target' if j==0 else 'Error: true target' if j==1 else 'Error: predicted target'
                    bad=[b for b in ex['fine_audit_failures_all_targets_baselines'] if b['baseline']=='mean' and b['target_class']==t]
                    ax.set_title(f"{names[ex['cohort']]} | {note} = {t}\n{ex['record_id']} | true {ex['true_class']}, predicted {ex['cached_predicted_class']}"+(' | fine QC FAIL' if bad else ''),fontsize=9)
            fig.colorbar(im,ax=axes.ravel().tolist(),label='Signed IG (% total pointwise |IG| per 50 ms cell)',shrink=.8)
            fig.suptitle(f'Task 1 | {target}: correct and incorrect examples across three institutions',fontsize=15)
            fig.supxlabel('Mean baseline; fixed examples selected before attribution viewing; each target has its own |IG| denominator.\nRed raises / blue lowers target log-odds relative to baseline. Absolute clock time across records is not physiologically aligned.',fontsize=9)
            save(fig,'task1_'+target+'_correct_error_all_institutions')
        fig,axes=plt.subplots(4,3,figsize=(16,12),layout='constrained')
        for i,target in enumerate(classes):
            for j,(metric,label) in enumerate([('positive_share','Positive pointwise IG / total |IG|'),('top10_mass','Top 10% lead-time cells: |IG| mass'),('hot300ms_mass','Most attributed 300 ms: |IG| mass')]):
                ax=axes[i,j]
                for ci,cohort in enumerate(cohorts):
                    for correct,marker,offset in [(True,'o',-.07),(False,'s',.07)]:
                        r=sf[sf.cohort.eq(cohort)&sf.true_class.eq(target)&sf.cached_correct.eq(correct)&sf.metric.eq(metric)].iloc[0]
                        ax.errorbar(ci+offset,r['mean'],yerr=[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt=marker,color=colors[cohort],capsize=3,markerfacecolor=colors[cohort] if correct else 'white')
                ax.set_xticks(range(3),[names[c] for c in cohorts],rotation=15,fontsize=8);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.2)
                ax.set_title(target+' | '+label,fontsize=10)
                if metric=='positive_share':ax.axhline(.5,color='gray',linestyle=':',linewidth=.8)
        fig.suptitle('Task 1 | True-class input attribution: correct vs error',fontsize=15)
        fig.supxlabel('Filled circles = correct; open squares = error. 50 ECGs per cohort / class / status.\n95% patient/group cluster bootstrap CIs; positive share is a sign-balance measure, not a disease probability.',fontsize=9)
        save(fig,'task1_correct_error_quantitative')
        fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
        for ax,(metric,label) in zip(axes,[('signed_patch_cosine','True vs predicted: signed-map cosine'),('top10_true_pred_overlap','True vs predicted: top 10% cell overlap'),('predicted_positive_share','Predicted-target positive IG share')]):
            for ci,cohort in enumerate(cohorts):
                rows=ef[ef.cohort.eq(cohort)&ef.metric.eq(metric)].set_index('true_class').loc[classes]
                ax.errorbar(np.arange(4)+(ci-1)*.15,rows['mean'],yerr=[rows['mean']-rows.ci_low,rows.ci_high-rows['mean']],fmt='o',color=colors[cohort],capsize=3,label=names[cohort])
            ax.set_xticks(range(4),classes);ax.set_title(label);ax.grid(axis='y',alpha=.2)
            ax.set_ylim(-1.05,1.05) if metric=='signed_patch_cosine' else ax.set_ylim(0,1)
        axes[0].legend(fontsize=8)
        fig.suptitle('Task 1 | Misclassified ECGs: do the true and predicted targets highlight the same regions?',fontsize=14)
        fig.supxlabel('599 errors; Georgia E09770 excluded from predicted-target comparisons because cached precision and FP32 argmax differ.\nSame mean-baseline input; 50 ms lead-time cells. CI uses shared patient/group resampling. Negative cosine does not mean disjoint regions.',fontsize=9)
        save(fig,'task1_error_true_predicted_comparison')
        # Task 2: every fixed example has an explicit, deterministic target-specific 300 ms zoom, without hiding context.
        cmap=LinearSegmentedColormap.from_list('task_trace_ig',['#2166ac','#777777','#b2182b'])
        for ex in examples:
            ds=datasets[ex['cohort']];idx=ex['record_axis_index'];det=ds['detections'][idx]
            ecg=ds['x']['x'][idx].astype(float)*np.asarray(stats['std'])[:,None]+np.asarray(stats['mean'])[:,None]
            targets=ex['targets']
            fig,axes=plt.subplots(13,len(targets),figsize=(7*len(targets),14),squeeze=False,layout='constrained',gridspec_kw={'height_ratios':[2]+[1]*12})
            mats=[norm_map(ds,idx,classes.index(t)) for t in targets];limit=max(np.abs(m).max() for m in mats)
            for j,(target,matrix) in enumerate(zip(targets,mats)):
                hs=hotspots[hotspots.cohort.eq(ex['cohort'])&hotspots.record_id.eq(ex['record_id'])&hotspots.target.eq(target)].iloc[0]
                start,end=float(hs.window_start_s),float(hs.window_end_s)
                ax=axes[0,j];ax.imshow(matrix,extent=[0,5,11.5,-.5],aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
                ax.axvline(start,color='black',linewidth=1);ax.axvline(end,color='black',linewidth=1)
                ax.set_yticks(range(12),leads,fontsize=6);ax.set_xlim(0,5)
                ax.set_title(f'Target {target} | full 5 s context\n300 ms zoom {start:.3f}–{end:.3f} s | {100*hs.absolute_ig_fraction:.1f}% total |IG|',fontsize=10)
                lo=max(0,int(round(start*fs))-50);hi=min(length,int(round(end*fs))+50)
                tx=np.arange(lo,hi)/fs
                for li in range(12):
                    ax=axes[li+1,j]
                    points=np.column_stack([tx,ecg[li,lo:hi]])
                    segments=np.stack([points[:-1],points[1:]],axis=1)
                    lc=LineCollection(segments,cmap=cmap,norm=Normalize(-limit,limit),linewidths=1.3)
                    lc.set_array(matrix[li,np.minimum(np.arange(lo,hi-1)//25,99)])
                    ax.add_collection(lc);ax.autoscale_view();ax.set_xlim(tx[0],tx[-1])
                    ax.axvspan(start,end,color='#ffce55',alpha=.12)
                    for p in det['peaks']:
                        if tx[0]<=p/fs<=tx[-1]:ax.axvline(p/fs,color='#ad5385',linestyle=':',linewidth=.65)
                    ax.set_ylabel(leads[li]+'\nmV',rotation=0,ha='right',va='center',fontsize=8)
                    ax.tick_params(labelsize=7);ax.grid(alpha=.15)
                    if li==11:ax.set_xlabel('Time (s)')
            fig.suptitle(f"Task 2 | {names[ex['cohort']]} | {ex['record_id']} | true {ex['true_class']} / predicted {ex['cached_predicted_class']}",fontsize=13)
            fig.supxlabel('Window rule: greatest sum of pointwise |IG| over all 12 leads in any contiguous 300 ms interval (2 ms grid); earliest tie.\nZoom adds 100 ms context each side. Red/blue: signed 50 ms IG, shared scale within record; yellow: selected window.\nPink dotted anchors are exploratory waveform detections. Selecting a high-IG window does not establish a disease feature.',fontsize=8)
            fig.colorbar(lc,ax=axes.ravel().tolist(),label='Signed IG (% total pointwise |IG| per 50 ms cell)',shrink=.45)
            save(fig,ex['stem']+'_hotspot_zoom')
        fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
        for ax,(metric,label) in zip(axes,[('hot300ms_mass','Strongest 300 ms: |IG| mass'),('hot300ms_baseline_interval_overlap','Mean vs zero: strongest-window overlap'),('top10_baseline_overlap','Mean vs zero: top 10% cell overlap')]):
            arrays=[frame[frame.cohort.eq(c)][metric].to_numpy() for c in cohorts]
            ax.boxplot(arrays,tick_labels=[names[c] for c in cohorts],showfliers=True,flierprops={'markersize':2},medianprops={'color':'#ad2c24'})
            ax.set_title(label);ax.set_ylim(-.02,1.02);ax.tick_params(axis='x',labelrotation=15);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Task 2 | Region concentration and baseline sensitivity | 1,200 true-target ECGs',fontsize=14)
        fig.supxlabel('300 ms is 6% of the full 5 s duration; all leads included. Window overlap = intersection / 300 ms.\nA different hottest window can occur on a similar waveform in another beat; this metric is a sensitivity diagnostic, not clinical equivalence.',fontsize=9)
        save(fig,'task2_hotspot_concentration_and_baseline')
        # Task 3: local waveform anchors, coverage, and duration-adjusted region concentration.
        coverage=detectors[detectors.quantitative].groupby(['cohort','true_class','cached_correct'],sort=False).agg(n=('detector_pass','size'),passed=('detector_pass','sum')).reset_index()
        coverage['excluded']=coverage.n-coverage.passed;coverage['coverage']=coverage.passed/coverage.n
        coverage.to_csv(out/'deflection_coverage.csv',index=False)
        fig,axes=plt.subplots(4,2,figsize=(15,13),layout='constrained')
        for i,target in enumerate(classes):
            for j,correct in enumerate([True,False]):
                ax=axes[i,j]
                for cohort in cohorts:
                    part=cf[cf.cohort.eq(cohort)&cf.true_class.eq(target)&cf.cached_correct.eq(correct)]
                    ax.plot(part.lag_ms,part['mean'],color=colors[cohort],label=f"{names[cohort]} (n={int(part.n_records.iloc[0])})")
                    ax.fill_between(part.lag_ms,part.ci_low,part.ci_high,color=colors[cohort],alpha=.14)
                ax.axvline(0,color='black',linewidth=.8);ax.axvspan(-60,60,color='gray',alpha=.08)
                ax.axhline(1,color='gray',linestyle=':',linewidth=.8)
                ax.set_title(f"{target} | {'correct' if correct else 'error'} | true-class target");ax.set_xlabel('Time relative to waveform deflection (ms)')
                ax.set_ylabel('Absolute IG / record time-average');ax.legend(fontsize=7);ax.grid(alpha=.15)
        fig.suptitle('Task 3 | Exploratory waveform-deflection-aligned attribution across institutions',fontsize=14)
        fig.supxlabel('Waveform-only heuristic; complete -200/+400 ms windows inside 0.25–4.75 s. Average beats within each ECG, then ECGs.\n95% patient/group cluster CIs. Curves are conditional on detector QC; anchors do not identify clinical wave boundaries.',fontsize=9)
        save(fig,'task3_deflection_aligned_cross_institution')
        fig,axes=plt.subplots(4,2,figsize=(14,12),layout='constrained')
        for i,target in enumerate(classes):
            for j,correct in enumerate([True,False]):
                ax=axes[i,j]
                for ci,cohort in enumerate(cohorts):
                    rows=sf[sf.cohort.eq(cohort)&sf.true_class.eq(target)&sf.cached_correct.eq(correct)].set_index('metric')
                    metrics=[f'anchor_enrichment_{ms}ms' for ms in [40,60,80]]
                    part=rows.loc[metrics]
                    ax.errorbar(np.array([40,60,80])+(ci-1)*2,part['mean'],yerr=[part['mean']-part.ci_low,part.ci_high-part['mean']],fmt='o-',color=colors[cohort],capsize=3,label=names[cohort])
                ax.axhline(1,color='gray',linestyle=':');ax.set_xticks([40,60,80]);ax.set_xlabel('Half-window around each deflection (ms)')
                ax.set_ylabel('Duration-adjusted |IG| enrichment');ax.set_title(f"{target} | {'correct' if correct else 'error'}")
                ax.grid(alpha=.15)
                if i==0 and j==0:ax.legend(fontsize=8)
        fig.suptitle('Task 3 | Is attribution enriched near waveform deflections?',fontsize=14)
        fig.supxlabel('Enrichment = |IG| fraction in the union of peak windows / duration fraction, both within 0.25–4.75 s.\nValues >1 indicate concentration near detected deflections; ±40/60/80 ms sensitivity. This does not validate pathology recognition.',fontsize=9)
        save(fig,'task3_deflection_region_enrichment')
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        covmatrix=np.array([[coverage[(coverage.cohort==c)&(coverage.true_class==t)&(coverage.cached_correct==correct)].coverage.iloc[0] for c in cohorts] for t,correct in itertools.product(classes,[True,False])])
        im=axes[0].imshow(covmatrix,vmin=0,vmax=1,cmap='Blues',aspect='auto');axes[0].set_xticks(range(3),[names[c] for c in cohorts],rotation=15)
        axes[0].set_yticks(range(8),[t+' '+('correct' if correct else 'error') for t,correct in itertools.product(classes,[True,False])])
        for r in range(8):
            for c in range(3):axes[0].text(c,r,f'{int(round(covmatrix[r,c]*50))}/50',ha='center',va='center',color='white' if covmatrix[r,c]>.6 else 'black')
        fig.colorbar(im,ax=axes[0],label='Detector QC coverage')
        crossdf=pd.DataFrame(cross_curve)
        for ci,cohortpair in enumerate(itertools.combinations(cohorts,2)):
            values=[crossdf[(crossdf.true_class==t)&(crossdf.cached_correct==correct)&(crossdf.cohort_a==cohortpair[0])&(crossdf.cohort_b==cohortpair[1])].aligned_profile_pearson.iloc[0] for t,correct in itertools.product(classes,[True,False])]
            axes[1].plot(range(8),values,'o-',label=names[cohortpair[0]]+' / '+names[cohortpair[1]],linewidth=1)
        axes[1].set_xticks(range(8),[t+'\n'+('correct' if correct else 'error') for t,correct in itertools.product(classes,[True,False])],fontsize=8)
        axes[1].set_ylim(-1,1);axes[1].set_ylabel('Pearson of 301-point mean aligned profiles');axes[1].legend(fontsize=7);axes[1].grid(alpha=.2)
        fig.suptitle('Task 3 | Alignment coverage and descriptive cross-institution similarity',fontsize=14)
        fig.supxlabel('Shared mean waveform-deflection peaks can yield high correlation even when amplitudes/lead distributions differ.\nNo equivalence test or patient-generalization claim; excluded ECGs are algorithm exclusions, not clinically invalid recordings.',fontsize=9)
        save(fig,'task3_alignment_coverage_similarity')
        result=dict(status='completed',n_records=len(detectors),n_quantitative=len(frame),n_showcase=len(examples),
                    n_error_comparisons=len(errors),n_showcase_target_windows=len(hotspots),
                    detector_quantitative_passed=int(frame.detector_pass.sum()),detector_quantitative_failed=int((~frame.detector_pass).sum()),
                    detector_showcase_passed=int(detectors.loc[detectors.showcase,'detector_pass'].sum()),
                    excluded_precision_changed_predicted_target=frame.loc[frame.precision_changed,['cohort','record_id','true_class','cached_predicted_class']].to_dict('records'),
                    coverage=coverage.to_dict('records'),cross_aligned_profiles=cross_curve,
                    pooled_descriptive={m:dict(mean=float(frame[m].mean()),median=float(frame[m].median()),p05=float(frame[m].quantile(.05)),p95=float(frame[m].quantile(.95))) for m in metric_names},
                    existing_fine_audit_failures=old['n_fine_audit_failures'],
                    definitions=dict(score='class log odds relative to per-lead temporal-mean baseline',
                                     true_target='True class for all quantitative summaries; frozen cached-correctness strata',
                                     hotspot='Largest sum of pointwise |IG| over all 12 leads in any 150-sample/300ms contiguous window; 2ms grid; earliest tie',
                                     positive_share='sum positive pointwise IG / sum absolute pointwise IG; negative share = 1-positive',
                                     detector='Custom unvalidated waveform-only FFT band envelope heuristic; reflect pad 500ms; cosine 2-5Hz rise, 5-25Hz passband, 25-35Hz fall; median of 12 lead squared derivatives smoothed 82ms; threshold max(.25*p99,4*median); energy peaks separated >=280ms then refined within +/-60ms by median absolute filtered amplitude',
                                     detector_qc='3-12 anchors in 0.25-4.75s; refined RR 0.25-2s; RR CV<=0.5; >=2 complete -200/+400ms windows within domain; finite nonflat energy; conditional sample, not waveform clinical validity',
                                     region_enrichment='pointwise absolute IG fraction in union of +/-40/60/80ms anchor windows / their duration fraction; both numerator and denominator use 0.25-4.75s domain',
                                     aligned_curve='for each QC-passing ECG average absolute all-lead IG / whole-record mean over complete -200/+400ms windows; windows may overlap, ECG remains unit; then record-weighted means',
                                     bootstrap=f'{bootstrap} cohort-wide patient/group multinomial resamples, same weights applied jointly to every class/status stratum, seed {seed}; conditional on fixed models, selected sample and detector; no multiple-comparison correction',
                                     clinical_limit='No validated P/QRS/ST/T delineation, diagnoses or mechanism established by IG; broad class labels; clinical expertise required'))
        (out/'task_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        lines=['# Input IG: assignment tasks 1–3', '', 'All analysis reuses frozen main_v2 input IG. No model inference or training. The original 242-file result and prior 117-file report are verified before and after.', '',
               '## Task 1 — Correct and incorrect examples in each class', '',
               'Four class-centered figures show all three institutions and correct true-target / error true-target / error predicted-target panels. The 24 cases were selected before viewing attribution. Mean baseline; signed 50 ms sums normalized by each target’s total pointwise |IG|; raw positive/negative magnitudes remain in tables. Negative attribution lowers target log-odds relative to the baseline, not disease probability.', '',
               '- [Quantitative correct/error comparison](figures/task1_correct_error_quantitative.png)',
               '- [Error true/predicted target comparison](figures/task1_error_true_predicted_comparison.png)', '']
        for target in classes:
            lines.append(f'- [{target}: all institutions, correct and error](figures/task1_{target}_correct_error_all_institutions.png)')
        lines+=['','Quantitative interpretation uses 50 ECGs per institution × true class × correctness (1,200 total). The 21 showcase-only cases do not enter quantitative means. Error-target comparisons use 599 records: Georgia E09770 is excluded because cached and FP32 predictions differ; it remains explicitly flagged in the frozen true-target stratum.', '',
                '| Class | Institution | Positive share: correct / error | Top10% mass: correct / error | Error true/pred signed cosine |', '|---|---|---:|---:|---:|']
        for target,cohort in itertools.product(classes,cohorts):
            def val(metric,correct):return float(sf[(sf.cohort==cohort)&(sf.true_class==target)&(sf.cached_correct==correct)&(sf.metric==metric)]['mean'].iloc[0])
            er=float(ef[(ef.cohort==cohort)&(ef.true_class==target)&(ef.metric=='signed_patch_cosine')]['mean'].iloc[0])
            lines.append(f'| {target} | {names[cohort]} | {val("positive_share",True):.3f} / {val("positive_share",False):.3f} | {val("top10_mass",True):.3f} / {val("top10_mass",False):.3f} | {er:.3f} |')
        lines+=['','The table is descriptive. Shared group-bootstrap intervals and correct-minus-error contrasts are in task_stratum_summary.csv and correct_minus_error_contrasts.csv. Positive sign share reflects target-relative evidence balance, and does not by itself establish faithful disease features. Each target score subtracts logsumexp of the other class logits from its own logit. Increasing a competing class can therefore lower this target score, so cross-target opposition is partly induced by the score definition; cosine is not independent clinical evidence.', '',
                '## Task 2 — Lead × time maps, waveform overlays and explicit hotspots', '',
                '- [Window concentration and baseline sensitivity](figures/task2_hotspot_concentration_and_baseline.png)', '',
                'Every fixed case gets a 12-lead zoom beside its full 5-second map. Selection was specified before plots: maximize summed pointwise |IG| across all 12 leads in a contiguous 300 ms interval, scanning at 2 ms resolution (earliest tie). Zoom adds 100 ms on each side. This deliberately answers where the model attribution is highest; it does not identify a clinical lesion. No lead is hidden from the zoom.', '',
                'showcase_hotspots_300ms.csv records ID, target, start/end, signed/positive/negative mass, dominant leads and zero-baseline overlap for all 36 displayed targets. showcase_top10_cells.csv records the top ten 50 ms cells per target. CSV units are explicit; negative_ig_sum is negative.', '',
                f'Across 1,200 true-target maps, the strongest 300 ms contains mean {100*frame.hot300ms_mass.mean():.1f}% of all absolute IG (duration fraction 6%). The median mean-vs-zero strongest-window overlap is {100*frame.hot300ms_baseline_interval_overlap.median():.1f}%; median top-10% cell overlap is {100*frame.top10_baseline_overlap.median():.1f}%. Windows can move to another beat, so neither zero overlap nor high overlap alone diagnoses clinical stability.', '',
                '## Task 3 — Cross-institution highlighted-region stability', '',
                '- [Deflection-aligned curves](figures/task3_deflection_aligned_cross_institution.png)',
                '- [Duration-adjusted region enrichment, ±40/60/80 ms](figures/task3_deflection_region_enrichment.png)',
                '- [Coverage and descriptive similarity](figures/task3_alignment_coverage_similarity.png)', '',
                'The prior [lead profiles](../interpretation_v2/figures/lead_share_cross_institution.png) compare spatial allocation. This extension adds temporal morphology-relative comparisons using a waveform-only, unvalidated ventricular-deflection heuristic. It is NOT a validated R-peak detector and does not delineate P/QRS/ST/T. Every showcase has a marker audit plot, with fixed six leads II/III/aVF/V1/V3/V5; all 12 leads determine the detector.', '',
                f'Detector QC passes {int(frame.detector_pass.sum())}/1,200 quantitative ECGs and {int(detectors.loc[detectors.showcase,"detector_pass"].sum())}/24 showcases. Exclusion is algorithm-specific and may correlate with irregular rhythm, broad complexes or noise; excluded records are not clinically invalid. Coverage by all 24 strata is in deflection_coverage.csv. The curves and region metrics are conditional on this subset.', '',
                'Complete -200/+400 ms windows must fit within 0.25–4.75 s. Overlapping windows are allowed in the per-record mean curve; ECG, not beat or timestamp, is the statistical unit. Region enrichment uses a union of anchor windows and its actual duration within the same 0.25–4.75 s domain, avoiding double counting. An enrichment >1 means attribution is more concentrated near detected deflections than under uniform time allocation.', '',
                'High cross-institution aligned-profile correlation can be driven by a shared deflection-centered peak and does not establish identical ECG pathology, equal lead distributions, or equivalence. Compare the ±40/60/80 ms result and existing baseline sensitivity before claiming stable regions. This analysis supports or limits descriptive localization, not causal validity or clinical diagnostic accuracy.', '',
                '## Clinical plausibility boundary', '',
                'A correctly recognized broad class is not a waveform annotation. Attribution coinciding with sharp ventricular deflections is compatible with morphology-based use of the ECG, but cannot establish which conduction, repolarization, hypertrophy, or normality criteria the model used. In particular, this report does not assert ST-segment/T-wave localization for STTC or formal voltage/duration criteria for HYP/CD. The root task report supplies case-specific waveform observations and clinical references; expert/delineation validation remains separate.', '',
                '## Fixed-example index', '', '| Institution | True → predicted | Record | 300 ms waveform zoom | Detector marker audit |', '|---|---|---|---|---|']
        for ex in examples:
            lines.append(f'| {names[ex["cohort"]]} | {ex["true_class"]} → {ex["cached_predicted_class"]} | {ex["record_id"]} | [PNG](figures/{ex["stem"]}_hotspot_zoom.png) | [PNG](figures/{ex["stem"]}_deflection_qc.png) |')
        lines+=['','## Reproducibility and retained caveats', '',
                f'Run: `REPORT_MODE=full-ig-task-report bash attribution_overlap/render_full_ig.sh {run} NEW_REPORT_NAME`. One CPU, no GPU; environment, command, source hashes, progress and exit are logged. New report files have their own report_manifest.json; frozen input and prior report are unchanged.', '',
                'Primary completeness passed all 3,786 maps. Five doubled-node audit failures are retained in the original per-target QC; displayed affected heatmaps are flagged. This report does not reclassify them as passes. Georgia E09770 precision change is preserved. No retraining, new predictions, post hoc showcase reselection, or population-prevalence inference is performed.', '']
        (out/'REPORT.md').write_text('\n'.join(lines))
        verify()
        if digest(source)!=source_sha:raise ValueError('Analysis source changed during execution')
        status.update(status='completed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_status=0,
                      figures_png=len(list(figures.glob('*.png'))),figures_pdf=len(list(figures.glob('*.pdf'))),
                      original_manifest_files_verified=len(frozen['files']),previous_report_files_verified=len(previous_manifest['files']))
        write_status();log.info('TASK_REPORT_COMPLETE figures=%s out=%s',status['figures_png'],out);file_handler.flush()
        inventory={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='report_manifest.json'}
        (out/'report_manifest.json').write_text(json.dumps(dict(files=inventory,input_manifest_sha256=manifest_sha,previous_report_manifest_sha256=previous_sha),indent=2)+'\n')
        return result
    except BaseException:
        status.update(status='failed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_status=1,error=traceback.format_exc())
        write_status();log.exception('TASK_REPORT_FAILED');raise


def report_average_correct_error_ig(run, report_name='average_correct_error_v1', bootstrap=1000, seed=20261208):
    """Equal-record/cohort averages of frozen true-target IG, with saved waveform alignment."""
    import itertools
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    run = Path(run).expanduser().resolve()
    if Path(report_name).name != report_name:
        raise ValueError('Report name must be one directory component')
    if bootstrap < 1:
        raise ValueError('bootstrap must be positive')
    out = run / report_name
    out.mkdir(exist_ok=False)
    figures = out / 'figures'; figures.mkdir()
    source = Path(__file__).resolve()
    def sha(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    source_sha=sha(source)
    frozen_inputs=[]
    for parent,manifest_name in [(run,'manifest.json'),(run/'interpretation_v2','report_manifest.json'),(run/'task_analysis_v1','report_manifest.json')]:
        manifest_path=parent/manifest_name
        frozen_inputs.append((parent,manifest_path,sha(manifest_path),json.loads(manifest_path.read_text())))
    log=logging.getLogger('average_correct_error_ig');log.setLevel(logging.INFO)
    handler=logging.FileHandler(out/'execution.log');handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler);log.addHandler(logging.StreamHandler(sys.stdout))
    status=dict(status='running',started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),command=shlex.join(sys.argv),
                source_sha256=source_sha,cpu=1,gpu=0,job_id=None,bootstrap=bootstrap,seed=seed,
                environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
                input_manifests=[dict(path=str(p),sha256=s) for _,p,s,_ in frozen_inputs])
    def write_status():(out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    def verify():
        for parent,mp,msha,manifest in frozen_inputs:
            for rel,item in manifest['files'].items():
                path=parent/rel
                if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError(f'Frozen input changed: {path}')
            if sha(mp)!=msha:raise ValueError(f'Manifest changed: {mp}')
        log.info('Verified frozen inventories: %s',[len(m['files']) for _,_,_,m in frozen_inputs])
    write_status()
    try:
        verify();shutil.copyfile(source,out/'analyze_source.py');shutil.copyfile(source.parent/'render_full_ig.sh',out/'render_full_ig.sh')
        classes=['Normal','CD','STTC','HYP'];leads=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
        cohorts=['test','chapman_shaoxing','georgia'];cohort_axis=cohorts+['pooled']
        names={'test':'PTB-XL','chapman_shaoxing':'Chapman-Shaoxing','georgia':'Georgia','pooled':'Equal-institution pooled'}
        baselines=['mean','zero'];statuses=['correct','error'];lags=np.arange(-100,200);lag_ms=lags*2
        windows=[(-200,-60),(-60,60),(60,200),(200,400)];window_names=[f'[{a},{b})' for a,b in windows]
        detectors=pd.read_csv(run/'task_analysis_v1/deflection_detector_qc.csv',dtype={'record_id':str,'group':str})
        anchors=pd.read_csv(run/'task_analysis_v1/deflection_anchors.csv',dtype={'record_id':str,'group':str})
        metrics=['absolute_normalized','signed_normalized','absolute_raw','signed_raw','absolute_whole_record_ratio']
        average={}
        for domain,size in [('clock',100),('aligned',300)]:
            for metric in metrics:
                if domain=='clock' and metric=='absolute_whole_record_ratio':continue
                average[f'{domain}_{metric}']=np.full((2,4,4,2,12,size),np.nan,dtype=np.float64)
        curves={d:np.full((2,4,4,2,bootstrap,size),np.nan) for d,size in [('clock',100),('aligned',300)]}
        datasets={};coverage=[];records=[];rng=np.random.default_rng(seed)
        for ci,cohort in enumerate(cohorts):
            p=run/'cohorts'/cohort;d=dict(np.load(p/'numerical.npz',allow_pickle=False));pred=dict(np.load(p/'predictions.npz',allow_pickle=False))
            raw=np.load(p/'input_ig.npy',mmap_mode='r');indices=np.flatnonzero(d['quantitative']);n=len(indices)
            if n!=400:raise ValueError('Expected 400 quantitative ECGs per institution')
            ids=d['record_id'][indices].astype(str);groups=d['groups'][indices].astype(str);y=d['y'][indices]
            correct=pred['cached_predicted_class'][indices]==y
            det=detectors[detectors.cohort.eq(cohort)].set_index('record_id').loc[ids]
            passed=det.detector_pass.to_numpy(bool)
            cohort_data=dict(record_id=ids,groups=groups,y=y,cached_correct=correct,detector_pass=passed,record_axis_index=indices,
                             source_indices=d['source_indices'][indices],prediction_precision_changed=pred['cached_predicted_class'][indices]!=pred['fp32_predicted_class'][indices])
            for key,val in average.items():cohort_data[key]=np.full((2,n,12,val.shape[-1]),np.nan,dtype=np.float64)
            for ri,idx in enumerate(indices):
                target=int(y[ri]);rid=str(ids[ri])
                if not d['converged'][:,target,idx].all():raise ValueError('Requested quantitative map did not converge')
                kept=anchors[anchors.cohort.eq(cohort)&anchors.record_id.eq(rid)&anchors.complete_window&anchors.detector_pass]['sample'].to_numpy(int)
                if passed[ri] and len(kept)<2:raise ValueError('Missing saved complete anchors')
                records.append(dict(cohort=cohort,record_id=rid,group=str(groups[ri]),record_axis_index=int(idx),true_class=classes[target],
                                    cached_correct=bool(correct[ri]),detector_pass=bool(passed[ri]),n_saved_complete_anchors=len(kept),
                                    saved_anchor_samples=';'.join(map(str,kept)),precision_changed=bool(cohort_data['prediction_precision_changed'][ri])))
                for bi in range(2):
                    ig=np.asarray(raw[bi,target,idx],dtype=float);absolute=np.abs(ig);denom=absolute.sum()
                    signed_patch=ig.reshape(12,100,25).sum(axis=2);abs_patch=absolute.reshape(12,100,25).sum(axis=2)
                    cohort_data['clock_absolute_normalized'][bi,ri]=abs_patch/denom
                    cohort_data['clock_signed_normalized'][bi,ri]=signed_patch/denom
                    cohort_data['clock_absolute_raw'][bi,ri]=abs_patch;cohort_data['clock_signed_raw'][bi,ri]=signed_patch
                    if passed[ri]:
                        abs_aligned=np.stack([absolute[:,q+lags] for q in kept]).mean(axis=0)
                        signed_aligned=np.stack([ig[:,q+lags] for q in kept]).mean(axis=0)
                        aden=abs_aligned.sum()
                        cohort_data['aligned_absolute_normalized'][bi,ri]=abs_aligned/aden
                        cohort_data['aligned_signed_normalized'][bi,ri]=signed_aligned/aden
                        cohort_data['aligned_absolute_raw'][bi,ri]=abs_aligned;cohort_data['aligned_signed_raw'][bi,ri]=signed_aligned
                        # Summing across leads gives attribution relative to the full-record per-timepoint mean.
                        cohort_data['aligned_absolute_whole_record_ratio'][bi,ri]=abs_aligned*2500/denom
            unique,inverse=np.unique(groups,return_inverse=True)
            counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=bootstrap)
            weights=counts[:,inverse]
            cohort_data['bootstrap_group_names']=unique;cohort_data['bootstrap_group_counts']=counts
            for ti,target in enumerate(classes):
                for si,is_correct in enumerate([True,False]):
                    mask=(y==ti)&(correct==is_correct);aligned_mask=mask&passed
                    if mask.sum()!=50:raise ValueError('Frozen class/status stratum is not 50')
                    coverage.append(dict(cohort=cohort,true_class=target,cached_correct=is_correct,n_clock=int(mask.sum()),n_aligned=int(aligned_mask.sum()),n_groups_clock=len(np.unique(groups[mask])),n_groups_aligned=len(np.unique(groups[aligned_mask]))))
                    for key in average:
                        take=aligned_mask if key.startswith('aligned_') else mask
                        average[key][:,ci,ti,si]=cohort_data[key][:,take].mean(axis=1)
                    for domain,take in [('clock',mask),('aligned',aligned_mask)]:
                        w=weights[:,take];den=w.sum(axis=1)
                        if not (den>0).all():raise ValueError('Empty bootstrap stratum; review output handling')
                        for bi in range(2):
                            temporal=cohort_data[f'{domain}_absolute_normalized'][bi,take].sum(axis=1)
                            curves[domain][bi,ci,ti,si]=w@temporal/den[:,None]
            np.savez_compressed(out/f'per_record_{cohort}.npz',**{k:(v.astype('float32') if isinstance(v,np.ndarray) and np.issubdtype(v.dtype,np.floating) else v) for k,v in cohort_data.items()})
            datasets[cohort]=cohort_data
            log.info('Averages and shared bootstrap ready %s n=%s aligned=%s groups=%s',cohort,n,int(passed.sum()),len(unique))
        for key,val in average.items():val[:,3]=val[:,:3].mean(axis=1)
        for domain,val in curves.items():val[:,3]=val[:,:3].mean(axis=1)
        pd.DataFrame(records).to_csv(out/'selected_records_and_anchors.csv',index=False)
        coverage_frame=pd.DataFrame(coverage);coverage_frame.to_csv(out/'coverage.csv',index=False)
        np.savez_compressed(out/'average_maps.npz',**{k:v.astype('float32') for k,v in average.items()},baseline_names=np.array(baselines),cohort_names=np.array(cohort_axis),class_names=np.array(classes),status_names=np.array(statuses),lead_names=np.array(leads),aligned_lag_ms=lag_ms,clock_cell_start_ms=np.arange(100)*50)
        # Retain actual draws, making pointwise intervals and pooled weighting independently reproducible.
        np.savez_compressed(out/'bootstrap_temporal_profiles.npz',**{k:v.astype('float32') for k,v in curves.items()},baseline_names=np.array(baselines),cohort_names=np.array(cohort_axis),class_names=np.array(classes),status_names=np.array(statuses))
        def corr(a,b):
            a=pd.Series(np.asarray(a).ravel()).rank().to_numpy();b=pd.Series(np.asarray(b).ravel()).rank().to_numpy()
            a-=a.mean();b-=b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
            return float(a@b/den) if den else np.nan
        def strongest(profile,domain):
            width=50 if domain=='aligned' else 2
            scale=2 if domain=='aligned' else 50
            offset=-200 if domain=='aligned' else 0
            sums=np.convolve(profile,np.ones(width),mode='valid');i=int(np.argmax(sums))
            return dict(start_ms=int(offset+i*scale),end_ms=int(offset+(i+width)*scale),mass=float(sums[i]))
        comparison_rows=[];window_rows=[];profile_rows=[];sensitivity_rows=[]
        for bi,baseline in enumerate(baselines):
            for ci,cohort in enumerate(cohort_axis):
                for ti,target in enumerate(classes):
                    for domain in ['clock','aligned']:
                        maps=average[f'{domain}_absolute_normalized'][bi,ci,ti]
                        profile=maps.sum(axis=1)
                        c,e=profile;cw,ew=strongest(c,domain),strongest(e,domain)
                        comparison_rows.append(dict(baseline=baseline,cohort=cohort,true_class=target,domain=domain,
                                                    temporal_overlap=float(np.minimum(c,e).sum()),temporal_spearman=corr(c,e),
                                                    joint_lead_time_overlap=float(np.minimum(maps[0],maps[1]).sum()),joint_lead_time_spearman=corr(maps[0],maps[1]),
                                                    correct_strongest100ms_start=cw['start_ms'],correct_strongest100ms_end=cw['end_ms'],correct_strongest100ms_mass=cw['mass'],
                                                    error_strongest100ms_start=ew['start_ms'],error_strongest100ms_end=ew['end_ms'],error_strongest100ms_mass=ew['mass']))
                        draws=curves[domain][bi,ci,ti]
                        delta=draws[0]-draws[1];dlo,dhi=np.percentile(delta,[2.5,97.5],axis=0)
                        lo,hi=np.percentile(draws,[2.5,97.5],axis=1)
                        times=lag_ms if domain=='aligned' else np.arange(100)*50
                        for j,t in enumerate(times):
                            profile_rows.append(dict(baseline=baseline,cohort=cohort,true_class=target,domain=domain,time_ms=int(t),
                                                     correct_mean=float(c[j]),correct_ci_low=float(lo[0,j]),correct_ci_high=float(hi[0,j]),
                                                     error_mean=float(e[j]),error_ci_low=float(lo[1,j]),error_ci_high=float(hi[1,j]),
                                                     correct_minus_error=float(c[j]-e[j]),difference_ci_low=float(dlo[j]),difference_ci_high=float(dhi[j])))
                    aligned=average['aligned_absolute_normalized'][bi,ci,ti].sum(axis=1)
                    draws=curves['aligned'][bi,ci,ti]
                    for (a,b),wname in zip(windows,window_names):
                        mask=(lag_ms>=a)&(lag_ms<b);mass=aligned[:,mask].sum(axis=1)
                        boots=draws[:,:,mask].sum(axis=2);diff=boots[0]-boots[1]
                        lo,hi=np.percentile(boots,[2.5,97.5],axis=1);dlo,dhi=np.percentile(diff,[2.5,97.5])
                        duration=(b-a)/600
                        window_rows.append(dict(baseline=baseline,cohort=cohort,true_class=target,window=wname,start_ms=a,end_ms=b,duration_ms=b-a,
                                                correct_mass=float(mass[0]),error_mass=float(mass[1]),correct_ci_low=float(lo[0]),correct_ci_high=float(hi[0]),
                                                error_ci_low=float(lo[1]),error_ci_high=float(hi[1]),correct_minus_error=float(mass[0]-mass[1]),
                                                difference_ci_low=float(dlo),difference_ci_high=float(dhi),correct_duration_enrichment=float(mass[0]/duration),error_duration_enrichment=float(mass[1]/duration)))
        comparisons=pd.DataFrame(comparison_rows);comparisons.to_csv(out/'correct_error_profile_comparisons.csv',index=False)
        window_frame=pd.DataFrame(window_rows);window_frame.to_csv(out/'fixed_window_comparisons.csv',index=False)
        profile_frame=pd.DataFrame(profile_rows);profile_frame.to_csv(out/'temporal_profiles_with_ci.csv',index=False)
        for ci,cohort in enumerate(cohort_axis):
            for ti,target in enumerate(classes):
                for si,state in enumerate(statuses):
                    a=average['aligned_absolute_normalized'][0,ci,ti,si];b=average['aligned_absolute_normalized'][1,ci,ti,si]
                    sensitivity_rows.append(dict(cohort=cohort,true_class=target,status=state,temporal_mean_zero_overlap=float(np.minimum(a.sum(axis=0),b.sum(axis=0)).sum()),temporal_mean_zero_spearman=corr(a.sum(axis=0),b.sum(axis=0)),joint_mean_zero_overlap=float(np.minimum(a,b).sum()),joint_mean_zero_spearman=corr(a,b)))
        sensitivity=pd.DataFrame(sensitivity_rows);sensitivity.to_csv(out/'baseline_sensitivity.csv',index=False)
        window_sensitivity=window_frame.pivot(index=['cohort','true_class','window'],columns='baseline',values='correct_minus_error').reset_index()
        window_sensitivity['same_direction']=np.sign(window_sensitivity['mean'])==np.sign(window_sensitivity['zero'])
        window_sensitivity.to_csv(out/'baseline_window_direction.csv',index=False)
        log.info('ALL_AVERAGE_TABLES_READY %s',out)
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
        def save(fig,stem):
            for ext in ['png','pdf']:fig.savefig(figures/f'{stem}.{ext}',dpi=170,bbox_inches='tight')
            plt.close(fig)
        def maps_figure(domain,ci,signed=False):
            key=f"{domain}_{'signed' if signed else 'absolute'}_normalized"
            mats=average[key][0,ci]
            if domain=='aligned':mats=mats.reshape(4,2,12,30,10).sum(axis=-1)
            mats=mats*100
            absolute_limit=float(np.abs(mats).max())
            diff=mats[:,0]-mats[:,1];diff_limit=float(np.abs(diff).max())
            fig,axes=plt.subplots(4,3,figsize=(16,12),layout='constrained')
            ext=[-.2,.4,11.5,-.5] if domain=='aligned' else [0,5,11.5,-.5]
            for ti,target in enumerate(classes):
                for col in range(3):
                    ax=axes[ti,col];matrix=diff[ti] if col==2 else mats[ti,col]
                    cmap='RdBu_r' if signed or col==2 else 'magma'
                    v=diff_limit if col==2 else absolute_limit
                    im=ax.imshow(matrix,aspect='auto',extent=ext,interpolation='nearest',cmap=cmap,vmin=-v if signed or col==2 else 0,vmax=v)
                    ax.set_yticks(range(12),leads,fontsize=7);ax.tick_params(labelsize=8)
                    if domain=='aligned':ax.axvline(0,color='cyan' if not signed and col<2 else 'black',linewidth=.6,alpha=.7)
                    ax.set_xlabel('Time from waveform deflection (s)' if domain=='aligned' else 'Input clock time (s)',fontsize=9)
                    counts=coverage_frame[coverage_frame.true_class.eq(target)]
                    if ci<3:counts=counts[counts.cohort.eq(cohort_axis[ci])]
                    n=[int(counts[counts.cached_correct.eq(c)][f'n_{domain}'].sum()) for c in [True,False]]
                    ax.set_title(f"{target} | {'correct (n='+str(n[0])+')' if col==0 else 'error (n='+str(n[1])+')' if col==1 else 'correct − error'}",fontsize=10)
                    if ti==3:
                        fig.colorbar(im,ax=axes[:,col].tolist(),orientation='horizontal',fraction=.025,pad=.025,label=('Signed IG / total |IG|' if signed else 'Absolute IG mass')+' (% per '+('20 ms' if domain=='aligned' else '50 ms')+' cell)'+(' / difference in pp' if col==2 else ''))
            fig.suptitle(f"{names[cohort_axis[ci]]} | {domain} mean true-target IG | {'signed attribution' if signed else 'absolute focus'}",fontsize=15)
            fig.supxlabel(('Each record: average saved complete beats, then normalize total aligned |IG| to 1; 20 ms display bins, 2 ms arrays.\n' if domain=='aligned' else 'Each record: normalize pointwise |IG| over the full 5 s input; 50 ms display cells. Absolute clock time is not beat-aligned.\n')+('Pooled means weight each institution equally (1/3). ' if ci==3 else 'Records have equal weight within this institution. ')+('Signed colors can cancel and are supplementary; focus comparisons use absolute IG.' if signed else 'Correct/error use one shared scale; difference uses a separate symmetric scale. Mean baseline.'),fontsize=8)
            save(fig,f"{'pooled' if ci==3 else cohort_axis[ci]}_{domain}_{'signed' if signed else 'absolute'}_averages")
        for ci in range(4):
            maps_figure('clock',ci);maps_figure('aligned',ci)
        maps_figure('clock',3,True);maps_figure('aligned',3,True)
        log.info('AVERAGE_MAP_FIGURES_READY %s',figures)
        fig,axes=plt.subplots(4,2,figsize=(15,12),layout='constrained',gridspec_kw={'width_ratios':[1.4,1]})
        for ti,target in enumerate(classes):
            part=profile_frame[(profile_frame.baseline=='mean')&(profile_frame.cohort=='pooled')&(profile_frame.true_class==target)&(profile_frame.domain=='aligned')]
            ax,dx=axes[ti];time=part.time_ms
            for state,color,label in [('correct','#2266a8','Correct'),('error','#d16f25','Error')]:
                ax.plot(time,part[f'{state}_mean']*100,color=color,label=label)
                ax.fill_between(time,part[f'{state}_ci_low']*100,part[f'{state}_ci_high']*100,color=color,alpha=.18)
            dx.plot(time,part.correct_minus_error*100,color='#6f3a89');dx.fill_between(time,part.difference_ci_low*100,part.difference_ci_high*100,color='#6f3a89',alpha=.18);dx.axhline(0,color='black',linewidth=.7)
            for axis in [ax,dx]:
                for wi,(a,b) in enumerate(windows):axis.axvspan(a,b,color=['#87bedc','#f3bd85','#a7d5b5','#d8b7e0'][wi],alpha=.10)
                axis.axvline(0,color='gray',linewidth=.6);axis.set_xlabel('Time relative to waveform deflection (ms)');axis.grid(alpha=.12)
            ax.set_title(f'{target} | equal-institution mean time profile');dx.set_title(f'{target} | correct − error')
            ax.set_ylabel('Aligned |IG| mass per 2 ms (%)');dx.set_ylabel('Difference (percentage points)')
            if ti==0:ax.legend()
        fig.suptitle('Do correctly and incorrectly classified ECGs focus on the same relative time regions?',fontsize=15)
        fig.supxlabel('True-class targets; mean baseline; 1,163 ECGs passing the prior waveform-anchor QC. Each aligned record has total mass 1.\nShading: prespecified windows [-200,-60), [-60,60), [60,200), [200,400) ms. CIs are pointwise nominal 95% shared patient bootstrap, not simultaneous bands.',fontsize=9)
        save(fig,'pooled_aligned_correct_error_profiles')
        fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
        for ax,target in zip(axes.ravel(),classes):
            for ci,cohort in enumerate(cohort_axis):
                part=window_frame[(window_frame.baseline=='mean')&(window_frame.cohort==cohort)&(window_frame.true_class==target)].set_index('window').loc[window_names]
                ax.errorbar(np.arange(4)+(ci-1.5)*.12,part.correct_minus_error*100,yerr=[(part.correct_minus_error-part.difference_ci_low)*100,(part.difference_ci_high-part.correct_minus_error)*100],fmt='o-',capsize=3,label=names[cohort],linewidth=.8)
            ax.axhline(0,color='black',linewidth=.7);ax.set_xticks(range(4),window_names,fontsize=8);ax.set_xlabel('Prespecified relative window (ms)')
            ax.set_ylabel('Correct − error |IG| mass (pp)');ax.set_title(target);ax.grid(axis='y',alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Fixed relative-window attribution differences | mean baseline',fontsize=14)
        fig.supxlabel('95% nominal paired patient/group bootstrap intervals; shared draws across class/status/baseline. Pooled = equal institution means.\nWindow widths differ (140,120,140,200 ms); compare correct vs error within a window, not mass across different widths. Duration-adjusted values are in CSV.',fontsize=9)
        save(fig,'fixed_window_correct_minus_error')
        fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
        pooled_comp=comparisons[(comparisons.cohort=='pooled')&(comparisons.domain=='aligned')]
        for bi,baseline in enumerate(baselines):
            part=pooled_comp[pooled_comp.baseline==baseline].set_index('true_class').loc[classes]
            axes[0].plot(range(4),part.temporal_overlap,'o-',label=baseline)
            axes[1].plot(range(4),part.temporal_spearman,'o-',label=baseline)
        for ax,label in zip(axes[:2],['Correct/error temporal overlap coefficient','Correct/error temporal Spearman']):
            ax.set_xticks(range(4),classes);ax.set_ylim(0,1.02);ax.set_title(label);ax.grid(alpha=.2);ax.legend()
        for si,state in enumerate(statuses):
            part=sensitivity[(sensitivity.cohort=='pooled')&(sensitivity.status==state)].set_index('true_class').loc[classes]
            axes[2].plot(range(4),part.temporal_mean_zero_overlap,'o-',label=state)
        axes[2].set_xticks(range(4),classes);axes[2].set_ylim(0,1.02);axes[2].set_title('Mean/zero baseline overlap within status');axes[2].legend();axes[2].grid(alpha=.2)
        fig.suptitle('Baseline sensitivity of aligned average-focus conclusions',fontsize=15)
        fig.supxlabel('Same 1,163 records, saved anchors, per-record aligned normalization and equal-institution pooling for both baselines.\nOverlap is sum of elementwise minima of unit-mass temporal profiles; similarity is descriptive, not statistical equivalence.',fontsize=9)
        save(fig,'baseline_sensitivity_aligned_focus')
        pooled_mean=comparisons[(comparisons.baseline=='mean')&(comparisons.cohort=='pooled')&(comparisons.domain=='aligned')]
        result=dict(status='completed',n_quantitative=1200,n_aligned=int(coverage_frame.n_aligned.sum()),baseline_names=baselines,
                    cohorts=cohort_axis,classes=classes,primary_target='true class for both cached correct/error; Georgia E09770 remains in frozen true-target stratum',
                    coverage=coverage,pooled_mean_aligned_comparisons=pooled_mean.to_dict('records'),
                    pooled_fixed_window_results=window_frame[window_frame.cohort.eq('pooled')].to_dict('records'),
                    baseline_sensitivity=sensitivity.to_dict('records'),baseline_window_direction=window_sensitivity.to_dict('records'),
                    definitions=dict(clock_normalization='For each record and baseline, sum pointwise abs IG in each 12x100 lead-by-50ms cell, divide by the whole record total pointwise abs IG. Equal record mean within cohort/class/status; pooled equal 1/3 cohort means.',
                                     aligned_normalization='Reuse prior complete anchors and QC; sample lags -100..199 at500Hz =>[-200,400)ms. Average pointwise abs IG across complete beats within record, normalize the resulting12x300 matrix by its own total. Signed map uses signed beat mean divided by the same absolute denominator.',
                                     aligned_raw='Per-record beat mean raw IG and mean abs IG in original log-odds attribution units are retained separately.',
                                     whole_record_ratio='Aligned beat-mean pointwise abs IG *2500 / total whole-record abs IG; sum across leads to compare with full-record mean temporal absolute attribution.',
                                     average='Record-weighted within each cohort/class/status; pooled equal institution weight even when QC counts differ; same record set and anchors for both baselines.',
                                     heatmap='Clock50ms cells; aligned20ms cells sum10native2ms samples. Separate correct/error-shared scale and symmetric correct-minus-error scale. Signed means supplementary.',
                                     temporal_overlap='sum min(correct time-profile,error time-profile), both unit mass; equals1-totalvariation. Lead/time joint overlap is separate.',
                                     strongest100ms='Max sum in100ms of group-average temporal absolute profile; native2ms grid aligned,50ms grid clock; earliest tie. Selected window descriptive, no CI claimed.',
                                     fixed_windows='[-200,-60),[-60,60),[60,200),[200,400)ms widths140,120,140,200. Half-open sample support; aligned300samples each2ms.',
                                     bootstrap=f'{bootstrap} cohort-wide group multinomial resamples seed{seed}; same patient multiplicities applied jointly across all strata and baselines; pooled replicate is equal mean of three independently resampled cohorts. CI pointwise/nominal95%, no multiplicity adjustment.',
                                     limits='Exploratory unvalidated waveform-deflection anchors, not P/QRS/ST/T boundaries. QC selection especially reduces ChapmanCD. Averaging can hide individual heterogeneity. Temporal similarity does not imply identical lead use, clinical mechanism, causal feature validity or model equivalence. Absolute clock time cannot align physiological phase.'),
                    arrays=dict(average_maps_axes='baseline,cohort,class,status,lead,time; baseline mean/zero, cohort test/chapman_shaoxing/georgia/pooled, status correct/error',
                                per_record_axes='baseline,record,lead,time; failed aligned maps NaN; group bootstrap counts stored in original draw order',
                                bootstrap_temporal_profiles_axes='baseline,cohort,class,status,replicate,time; float32 saved; calculations performed float64'))
        (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        lines=['# Average true-class input IG: correct vs incorrect ECGs','',
               'This report reuses frozen input IG, all 1,200 balanced quantitative records, and the prior saved waveform detector/anchors. No inference, new detector, training or new example selection.', '',
               '## Primary comparison and plots','',
               '- [Aligned absolute-focus averages: correct / error / difference](figures/pooled_aligned_absolute_averages.png)',
               '- [Aligned time profiles with pointwise CIs](figures/pooled_aligned_correct_error_profiles.png)',
               '- [Fixed relative-window differences with CIs](figures/fixed_window_correct_minus_error.png)',
               '- [Clock-time absolute averages](figures/pooled_clock_absolute_averages.png)',
               '- [Aligned signed averages](figures/pooled_aligned_signed_averages.png)',
               '- [Clock-time signed averages](figures/pooled_clock_signed_averages.png)',
               '- [Baseline sensitivity](figures/baseline_sensitivity_aligned_focus.png)','',
               '| Class | Correct/error temporal overlap | Spearman | Strongest100ms correct | Strongest100ms error | Jointlead/time overlap |',
               '|---|---:|---:|---|---|---:|']
        for r in pooled_mean.itertuples():lines.append(f'|{r.true_class}|{r.temporal_overlap:.4f}|{r.temporal_spearman:.4f}|[{r.correct_strongest100ms_start},{r.correct_strongest100ms_end})ms|[{r.error_strongest100ms_start},{r.error_strongest100ms_end})ms|{r.joint_lead_time_overlap:.4f}|')
        lines+=['','Focus is defined by pointwise absolute IG, avoiding signed cancellation. A high temporal overlap means the mean distributions share time support; it does not imply identical signs, leads, individual examples, or clinical mechanisms. Strongest windows are selected from group means and reported descriptively; the confidence intervals apply to prespecified windows and profile points, not selected peak locations.', '',
                '## Weighting, domains and uncertainty','',
                'Clock maps: each ECG is normalized by its total pointwise |IG| across all12leads×5seconds, then averaged with equal record weight within institution/class/correctness. Clock cells are50ms. Comparing absolute seconds across recordings does not align cardiac phase.', '',
                'Aligned maps: use exactly the prior QC-passing records and saved complete beat anchors, with original complete-window filtering retained conservatively. Drop the prior +400ms endpoint, giving300 native2ms samples on[-200,400)ms. Average pointwise |IG| over beats within each record, then normalize the resulting12×300 matrix by its own total. Signed averages use the same absolute denominator. Heatmaps sum10points into20ms cells; arrays retain2ms resolution.', '',
                'Pooled means are the equal1/3 average of the three institution means, including every bootstrap draw. They are not the concatenated1163-record mean. Source per-record raw maps, normalized maps and full-record-amplitude ratios are retained separately to expose the effect of shape normalization.', '',
                f'Alignment includes {int(coverage_frame.n_aligned.sum())}/1200 records. Means are record-weighted; bootstrap resamples whole patient/group IDs within each institution (383/400/400 distinct groups from all400 original records), with the same multiplicities across all classes, statuses and baselines. CIs condition on this fixed model, sample and detector; they are nominal pointwise95%, not simultaneous bands, with no multiple-comparison adjustment.', '',
                'Fixedwindows have unequal durations140/120/140/200ms. Correct-minus-error mass is compared within each window; duration-adjusted enrichment is also in fixed_window_comparisons.csv. Do not infer that a wider window is more concentrated simply because its mass is larger.', '',
                '## Institution-specific maps','']
        for c in cohorts:lines.append(f'- {names[c]}: [clock](figures/{c}_clock_absolute_averages.png), [aligned](figures/{c}_aligned_absolute_averages.png)')
        lines+=['','## Baseline sensitivity and caveats','',
                'The zero baseline uses the same records, anchors, normalization, pooling and bootstrap draws. baseline_sensitivity.csv compares mean/zero shapes; baseline_window_direction.csv reports whether correct-minus-error fixed-window differences have the same sign. All baseline-specific means and CIs are in the main CSVs. Similarity is descriptive rather than an equivalence test.', '',
                'The waveform detector is an unvalidated heuristic; labels such as QRS/ST/T are not used. Chapman CD has35/50 correct and36/50 error records passing QC; other strata and reasons are in coverage.csv and the previous task_analysis_v1 report. Algorithm exclusions need not be clinically invalid ECGs. Shape normalization removes overall attribution magnitude, and a common deflection-centered peak can drive high similarity. Per-record heterogeneity can disappear in an average.', '',
                'Frozen true-target correctness labels are retained, including the known Georgia E09770 precision change. Five original doubled-node completeness failures remain documented; all requested primary maps passed. No audit flags are reclassified.', '',
                '## Reproduce and data','',
                f'`REPORT_MODE=full-ig-average-report BOOTSTRAP=1000 SEED=20261208 bash attribution_overlap/render_full_ig.sh {run} NEW_REPORT_NAME`', '',
                'One CPU, zero GPU. Log includes exact command, versions, source/input hashes, start/end, progress and exit. Original242files, prior117files, and task_analysis_v1 inventory are verified before and after. This report has its own source snapshot and manifest.', '',
                'average_maps.npz axes:baseline×cohort×class×status×lead×time. Status is correct/error, cohorts include equal-weight pooled last. per_record_*.npz contains inputs to averages and group bootstrap draws; aligned failures are NaN, not zeros. bootstrap_temporal_profiles.npz stores actual draws. summary.json gives all units and axes.','']
        (out/'REPORT.md').write_text('\n'.join(lines))
        verify()
        if sha(source)!=source_sha:raise ValueError('Source changed during run')
        status.update(status='completed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_status=0,
                      figures_png=len(list(figures.glob('*.png'))),figures_pdf=len(list(figures.glob('*.pdf'))),frozen_files_verified=sum(len(m['files']) for _,_,_,m in frozen_inputs))
        write_status();log.info('AVERAGE_REPORT_COMPLETE figures=%s out=%s',status['figures_png'],out);handler.flush()
        inventory={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='report_manifest.json'}
        (out/'report_manifest.json').write_text(json.dumps(dict(files=inventory,input_manifests=status['input_manifests']),indent=2)+'\n')
        return result
    except BaseException:
        status.update(status='failed',finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_status=1,error=traceback.format_exc());write_status();log.exception('AVERAGE_REPORT_FAILED');raise


def report_internal_ig_examples(run, report_name='cd_examples_v1', class_names=('CD',), split_stages=False,
                                combined_sheet=False):
    """Plot fixed PTB correct/error examples at both boundaries; no inference."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    run = Path(run).expanduser().resolve()
    if Path(report_name).name != report_name or report_name in ('', '.', '..'):
        raise ValueError('Report name must be a new single directory component')
    out = run / report_name
    out.mkdir(exist_ok=False)
    source = Path(__file__).resolve()
    wrapper = source.parent / 'render_full_ig.sh'
    def sha(path):
        value = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                value.update(block)
        return value.hexdigest()
    def write(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + '\n')
    manifest = json.loads((run / 'manifest.json').read_text())
    manifest_sha = sha(run / 'manifest.json')
    status = dict(status='running', started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  command=shlex.join(sys.argv), source_sha256=sha(source), input_manifest_sha256=manifest_sha,
                  cpu=1, gpu=0, job_id=None, class_names=list(class_names), split_stages=split_stages,
                  combined_sheet=combined_sheet,
                  environment=dict(python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__))
    write('status.json', status)
    log = logging.getLogger('internal_ig_examples'); log.setLevel(logging.INFO)
    handler = logging.FileHandler(out / 'execution.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler); log.addHandler(logging.StreamHandler(sys.stdout))
    def verify():
        for name, entry in manifest['files'].items():
            path = run / name
            if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
                raise ValueError('Frozen input changed: ' + name)
        if sha(run / 'manifest.json') != manifest_sha:
            raise ValueError('Frozen input manifest changed')
        log.info('Verified %d frozen files', len(manifest['files']))
    try:
        verify()
        shutil.copyfile(source, out / 'analyze_source.py')
        shutil.copyfile(wrapper, out / 'render_full_ig.sh')
        with (run / 'fixed_examples.csv').open(newline='') as stream:
            fixed = [row for row in csv.DictReader(stream) if row['cohort'] == 'test' and row['true_class'] in class_names]
        co = run / 'cohorts/test'
        with np.load(co / 'metadata.npz', allow_pickle=False) as z:
            meta = {k: z[k] for k in z.files}
        with np.load(co / 'predictions.npz', allow_pickle=False) as z:
            predictions = z['fp32_predicted_class'].copy()
        with np.load(co / 'temporal_profiles.npz', allow_pickle=False) as z:
            saved_profiles = z['profile'].copy()
        bi = list(meta['baseline_names']).index('mean')
        classes = list(meta['class_names'])
        if not class_names or len(set(class_names)) != len(class_names) or any(c not in classes for c in class_names):
            raise ValueError('Expected distinct existing true classes')
        stages = ['transformer_input', 'patch_embedding']
        colors = {'transformer_input': '#d62728', 'patch_embedding': '#1f77b4'}
        light_colors = {'transformer_input': '#ef8fa5', 'patch_embedding': '#83b9e0'}
        linewidth = 2.8 if combined_sheet else 1.7
        labels = {'transformer_input': 'Transformer IG', 'patch_embedding': 'Patch IG'}
        examples = []; curves = []; rows = []; maximum_profile_difference = 0.0
        for target, state, correct in [(target, state, correct) for target in class_names
                                       for state, correct in [('correct', True), ('error', False)]]:
            target_index = classes.index(target)
            selected = [row for row in fixed if row['status'] == state and row['true_class'] == target]
            if len(selected) != 2 or {row['stage'] for row in selected} != set(stages):
                raise ValueError('Expected one fixed example per stage, class and correctness')
            identities = {(row['record_id'], int(row['record_axis_index'])) for row in selected}
            if len(identities) != 1:
                raise ValueError('Stage selections must use the same ECG')
            rid, ri = identities.pop()
            if str(meta['record_id'][ri]) != rid or meta['y'][ri] != target_index:
                raise ValueError('Example identity or true class mismatch')
            if bool(meta['cached_correct'][ri]) != correct or bool(predictions[ri] == target_index) != correct:
                raise ValueError('Cached/current prediction does not match example correctness')
            display = 'correct' if correct else 'incorrect'
            examples.append(dict(record_id=rid, record_axis_index=ri, true_class=target, status=display,
                                 cached_prediction=classes[int(meta['cached_predicted_class'][ri])],
                                 fp32_prediction=classes[int(predictions[ri])]))
            for stage in stages:
                raw = np.load(co / f'{stage}_ig.npy', mmap_mode='r')
                ig = np.asarray(raw[bi, ri], dtype=np.float64)
                if ig.shape != (256, 100) or not np.isfinite(ig).all():
                    raise ValueError('Invalid IG map')
                absolute = np.abs(ig).sum(axis=0); total = absolute.sum()
                if total <= 0:
                    raise ValueError('Cannot normalize zero attribution mass')
                profile = absolute / total
                si = list(meta['stage_names']).index(stage)
                difference = float(np.max(np.abs(profile - saved_profiles[si, bi, ri])))
                maximum_profile_difference = max(maximum_profile_difference, difference)
                if difference > 1e-7 or not np.isclose(profile.sum(), 1):
                    raise ValueError('Raw IG does not reproduce the saved patch profile')
                curve = dict(stage=stage, record_id=rid, true_class=target, status=display,
                             color=light_colors[stage] if combined_sheet and not correct else colors[stage],
                             linewidth_pt=linewidth,
                             marker='o' if correct else '^', linestyle='-' if correct else '--',
                             label=f'{labels[stage]} — {display}', profile=profile)
                curves.append(curve)
                for patch in range(100):
                    rows.append(dict(record_id=rid, status=display, true_class=target, stage=stage,
                                     baseline='mean', patch_index=patch, absolute_ig=float(absolute[patch]),
                                     signed_ig=float(ig[:, patch].sum()), absolute_ig_share_percent=float(100 * profile[patch])))
        with (out / 'patch_profiles.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write('selected_examples.json', examples)
        plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                             'savefig.facecolor': 'white'})
        markers = list(range(0, 100, 5)) + [99]
        from matplotlib.backends.backend_pdf import PdfPages
        combined = PdfPages(out / 'all_classes_split.pdf') if split_stages and not combined_sheet else None
        if combined_sheet:
            if not split_stages:
                raise ValueError('Combined sheet requires split stages')
            sheet, sheet_axes = plt.subplots(len(class_names), 2, figsize=(15, 17.5),
                                            squeeze=False, sharex=True, sharey='row')
            sheet.subplots_adjust(left=.075, right=.985, bottom=.075, top=.855, hspace=.46, wspace=.10)
        figure_names = []
        for row_index, target in enumerate(class_names):
            chosen = [e for e in examples if e['true_class'] == target]
            target_curves = [c for c in curves if c['true_class'] == target]
            if combined_sheet:
                fig, axes = sheet, sheet_axes[row_index]
            else:
                fig, axes = plt.subplots(1, 2 if split_stages else 1, figsize=(14, 6.4) if split_stages else (13, 6.8),
                                         squeeze=False, sharex=True, sharey=True)
                axes = axes.ravel()
                fig.subplots_adjust(left=.07, right=.985, bottom=.18, top=.76 if split_stages else .72, wspace=.12)
            panels = [(axes[i], [c for c in target_curves if c['stage'] == stage])
                      for i, stage in enumerate(stages)] if split_stages else [(axes[0], target_curves)]
            for ax, panel_curves in panels:
                for curve in panel_curves:
                    ax.plot(np.arange(100), 100 * curve['profile'], color=curve['color'],
                            marker=curve['marker'], linestyle=curve['linestyle'], linewidth=curve['linewidth_pt'],
                            markersize=6 if combined_sheet else 5.5, markerfacecolor='white',
                            markeredgewidth=1.5 if combined_sheet else 1.3,
                            markevery=markers, label=curve['status'].capitalize() if split_stages else curve['label'])
                ax.set(xlabel='Patch index (0–99)' if not combined_sheet or row_index == len(class_names)-1 else '', xlim=(0, 99))
                ax.tick_params(axis='x', labelbottom=True)
                ax.set_ylim(bottom=0); ax.set_xticks([0, 20, 40, 60, 80, 99] if split_stages else [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99])
                ax.grid(axis='y', color='#e2e6eb', linewidth=.7); ax.set_axisbelow(True)
                if split_stages and not combined_sheet:
                    stage = panel_curves[0]['stage']
                    ax.set_title(labels[stage], color=colors[stage], fontsize=14, pad=43)
                    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.01),
                              frameon=False, handlelength=3, columnspacing=2)
                elif not combined_sheet:
                    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.015), frameon=False,
                              columnspacing=3, handlelength=3)
                if len(ax.lines) != len(panel_curves) or any(line.get_color() != curve['color'] or line.get_marker() != curve['marker']
                                                           or line.get_linewidth() != curve['linewidth_pt']
                                                           for line, curve in zip(ax.lines, panel_curves)):
                    raise ValueError('Figure does not implement requested curve styling')
            axes[0].set_ylabel('Absolute IG share (%)')
            if combined_sheet:
                axes[0].set_title(target, loc='left', fontsize=15, fontweight='bold', pad=12)
                axes[1].set_title(f"Correct: {chosen[0]['record_id'].split('/')[-1]} ({target})   |   "
                                  f"Incorrect: {chosen[1]['record_id'].split('/')[-1]} ({chosen[1]['fp32_prediction']})",
                                  loc='left', fontsize=10.5, color='#39434d', pad=12)
                continue
            fig.suptitle(f'{target}: one correct and one incorrect example', fontsize=17, y=.975)
            fig.text(.5, .915, f"PTB-XL · Correct: {chosen[0]['record_id']} ({target} → {target})   |   "
                     f"Incorrect: {chosen[1]['record_id']} ({target} → {chosen[1]['fp32_prediction']})",
                     ha='center', fontsize=11, color='#39434d')
            fig.text(.5, .055, f'Target: {target} log-odds · Mean-ECG reference · Sum |IG| over 256 features; each curve sums to 100%.\n'
                     'Circles / solid: correct · Triangles / dashed: incorrect · Markers every 5 patches and at patch 99.',
                     ha='center', fontsize=10, color='#39434d', linespacing=1.6)
            stem = f'{target.lower()}_correct_incorrect_patch_ig' + ('_split' if split_stages else '')
            for ext in ('png', 'pdf'):
                fig.savefig(out / f'{stem}.{ext}', dpi=220)
            if combined is not None:
                combined.savefig(fig)
            figure_names.append(dict(true_class=target, stem=stem))
            plt.close(fig)
        if combined is not None:
            combined.close()
        if combined_sheet:
            sheet.suptitle('Patch-level IG: correct and incorrect ECG examples', fontsize=20, y=.978)
            sheet.text(.5, .951, 'PTB-XL · One fixed correct and one fixed incorrect example per class',
                       ha='center', fontsize=12, color='#39434d')
            for column, stage in enumerate(stages):
                position = sheet_axes[0, column].get_position()
                center = (position.x0 + position.x1) / 2
                sheet.text(center, .925, labels[stage], ha='center', fontsize=17, color=colors[stage], fontweight='bold')
                handles, legend_labels = sheet_axes[0, column].get_legend_handles_labels()
                sheet.legend(handles, legend_labels, ncol=2, loc='lower center', bbox_to_anchor=(center, .888),
                             frameon=False, handlelength=3.3, columnspacing=2.2, fontsize=12)
            sheet.text(.5, .027, 'Target: true-class log-odds · Mean-ECG reference · Each curve sums to 100% across 100 patches.\n'
                       'Circles / solid: correct · Triangles / dashed: incorrect · Same y-scale within each row; different rows may differ.',
                       ha='center', fontsize=10.5, color='#39434d', linespacing=1.6)
            stem = 'all_classes_patch_ig_comparison'
            for ext in ('png', 'pdf'):
                sheet.savefig(out / f'{stem}.{ext}', dpi=240)
            figure_names.append(dict(true_class='All four classes', stem=stem))
            plt.close(sheet)
        style = [{k: v for k, v in curve.items() if k != 'profile'} for curve in curves]
        write('plot_spec.json', dict(curves=style, marker_patch_indices=markers,
                                    normalization='100 * sum_feature(abs(IG)) / sum_feature_patch(abs(IG))',
                                    selection='Existing fixed PTB-XL correct/error examples at both stages; no selection by curve appearance',
                                    baseline='induced mean ECG', target='true-class log odds',
                                    class_names=list(class_names), split_stages=split_stages, combined_sheet=combined_sheet,
                                    layout_rows=len(class_names) if combined_sheet else 1,
                                    layout_columns=2 if split_stages else 1, linewidth_pt=linewidth,
                                    left_panel='transformer_input' if split_stages else 'all curves',
                                    right_panel='patch_embedding' if split_stages else None,
                                    shared_y_scale_within_figure=True, figures=figure_names,
                                    max_difference_from_saved_profile=maximum_profile_difference))
        mode = 'internal-ig-class-sheet' if combined_sheet else 'internal-ig-class-examples' if split_stages else 'internal-ig-cd-examples'
        report = ['# Fixed correct/incorrect examples: internal patch IG', '',
                  'One correct and one incorrect example per true class are reused from the existing fixed PTB-XL test selections. The target is the true-class log-odds for both records. These are individual examples, without averaging, new inference, gradient computation or selection by curve appearance.', '',
                  ('Transformer-input IG uses red for correct and pink for incorrect; patch-embedding IG uses blue for correct and light blue for incorrect. Lines are 2.8 pt (previously 1.7 pt). Four class rows and two representation columns form one figure. ' if combined_sheet else 'Transformer-input IG is red; patch-embedding IG is blue. ')
                  + 'Correct uses circles and solid lines; incorrect uses triangles and dashed lines. '
                  + ('Transformer IG is on the left and Patch IG on the right; both panels share the same y-axis scale within each class figure. Different classes may use different y-axis maxima. ' if split_stages else '')
                  + 'All 100 patch values are connected without smoothing; markers appear every five patches and at patch 99. Each curve is the per-patch sum of absolute IG over 256 features, independently normalized to 100% across patches. Signed values are retained in the CSV.', '',
                  '[Plot data](patch_profiles.csv) · [Selected records](selected_examples.json)' + (' · [All four classes, four-page PDF](all_classes_split.pdf)' if split_stages and not combined_sheet else ''), '',
                  '| True class | Correct record / prediction | Incorrect record / prediction |',
                  '|---|---|---|']
        for target in class_names:
            a, b = [e for e in examples if e['true_class'] == target]
            report.append(f"| {target} | {a['record_id']} / {a['fp32_prediction']} | {b['record_id']} / {b['fp32_prediction']} |")
        for item in figure_names:
            report += ['', f"## {item['true_class']}", '', f"![{item['true_class']} comparison]({item['stem']}.png)", '', f"[PDF export]({item['stem']}.pdf)"]
        report += ['', 'These illustrative records do not establish population differences. The references and representation boundaries are those in the parent internal-IG report. Token positions are not aligned cardiac phases; Transformer-input vectors already mix patch context.', '',
                  'Reproduce from hypo1_ablation with one CPU and no GPU, choosing a new output name:', '',
                  '```bash', 'REPORT_PYTHON=/private/tmp/ecg-attention-venv/bin/python \\',
                  f'REPORT_MODE={mode} BOOTSTRAP=0 \\',
                  '  bash attribution_overlap/render_full_ig.sh \\',
                  '  attribution_overlap/runs/main_v2_internal_ig_v1 ' + ('class_examples_sheet_REPRO' if combined_sheet else 'class_examples_split_REPRO' if split_stages else 'cd_examples_REPRO'), '```', '',
                  'The wrapper logs command, environment, hashes, start/end and exit. The bootstrap/seed wrapper options are unused because this is a fixed-example plot. All 295 original manifest files are checked before and after; this extension has its own source snapshot, status and manifest. Raw-map reductions are checked against saved patch profiles; curve colors and marker shapes are checked against the requested encoding.', '']
        (out / 'REPORT.md').write_text('\n'.join(report))
        verify()
        if sha(source) != status['source_sha256']:
            raise ValueError('Plotting source changed during execution')
        status.update(status='completed', finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                      exit_status=0, examples=len(examples), curves=len(curves), figures_png=len(figure_names),
                      figures_pdf=len(figure_names), combined_pdf_pages=1 if combined_sheet else len(figure_names) if split_stages else 0,
                      frozen_files_verified=len(manifest['files']))
        write('status.json', status)
        log.info('INTERNAL_EXAMPLES_COMPLETE classes=%s max_profile_difference=%g output=%s', list(class_names), maximum_profile_difference, out)
        handler.flush(); handler.close(); log.removeHandler(handler)
        inventory = {str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=sha(p))
                     for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'report_manifest.json'}
        write('report_manifest.json', dict(files=inventory, input_manifest_sha256=manifest_sha))
    except BaseException:
        status.update(status='failed', finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                      exit_status=1, error=traceback.format_exc())
        write('status.json', status); log.exception('INTERNAL_EXAMPLES_FAILED'); raise


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('internal-ig-cd-examples', 'internal-ig-class-examples', 'internal-ig-class-sheet'):
    parser = argparse.ArgumentParser(description='Plot fixed correct/incorrect examples at both internal IG boundaries.')
    parser.add_argument('command', choices=['internal-ig-cd-examples', 'internal-ig-class-examples', 'internal-ig-class-sheet'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report-name', default=None)
    parser.add_argument('--bootstrap', type=int, default=0, help='Unused; compatibility with saved-report wrapper')
    parser.add_argument('--seed', type=int, default=20261208, help='Unused; fixed saved examples are reused')
    args = parser.parse_args()
    sheet = args.command == 'internal-ig-class-sheet'
    split = args.command != 'internal-ig-cd-examples'
    report_internal_ig_examples(args.output, args.report_name or ('class_examples_sheet_v1' if sheet else 'class_examples_split_v1' if split else 'cd_examples_v1'),
                               class_names=('Normal', 'CD', 'STTC', 'HYP') if split else ('CD',),
                               split_stages=split, combined_sheet=sheet)
    sys.exit(0)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'full-ig-average-report':
    parser=argparse.ArgumentParser(description='Average saved true-target IG maps for correct and incorrect ECGs.')
    parser.add_argument('command',choices=['full-ig-average-report'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report-name',default='average_correct_error_v1')
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20261208)
    args=parser.parse_args();report_average_correct_error_ig(args.output,args.report_name,args.bootstrap,args.seed);sys.exit(0)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'full-ig-task-report':
    parser = argparse.ArgumentParser(description='Task-wise interpretation of frozen input IG, including exploratory waveform alignment.')
    parser.add_argument('command', choices=['full-ig-task-report'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report-name', default='task_analysis_v1')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args()
    report_full_ig_tasks(args.output, args.report_name, args.bootstrap, args.seed)
    sys.exit(0)


# Saved full-model interpretation runs without Torch or checkpoint loading.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'full-ig-report':
    parser = argparse.ArgumentParser(description='Visualize and summarize saved full-model input IG.')
    parser.add_argument('command', choices=['full-ig-report'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report-name', default='interpretation_v1')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args()
    report_full_input_ig(args.output, args.report_name, args.bootstrap, args.seed)
    sys.exit(0)


# Lightweight saved attribution visualization: no Torch/SciPy or model inference.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'plot-attribution':
    parser = argparse.ArgumentParser(description='Visualize fixed saved lead-by-patch attribution examples.')
    parser.add_argument('command', choices=['plot-attribution'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', choices=['test', 'chapman_shaoxing', 'georgia'], default='test')
    args = parser.parse_args()
    plot_saved_attribution_overlap(args.output, args.cohort)
    sys.exit(0)


# Lightweight saved-array statistics: branch before importing Torch/SciPy.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'correlate':
    parser = argparse.ArgumentParser(description='Per-ECG timestamp/patch Pearson and Spearman from saved mean-baseline IG.')
    parser.add_argument('command', choices=['correlate'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args()
    correlate_saved_timestamps(args.output, args.bootstrap, args.seed)
    sys.exit(0)


# Lightweight presentation replay: no Torch, checkpoint, inference, or bootstrap needed.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'plot-curves':
    parser = argparse.ArgumentParser(description='Render existing occlusion CSV with explicit model names.')
    parser.add_argument('command', choices=['plot-curves'])
    parser.add_argument('--output', type=Path, required=True, help='Existing run directory containing curves.csv')
    parser.add_argument('--cnn-benchmark', action='store_true', help='Show only CNN predictions under CNN-ranked and Transformer-ranked masking')
    args = parser.parse_args()
    with (args.output / 'curves.csv').open(newline='') as source:
        saved_rows = list(csv.DictReader(source))
    if args.cnn_benchmark:
        for cohort in sorted({r['cohort'] for r in saved_rows}):
            plot_occlusion_curves(saved_rows, args.output / 'figures', stem=f'cnn_region_benchmark_{cohort}',
                                  cohort=cohort, recipient='C', selectors=('C', 'T'))
    else:
        plot_occlusion_curves(saved_rows, args.output / 'figures', stem='reciprocal_occlusion_full_names')
        plot_occlusion_curves(saved_rows, args.output / 'figures', stem='reciprocal_occlusion_ptb_cnn_full_names',
                              cohort='test', recipient='C')
    print('Rendered existing class-balanced interpolation/probability means; no model inference or statistics recomputed.')
    sys.exit(0)

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy.stats import rankdata
from model import train
from model.common import protocol as h
import reproduce

CLASSES = list(h.CLASSES)
COHORTS = list(h.COHORTS)
MODELS = {'C': 'main_v2_no_transformer_fusion', 'T': 'main_v2_no_cnn_fusion'}
HASHES = {'C': '13e879b029a335ee0ef2fd387dedb1b66af708c9ba560278a2a578782bc7d092',
          'T': '70ff8952449cef1e29e89a17b03348110d6bd2c109e2cbfe86648a0dacdd864e'}
LOG = logging.getLogger('attribution_overlap')

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def nullable(value):
    return float(value) if np.isfinite(value) else None

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + '\n')

def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def score(logits, targets):
    selected = logits.gather(1, targets[:, None]).squeeze(1)
    other = logits.masked_fill(torch.nn.functional.one_hot(targets, logits.shape[1]).bool(), -torch.inf)
    return selected - torch.logsumexp(other, dim=1)


INTERNAL_IG_STAGES = ('patch_embedding', 'transformer_input')


class InternalIGContinuation(torch.nn.Module):
    """Frozen model continuation from one [B,100,256] patch-token boundary."""

    def __init__(self, model, stage):
        super().__init__()
        require(stage in INTERNAL_IG_STAGES, 'Unknown internal IG stage')
        self.model, self.stage = model, stage

    def forward(self, representation):
        self.model._check_patch_features(representation)
        if self.stage == 'patch_embedding':
            representation = self.model.fuse_patches(self.model.position_patches(representation))
        tokens = self.model.encode_tokens(representation)
        pooled = torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1)
        return self.model.head(pooled)


def internal_ig_representations(model, x):
    """A is post Conv/LN/GELU, pre PE; B is post CNN/SE, pre fixed CLS."""
    a = model.encode_patches(x)
    b = model.fuse_patches(model.position_patches(a))
    model._check_patch_features(a)
    model._check_patch_features(b)
    return dict(patch_embedding=a, transformer_input=b)


def internal_ig_select(saved, cohort, seed, pilot_only=False, all_correct=False):
    """Reuse quantitative membership; pilot takes one first-hash record per stratum."""
    eligible = np.flatnonzero(saved['quantitative'])
    y, predicted = saved['y'], saved['cached_predicted_class']
    if all_correct:
        require(np.all(predicted[eligible] == y[eligible]), 'All-correct input includes an incorrect record')
        if not pilot_only:
            return eligible
        selected = []
        for cls in range(4):
            rows = eligible[y[eligible] == cls]
            require(len(rows) >= 2, f'{cohort}: too few correct records for class {cls}')
            selected.extend(rows[hash_order(saved['record_id'][rows], seed, cohort)[:2]])
        return np.array(sorted(selected), dtype=np.int64)
    selected = []
    for cls in range(4):
        for correct in (True, False):
            rows = eligible[(y[eligible] == cls) & ((predicted[eligible] == y[eligible]) == correct)]
            require(len(rows) == 50, f'{cohort}: expected original 50 quantitative records per stratum')
            order = hash_order(saved['record_id'][rows], seed, cohort)
            selected.extend(rows[order[:1] if pilot_only else order].tolist())
    return np.array(sorted(selected), dtype=np.int64)


def internal_ig_patch_components(attributions):
    """Reduce feature rows only, after absolute/positive/negative at each cell.

    Accept NumPy arrays ending in [256,100]. Signed raw cells remain available.
    """
    values = np.asarray(attributions)
    require(values.shape[-2:] == (256, 100), 'Expected feature-by-patch internal IG')
    return dict(signed=values.sum(-2), absolute=np.abs(values).sum(-2),
                positive=np.maximum(values, 0).sum(-2), negative=np.minimum(values, 0).sum(-2))

def integrated_gradients(model, x, baseline, targets, steps=128, internal_batch=64):
    """Gauss–Legendre path integral; fixed detached baseline and target for each record."""
    x, baseline = x.detach(), baseline.detach()
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    # alpha=t^3 is the same line integral with quadrature concentrated near
    # the baseline, important for bias-free patch Conv + LayerNorm near zero.
    t = (nodes + 1) / 2
    nodes = torch.as_tensor(t ** 3, dtype=x.dtype, device=x.device)
    weights = torch.as_tensor(weights / 2 * 3 * t ** 2, dtype=x.dtype, device=x.device)
    delta = x - baseline
    total = torch.zeros_like(x)
    chunk = max(1, internal_batch // len(x))
    with torch.enable_grad():
        for start in range(0, steps, chunk):
            ns = nodes[start:start+chunk]
            shape = (len(ns),) + (1,) * x.ndim
            points = (baseline[None] + ns.reshape(shape) * delta[None]).reshape((-1,) + x.shape[1:]).requires_grad_(True)
            value = score(model(points), targets.repeat(len(ns)))
            grad, = torch.autograd.grad(value.sum(), points)
            grad = grad.reshape((len(ns),) + x.shape)
            total += (grad * weights[start:start+chunk].reshape(shape)).sum(0)
    return delta * total

def infer(model, x, internal_batch=64):
    with torch.no_grad():
        return torch.cat([model(part) for part in x.split(internal_batch)])

def adaptive_ig(model, x, baseline, targets, args):
    with torch.no_grad():
        delta = score(model(x), targets) - score(model(baseline), targets)
    tolerance = args.atol + args.rtol * delta.abs()
    attr = integrated_gradients(model, x, baseline, targets, args.steps, args.internal_batch)
    steps = torch.full((len(x),), args.steps, dtype=torch.int64, device=x.device)
    error = (attr.flatten(1).sum(1) - delta).abs()
    nsteps = args.steps
    while nsteps < args.max_steps and bool((error > tolerance).any()):
        nsteps = min(nsteps * 2, args.max_steps)
        bad = torch.where(error > tolerance)[0]
        LOG.info('IG_RETRY context=%s records=%s nodes=%d previous_max_error=%.7g',
                 getattr(args, 'retry_context', 'unspecified'), bad.cpu().tolist(), nsteps,
                 float(error[bad].max()))
        attr[bad] = integrated_gradients(model, x[bad], baseline[bad], targets[bad], nsteps, args.internal_batch)
        steps[bad] = nsteps
        error[bad] = (attr[bad].flatten(1).sum(1) - delta[bad]).abs()
    require(bool(torch.isfinite(attr).all()), 'Nonfinite attribution')
    return attr, error, tolerance, steps, delta

def similarities(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.ndim == 2, 'Similarity requires aligned N by D arrays')
    ar, br = rankdata(a, axis=1), rankdata(b, axis=1)
    ar -= ar.mean(1, keepdims=True)
    br -= br.mean(1, keepdims=True)
    den = np.linalg.norm(ar, axis=1) * np.linalg.norm(br, axis=1)
    rho = np.divide((ar*br).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide((a*b).sum(1), norm, out=np.full(len(a), np.nan), where=(norm > 0) & (den > 0))
    result = {'spearman':rho, 'cosine':cosine}
    for name, fraction in [('top10', .1), ('top20', .2)]:
        k = max(1, int(round(a.shape[1]*fraction)))
        overlap = np.full(len(a), np.nan)
        for i in np.flatnonzero(den > 0):
            # Stable feature-index tie breaking; undefined constant maps are excluded.
            ai, bi = np.argsort(-a[i], kind='stable')[:k], np.argsort(-b[i], kind='stable')[:k]
            overlap[i] = len(np.intersect1d(ai, bi)) / k
        result[name] = overlap
    return result

def replace_regions(x, selected, method, baseline):
    x, baseline = np.asarray(x), np.asarray(baseline)
    selected = np.asarray(selected, dtype=bool)
    require(x.ndim == 2 and x.shape == baseline.shape and x.shape[1] == 25*len(selected), 'Bad replacement shape')
    changed = x.copy()
    mask = np.repeat(selected, 25)
    if method == 'baseline':
        changed[:, mask] = baseline[:, mask]
    elif method == 'interpolate':
        edges = np.diff(np.r_[False, mask, False].astype(np.int8))
        for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if lo == 0 and hi == x.shape[1]:
                changed[:] = baseline
            elif lo == 0:
                changed[:, :hi] = x[:, hi:hi+1]
            elif hi == x.shape[1]:
                changed[:, lo:] = x[:, lo-1:lo]
            else:
                alpha = np.arange(1, hi-lo+1, dtype=np.float32) / (hi-lo+1)
                changed[:, lo:hi] = x[:, lo-1:lo]*(1-alpha) + x[:, hi:hi+1]*alpha
    else:
        raise ValueError(method)
    return changed

def hash_order(ids, seed, prefix):
    return sorted(range(len(ids)), key=lambda i: hashlib.sha256(f'{seed}:{prefix}:{ids[i]}'.encode()).digest())

def select_records(cache, cohort, per_class, seed):
    chosen = []
    for cls in range(4):
        eligible = np.flatnonzero(cache['primary'] & (cache['y'] == cls))
        order = hash_order(cache['record_id'][eligible], seed, cohort)
        chosen.extend(eligible[order[:per_class]].tolist())
    return np.array(chosen, dtype=np.int64)

def configure(args):
    h.seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    for backend in ('flash', 'mem_efficient', 'math', 'cudnn'):
        getattr(torch.backends.cuda, 'enable_' + backend + '_sdp')(backend == 'math')
    torch.set_num_threads(args.threads)
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Use run.slurm deterministic environment')

def load_models(device):
    models, records = {}, {}
    for key, name in MODELS.items():
        run = ROOT / 'model/runs' / name / 'main_v2_ablation_v1_seed44'
        config = train.read_config(run / 'config.resolved.yaml')
        selection = h.read_json(run / 'selection.json')
        checkpoint = run / 'checkpoints/best.pt'
        require(h.sha256(checkpoint) == HASHES[key] == selection['best_checkpoint_sha256'], 'Wrong checkpoint '+key)
        state = h.load_checkpoint(checkpoint, 'cpu')
        require(state['run_fingerprint'] == selection['run_fingerprint'] and state['epoch'] == selection['best_epoch'], 'Wrong checkpoint metadata')
        model = train.build_model(config).to(device).eval()
        model.load_state_dict(state['model'], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        models[key] = model
        records[key] = {'run':run, 'config':config, 'selection':selection, 'sha256':HASHES[key]}
    return models, records

def get_cohort(cohort, args, metadata, data, external, records):
    caches = {}
    for key, entry in records.items():
        path = entry['run'] / 'evaluations/frozen_test/predictions' / (cohort+'_predictions.npz')
        with np.load(path, allow_pickle=False) as z:
            caches[key] = {name:z[name] for name in z.files}
        require(caches[key]['checkpoint_sha256'].item() == entry['sha256'], 'Cache checkpoint mismatch')
        require(caches[key]['run_fingerprint'].item() == entry['selection']['run_fingerprint'], 'Cache run mismatch')
    if cohort == 'test':
        dataset = h.load_split(args.data_dir, 'test', data['split_hashes']['test'])
        actual = {'record_id':metadata['test']['record_id'].astype(str), 'groups':metadata['test']['patient_id'].astype(str),
                  'primary':np.ones(len(dataset), dtype=bool), 'y':dataset.tensors[1].numpy()}
    else:
        entry = external[cohort]
        dataset = h.ExternalDataset(args.data_dir, entry['source'], entry['selected'])
        actual = {'record_id':entry['record_id'].astype(str), 'groups':entry['groups'].astype(str),
                  'primary':entry['primary'], 'y':np.array([r['y'] for r in entry['selected']])}
    for key in caches:
        for field in actual:
            require(np.array_equal(caches[key][field], actual[field]), f'Cohort/cache mismatch {key}/{cohort}/{field}')
    require(int(actual['primary'].sum()) == train.EXPECTED_PRIMARY[cohort], 'Unexpected primary cohort size')
    return dataset, caches

def gradient_checks(model, x, targets):
    x = x[:2].detach().requires_grad_(True)
    logits = model(x)
    grad, = torch.autograd.grad(score(logits, targets[:2]).sum(), x)
    repeated = x.detach().requires_grad_(True)
    g2, = torch.autograd.grad(score(model(repeated), targets[:2]).sum(), repeated)
    require(torch.equal(grad, g2), 'Nondeterministic gradient')
    single_grads = []
    for i in range(len(x)):
        xx = x[i:i+1].detach().requires_grad_(True)
        gg, = torch.autograd.grad(score(model(xx), targets[i:i+1]).sum(), xx)
        single_grads.append(gg)
    torch.testing.assert_close(grad, torch.cat(single_grads), atol=3e-5, rtol=3e-4)
    ordinary = infer(model, x.detach())
    torch.testing.assert_close(logits.detach(), ordinary, atol=3e-5, rtol=3e-4)
    # Small directional central differences; max pooling may be nonsmooth, so save errors.
    direction = grad[0:1] / grad[0:1].norm().clamp_min(1e-12)
    expected = float((grad[0:1]*direction).sum())
    diffs = []
    for eps in (1e-2, 1e-3, 1e-4):
        plus = score(infer(model, x[:1].detach()+eps*direction), targets[:1])
        minus = score(infer(model, x[:1].detach()-eps*direction), targets[:1])
        observed = float((plus-minus)/(2*eps))
        diffs.append({'epsilon':eps, 'expected':expected, 'observed':observed, 'absolute_error':abs(expected-observed)})
    require(min(d['absolute_error'] for d in diffs) <= .03*abs(expected)+.003, 'Input finite difference mismatch')
    return {'repeat_gradient_bitwise':True, 'batch_independence':True,
            'forward_max_abs_difference':float((logits.detach()-ordinary).abs().max()), 'directional_finite_difference':diffs}

def reference_sanity(models, records, x, y, ids, absolute, signed, references, args, co):
    """Fixed small audit: random parameters and real training-waveform IG references."""
    device = next(models['C'].parameters()).device
    selected = np.concatenate([np.flatnonzero(y==c)[:args.audit_per_class] for c in range(4)])
    xx = torch.as_tensor(x[selected],device=device)
    targets = torch.as_tensor(y[selected],device=device)
    mean = xx.mean(2,keepdim=True).expand_as(xx).detach()
    rows, control_maps, reference_maps = [], [], []
    for mi,(key,model) in enumerate(models.items()):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 700 + mi)
            randomized = train.build_model(records[key]['config']).to(device).eval()
        for p in randomized.parameters():
            p.requires_grad_(False)
        random_attr,random_error,random_tol,random_steps,_ = adaptive_ig(randomized,xx,mean,targets,args)
        random_abs = random_attr.abs().reshape(-1,12,100,25).sum(3).cpu().numpy()
        del randomized
        total = torch.zeros_like(xx)
        reference_errors = []
        for reference in references:
            baseline = torch.as_tensor(reference,device=device)[None].expand_as(xx)
            attr,err,tol,ns,_ = adaptive_ig(model,xx,baseline,targets,args)
            total += attr / len(references)
            reference_errors.append({'absolute_error':err.cpu().tolist(),'tolerance':tol.cpu().tolist(),'steps':ns.cpu().tolist()})
        expected_abs = total.abs().reshape(-1,12,100,25).sum(3).cpu().numpy()
        trained = absolute[0,mi,selected].reshape(len(selected),-1)
        random_sim = similarities(trained,random_abs.reshape(len(selected),-1))
        reference_sim = similarities(trained,expected_abs.reshape(len(selected),-1))
        trained_signed = signed[0,mi,selected].reshape(len(selected),-1)
        random_signed = random_attr.reshape(-1,12,100,25).sum(3).cpu().numpy().reshape(len(selected),-1)
        reference_signed = total.reshape(-1,12,100,25).sum(3).cpu().numpy().reshape(len(selected),-1)
        random_signed_cosine = similarities(trained_signed,random_signed)['cosine']
        reference_signed_cosine = similarities(trained_signed,reference_signed)['cosine']
        for j,index in enumerate(selected):
            rows.append({'model':key,'record_id':str(ids[index]),'true_class':int(y[index]),
                 'randomized_vs_trained_mean':{k:nullable(v[j]) for k,v in random_sim.items()},
                 'real_training_reference_vs_mean':{k:nullable(v[j]) for k,v in reference_sim.items()},
                 'randomized_signed_leadpatch_cosine':nullable(random_signed_cosine[j]),
                 'training_reference_signed_leadpatch_cosine':nullable(reference_signed_cosine[j]),
                 'randomized_completeness_error':float(random_error[j]),'randomized_tolerance':float(random_tol[j]),
                 'reference_completeness':[{'absolute_error':item['absolute_error'][j],'tolerance':item['tolerance'][j],'steps':item['steps'][j]} for item in reference_errors]})
        control_maps.append(random_abs)
        reference_maps.append(expected_abs)
    np.savez_compressed(co/'sanity_maps.npz',source_indices=selected,record_id=ids[selected],
          random_parameter_abs_patch=np.stack(control_maps),training_reference_abs_patch=np.stack(reference_maps))
    return {'records_per_model':len(selected),'randomization':'all parameters freshly initialized, same architecture, no training; compare to trained mean-baseline attribution',
            'training_references':'average signed IG across four fixed training ECGs (one/class) before absolute patch aggregation; common references for both models', 'rows':rows}

def occlusion(models, x, y, signed, absolute, ids, args):
    # Shape: [replacement, ordering, recipient, record, fraction].
    order_names = ['C_support','T_support','C_abs','T_abs','C_low','T_low','amplitude'] + [f'random_{i:02d}' for i in range(args.random_orders)]
    fractions = np.array([0,.05,.1,.2,.3,.4], dtype=np.float32)
    replacement_names = ['interpolate', 'baseline']
    n = len(x)
    margins = np.empty((2,len(order_names),2,n,len(fractions)), dtype=np.float32)
    probs = np.empty_like(margins)
    masks = np.empty((n,len(order_names),100), dtype=np.int16)
    device = next(models['C'].parameters()).device
    for i in range(n):
        cs, ts = signed[:,i].sum(1)
        ca, ta = absolute[:,i].sum(1)
        amplitude = np.abs(x[i] - x[i].mean(1,keepdims=True)).reshape(12,100,25).sum((0,2))
        rankings = [np.argsort(-cs,kind='stable'), np.argsort(-ts,kind='stable'),
                    np.argsort(-ca,kind='stable'), np.argsort(-ta,kind='stable'),
                    np.argsort(ca,kind='stable'), np.argsort(ta,kind='stable'), np.argsort(-amplitude,kind='stable')]
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{args.seed}:mask:{ids[i]}'.encode()).digest()[:8], 'little'))
        rankings += [rng.permutation(100) for _ in range(args.random_orders)]
        masks[i] = rankings
        baseline = np.broadcast_to(x[i].mean(1,keepdims=True), x[i].shape)
        for ri, replacement in enumerate(replacement_names):
            variants = []
            for order in rankings:
                for fraction in fractions:
                    selected = np.zeros(100, dtype=bool)
                    selected[order[:int(round(float(fraction)*100))]] = True
                    variants.append(replace_regions(x[i], selected, replacement, baseline))
            xx = torch.as_tensor(np.stack(variants), device=device)
            target = torch.full((len(xx),), int(y[i]), device=device, dtype=torch.int64)
            for mi, model in enumerate(models.values()):
                logits = infer(model, xx, args.internal_batch)
                margins[ri,:,mi,i] = score(logits,target).cpu().numpy().reshape(len(order_names),-1)
                probs[ri,:,mi,i] = logits.softmax(1).gather(1,target[:,None]).squeeze(1).cpu().numpy().reshape(len(order_names),-1)
        if (i+1) % 32 == 0 or i+1 == n:
            LOG.info('OCCLUSION progress=%d/%d', i+1,n)
    return {'occluded_margin':margins, 'occluded_probability':probs, 'mask_rankings':masks,
            'order_names':np.array(order_names), 'fractions':fractions, 'replacement_names':np.array(replacement_names)}

def full_ig_selection(cache, cohort, per_stratum, seed, showcase_source_indices, pilot_only=False):
    """Select before attribution; return source indices and masks on the selected axis."""
    ids = np.asarray(cache['record_id']).astype(str)
    y = np.asarray(cache['y'])
    primary = np.asarray(cache['primary'], dtype=bool)
    probabilities = np.asarray(cache['probabilities'])
    require(per_stratum > 0 and len(ids) == len(y) == len(primary), 'Bad full-IG sampling input')
    require(len(np.unique(ids)) == len(ids), 'Duplicate source record IDs')
    require(probabilities.shape == (len(ids), 4) and np.isfinite(probabilities).all(), 'Bad cached probabilities')
    require(np.isin(y, np.arange(4)).all(), 'Invalid class label')
    showcase = np.asarray(showcase_source_indices, dtype=np.int64)
    require(showcase.ndim == 1 and len(np.unique(showcase)) == len(showcase), 'Duplicate showcase indices')
    require(np.all((showcase >= 0) & (showcase < len(ids))), 'Showcase index out of bounds')
    require(primary[showcase].all(), 'Showcase must belong to primary analysis cohort')
    pred = probabilities.argmax(1)
    quantitative = []
    if not pilot_only:
        for cls in range(4):
            for correct in (True, False):
                eligible = np.flatnonzero(primary & (y == cls) & ((pred == y) == correct))
                order = hash_order(ids[eligible], seed, cohort)
                quantitative.extend(eligible[order[:per_stratum]].tolist())
    selected = np.array(sorted(set(quantitative) | set(showcase.tolist())), dtype=np.int64)
    quantitative_mask = np.isin(selected, quantitative)
    showcase_mask = np.isin(selected, showcase)
    target_requested = np.zeros((4, len(selected)), dtype=bool)
    target_requested[y[selected], np.arange(len(selected))] = True
    target_requested[pred[selected], np.arange(len(selected))] = True
    target_requested[:, showcase_mask] = True
    return selected, quantitative_mask, showcase_mask, target_requested


def full_ig_showcase(run_path, cohort, cache, checkpoint_sha256):
    """Verify and reuse the original eight Grad-CAM example IDs, never its maps."""
    run_path = Path(run_path).resolve()
    manifest_path = run_path / 'manifest.json'
    manifest = h.read_json(manifest_path)
    require(manifest.get('complete') is True, 'Showcase source is not completed')
    manifest_files = {item['path']: item for item in manifest['files']}
    require(len(manifest_files) == len(manifest['files']), 'Duplicate showcase manifest entries')
    checked = {'manifest.json': {'sha256': h.sha256(manifest_path), 'bytes': manifest_path.stat().st_size}}
    def verified(relative):
        path = run_path / relative
        expected = {key: manifest_files[relative][key] for key in ('sha256', 'bytes')}
        actual = {'sha256': h.sha256(path), 'bytes': path.stat().st_size}
        require(actual == expected, 'Showcase input manifest mismatch: ' + relative)
        checked[relative] = actual
        return path
    source_plan = h.read_json(verified('plan.json'))
    require(source_plan['checkpoint_sha256'] == checkpoint_sha256, 'Showcase model differs from full-IG model')
    with np.load(verified(f'results/{cohort}.npz'), allow_pickle=False) as z:
        source = {name: z[name] for name in ('record_id', 'groups', 'y_true', 'target_class',
                                            'probability_cached', 'original_index')}
    primary = np.flatnonzero(cache['primary'])
    require(np.array_equal(source['original_index'], primary), 'Showcase source primary index differs')
    for left, right in (('record_id', 'record_id'), ('groups', 'groups'), ('y_true', 'y'),
                        ('probability_cached', 'probabilities')):
        require(np.array_equal(source[left], cache[right][primary]), 'Showcase/cache mismatch: ' + left)
    require(np.array_equal(source['target_class'], cache['probabilities'][primary].argmax(1)), 'Showcase targets differ')
    with np.load(verified(f'examples/{cohort}.npz'), allow_pickle=False) as z:
        rows, x = z['row_indices'], z['x']
    expected = []
    for cls in range(4):
        for correct in (True, False):
            candidates = np.flatnonzero((source['y_true'] == cls) &
                                       ((source['target_class'] == source['y_true']) == correct))
            if len(candidates):
                expected.append(min(candidates, key=lambda i: hashlib.sha256(
                    f"{source_plan['args']['seed']}:{source['record_id'][i]}".encode()).digest()))
    require(set(rows.tolist()) == set(expected) and len(rows) == len(expected) == 8,
            'Expected original eight preselected showcase records per cohort')
    require(x.shape == (8, 12, 2500) and x.dtype == np.float32 and np.isfinite(x).all(), 'Bad showcase inputs')
    return primary[rows], x, {'run': str(run_path), 'files_verified': checked,
                              'original_selection_seed': source_plan['args']['seed']}


def prepare_correct_ig_inputs(args, output):
    """Extract every frozen-cache primary correct test record, with verified IDs/labels.

    Cached BF16 evaluation defines correctness; FP32 attribution predictions are
    independently recorded and sensitivity analysis can exclude any disagreement.
    """
    reference = ROOT / 'model/runs/main_v2/main_v2_valf1_earlystop_seed44'
    selection = h.read_json(reference / 'selection.json')
    config = train.read_config(ROOT / 'model/configs/best_hyperpara.yaml')
    metadata, data = train.verify_data(config, args.data_dir)
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir, label_dir=args.label_dir,
                                                  georgia_patient_map=None), data['stats_id'])
    # Reuse the frozen protocol and the completed session payload audit. Avoid
    # rescanning 15 GB before each computation; membership is checked below.
    write_json(output / 'data_verification.json', dict(
        status='frozen_metadata_verified', data=data,
        external_metadata={cohort:entry['metadata'] for cohort,entry in external.items()},
        scope='Frozen normalization/split/label metadata and per-record cache alignment; no repeated full waveform hash scan',
        decision='Direct computation from frozen data; prior full payload audit, when available, is retained separately in task logs'))
    source = output / 'correct_inputs'
    source.mkdir()
    coverage, provenance = [], {}
    records = {'full': dict(run=reference, selection=selection, sha256=selection['best_checkpoint_sha256'])}
    frozen_evaluation=h.read_json(reference/'evaluations/frozen_test/manifest.json')
    require(frozen_evaluation['status']=='completed' and
            frozen_evaluation['checkpoint_sha256']==selection['best_checkpoint_sha256'],
            'Frozen evaluation manifest mismatch')
    for cohort in args.cohorts:
        cache_path=reference/'evaluations/frozen_test/predictions'/f'{cohort}_predictions.npz'
        require(h.sha256(cache_path)==frozen_evaluation['cohorts'][cohort]['prediction_sha256'],
                'Frozen prediction bytes changed: '+cohort)
        dataset, caches = get_cohort(cohort, args, metadata, data, external, records)
        cache = caches['full']
        predicted = cache['probabilities'].argmax(1)
        selected = np.flatnonzero(cache['primary'] & (predicted == cache['y']))
        for cls in range(4):
            total = int((cache['primary'] & (cache['y'] == cls)).sum())
            rows = selected[cache['y'][selected] == cls]
            coverage.append(dict(cohort=cohort, true_class=CLASSES[cls], total_primary=total,
                correct_primary=len(rows), selected_correct=min(2,len(rows)) if args.pilot_only else len(rows),
                n_groups=len(np.unique(cache['groups'][rows])), accuracy=len(rows)/total))
        if args.pilot_only:
            selected = np.array(sorted(i for cls in range(4) for i in
                selected[cache['y'][selected] == cls][hash_order(cache['record_id'][selected[cache['y'][selected] == cls]],
                    args.seed,cohort)[:2]]),dtype=np.int64)
        x = np.stack([dataset[int(i)][0].numpy() for i in selected]).astype(np.float32,copy=False)
        y = cache['y'][selected].astype(np.int64)
        require(np.array_equal(y,np.array([int(dataset[int(i)][1]) for i in selected])), 'Correct input labels differ')
        co = source/'cohorts'/cohort
        co.mkdir(parents=True)
        np.savez_compressed(co/'selected_inputs.npz', x=x, y=y,
            record_id=cache['record_id'][selected].astype(str), groups=cache['groups'][selected].astype(str),
            cached_predicted_class=predicted[selected].astype(np.int64), source_indices=selected,
            quantitative=np.ones(len(selected),dtype=bool))
        cache_path=reference/'evaluations/frozen_test/predictions'/f'{cohort}_predictions.npz'
        provenance[cohort]=dict(prediction_cache=str(cache_path),sha256=h.sha256(cache_path),
            eligible_correct=int((cache['primary']&(predicted==cache['y'])).sum()),selected=len(selected))
        LOG.info('ALL_CORRECT_INPUT cohort=%s n=%d source=%s',cohort,len(selected),args.data_dir)
        del dataset,x
    write_csv(output/'coverage.csv',coverage)
    write_json(source/'plan.json',dict(checkpoint_sha256=selection['best_checkpoint_sha256'],
        frozen_evaluation_manifest_sha256=h.sha256(reference/'evaluations/frozen_test/manifest.json'),
        stats_id=data['stats_id'],cohorts=provenance,selection='all primary & cached argmax==true class; PTB fold10',
        pilot_only=args.pilot_only,started_at_utc=now()))
    write_json(source/'manifest.json',dict(files={str(p.relative_to(source)):dict(bytes=p.stat().st_size,sha256=h.sha256(p))
        for p in source.rglob('*') if p.is_file()}))
    return source


def internal_ig(args, output):
    """New hidden-space IG, using the frozen input-run quantitative ECG selection."""
    configure(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    device = torch.device(args.device)
    all_correct = args.command == 'cross-institution-ig'
    source_run = prepare_correct_ig_inputs(args,output) if all_correct else args.input_ig_run.resolve()
    source_manifest = h.read_json(source_run / 'manifest.json')
    verified_inputs = {}

    def verified(relative):
        path = source_run / relative
        entry = source_manifest['files'][relative]
        require(path.stat().st_size == entry['bytes'] and h.sha256(path) == entry['sha256'],
                'Frozen input hash mismatch: ' + relative)
        verified_inputs[relative] = entry
        return path

    previous_plan = h.read_json(verified('plan.json'))
    reference = ROOT / 'model/runs/main_v2/main_v2_valf1_earlystop_seed44'
    config_path, checkpoint = ROOT / 'model/configs/best_hyperpara.yaml', reference / 'checkpoints/best.pt'
    config, selection = train.read_config(config_path), h.read_json(reference / 'selection.json')
    expected_sha = '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7'
    require(selection['seed'] == 44 and selection['best_epoch'] == 11 and selection['model_id'] == 'main_v2',
            'Wrong internal IG frozen model selection')
    require(h.sha256(checkpoint) == selection['best_checkpoint_sha256'] == previous_plan['checkpoint_sha256'] == expected_sha,
            'Internal IG checkpoint differs from original input IG')
    source_paths = [Path(__file__), HERE / 'run.slurm', ROOT / 'tests/test_attribution_overlap.py',
                    config_path, reference / 'selection.json']
    if all_correct:
        source_paths.append(ROOT/'reproduce.py')
    wrapper_path = HERE / 'run_internal_ig.sh'
    if wrapper_path.exists():
        source_paths.append(wrapper_path)
    sources = {str(p.relative_to(ROOT)): h.sha256(p) for p in source_paths}
    sources.update(train.source_hashes(config))
    for name in sources:
        dest = output / 'source_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    plan = dict(started_at_utc=now(), command=shlex.join(sys.argv), args=vars(args), mode='internal_representation_ig',
        checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=expected_sha, selection=selection,
        input_run=str(source_run), input_manifest_sha256=h.sha256(source_run / 'manifest.json'), source_sha256=sources,
        boundaries=dict(patch_embedding='encode_patches: Conv25 stride25, LayerNorm, GELU; before positional addition',
                        transformer_input='fuse_patches(position_patches(encode_patches)): Conv7, BatchNorm, GELU, SE; before fixed CLS'),
        input_axes='native [record,100 patch positions,256 features]; saved/display [record,256 features,100 patch positions]',
        attribution_axes='[baseline(mean,zero),record,256 learned features,100 patch positions]',
        target='fixed true-class log odds z_y-logsumexp(z_other), including incorrect samples',
        baselines='Each raw ECG per-lead temporal mean (primary) or standardized zero (sensitivity) is passed through the frozen upstream network independently for each boundary. Hidden baselines are not zeroed directly.',
        path='Separate straight line in each hidden representation; downstream network includes all remaining computation. Fixed learned CLS is prepended unchanged; PE added exactly once.',
        quadrature='Gauss-Legendre t with alpha=t^3 and Jacobian3t^2; adaptive endpoint completeness, followed by independent doubled-node map audits',
        completeness_tolerance=f'{args.atol}+{args.rtol}*abs(endpoint true-class log-odds difference); residual and tolerance are in log-odds units',
        sampling='Exact original quantitative400/cohort (50 per true-class/cached-correctness); pilot uses first hash in each of8 strata/cohort; showcase-only extras excluded',
        doubled_node_audit='First two hash-selected quantitative records in each true-class/correctness stratum; pilot audits its one available record; both stages and baselines',
        precision='FP32 eval/frozen parameters, deterministic math attention, TF32 disabled',
        interpretation='Features are not leads. Token positions are 50ms apart; CNN/SE has nonlocal upstream context. Hidden paths differ across layers; sums explain the same endpoint difference but maps are not expected to agree.',
        environment=dict(python=sys.version, platform=platform.platform(), packages={p:importlib.metadata.version(p) for p in ('numpy','torch','scipy','matplotlib','scikit-learn')},
                         job_id=os.environ.get('SLURM_JOB_ID'),step_id=os.environ.get('SLURM_STEP_ID'),threads=args.threads,
                         device=str(device),mps_available=bool(torch.backends.mps.is_available()),
                         gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None))
    if all_correct:
        plan.update(mode='all_correct_cross_institution_internal_ig',
            sampling='All primary frozen-cache correctly classified test records; PTB-XL fold10; pilot first two hashes/class/cohort only',
            target='fixed true-class log odds z_y-logsumexp(z_other)',
            doubled_node_audit='First two hash-selected correct records per class/cohort, both stages and baselines',
            correctness='Frozen evaluation cached argmax; current FP32 argmax separately audited; discordance sensitivity in report',
            aggregate='Per ECG sum_feature(abs(IG)), divide by total absolute mass, then record-weighted class/cohort mean',
            reference_cohort='test (PTB-XL fold10)',
            inference='Group bootstrap within class/cohort; shared draws across stages/baselines and both PTB comparisons; nominal percentile 95% CI, no patch-independent p values')
    write_json(output / 'plan.json', plan)
    LOG.info('INTERNAL_IG_PLAN %s', json.dumps(plan, default=str))
    model = train.build_model(config).float().to(device).eval()
    state = h.load_checkpoint(checkpoint, 'cpu')
    require(state['run_fingerprint'] == selection['run_fingerprint'] and state['epoch'] == 11, 'Checkpoint metadata mismatch')
    model.load_state_dict(state['model'], strict=True)
    del state
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    continuations = {stage: InternalIGContinuation(model, stage).eval() for stage in INTERNAL_IG_STAGES}
    summary = dict(mode=plan['mode'], pilot_only=args.pilot_only, complete=False, cohorts={},
                   checkpoint_sha256=expected_sha, source_run=str(source_run))
    all_records, all_audits = [], []
    for cohort in args.cohorts:
        started = time.monotonic()
        with np.load(verified(f'cohorts/{cohort}/selected_inputs.npz'), allow_pickle=False) as archive:
            saved = {k:archive[k] for k in archive.files}
        selected = internal_ig_select(saved, cohort, args.seed, args.pilot_only, all_correct=all_correct)
        x, y = saved['x'][selected], saved['y'][selected].astype(np.int64)
        ids, groups = saved['record_id'][selected].astype(str), saved['groups'][selected].astype(str)
        pred = saved['cached_predicted_class'][selected].astype(np.int64)
        n = len(x)
        require(x.shape == (n,12,2500) and x.dtype == np.float32 and np.isfinite(x).all(), 'Unexpected internal IG waveform input')
        co = output / 'cohorts' / cohort
        co.mkdir(parents=True)
        metadata = dict(record_id=ids, groups=groups, y=y, cached_predicted_class=pred, cached_correct=pred==y,
                        original_record_axis_indices=selected, source_indices=saved['source_indices'][selected],
                        baseline_names=np.array(['mean','zero']), stage_names=np.array(INTERNAL_IG_STAGES), class_names=np.array(CLASSES),
                        patch_start_seconds=np.arange(100,dtype=np.float32)*.05, sample_rate_hz=np.array(500))
        np.savez_compressed(co / 'metadata.npz', **metadata)
        # All-correct extraction already preserves exact waveforms in correct_inputs.
        if not all_correct:
            np.savez_compressed(co / 'selected_inputs.npz', x=x, **metadata)
        representations = {stage:[] for stage in INTERNAL_IG_STAGES}
        endpoint_logits = []
        equality = []
        for reference_name in ('original','mean','zero'):
            stage_parts = {stage:[] for stage in INTERNAL_IG_STAGES}
            logits_parts = []
            for start in range(0,n,args.internal_batch):
                xx = torch.as_tensor(x[start:start+args.internal_batch],device=device)
                if reference_name == 'mean':
                    xx = xx.mean(2,keepdim=True).expand_as(xx).detach()
                elif reference_name == 'zero':
                    xx = torch.zeros_like(xx)
                with torch.no_grad():
                    full = model(xx)
                    reps = internal_ig_representations(model,xx)
                    for stage, values in reps.items():
                        resumed = continuations[stage](values)
                        torch.testing.assert_close(resumed,full,rtol=3e-5,atol=3e-5)
                        equality.append(dict(reference=reference_name,stage=stage,start_record=start,
                                             max_logit_error=float((resumed-full).abs().max())))
                        stage_parts[stage].append(values.cpu().numpy())
                logits_parts.append(full.cpu().numpy())
            endpoint_logits.append(np.concatenate(logits_parts))
            for stage in INTERNAL_IG_STAGES:
                representations[stage].append(np.concatenate(stage_parts[stage]))
        endpoint_logits = np.stack(endpoint_logits)
        np.savez_compressed(co / 'predictions.npz', reference_names=np.array(['original','mean','zero']),
                            logits=endpoint_logits, fp32_predicted_class=endpoint_logits[0].argmax(1), **metadata)
        if not all_correct:
            for stage in INTERNAL_IG_STAGES:
                np.savez_compressed(co / f'{stage}_representations.npz',
                    representation=np.stack(representations[stage]).transpose(0,1,3,2),
                    reference_names=np.array(['original','mean','zero']),record_id=ids)
        audit_indices=[]
        for cls in range(4):
            for correct in (True,False):
                rows=np.flatnonzero((y==cls)&((pred==y)==correct))
                audit_indices.extend(rows[hash_order(ids[rows],args.seed,cohort)[:2]].tolist())
        gradient_audits=[]
        for stage in INTERNAL_IG_STAGES:
            # Include both class/status samples and verify the midpoint used along integration paths.
            probe=(np.array(audit_indices[:2],dtype=int) if all_correct else
                   np.array([next(i for i in audit_indices if pred[i]==y[i]),
                             next(i for i in audit_indices if pred[i]!=y[i])],dtype=int))
            values=torch.as_tensor(representations[stage][0][probe],device=device)
            reference_values=torch.as_tensor(representations[stage][1][probe],device=device)
            for location,zz in (('endpoint',values),('midpoint',(values+reference_values)*.5)):
                gradient_audits.append(dict(stage=stage,location=location,
                    **gradient_checks(continuations[stage],zz,torch.as_tensor(y[probe],device=device))))
        write_json(co / 'endpoint_and_gradient_audit.json',dict(endpoint_equality=equality,gradient_checks=gradient_audits))
        stage_summary={}
        for stage in INTERNAL_IG_STAGES:
            continuation=continuations[stage]
            shape=(2,n)
            raw=np.lib.format.open_memmap(co/f'{stage}_ig.npy',mode='w+',dtype=np.float32,shape=shape+(256,100))
            raw[:]=np.nan;raw.flush()
            qc={k:np.full(shape,np.nan,dtype=np.float32) for k in ('completeness_error','completeness_tolerance','endpoint_score_delta','completeness_signed_residual')}
            steps=np.zeros(shape,dtype=np.int32)
            finite=np.zeros(shape,dtype=bool);converged=np.zeros(shape,dtype=bool)
            patch={k:np.full(shape+(100,),np.nan,dtype=np.float32) for k in ('signed','absolute','positive','negative')}
            doubled_rows=[]
            for bi,bname in enumerate(('mean','zero')):
                for start in range(0,n,args.record_batch):
                    rows=np.arange(start,min(start+args.record_batch,n))
                    zz=torch.as_tensor(representations[stage][0][rows],device=device)
                    z0=torch.as_tensor(representations[stage][bi+1][rows],device=device)
                    targets=torch.as_tensor(y[rows],device=device)
                    args.retry_context=f'internal/{cohort}/{stage}/{bname}/records={rows.tolist()}'
                    attr,err,tol,ns,delta=adaptive_ig(continuation,zz,z0,targets,args)
                    a=attr.cpu().numpy().transpose(0,2,1)
                    raw[bi,rows]=a
                    components=internal_ig_patch_components(a)
                    for key in patch:patch[key][bi,rows]=components[key]
                    for key,value in (('completeness_error',err),('completeness_tolerance',tol),('endpoint_score_delta',delta),
                                      ('completeness_signed_residual',attr.flatten(1).sum(1)-delta)):
                        qc[key][bi,rows]=value.cpu().numpy()
                    steps[bi,rows]=ns.cpu().numpy();finite[bi,rows]=np.isfinite(a).all((1,2));converged[bi,rows]=(err<=tol).cpu().numpy()
                    raw.flush()
                    write_json(co/'progress.json',dict(updated_at_utc=now(),stage=stage,baseline=bname,
                        completed_records=int(start+len(rows)),total_records=n,completeness_failed_so_far=int((finite&~converged).sum())))
                    LOG.info('INTERNAL_IG cohort=%s stage=%s baseline=%s records=%d/%d failed=%d max_nodes=%d',
                             cohort,stage,bname,start+len(rows),n,int((err>tol).sum()),int(ns.max()))
                fine_dir=co/'doubled_nodes';fine_dir.mkdir(exist_ok=True)
                for row in audit_indices:
                    zz=torch.as_tensor(representations[stage][0][row:row+1],device=device)
                    z0=torch.as_tensor(representations[stage][bi+1][row:row+1],device=device)
                    target=torch.as_tensor(y[row:row+1],device=device)
                    n2=int(steps[bi,row])*2
                    fine=integrated_gradients(continuation,zz,z0,target,n2,args.internal_batch).cpu().numpy()[0].T
                    require(np.isfinite(fine).all(),'Nonfinite doubled-node internal IG')
                    np.save(fine_dir/f'{stage}_baseline{bi}_record{row}.npy',fine)
                    coarse=np.asarray(raw[bi,row])
                    fine_patch=np.abs(fine).sum(0)
                    metrics=similarities(patch['absolute'][bi,row][None],fine_patch[None])
                    norm=float(np.linalg.norm(coarse)*np.linalg.norm(fine))
                    entry=dict(cohort=cohort,stage=stage,baseline=bname,record_id=str(ids[row]),record_axis_index=int(row),
                        true_class=CLASSES[y[row]],cached_correct=bool(pred[row]==y[row]),steps_original=int(steps[bi,row]),steps_fine=n2,
                        signed_relative_l1=float(np.abs(coarse-fine).sum()/max(np.abs(fine).sum(),1e-10)),
                        signed_cosine=float(np.dot(coarse.ravel(),fine.ravel())/norm) if norm>0 else None,
                        absolute_patch_spearman=nullable(metrics['spearman'][0]),absolute_patch_top10_overlap=nullable(metrics['top10'][0]),
                        fine_completeness_error=float(abs(fine.sum(dtype=np.float64)-qc['endpoint_score_delta'][bi,row])),
                        fine_completeness_tolerance=float(qc['completeness_tolerance'][bi,row]))
                    entry['fine_completeness_pass']=entry['fine_completeness_error']<=entry['fine_completeness_tolerance']
                    doubled_rows.append(entry);all_audits.append(entry)
                    LOG.info('INTERNAL_IG_MAP_AUDIT %s',json.dumps(entry))
                    write_json(co/f'{stage}_map_audit.json',doubled_rows)
            raw.flush();del raw
            np.savez_compressed(co/f'{stage}_numerical.npz',**metadata,**qc,ig_steps=steps,finite=finite,converged=converged,
                                **{'attribution_'+key+'_patch':value for key,value in patch.items()})
            for bi,bname in enumerate(('mean','zero')):
                for row in range(n):
                    absolute=patch['absolute'][bi,row].astype(np.float64)
                    total=float(absolute.sum())
                    require(total>0,'Zero internal attribution mass; normalized comparison is undefined')
                    profile=absolute/total
                    hot=int(np.convolve(profile,np.ones(6),mode='valid').argmax())
                    all_records.append(dict(cohort=cohort,stage=stage,baseline=bname,record_id=str(ids[row]),group=str(groups[row]),
                        true_class=CLASSES[y[row]],cached_predicted_class=CLASSES[pred[row]],cached_correct=bool(pred[row]==y[row]),
                        fp32_predicted_class=CLASSES[int(endpoint_logits[0,row].argmax())],finite=bool(finite[bi,row]),converged=bool(converged[bi,row]),
                        steps=int(steps[bi,row]),total_absolute_ig=total,signed_sum=float(patch['signed'][bi,row].sum(dtype=np.float64)),
                        positive_sum=float(patch['positive'][bi,row].sum(dtype=np.float64)),negative_sum=float(patch['negative'][bi,row].sum(dtype=np.float64)),
                        peak_patch_index=int(profile.argmax()),strongest_6patch_start_index=hot,strongest_6patch_end_exclusive=hot+6,
                        strongest_6patch_mass=float(profile[hot:hot+6].sum()),
                        strongest_300ms_start_s=hot*.05,strongest_300ms_mass=float(profile[hot:hot+6].sum()),
                        **{key:float(value[bi,row]) for key,value in qc.items()}))
            stage_summary[stage]=dict(n_maps=int(finite.sum()),n_completeness_failed=int((finite&~converged).sum()),
                max_completeness_error=float(qc['completeness_error'].max()),max_nodes=int(steps.max()),n_doubled_node_audits=len(doubled_rows),
                n_fine_completeness_failed=sum(not r['fine_completeness_pass'] for r in doubled_rows),
                median_doubled_node_relative_l1=float(np.median([r['signed_relative_l1'] for r in doubled_rows])),
                max_doubled_node_relative_l1=max(r['signed_relative_l1'] for r in doubled_rows))
            write_csv(output/'per_record.csv',all_records);write_csv(output/'doubled_node_audits.csv',all_audits)
        co_summary=dict(records=n,stages=stage_summary,seconds=time.monotonic()-started,
            endpoint_max_logit_error=max(r['max_logit_error'] for r in equality),
            cached_fp32_argmax_changes=int((endpoint_logits[0].argmax(1)!=pred).sum()),
            strata=[dict(true_class=CLASSES[c],cached_correct=status,n=int(((y==c)&((pred==y)==status)).sum())) for c in range(4) for status in (True,False)])
        summary['cohorts'][cohort]=co_summary
        write_json(co/'status.json',dict(status='computed',**co_summary));write_json(output/'summary.json',summary)
        LOG.info('INTERNAL_IG_COHORT_COMPLETE %s %s',cohort,json.dumps(co_summary))
        del representations,saved,x
    if hasattr(args,'retry_context'):del args.retry_context
    write_json(output/'input_verification.json',dict(source_run=str(source_run),manifest_sha256=plan['input_manifest_sha256'],files=verified_inputs))
    summary.update(n_records=sum(v['records'] for v in summary['cohorts'].values()),
        n_maps=sum(s['n_maps'] for v in summary['cohorts'].values() for s in v['stages'].values()),
        n_completeness_failed=sum(s['n_completeness_failed'] for v in summary['cohorts'].values() for s in v['stages'].values()),
        n_fine_completeness_failed=sum(s['n_fine_completeness_failed'] for v in summary['cohorts'].values() for s in v['stages'].values()),
        n_doubled_node_audits=len(all_audits))
    write_json(output/'summary.json',summary)
    if all_correct:
        report_cross_institution_ig(output,args.bootstrap,args.seed)
    else:
        report_internal_ig(output,args.bootstrap,args.seed)
    require(h.sha256(checkpoint)==expected_sha,'Checkpoint changed during internal IG')
    require(h.sha256(source_run/'manifest.json')==plan['input_manifest_sha256'],'Original input manifest changed')
    require(all(h.sha256(source_run/name)==entry['sha256'] for name,entry in verified_inputs.items()),'Frozen source inputs changed')
    require(all(h.sha256(ROOT/name)==digest for name,digest in sources.items()),'Code/configuration changed during internal IG')
    qc_ok=summary['n_completeness_failed']==0 and summary['n_fine_completeness_failed']==0
    summary.update(complete=qc_ok,status='completed' if qc_ok else 'failed_numerical_qc',finished_at_utc=now())
    write_json(output/'summary.json',summary)
    require(summary['n_completeness_failed']==0,'Internal IG primary completeness failed; retained arrays/QC/report are not a successful run')
    require(summary['n_fine_completeness_failed']==0,'Internal IG doubled-node completeness failed')
    LOG.info('INTERNAL_IG_COMPLETE %s',json.dumps(summary))


def report_cross_institution_ig(output, bootstrap=1000, seed=20261208):
    """Compare class-conditional patch focus from complete, saved internal IG.

    No waveform or model inference is performed. The two representation boundaries
    and two reference choices remain separate throughout this report.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output).expanduser().resolve()
    started = now()
    require(isinstance(bootstrap, (int, np.integer)) and bootstrap >= 0,
            'Bootstrap count must be a nonnegative integer')
    cohorts = ['test', 'chapman_shaoxing', 'georgia']
    cohort_titles = ['PTB-XL fold10', 'Chapman-Shaoxing', 'Georgia']
    stages = list(INTERNAL_IG_STAGES)
    baselines = ['mean', 'zero']
    require(stages == ['patch_embedding', 'transformer_input'], 'Unexpected internal IG stages')
    require(list(CLASSES) == ['Normal', 'CD', 'STTC', 'HYP'], 'Unexpected class order')
    summary = h.read_json(output / 'summary.json') if (output / 'summary.json').exists() else {}
    plan = h.read_json(output / 'plan.json') if (output / 'plan.json').exists() else {}
    pilot = bool(summary.get('pilot_only', plan.get('args', {}).get('pilot_only', False)))
    nboot = 0 if pilot else int(bootstrap)
    rng = np.random.default_rng(seed)
    shape = (2, 2, 3, 4, 100)  # stage, baseline, institution, true class, patch
    means = np.zeros(shape, dtype=np.float64)
    fp32_means = np.full(shape, np.nan, dtype=np.float64)
    boot = np.empty(shape[:-1] + (nboot, 100), dtype=np.float64)
    counts = np.zeros((3, 4), dtype=np.int64)
    fp32_counts = np.zeros_like(counts)
    group_numbers = np.zeros_like(counts)
    input_hashes, cohort_rows, prediction_changes = {}, [], []

    def provenance(path):
        input_hashes[str(path.relative_to(output))] = {
            'sha256': h.sha256(path), 'bytes': path.stat().st_size}

    def interval(values):
        values = np.asarray(values, dtype=np.float64)
        valid = np.isfinite(values)
        bounds = np.quantile(values[valid], [.025, .975]) if valid.any() else [np.nan, np.nan]
        return nullable(bounds[0]), nullable(bounds[1]), int(valid.sum())

    def comparisons(a, b):
        result = similarities(a, b)
        # Dot products can exceed the mathematical range by a final rounding bit.
        return {'spearman': np.clip(result['spearman'], -1, 1), 'top10_overlap': result['top10'],
                'mass_overlap': np.minimum(a, b).sum(axis=1)}

    for ci, cohort in enumerate(cohorts):
        co = output / 'cohorts' / cohort
        provenance(co / 'metadata.npz')
        with np.load(co / 'metadata.npz', allow_pickle=False) as z:
            meta = {key: z[key] for key in z.files}
        y = np.asarray(meta['y'], dtype=np.int64)
        ids, groups = meta['record_id'].astype(str), meta['groups'].astype(str)
        correct = np.asarray(meta['cached_correct'], dtype=bool)
        require(y.ndim == 1 and len(y) > 0 and ids.shape == groups.shape == correct.shape == y.shape,
                f'Invalid metadata axes: {cohort}')
        require(len(np.unique(ids)) == len(ids), f'Duplicate record IDs: {cohort}')
        require(bool(correct.all()), f'Report accepts correctly classified records only: {cohort}')
        require(bool(np.isin(y, np.arange(4)).all()), f'Unknown true class: {cohort}')
        if 'baseline_names' in meta:
            require(meta['baseline_names'].tolist() == baselines, f'Baseline order differs: {cohort}')
        if 'stage_names' in meta:
            require(meta['stage_names'].tolist() == stages, f'Stage order differs: {cohort}')
        if 'class_names' in meta:
            require(meta['class_names'].tolist() == list(CLASSES), f'Class order differs: {cohort}')
        prediction_path = co / 'predictions.npz'
        provenance(prediction_path)
        with np.load(prediction_path, allow_pickle=False) as z:
            fp32_pred = np.asarray(z['fp32_predicted_class'], dtype=np.int64)
            require(fp32_pred.shape == y.shape and bool(np.isin(fp32_pred, np.arange(4)).all()),
                    f'Invalid FP32 predicted classes: {cohort}')
            for key in ('record_id', 'y'):
                if key in z:
                    require(np.array_equal(z[key], meta[key]), f'Prediction metadata mismatch: {cohort}/{key}')
        fp32_correct = fp32_pred == y
        for record_index in np.flatnonzero(~fp32_correct):
            prediction_changes.append(dict(cohort=cohort, record_id=str(ids[record_index]),
                true_class=CLASSES[y[record_index]], cached_predicted_class=CLASSES[y[record_index]],
                fp32_predicted_class=CLASSES[fp32_pred[record_index]], record_axis_index=int(record_index)))
        profiles = np.empty((2, 2, len(y), 100), dtype=np.float64)
        for si, stage in enumerate(stages):
            source = co / f'{stage}_numerical.npz'
            provenance(source)
            with np.load(source, allow_pickle=False) as z:
                for key in ('record_id', 'groups', 'y', 'cached_correct'):
                    if key in z:
                        require(np.array_equal(z[key], meta[key]), f'Numerical metadata mismatch: {cohort}/{stage}/{key}')
                values = np.asarray(z['attribution_absolute_patch'], dtype=np.float64)
                require(values.shape == (2, len(y), 100), f'Invalid patch-mass axes: {cohort}/{stage}')
                require(bool(np.isfinite(values).all()) and bool((values >= 0).all()),
                        f'Invalid absolute IG masses: {cohort}/{stage}')
                for key in ('finite', 'converged'):
                    require(z[key].shape == (2, len(y)) and bool(z[key].all()),
                            f'All maps must pass {key}: {cohort}/{stage}')
                total = values.sum(axis=-1, keepdims=True)
                require(bool((total > 0).all()), f'Cannot normalize zero-mass IG: {cohort}/{stage}')
                profiles[si] = values / total
        require(np.allclose(profiles.sum(axis=-1), 1, rtol=0, atol=1e-12), 'Profile mass is not one')
        np.savez_compressed(co / 'cross_institution_profiles.npz',
                            profile=profiles, stage_names=np.array(stages),
                            baseline_names=np.array(baselines), record_id=ids, groups=groups, y=y)
        for cls, class_name in enumerate(CLASSES):
            rows = np.flatnonzero(y == cls)
            require(len(rows) > 0, f'Empty correct class: {cohort}/{class_name}')
            unique_groups, inverse = np.unique(groups[rows], return_inverse=True)
            counts[ci, cls], group_numbers[ci, cls] = len(rows), len(unique_groups)
            means[:, :, ci, cls] = profiles[:, :, rows].mean(axis=2)
            retained = rows[fp32_correct[rows]]
            fp32_counts[ci, cls] = len(retained)
            if len(retained):
                fp32_means[:, :, ci, cls] = profiles[:, :, retained].mean(axis=2)
            # Each sampled group carries all of its records in this class. Means
            # remain record weighted; stage and reference use identical draws.
            multiplicities = (rng.multinomial(len(unique_groups),
                                  np.full(len(unique_groups), 1 / len(unique_groups)),
                                  size=nboot).astype(np.int32)
                              if nboot else np.empty((0, len(unique_groups)), dtype=np.int32))
            group_record_counts = np.bincount(inverse, minlength=len(unique_groups))
            denominators = multiplicities @ group_record_counts
            if nboot:
                require(bool((denominators > 0).all()), 'Empty bootstrap denominator')
                for si in range(2):
                    for bi in range(2):
                        group_sums = np.zeros((len(unique_groups), 100), dtype=np.float64)
                        np.add.at(group_sums, inverse, profiles[si, bi, rows])
                        boot[si, bi, ci, cls] = (multiplicities @ group_sums) / denominators[:, None]
            np.savez_compressed(co / f'bootstrap_groups_{class_name}.npz',
                group_ids=unique_groups, group_counts=multiplicities,
                record_group_index=inverse, record_axis_indices=rows,
                record_id=ids[rows], group_record_counts=group_record_counts,
                replicate_record_counts=denominators, seed=np.array(seed),
                bootstrap_replicates=np.array(nboot))
            cohort_rows.append(dict(cohort=cohort, true_class=class_name,
                                    selected_correct=int(len(rows)), n_groups=int(len(unique_groups))))
    require(np.allclose(means.sum(axis=-1), 1, rtol=0, atol=1e-12), 'Mean profile mass is not one')
    if nboot:
        require(np.allclose(boot.sum(axis=-1), 1, rtol=0, atol=1e-12), 'Bootstrap profile mass is not one')
    axes = dict(stage_names=np.array(stages), baseline_names=np.array(baselines),
                cohort_names=np.array(cohorts), class_names=np.array(CLASSES),
                patch_index=np.arange(100), patch_start_seconds=np.arange(100) * .05)
    np.savez_compressed(output / 'mean_profiles.npz', profile=means, counts=counts,
                        n_groups=group_numbers, **axes)
    np.savez_compressed(output / 'bootstrap_mean_profiles.npz', profile=boot,
                        bootstrap_replicates=np.array(nboot), seed=np.array(seed), **axes)
    write_csv(output / 'analyzed_correct_counts.csv', cohort_rows)

    rows, sensitivity_rows, reference_rows, profile_rows = [], [], [], []
    lookup = {}
    for si, stage in enumerate(stages):
        for bi, baseline in enumerate(baselines):
            for cls, class_name in enumerate(CLASSES):
                a = means[si, bi, 0, cls]
                for ci in (1, 2):
                    b = means[si, bi, ci, cls]
                    point = comparisons(a[None], b[None])
                    sampled = comparisons(boot[si, bi, 0, cls], boot[si, bi, ci, cls]) if nboot else {}
                    row = dict(stage=stage, baseline=baseline, true_class=class_name,
                               reference_cohort='test', external_cohort=cohorts[ci],
                               reference_correct_n=int(counts[0, cls]), external_correct_n=int(counts[ci, cls]),
                               reference_groups=int(group_numbers[0, cls]), external_groups=int(group_numbers[ci, cls]),
                               bootstrap_replicates=nboot)
                    for metric in ('spearman', 'top10_overlap', 'mass_overlap'):
                        low, high, valid = interval(sampled[metric]) if nboot else (None, None, 0)
                        row[metric] = nullable(point[metric][0])
                        row[f'{metric}_ci_low'], row[f'{metric}_ci_high'] = low, high
                        row[f'{metric}_valid_bootstrap'] = valid
                    row['reference_top10_patch_indices'] = ','.join(map(str, np.argsort(-a, kind='stable')[:10]))
                    row['external_top10_patch_indices'] = ','.join(map(str, np.argsort(-b, kind='stable')[:10]))
                    rows.append(row)
                    lookup[si, bi, cls, ci] = row
            for ci, cohort in enumerate(cohorts):
                for cls, class_name in enumerate(CLASSES):
                    bounds = (np.quantile(boot[si, bi, ci, cls], [.025, .975], axis=0)
                              if nboot else np.full((2, 100), np.nan))
                    for patch in range(100):
                        profile_rows.append(dict(stage=stage, baseline=baseline, cohort=cohort,
                            true_class=class_name, patch_index=patch,
                            mean_share=float(means[si, bi, ci, cls, patch]),
                            ci_low=nullable(bounds[0, patch]), ci_high=nullable(bounds[1, patch])))
        for ci, cohort in enumerate(cohorts):
            for cls, class_name in enumerate(CLASSES):
                point = comparisons(means[si, 0, ci, cls][None], means[si, 1, ci, cls][None])
                sampled = comparisons(boot[si, 0, ci, cls], boot[si, 1, ci, cls]) if nboot else {}
                row = dict(stage=stage, cohort=cohort, true_class=class_name,
                           correct_n=int(counts[ci, cls]), n_groups=int(group_numbers[ci, cls]))
                for metric in ('spearman', 'top10_overlap', 'mass_overlap'):
                    low, high, valid = interval(sampled[metric]) if nboot else (None, None, 0)
                    row[metric] = nullable(point[metric][0])
                    row[f'{metric}_ci_low'], row[f'{metric}_ci_high'] = low, high
                    row[f'{metric}_valid_bootstrap'] = valid
                reference_rows.append(row)
        for cls, class_name in enumerate(CLASSES):
            for ci in (1, 2):
                row = dict(stage=stage, true_class=class_name, external_cohort=cohorts[ci],
                           difference='zero minus mean reference')
                mean_draws = comparisons(boot[si, 0, 0, cls], boot[si, 0, ci, cls]) if nboot else {}
                zero_draws = comparisons(boot[si, 1, 0, cls], boot[si, 1, ci, cls]) if nboot else {}
                for metric in ('spearman', 'top10_overlap', 'mass_overlap'):
                    first, second = lookup[si, 0, cls, ci][metric], lookup[si, 1, cls, ci][metric]
                    row[f'{metric}_difference'] = second - first if first is not None and second is not None else None
                    low, high, valid = interval(zero_draws[metric] - mean_draws[metric]) if nboot else (None, None, 0)
                    row[f'{metric}_difference_ci_low'], row[f'{metric}_difference_ci_high'] = low, high
                    row[f'{metric}_difference_valid_bootstrap'] = valid
                sensitivity_rows.append(row)
    write_csv(output / 'cross_institution_comparisons.csv', rows)
    write_csv(output / 'cross_institution_baseline_sensitivity.csv', sensitivity_rows)
    write_csv(output / 'within_institution_baseline_comparisons.csv', reference_rows)
    write_csv(output / 'mean_profiles_with_ci.csv', profile_rows)
    fp32_rows = []
    if prediction_changes:
        write_csv(output / 'fp32_argmax_changed_records.csv', prediction_changes)
        for si, stage in enumerate(stages):
            for bi, baseline in enumerate(baselines):
                for cls, class_name in enumerate(CLASSES):
                    for ci in (1, 2):
                        point = comparisons(fp32_means[si, bi, 0, cls][None], fp32_means[si, bi, ci, cls][None])
                        primary = lookup[si, bi, cls, ci]
                        row = dict(stage=stage, baseline=baseline, true_class=class_name,
                            reference_cohort='test', external_cohort=cohorts[ci],
                            reference_cached_correct_n=int(counts[0, cls]), external_cached_correct_n=int(counts[ci, cls]),
                            reference_fp32_retained_n=int(fp32_counts[0, cls]), external_fp32_retained_n=int(fp32_counts[ci, cls]),
                            reference_excluded_n=int(counts[0, cls] - fp32_counts[0, cls]),
                            external_excluded_n=int(counts[ci, cls] - fp32_counts[ci, cls]))
                        for metric in ('spearman', 'top10_overlap', 'mass_overlap'):
                            value = nullable(point[metric][0])
                            row[metric] = value
                            row[f'{metric}_minus_primary'] = (value - primary[metric]
                                if value is not None and primary[metric] is not None else None)
                        fp32_rows.append(row)
        write_csv(output / 'fp32_correct_sensitivity.csv', fp32_rows)
        np.savez_compressed(output / 'fp32_correct_sensitivity_profiles.npz', profile=fp32_means,
                            retained_counts=fp32_counts, primary_counts=counts, **axes)
    write_json(output / 'fp32_correctness_audit.json', dict(
        evaluated_records=int(counts.sum()), changed_cached_correct_records=len(prediction_changes),
        changes=prediction_changes, retained_counts=fp32_counts.tolist(),
        cohort_names=cohorts, class_names=list(CLASSES),
        policy='Frozen-cache correct defines primary eligibility; FP32-correct intersection is descriptive sensitivity only',
        sensitivity_comparisons=len(fp32_rows)))

    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    stage_titles = ['Patch embedding IG', 'Transformer input IG']
    colors = ['#30343b', '#197f9c', '#d57924']
    stage_order = [1, 0]
    figure_files = []

    def save(fig, name):
        for suffix in ('png', 'pdf'):
            path = figures / f'{name}.{suffix}'
            fig.savefig(path, dpi=200, facecolor='white', metadata={'Creator': 'ECG internal IG analysis'})
            figure_files.append(str(path.relative_to(output)))
        plt.close(fig)

    def number(value, digits=3):
        return 'undefined' if value is None else f'{value:.{digits}f}'

    def with_ci(row, metric, digits=3):
        point = number(row[metric], digits)
        lo, hi = row[f'{metric}_ci_low'], row[f'{metric}_ci_high']
        return point + (f' [{lo:.{digits}f}, {hi:.{digits}f}]' if lo is not None and hi is not None else '')

    for bi, baseline in enumerate(baselines):
        fig, grid = plt.subplots(4, 2, figsize=(15, 14), constrained_layout=True, sharex=True)
        for cls, class_name in enumerate(CLASSES):
            for col, si in enumerate(stage_order):
                ax = grid[cls, col]
                for ci, cohort in enumerate(cohorts):
                    ax.plot(np.arange(100), means[si, bi, ci, cls] * 100,
                            color=colors[ci], lw=2.5, label=f'{cohort_titles[ci]} (n={counts[ci, cls]})')
                    if nboot:
                        low, high = np.quantile(boot[si, bi, ci, cls], [.025, .975], axis=0) * 100
                        ax.fill_between(np.arange(100), low, high, color=colors[ci], alpha=.10, linewidth=0)
                ax.set_title(f'{class_name} | {stage_titles[si]}', fontsize=12, fontweight='semibold')
                ax.set(xlim=(-.5, 99.5), ylabel='Mean share of absolute IG (%)', xlabel='Patch index (0–99)')
                ax.set_xticks([0, 20, 40, 60, 80, 99])
                ax.set_ylim(bottom=0)
                ax.grid(alpha=.16)
                ax.legend(frameon=False, fontsize=9, loc='upper right')
                ax.spines[['top', 'right']].set_visible(False)
        label = 'Mean-derived reference (primary)' if bi == 0 else 'Zero-input-derived reference (sensitivity)'
        fig.suptitle('Cross-institution patch focus among correctly classified ECGs\n' + label +
                     (' | Numerical pilot only' if pilot else ''), fontsize=16)
        fig.supxlabel('Each ECG: sum |IG| over 256 features, normalize its 100 patches to 100%, then average within class.\n' +
                      ('Shading: nominal pointwise 95% patient/group bootstrap intervals. ' if nboot else 'No confidence intervals. ') +
                      'Patch positions are not beat aligned.', fontsize=10)
        save(fig, f'cross_institution_profiles_{baseline}')
        fig, ax = plt.subplots(figsize=(13.5, 7.5), constrained_layout=True)
        columns = [(si, ci) for si in stage_order for ci in (1, 2)]
        matrix = np.array([[lookup[si, bi, cls, ci]['spearman']
                            if lookup[si, bi, cls, ci]['spearman'] is not None else np.nan
                            for si, ci in columns] for cls in range(4)])
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(4), [f'{stage_titles[si]}\n{cohort_titles[ci]} vs PTB-XL' for si, ci in columns], fontsize=10)
        ax.set_yticks(range(4), list(CLASSES), fontsize=12)
        ax.tick_params(length=0)
        for cls in range(4):
            for col, (si, ci) in enumerate(columns):
                row = lookup[si, bi, cls, ci]
                value = row['spearman']
                annotation = f'ρ = {number(value)}'
                if row['spearman_ci_low'] is not None:
                    annotation += f"\n[{row['spearman_ci_low']:.3f}, {row['spearman_ci_high']:.3f}]"
                annotation += '\nTop 10 overlap: ' + (f"{row['top10_overlap'] * 10:.0f}/10" if row['top10_overlap'] is not None else 'undefined')
                ax.text(col, cls, annotation, ha='center', va='center', fontsize=10,
                        color='white' if value is not None and abs(value) > .60 else '#161616')
        fig.colorbar(im, ax=ax, shrink=.8, label='Spearman rank correlation of mean 100-patch profiles')
        ax.set_title(label + (' | Numerical pilot only' if pilot else '') +
                     ('\nBoth institutional means recomputed in each bootstrap replicate' if nboot else
                      '\nDescriptive comparison; no bootstrap intervals'), fontsize=14, pad=18)
        fig.supxlabel(('Brackets: nominal 95% patient/group bootstrap CI. ' if nboot else 'No confidence intervals. ') +
                      'Top 10: common highest-ranked patches out of 10; ties use lower patch index.\n'
                      'Correlation describes absolute recording-position importance, not matching clinical waveforms.', fontsize=10)
        save(fig, f'cross_institution_spearman_{baseline}')

    coverage_rows = []
    if (output / 'coverage.csv').exists():
        provenance(output / 'coverage.csv')
        with (output / 'coverage.csv').open(newline='') as stream:
            coverage_rows = list(csv.DictReader(stream))
        if coverage_rows and all(key in coverage_rows[0] for key in ('cohort', 'true_class', 'selected_correct')):
            for row in cohort_rows:
                matching = [r for r in coverage_rows if r['cohort'] == row['cohort'] and r['true_class'] == row['true_class']]
                require(len(matching) == 1 and int(matching[0]['selected_correct']) == row['selected_correct'],
                        'Coverage count differs from analyzed records')
    report_summary = dict(started_at_utc=started, finished_at_utc=now(), pilot_only=pilot,
        bootstrap_replicates=nboot, seed=seed, reference_cohort='PTB-XL fold10 test',
        correct_records=int(counts.sum()), correct_records_by_cohort=dict(zip(cohorts, counts.sum(axis=1).tolist())),
        fp32_correctness_disagreements=len(prediction_changes),
        comparisons_primary=16, comparisons_sensitivity=16, figures_png=4,
        normalization='per record sum_feature(abs(IG)), then divide by sum_patch; record-weighted mean within class and cohort',
        bootstrap_unit='patient/group within each cohort and true class; multinomial G draws from G unique groups',
        bootstrap_shared='same group multiplicities across stages and references; same PTB replicate for both external comparisons',
        confidence_intervals='nominal 95% percentile, finite draws only with valid counts reported; not simultaneous or multiplicity-adjusted',
        constant_profiles='Spearman and top10 overlap undefined; mass overlap remains defined',
        input_files=input_hashes, figures=figure_files,
        python=sys.version, numpy=np.__version__, command=shlex.join(sys.argv))
    write_json(output / 'cross_institution_report_summary.json', report_summary)

    def value_range(selected, key, percent=False):
        values = [r[key] for r in selected if r[key] is not None]
        if not values:
            return 'undefined'
        scale, suffix, digits = (100, '%', 1) if percent else (1, '', 3)
        return f'{min(values) * scale:.{digits}f}–{max(values) * scale:.{digits}f}{suffix}'

    scope = ('Numerical pilot only; these examples do not establish full-test stability.' if pilot else
             'All supplied correctly classified test records are analyzed; frozen-cache classification defines eligibility. '
             'Full eligible-pool coverage is recorded by the computation in coverage.csv and plan.json.')
    lines = ['# Cross-institution internal IG comparison', '', scope, '',
        '**Reference:** PTB-XL fold10 test set. Fold9 was used for validation and is not the reference here. '
        '**Comparisons:** Chapman-Shaoxing and Georgia versus PTB-XL, separately for Normal, CD, STTC and HYP '
        'and the two internal representation boundaries.', '',
        '## Main results', '']
    for si in stage_order:
        selected = [r for r in rows if r['stage'] == stages[si] and r['baseline'] == 'mean']
        positive = sum(r['spearman_ci_low'] is not None and r['spearman_ci_low'] > 0 for r in selected)
        lines.append(f'- **{stage_titles[si]}:** primary-reference Spearman range {value_range(selected, "spearman")}; '
                     f'top-10 overlap {value_range(selected, "top10_overlap", True)}; '
                     f'total profile-mass overlap {value_range(selected, "mass_overlap", True)}. '
                     + (f'{positive}/8 nominal Spearman intervals lie wholly above zero.' if nboot else 'No uncertainty intervals in this run.'))
    lines += ['', 'A positive correlation supports similar rankings of absolute patch positions among correctly classified records. '
              'The top-10 overlap measures whether the highest-ranked positions themselves coincide. These are different questions: '
              'a high rank correlation does not guarantee identical top patches, and a low correlation does not identify a clinical cause. '
              'The results below are descriptive and do not use an arbitrary threshold to label an institution stable.', '',
              '![Mean-reference profiles](figures/cross_institution_profiles_mean.png)', '',
              '![Primary Spearman comparison](figures/cross_institution_spearman_mean.png)', '',
              '| Class | IG boundary | External institution | Spearman [95% CI] | Top-10 overlap [95% CI] | Mass overlap [95% CI] |',
              '|---|---|---|---:|---:|---:|']
    for cls, class_name in enumerate(CLASSES):
        for si in stage_order:
            for ci in (1, 2):
                row = lookup[si, 0, cls, ci]
                lines.append(f'| {class_name} | {stage_titles[si]} | {cohort_titles[ci]} | '
                             f'{with_ci(row, "spearman")} | {with_ci(row, "top10_overlap")} | {with_ci(row, "mass_overlap")} |')
    lines += ['', 'Overlap values in the table range from 0 to 1. Top-10 overlap 0.4 means 4 shared patches out of 10. '
              'Mass overlap is the sum of the componentwise minimum of the two unit-mass mean vectors.', '',
              '## Reference sensitivity', '',
              'Zero-input-derived references repeat the same calculation on the same eligible records and bootstrap draws. '
              'They are a sensitivity analysis, not a second independent validation sample.', '']
    for si in stage_order:
        zero = [r for r in rows if r['stage'] == stages[si] and r['baseline'] == 'zero']
        diff = [r for r in sensitivity_rows if r['stage'] == stages[si]]
        lines.append(f'- **{stage_titles[si]}:** zero-reference Spearman {value_range(zero, "spearman")}; '
                     f'zero-minus-mean change in Spearman {value_range(diff, "spearman_difference")}; '
                     f'zero-reference top-10 overlap {value_range(zero, "top10_overlap", True)}.')
    lines += ['', '[Zero-reference profiles](figures/cross_institution_profiles_zero.png) · '
              '[Zero-reference comparison](figures/cross_institution_spearman_zero.png). '
              'Paired uncertainty for the change in each cross-institution metric is in cross_institution_baseline_sensitivity.csv. '
              'Within-institution mean-versus-zero profile comparisons are in within_institution_baseline_comparisons.csv.', '',
              '## Prediction-precision sensitivity', '',
              f'{len(prediction_changes)} of {int(counts.sum())} frozen-cache-correct records became incorrect under the current '
              'FP32 forward pass. Primary eligibility remains fixed by the original prediction cache. '
              + ('The intersection of cached-correct and FP32-correct records is re-averaged separately for each class, '
                 'institution, boundary and reference in fp32_correct_sensitivity.csv; retained sample counts and '
                 'changes from the primary Spearman/top-10/mass-overlap metrics are reported without extra confidence '
                 'intervals. Changed record IDs are listed in fp32_argmax_changed_records.csv.' if prediction_changes else
                 'No exclusion sensitivity is needed because every selected record remains FP32-correct.') +
              ' The audit is saved in fp32_correctness_audit.json.', '',
              '## Analyzed sample counts', '',
              '| Institution | Class | Correct records analyzed | Patient/group units |', '|---|---|---:|---:|']
    for row in cohort_rows:
        ci = cohorts.index(row['cohort'])
        lines.append(f"| {cohort_titles[ci]} | {row['true_class']} | {row['selected_correct']} | {row['n_groups']} |")
    if coverage_rows:
        fields = list(coverage_rows[0])
        lines += ['', 'Full test-pool accounting from coverage.csv:', '', '| ' + ' | '.join(fields) + ' |',
                  '| ' + ' | '.join(['---'] * len(fields)) + ' |']
        lines += ['| ' + ' | '.join(str(row.get(key, '')) for key in fields) + ' |' for row in coverage_rows]
    lines += ['', '## Method and interpretation', '',
        'The frozen main_v2 classifier is explained using true-class log-odds. Separate straight-line IG calculations start '
        'at (1) the patch-embedding representation before positional addition and CNN fusion, and (2) the Transformer-input '
        'representation after positional addition and CNN/SE fusion, before the CLS token is prepended. Each has 256 learned '
        'features by 100 patches. Raw per-lead temporal-mean or standardized-zero ECG references are propagated to the '
        'corresponding boundary; the two reference choices and boundaries are never pooled.', '',
        'For ECG i and patch p, a_i[p] = sum_d |IG_i[d,p]| and v_i[p] = a_i[p] / sum_p a_i[p]. '
        'The class/institution vector is the arithmetic mean of v_i over its correctly classified ECGs. Absolute values '
        'are taken before summing features; this measures attribution magnitude, not positive versus negative contribution. '
        'Each ECG has total weight one before averaging. Signed attributions are not averaged and then rectified.', '',
        'Spearman is calculated across the 100 entries of two mean vectors using average ranks for ties. Top-10 sets use '
        'descending mass with a stable lower-patch-index tie break. Exactly constant profiles have undefined Spearman and '
        'undefined top-10 agreement, rather than an artificial perfect result from tie breaking. No default Spearman '
        'p-values are used because adjacent patches are not independent observations. '
        '[SciPy Spearman documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).', '',
        f'Bootstrap: {nboot} replicates, seed {seed}. Within each institution and true class, sample G patient/group IDs '
        'with replacement from its G observed groups, carrying every record in that class from each sampled group. '
        'Compute record-weighted means and recompute both the PTB-XL and external mean vectors in every replicate. '
        'Replicate r uses the same PTB-XL draw for both external comparisons and the same group multiplicities for '
        'both boundaries and references. Class strata are resampled separately; this report does not estimate joint '
        'cross-class covariance. Georgia groups are record-level when patient linkage is unavailable. Nominal percentile '
        '95% intervals are conditional on this fixed model and the observed correct-classification selection; they are '
        'not simultaneous and are not adjusted for multiple comparisons. Figures show pointwise profile intervals. '
        'Undefined bootstrap correlations are excluded from interval quantiles and their valid-draw counts are retained '
        'in the CSV, including zero if every draw is undefined. '
        '[SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).', '',
        'The estimand is consistency of recording-position importance among correctly classified ECGs, not consistency '
        'over every test ECG. The correct subsets can have different disease severity and case mix across institutions. '
        'Model training uncertainty, errors excluded by the selection, and unobserved patient linkage are not represented '
        'in these intervals.', '',
        'Patch indices 0–99 span the processed 5-second recording (25 samples / 50 ms each at 500 Hz), with no beat or '
        'fiducial alignment. A shared patch position therefore does not establish that the model highlighted the same '
        'QRS, ST or T-wave region. Transformer-input vectors additionally contain CNN and global SE context. Positional '
        'structure, preprocessing and architecture can contribute to agreement. Clinical plausibility cannot be '
        'established from these mean patch-position vectors alone; this analysis does not make causal clinical claims.', '',
        '## Reproducibility and validation', '',
        'The report refuses maps with failed finite or completeness flags, negative/nonfinite absolute patch masses, '
        'zero total attribution, duplicate record IDs, mismatched metadata axes or an empty class. All normalized '
        'per-record, group-mean and bootstrap vectors must sum to one. Input hashes and execution metadata are in '
        'cross_institution_report_summary.json; compute provenance, model/data hashes, numerical audits and execution '
        'logs are recorded by the run in plan.json, summary.json and its log files.', '',
        'mean_profiles.npz axes are [stage, baseline, institution, class, patch]. '
        'bootstrap_mean_profiles.npz adds replicate before patch. Per-record normalized profiles and '
        'bootstrap_groups_<class>.npz under each cohort retain group IDs, record-to-group mappings, bootstrap '
        'multiplicities and denominators. CSVs retain every mean patch and pointwise interval, every comparison '
        'with valid-bootstrap counts, and both reference-sensitivity analyses. PNG and PDF figures are both saved.', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    LOG.info('CROSS_INSTITUTION_IG_REPORT_COMPLETE records=%d bootstrap=%d comparisons=%d',
             int(counts.sum()), nboot, len(rows))
    return report_summary


def report_internal_ig(output, bootstrap=1000, seed=20261208):
    """Report feature×patch averages and their temporal profiles from saved hidden IG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    plan=h.read_json(output/'plan.json');summary=h.read_json(output/'summary.json')
    cohorts=list(summary['cohorts']);cohort_axis=cohorts+['pooled'];statuses=['correct','error'];baselines=['mean','zero']
    stages=list(INTERNAL_IG_STAGES)
    # A one-record-per-stratum pilot is for numeric/runtime checks, not uncertainty estimation.
    nboot=0 if summary['pilot_only'] else bootstrap
    require(bootstrap>=0,'Bootstrap count must be nonnegative')
    rng=np.random.default_rng(seed)
    means=np.empty((2,2,len(cohort_axis),4,2,256,100),dtype=np.float32)
    means_signed=np.empty_like(means)
    raw_means=np.empty_like(means)
    draws=np.full((2,2,len(cohort_axis),4,2,nboot,100),np.nan,dtype=np.float32)
    counts=np.zeros((len(cohorts),4,2),dtype=int)
    paired_rows=[];example_rows=[]
    figures=output/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        for suffix in ('png','pdf'):fig.savefig(figures/f'{name}.{suffix}',dpi=180)
        plt.close(fig)
    for ci,cohort in enumerate(cohorts):
        co=output/'cohorts'/cohort
        with np.load(co/'metadata.npz',allow_pickle=False) as z:meta={k:z[k] for k in z.files}
        y,correct,ids=meta['y'],meta['cached_correct'],meta['record_id']
        unique,inverse=np.unique(meta['groups'],return_inverse=True)
        group_counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=nboot) if nboot else np.zeros((0,len(unique)),dtype=int)
        np.savez_compressed(co/'bootstrap_group_draws.npz',group_ids=unique,record_group_index=inverse,
                            group_counts=group_counts,record_id=ids,seed=np.array(seed))
        profiles=[]
        for si,stage in enumerate(stages):
            raw=np.load(co/f'{stage}_ig.npy',mmap_mode='r')
            require(raw.shape==(2,len(y),256,100) and np.isfinite(raw).all(),'Invalid hidden IG saved axes/data')
            stage_profiles=[]
            for bi,baseline in enumerate(baselines):
                values=np.asarray(raw[bi],dtype=np.float64)
                total=np.abs(values).sum((1,2))
                require(bool((total>0).all()),'Cannot normalize zero-mass hidden IG')
                normalized=np.abs(values)/total[:,None,None]
                signed=values/total[:,None,None]
                profile=normalized.sum(1)
                stage_profiles.append(profile)
                for cls in range(4):
                    for status,flag in enumerate((True,False)):
                        mask=(y==cls)&(correct==flag)
                        require(mask.any(),'Empty class/status stratum')
                        counts[ci,cls,status]=int(mask.sum())
                        means[si,bi,ci,cls,status]=normalized[mask].mean(0)
                        means_signed[si,bi,ci,cls,status]=signed[mask].mean(0)
                        raw_means[si,bi,ci,cls,status]=values[mask].mean(0)
                        if nboot:
                            weights=group_counts[:,inverse[mask]]
                            denominator=weights.sum(1)
                            require(bool((denominator>0).all()),'Bootstrap draw has empty stratum; do not silently drop draws')
                            draws[si,bi,ci,cls,status]=(weights@profile[mask])/denominator[:,None]
                        if bi==0:
                            rows=np.flatnonzero(mask)
                            row=int(rows[hash_order(ids[rows],seed,cohort)[0]])
                            example_rows.append(dict(cohort=cohort,stage=stage,true_class=CLASSES[cls],status=statuses[status],
                                                     record_id=str(ids[row]),record_axis_index=row))
                del values,normalized,signed
            profiles.append(np.stack(stage_profiles))
        # Same-record cross-stage comparison is restricted to reduced temporal profiles.
        for bi,baseline in enumerate(baselines):
            for row in range(len(y)):
                a,b=profiles[0][bi,row],profiles[1][bi,row]
                sim=similarities(a[None],b[None])
                paired_rows.append(dict(cohort=cohort,baseline=baseline,record_id=str(ids[row]),group=str(meta['groups'][row]),
                    true_class=CLASSES[y[row]],cached_correct=bool(correct[row]),temporal_overlap=float(np.minimum(a,b).sum()),
                    temporal_spearman=nullable(sim['spearman'][0]),temporal_top10_overlap=nullable(sim['top10'][0])))
        np.savez_compressed(co/'temporal_profiles.npz',profile=np.stack(profiles).astype(np.float32),**meta)
    means[:,:, -1]=means[:,:,:len(cohorts)].mean(2)
    means_signed[:,:, -1]=means_signed[:,:,:len(cohorts)].mean(2)
    raw_means[:,:, -1]=raw_means[:,:,:len(cohorts)].mean(2)
    if nboot:draws[:,:, -1]=draws[:,:,:len(cohorts)].mean(2)
    temporal=means.sum(-2,dtype=np.float64)
    common=dict(stage_names=np.array(stages),baseline_names=np.array(baselines),cohort_names=np.array(cohort_axis),
                class_names=np.array(CLASSES),status_names=np.array(statuses),patch_start_seconds=np.arange(100)*.05)
    np.savez_compressed(output/'average_maps.npz',absolute_normalized=means,signed_normalized=means_signed,
                        signed_raw_mean=raw_means,counts=counts,**common)
    np.savez_compressed(output/'bootstrap_temporal_profiles.npz',profile=draws,**common)
    comparison_rows=[];profile_rows=[];window_rows=[];stage_rows=[];baseline_rows=[]
    for si,stage in enumerate(stages):
        for bi,baseline in enumerate(baselines):
            for ci,cohort in enumerate(cohort_axis):
                for cls in range(4):
                    a,b=temporal[si,bi,ci,cls]
                    sim=similarities(a[None],b[None])
                    wa=int(np.convolve(a,np.ones(6),mode='valid').argmax())
                    wb=int(np.convolve(b,np.ones(6),mode='valid').argmax())
                    comparison_rows.append(dict(stage=stage,baseline=baseline,cohort=cohort,true_class=CLASSES[cls],
                        correct_error_temporal_overlap=float(np.minimum(a,b).sum()),temporal_spearman=nullable(sim['spearman'][0]),
                        top10_patch_overlap=nullable(sim['top10'][0]),
                        joint_feature_patch_overlap=float(np.minimum(means[si,bi,ci,cls,0],means[si,bi,ci,cls,1]).sum(dtype=np.float64)),
                        correct_peak_patch=int(a.argmax()),error_peak_patch=int(b.argmax()),
                        correct_strongest_6patch_start_index=wa,correct_strongest_6patch_end_exclusive=wa+6,
                        error_strongest_6patch_start_index=wb,error_strongest_6patch_end_exclusive=wb+6,
                        correct_strongest_300ms_start_s=wa*.05,error_strongest_300ms_start_s=wb*.05,
                        strongest_300ms_interval_overlap=max(0,6-abs(wa-wb))/6,
                        correct_strongest_300ms_mass=float(a[wa:wa+6].sum()),error_strongest_300ms_mass=float(b[wb:wb+6].sum())))
                    if nboot:
                        aa,bb=draws[si,bi,ci,cls]
                        ci_a,ci_b=np.quantile(aa,[.025,.975],axis=0),np.quantile(bb,[.025,.975],axis=0)
                        ci_difference=np.quantile(aa-bb,[.025,.975],axis=0)
                    else:
                        ci_a=ci_b=ci_difference=np.full((2,100),np.nan)
                    for patch_index in range(100):
                        profile_rows.append(dict(stage=stage,baseline=baseline,cohort=cohort,true_class=CLASSES[cls],patch_index=patch_index,
                            start_s=patch_index*.05,end_s=(patch_index+1)*.05,correct=float(a[patch_index]),error=float(b[patch_index]),
                            correct_minus_error=float(a[patch_index]-b[patch_index]),correct_ci_low=nullable(ci_a[0,patch_index]),correct_ci_high=nullable(ci_a[1,patch_index]),
                            error_ci_low=nullable(ci_b[0,patch_index]),error_ci_high=nullable(ci_b[1,patch_index]),
                            difference_ci_low=nullable(ci_difference[0,patch_index]),difference_ci_high=nullable(ci_difference[1,patch_index])))
                    for window in range(5):
                        start,end=window*20,(window+1)*20
                        interval=np.quantile((aa-bb)[:,start:end].sum(1),[.025,.975]) if nboot else [np.nan,np.nan]
                        window_rows.append(dict(stage=stage,baseline=baseline,cohort=cohort,true_class=CLASSES[cls],
                            start_patch_index=start,end_patch_exclusive=end,start_s=window,end_s=window+1,
                            correct=float(a[start:end].sum()),error=float(b[start:end].sum()),correct_minus_error=float((a-b)[start:end].sum()),
                            difference_ci_low=nullable(interval[0]),difference_ci_high=nullable(interval[1])))
                    for status in range(2):
                        first,second=temporal[0,bi,ci,cls,status],temporal[1,bi,ci,cls,status]
                        if si==0:
                            stage_rows.append(dict(baseline=baseline,cohort=cohort,true_class=CLASSES[cls],status=statuses[status],
                                temporal_overlap=float(np.minimum(first,second).sum()),
                                temporal_spearman=nullable(similarities(first[None],second[None])['spearman'][0])))
                        if bi==0:
                            first,second=temporal[si,0,ci,cls,status],temporal[si,1,ci,cls,status]
                            baseline_rows.append(dict(stage=stage,cohort=cohort,true_class=CLASSES[cls],status=statuses[status],
                                temporal_overlap=float(np.minimum(first,second).sum()),
                                temporal_spearman=nullable(similarities(first[None],second[None])['spearman'][0])))
    for filename,rows in [('correct_error_comparisons.csv',comparison_rows),('temporal_profiles_with_ci.csv',profile_rows),
                          ('fixed_20patch_window_comparisons.csv',window_rows),('fixed_1s_window_comparisons.csv',window_rows),
                          ('stage_profile_comparisons.csv',stage_rows),
                          ('same_record_stage_comparisons.csv',paired_rows),('baseline_profile_sensitivity.csv',baseline_rows),
                          ('fixed_examples.csv',example_rows)]:write_csv(output/filename,rows)
    stage_titles=['Patch embedding: before PE / CNN fusion','Transformer input: after CNN / SE, before CLS']
    def map_figure(si,ci,signed=False):
        data=(means_signed if signed else means)[si,0,ci].astype(np.float64)*100
        vmax=float(np.max(np.abs(data)))
        diff=data[:,0]-data[:,1];dmax=float(np.max(np.abs(diff)))
        fig,axes=plt.subplots(4,3,figsize=(15,12),constrained_layout=True)
        for cls in range(4):
            for col in range(3):
                ax=axes[cls,col];difference=col==2;value=diff[cls] if difference else data[cls,col]
                lim=dmax if difference else vmax
                im=ax.imshow(value,aspect='auto',interpolation='nearest',origin='lower',extent=(-.5,99.5,-.5,255.5),
                    cmap='RdBu_r' if difference or signed else 'magma',vmin=-lim if difference or signed else 0,vmax=lim)
                ax.set(xlabel='Patch index (0–99)',ylabel='Learned feature index')
                ax.set_yticks([0,64,128,192,255]);ax.set_xticks([0,20,40,60,80,99])
                ax.set_title(f'{CLASSES[cls]} | '+['Correct','Incorrect','Correct − incorrect'][col],fontsize=11)
                if col==1:main_im=im
                if col==2:diff_im=im
        fig.colorbar(main_im,ax=axes[:,:2],shrink=.72,label='Cell attribution / total |IG| (%)')
        fig.colorbar(diff_im,ax=axes[:,2],shrink=.72,label='Correct − incorrect (percentage points)')
        fig.suptitle(stage_titles[si]+f'\n{cohort_axis[ci]} | '+('signed' if signed else 'absolute')+' true-class IG; mean-derived baseline',fontsize=14)
        fig.supxlabel('256 learned features × 100 patches; feature rows are not ECG leads. Each ECG normalized by total absolute IG.\n'+
            ('Institutions weighted equally. ' if ci==len(cohorts) else '')+
            ('Signed values can cancel; use absolute maps for focus. ' if signed else '')+
            'Patch positions are not beat-aligned; CNN / SE features contain upstream context.',fontsize=9)
        save(fig,f'{stages[si]}_{cohort_axis[ci]}_'+('signed' if signed else 'absolute')+'_averages')
    for si,stage in enumerate(stages):
        for ci in range(len(cohort_axis)):map_figure(si,ci)
        map_figure(si,len(cohorts),signed=True)
        fig,axes=plt.subplots(4,2,figsize=(13,11),constrained_layout=True)
        t=np.arange(100)
        for cls in range(4):
            a,b=temporal[si,0,-1,cls]*100
            ax,delta_ax=axes[cls]
            ax.plot(t,a,color='#24609b',label='Correct');ax.plot(t,b,color='#d77b28',label='Incorrect')
            if nboot:
                for status,color in ((0,'#24609b'),(1,'#d77b28')):
                    low,high=np.quantile(draws[si,0,-1,cls,status]*100,[.025,.975],axis=0)
                    ax.fill_between(t,low,high,color=color,alpha=.15)
                low,high=np.quantile((draws[si,0,-1,cls,0]-draws[si,0,-1,cls,1])*100,[.025,.975],axis=0)
                delta_ax.fill_between(t,low,high,color='#62538d',alpha=.2)
            delta_ax.plot(t,a-b,color='#62538d');delta_ax.axhline(0,color='.4',lw=.8)
            ax.set_title(CLASSES[cls]);delta_ax.set_title(CLASSES[cls]+' | correct − incorrect')
            ax.set_ylabel('|IG| share per patch (%)');delta_ax.set_ylabel('Difference (percentage points)')
            ax.legend(frameon=False)
            for aaax in (ax,delta_ax):
                aaax.set(xlim=(-.5,99.5),xlabel='Patch index (0–99)');aaax.set_xticks([0,20,40,60,80,99]);aaax.grid(alpha=.2)
        fig.suptitle(stage_titles[si]+'\nCorrect versus incorrect patch-importance profiles | institutions weighted equally',fontsize=14)
        fig.supxlabel(('Nominal pointwise 95% patient/group bootstrap bands; shared resampling across classes, statuses, stages and baselines.\n' if nboot else 'Pilot only: one ECG per class/status/institution; no confidence intervals.\n')+
            'True-class targets; absolute IG summed over 256 features before patch comparison. No waveform alignment.',fontsize=9)
        save(fig,f'{stage}_pooled_correct_error_profiles')
    fig,axes=plt.subplots(4,2,figsize=(13,10),constrained_layout=True)
    t=np.arange(100)
    for cls in range(4):
        for status in range(2):
            ax=axes[cls,status]
            for si,color in ((0,'#24609b'),(1,'#b14f4d')):
                ax.plot(t,temporal[si,0,-1,cls,status]*100,color=color,label=stages[si].replace('_',' '))
            ax.set(title=f'{CLASSES[cls]} | {statuses[status]}',xlabel='Patch index (0–99)',ylabel='Absolute attribution share (%)',xlim=(-.5,99.5))
            ax.set_xticks([0,20,40,60,80,99])
            ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Same ECGs and true-class target: patch embedding versus Transformer input',fontsize=14)
    fig.supxlabel('Each map normalized independently. These are separate hidden-space paths, not a decomposition of CNN versus attention importance.\nChannel coordinates differ after CNN fusion; compare temporal profiles, not matching feature-row identities.',fontsize=9)
    save(fig,'pooled_stage_temporal_profiles')
    observations=[r for r in comparison_rows if r['baseline']=='mean' and r['cohort']=='pooled']
    report_summary=dict(primary=observations,bootstrap=nboot,requested_bootstrap=bootstrap,seed=seed,
        mean_axes='stage,baseline,cohort,class,status,feature,patch',draw_axes='stage,baseline,cohort,class,status,bootstrap,patch',
        counts=counts.tolist(),cohorts=cohort_axis,n_records=summary['n_records'],pilot_only=summary['pilot_only'],
        n_primary_completeness_failures=summary['n_completeness_failed'],n_fine_completeness_failures=summary['n_fine_completeness_failed'],
        figures_png=len(list(figures.glob('*.png'))),figures_pdf=len(list(figures.glob('*.pdf'))))
    write_json(output/'report_summary.json',report_summary)
    lines=['# Internal patch-vector Integrated Gradients','',
        ('**Pilot only: numeric/runtime check; not a quantitative population analysis.**' if summary['pilot_only'] else f"{summary['n_records']} frozen quantitative ECGs; same records at both boundaries."),'',
        'Two independently integrated boundaries: A = patch embedding output after Conv25/LayerNorm/GELU, before PE; B = CNN/SE output immediately before fixed CLS insertion and Transformer. Both displayed maps have256 learned features ×100 patch positions. These rows are not ECG leads. The literal encoder receives101tokens including CLS; CLS is unchanged and excluded from attribution.', '',
        'The true-class log odds is the target for both correct and incorrect records. Baselines are the hidden representations induced by each raw ECG’s per-lead temporal mean or standardized zero. Each hidden representation is integrated along its own straight line. The complete frozen downstream computation is retained; PE is applied exactly once. Signed sums target the same full-model endpoint difference, but cellwise maps and total absolute magnitudes can differ across representations.', '',
        f"Primary completeness failures: {summary['n_completeness_failed']}; doubled-node completeness failures: {summary['n_fine_completeness_failed']}. See per_record.csv and doubled_node_audits.csv for every check; completeness alone does not establish spatial-map convergence.", '',
        '## Correct versus incorrect patch focus','',
        '| Boundary | Class | Patch-profile overlap | Correct strongest6patches | Incorrect strongest6patches | Window overlap |',
        '|---|---|---:|---|---|---:|']
    for row in observations:
        a,b=row['correct_strongest_6patch_start_index'],row['error_strongest_6patch_start_index']
        lines.append(f"| {row['stage']} | {row['true_class']} | {100*row['correct_error_temporal_overlap']:.2f}% | [{a},{a+6}) | [{b},{b+6}) | {100*row['strongest_300ms_interval_overlap']:.1f}% |")
    lines += ['', 'Patch-profile overlap is the sum of elementwise minima of the two unit-mass group-average patch profiles. It is not the proportion of patients with identical important regions, accuracy, or evidence of equivalence. Strongest6patch windows are descriptive maxima of six adjacent patches, without post-selection confidence intervals. Intervals use zero-based [start,end) indices. Fixed20patch-block contrasts and their nominal intervals are saved separately.', '',
        '## Figures','']
    for stage in stages:
        lines += [f'### {stage.replace("_"," ")}', '',f'![Average absolute IG](figures/{stage}_pooled_absolute_averages.png)','',
                  f'[Signed maps](figures/{stage}_pooled_signed_averages.png) · [Patch-importance profiles](figures/{stage}_pooled_correct_error_profiles.png)','']
    lines += ['[Same-record stage comparison](figures/pooled_stage_temporal_profiles.png)','',
        'Institution-specific absolute maps are also in figures/. All maps preserve the original feature order. Correct/error share one scale within a figure; differences have their own symmetric scale. Each map is divided by its total cellwise absolute IG before averaging; signed values use this same denominator. Pooled averages weight each institution equally. Absolute IG is taken before summing the256features, so positive/negative cancellation cannot conceal focus.', '',
        f'Bootstrap: {nboot} cohort-wide patient/group multinomial draws with seed{seed}; shared multiplicities across class/status/stage/baseline, record-weighted means within institution, equal institution pooling in every replicate. Georgia groups are records when patient linkage is unavailable. Intervals are nominal pointwise95%, conditional on this frozen model and selected sample, not simultaneous or multiplicity-adjusted. These are not matched correct/incorrect patient pairs.', '',
        'Indices0–99 denote the model’s100 patch positions; each patch covers25samples (50ms at500Hz), hence the full recording spans5s. Different ECGs can have different beat phases. B’s Conv7 and global SE produce nonlocal context; a highlighted token identifies an attributed internal representation, not an exclusively local ECG waveform or clinical phase. Different stages have different learned feature coordinates. This analysis does not identify causal reasons for errors, quantify attention versus CNN contribution, or prove clinical plausibility.', '',
        f"Completeness tolerance: {plan.get('completeness_tolerance', 'atol + rtol × absolute endpoint score difference')}. This checks signed attribution sums in log-odds units; normalized display shares are dimensionless.", '',
        '## Reproduction and files','',f'Command: `{plan["command"]}`','',
        'Run source_snapshot/, plan.json, input_verification.json, execution.log and final manifest bind code, checkpoint, exact original inputs and outputs. No training is performed. Each cohort contains selected_inputs.npz, metadata.npz, predictions.npz, <stage>_representations.npz [reference(original,mean,zero),record,feature,patch], <stage>_ig.npy [baseline,record,feature,patch], <stage>_numerical.npz, endpoint/gradient audits and independent doubled-node maps.', '',
        'average_maps.npz contains normalized absolute/signed means and unnormalized signed means. temporal_profiles_with_ci.csv retains all100patches; correct_error_comparisons.csv, fixed_20patch_window_comparisons.csv (also saved under the equivalent1s alias), stage_profile_comparisons.csv, same_record_stage_comparisons.csv and baseline_profile_sensitivity.csv provide comparison details. Bootstrap draws and group multiplicities are saved for independent audit.', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    LOG.info('INTERNAL_IG_REPORT_COMPLETE figures=%d bootstrap=%d',report_summary['figures_png'],nboot)
    return report_summary


def full_ig(args, output):
    """Compute all requested lead×time arrays without choosing display leads or windows."""
    configure(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    device = torch.device(args.device)
    reference = ROOT / 'model/runs/main_v2/main_v2_valf1_earlystop_seed44'
    config_path = ROOT / 'model/configs/best_hyperpara.yaml'
    checkpoint = reference / 'checkpoints/best.pt'
    expected_sha = '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7'
    config, selection = train.read_config(config_path), h.read_json(reference / 'selection.json')
    require(selection['seed'] == 44 and selection['best_epoch'] == 11 and
            selection['model_id'] == 'main_v2', 'Wrong frozen full-model selection')
    require(h.sha256(checkpoint) == selection['best_checkpoint_sha256'] == expected_sha, 'Wrong full-model checkpoint')
    source_paths = [Path(__file__), HERE / 'run.slurm', HERE / 'README.md', ROOT / 'reproduce.py',
                    ROOT / 'tests/test_attribution_overlap.py', config_path, reference / 'selection.json']
    sources = {str(p.relative_to(ROOT)): h.sha256(p) for p in source_paths}
    sources.update(train.source_hashes(config))
    plan = {'started_at_utc': now(), 'command': shlex.join(sys.argv), 'args': vars(args),
            'mode': 'full_model_input_ig', 'checkpoint': str(checkpoint.relative_to(ROOT)),
            'checkpoint_sha256': expected_sha, 'selection': selection, 'source_sha256': sources,
            'target': 'fixed class log-odds z_c-logsumexp(z_other); true and frozen-cache predicted classes; all four classes for original 24 showcase records',
            'sampling': 'up to per_stratum lowest SHA256(seed:cohort:record_id) per primary cohort×true class×cached correctness, union original showcase; showcase-only extras excluded from quantitative summaries; pilot-only contains no quantitative records',
            'quadrature': 'Gauss-Legendre in t; alpha=t^3 and weights include Jacobian 3t^2; straight input path; adaptive completeness then separate doubled-node map audit',
            'baselines': ['mean: fixed detached per-record per-lead temporal mean', 'zero: zero standardized input'],
            'precision': 'FP32 inputs, model, gradients and arrays; eval; parameters frozen; deterministic algorithms; MHA fastpath disabled; math SDPA only; TF32 disabled',
            'array_axes': {'input_ig.npy': ['baseline(mean,zero)', 'target(Normal,CD,STTC,HYP)', 'record', 'lead', 'sample'],
                           'summaries': ['baseline', 'target', 'record', 'lead', 'optional 25-sample patch']},
            'unrequested': 'NaN in maps/QC/summaries and false in target_requested; zero steps; target_valid requires computed finite IG, convergence recorded separately',
            'patch_summary': 'non-overlapping 25-sample sums (50 ms at 500 Hz); absolute and positive/negative computed pointwise before summing; negative values retain negative sign',
            'scope': 'calculation and numerical QA only; no display lead/time/class chosen, no clinical or cross-institution stability conclusion',
            'environment': {'python': sys.version, 'platform': platform.platform(),
                'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'torch', 'scipy', 'matplotlib', 'scikit-learn')},
                'job_id': os.environ.get('SLURM_JOB_ID'), 'step_id': os.environ.get('SLURM_STEP_ID'),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}}
    write_json(output / 'plan.json', plan)
    for name in sources:
        dest = output / 'source_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    LOG.info('FULL_IG_PLAN %s', json.dumps(plan, default=str))
    write_json(output / 'bundle_verification.json', reproduce.verify_bundle())
    write_json(output / 'input_verification.json', reproduce.verify_data(args))
    metadata, data = train.verify_data(config, args.data_dir)
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir, label_dir=args.label_dir,
                                                  georgia_patient_map=None), data['stats_id'])
    # Copy the normalization metadata needed to recover millivolts later; x remains normalized.
    shutil.copy2(args.data_dir / 'normalization_stats.json', output / 'normalization_stats.json')
    normalization = h.read_json(output / 'normalization_stats.json')
    lead_names = normalization['configuration']['canonical_leads']
    require(lead_names == ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'] and
            normalization['configuration']['sampling_rate'] == 500 and
            normalization['physical_unit_before_normalization'] == 'mV' and
            normalization['stats_id'] == data['stats_id'], 'Normalization axes or units differ')
    model = train.build_model(config).float().to(device).eval()
    state = h.load_checkpoint(checkpoint, 'cpu')
    require(state['run_fingerprint'] == selection['run_fingerprint'] and state['epoch'] == 11,
            'Full-model checkpoint metadata mismatch')
    model.load_state_dict(state['model'], strict=True)
    del state
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    records = {'full': {'run': reference, 'selection': selection, 'sha256': expected_sha}}
    summary = {'mode': plan['mode'], 'pilot_only': args.pilot_only, 'cohorts': {}, 'complete': False}
    all_qc, all_leads = [], []
    for cohort in args.cohorts:
        t0 = time.monotonic()
        dataset, caches = get_cohort(cohort, args, metadata, data, external, records)
        cache = caches['full']
        showcase_indices, showcase_x, showcase_audit = full_ig_showcase(args.showcase_run, cohort, cache, expected_sha)
        selected, quantitative, showcase, requested = full_ig_selection(
            cache, cohort, args.per_stratum, args.seed, showcase_indices, args.pilot_only)
        x = np.stack([dataset[int(i)][0].numpy() for i in selected]).astype(np.float32, copy=False)
        require(x.shape == (len(selected), 12, 2500) and np.isfinite(x).all(), 'Unexpected full-model inputs')
        selected_lookup = {int(source): row for row, source in enumerate(selected)}
        require(np.array_equal(x[[selected_lookup[int(i)] for i in showcase_indices]], showcase_x),
                'Showcase waveforms differ from independently loaded frozen input')
        y, ids = cache['y'][selected].astype(np.int64), cache['record_id'][selected].astype(str)
        groups = cache['groups'][selected].astype(str)
        cached = cache['probabilities'][selected].astype(np.float32)
        pred = cached.argmax(1)
        require(np.array_equal(y, np.array([int(dataset[int(i)][1]) for i in selected])), 'Selected labels differ')
        co = output / 'cohorts' / cohort
        co.mkdir(parents=True)
        write_json(co / 'showcase_verification.json', showcase_audit)
        primary = cache['primary']
        full_pred = cache['probabilities'].argmax(1)
        quant_sources = set(selected[quantitative].tolist())
        show_sources = set(showcase_indices.tolist())
        candidates = [{'source_index': int(i), 'record_id': str(cache['record_id'][i]),
            'group': str(cache['groups'][i]), 'true_class': CLASSES[int(cache['y'][i])],
            'cached_predicted_class': CLASSES[int(full_pred[i])], 'cached_correct': bool(full_pred[i] == cache['y'][i]),
            'selection_sha256': hashlib.sha256(f"{args.seed}:{cohort}:{cache['record_id'][i]}".encode()).hexdigest(),
            'quantitative': int(i) in quant_sources, 'showcase': int(i) in show_sources}
            for i in np.flatnonzero(primary)]
        write_csv(co / 'candidate_pool.csv', candidates)
        selected_rows = [{**candidates_row, 'record_axis_index': selected_lookup[candidates_row['source_index']]}
                         for candidates_row in candidates if candidates_row['source_index'] in selected_lookup]
        write_csv(co / 'selected_records.csv', selected_rows)
        np.savez_compressed(co / 'selected_inputs.npz', x=x, y=y, record_id=ids, groups=groups,
            source_indices=selected, quantitative=quantitative, showcase=showcase,
            cached_predicted_class=pred, target_requested=requested,
            baseline_names=np.array(['mean', 'zero']), target_names=np.array(CLASSES),
            lead_names=np.array(lead_names), sample_rate_hz=500)
        n = len(x)
        original = infer(model, torch.as_tensor(x, device=device), args.internal_batch).cpu().numpy()
        fp32_probs = torch.from_numpy(original).softmax(1).numpy()
        xt = torch.as_tensor(x, device=device)
        baseline_logits = np.stack([infer(model,
            xt.mean(2, keepdim=True).expand_as(xt).detach() if name == 'mean' else torch.zeros_like(xt),
            args.internal_batch).cpu().numpy() for name in ('mean', 'zero')])
        del xt
        baseline_probs = torch.from_numpy(baseline_logits).softmax(2).numpy()
        require(np.isfinite(original).all() and np.isfinite(baseline_logits).all(), 'Nonfinite endpoint logits')
        cache_logits = cache.get('logits')
        cached_logits = (cache_logits[selected].astype(np.float32) if cache_logits is not None else
                         np.full_like(original, np.nan))
        # Most historical caches contain probabilities only; do not fabricate raw logits from them.
        np.savez_compressed(co / 'predictions.npz', record_id=ids, y=y, cached_predicted_class=pred,
            fp32_predicted_class=fp32_probs.argmax(1), cached_probabilities=cached,
            fp32_logits=original, fp32_probabilities=fp32_probs, cached_logits=cached_logits,
            cached_logits_available=np.array(cache_logits is not None),
            fp32_minus_cached_probabilities=fp32_probs-cached,
            fp32_minus_cached_logits=original-cached_logits,
            baseline_logits=baseline_logits, baseline_probabilities=baseline_probs)
        audit = {'gradient_checks': [], 'map_convergence': [], 'showcase_verification': showcase_audit,
                 'prediction_precision': {'max_abs_probability_difference': float(np.abs(fp32_probs-cached).max()),
                    'mean_abs_probability_difference': float(np.abs(fp32_probs-cached).mean()),
                    'argmax_changes': int((fp32_probs.argmax(1) != pred).sum()),
                    'changed_record_ids': ids[fp32_probs.argmax(1) != pred].tolist(),
                    'cached_logits_available': cache_logits is not None}}
        showcase_rows = np.flatnonzero(showcase)
        for start in range(0, len(showcase_rows), 2):
            pair = showcase_rows[start:start+2]
            audit['gradient_checks'].append({'record_ids': ids[pair].tolist(), 'targets': y[pair].tolist(),
                **gradient_checks(model, torch.as_tensor(x[pair], device=device), torch.as_tensor(y[pair], device=device))})
        shape = (2, 4, n)
        qc = {name: np.full(shape, np.nan, dtype=np.float32) for name in
              ('completeness_error', 'completeness_tolerance', 'endpoint_score_delta', 'completeness_signed_residual')}
        steps = np.zeros(shape, dtype=np.int32)
        finite = np.zeros(shape, dtype=bool)
        converged = np.zeros(shape, dtype=bool)
        patch = {name: np.full(shape + (12, 100), np.nan, dtype=np.float32)
                 for name in ('signed', 'positive', 'negative', 'absolute')}
        raw = np.lib.format.open_memmap(co / 'input_ig.npy', mode='w+', dtype=np.float32, shape=shape+(12, 2500))
        raw[:] = np.nan
        raw.flush()
        LOG.info('FULL_IG_COHORT_START cohort=%s records=%d quantitative=%d showcase=%d targets_per_baseline=%d',
                 cohort, n, quantitative.sum(), showcase.sum(), requested.sum())
        for bi, bname in enumerate(('mean', 'zero')):
            for target_class in range(4):
                indices = np.flatnonzero(requested[target_class])
                for start in range(0, len(indices), args.record_batch):
                    batch = indices[start:start+args.record_batch]
                    xx = torch.as_tensor(x[batch], device=device)
                    targets = torch.full((len(batch),), target_class, dtype=torch.int64, device=device)
                    baseline = xx.mean(2, keepdim=True).expand_as(xx).detach() if bname == 'mean' else torch.zeros_like(xx)
                    args.retry_context = f'{cohort}/{bname}/{CLASSES[target_class]}/record_rows={batch.tolist()}'
                    attr, err, tol, ns, delta = adaptive_ig(model, xx, baseline, targets, args)
                    a = attr.cpu().numpy()
                    raw[bi, target_class, batch] = a
                    components = {'signed': a, 'positive': np.maximum(a, 0),
                                  'negative': np.minimum(a, 0), 'absolute': np.abs(a)}
                    for key, values in components.items():
                        patch[key][bi, target_class, batch] = values.reshape(-1, 12, 100, 25).sum(3)
                    for key, value in (('completeness_error', err), ('completeness_tolerance', tol),
                                       ('endpoint_score_delta', delta),
                                       ('completeness_signed_residual', attr.flatten(1).sum(1)-delta)):
                        qc[key][bi, target_class, batch] = value.cpu().numpy()
                    steps[bi, target_class, batch] = ns.cpu().numpy()
                    finite[bi, target_class, batch] = np.isfinite(a).all(axis=(1, 2))
                    converged[bi, target_class, batch] = (err <= tol).cpu().numpy()
                    raw.flush()
                    write_json(co / 'progress.json', {'updated_at_utc': now(), 'baseline': bname,
                        'target_class': CLASSES[target_class], 'completed_target_records': int(finite.sum()),
                        'requested_target_records': int(2*requested.sum()),
                        'completeness_failures_so_far': int((finite & ~converged).sum())})
                    LOG.info('FULL_IG cohort=%s baseline=%s target=%s progress=%d/%d completeness_failed=%d max_nodes=%d',
                             cohort, bname, CLASSES[target_class], min(start+len(batch), len(indices)), len(indices),
                             int((err > tol).sum()), int(ns.max()))
                # Audit all preselected showcase maps, keeping the original and fine maps separately.
                for idx in showcase_rows:
                    xx = torch.as_tensor(x[idx:idx+1], device=device)
                    targets = torch.tensor([target_class], dtype=torch.int64, device=device)
                    baseline = xx.mean(2, keepdim=True).expand_as(xx).detach() if bname == 'mean' else torch.zeros_like(xx)
                    n2 = int(steps[bi, target_class, idx])*2
                    fine = integrated_gradients(model, xx, baseline, targets, n2, args.internal_batch).cpu().numpy()[0]
                    require(np.isfinite(fine).all(), 'Nonfinite doubled-step showcase IG')
                    fine_abs = np.abs(fine).reshape(12, 100, 25).sum(2)
                    original_raw = raw[bi, target_class, idx]
                    sim = similarities(patch['absolute'][bi, target_class, idx].reshape(1, -1), fine_abs.reshape(1, -1))
                    denominator = float(np.linalg.norm(original_raw)*np.linalg.norm(fine))
                    cosine = float(np.dot(original_raw.ravel(), fine.ravel()) / denominator) if denominator > 0 else None
                    row = {'record_id': str(ids[idx]), 'baseline': bname, 'target_class': CLASSES[target_class],
                        'steps_original': int(steps[bi, target_class, idx]), 'steps_fine': n2,
                        'absolute_patch_spearman': nullable(sim['spearman'][0]),
                        'absolute_patch_top10_overlap': nullable(sim['top10'][0]), 'signed_raw_cosine': cosine,
                        'signed_raw_relative_l1': float(np.abs(original_raw-fine).sum()/max(np.abs(fine).sum(), 1e-10)),
                        'fine_completeness_error': float(abs(fine.sum()-qc['endpoint_score_delta'][bi, target_class, idx])),
                        'fine_completeness_tolerance': float(qc['completeness_tolerance'][bi, target_class, idx])}
                    audit['map_convergence'].append(row)
                    fine_dir = co / 'showcase_doubled_nodes'
                    fine_dir.mkdir(exist_ok=True)
                    np.save(fine_dir / f'baseline{bi}_target{target_class}_record{idx}.npy', fine)
                    LOG.info('FULL_IG_MAP_AUDIT %s', json.dumps(row))
                    write_json(co / 'audit.json', audit)
        raw.flush()
        del raw
        if hasattr(args, 'retry_context'):
            del args.retry_context
        leads = {key: value.sum(4) for key, value in patch.items()}
        require(np.array_equal(finite, np.broadcast_to(requested, shape)), 'Requested targets not all computed')
        np.savez_compressed(co / 'numerical.npz', record_id=ids, groups=groups, y=y,
            source_indices=selected, quantitative=quantitative, showcase=showcase,
            target_requested=requested, target_valid=finite, finite=finite, converged=converged,
            baseline_names=np.array(['mean', 'zero']), target_names=np.array(CLASSES),
            ig_steps=steps, **qc, **{'attribution_'+k+'_patch': v for k, v in patch.items()},
            **{'attribution_'+k+'_lead': v for k, v in leads.items()})
        for bi, bname in enumerate(('mean', 'zero')):
            for target_class, idx in zip(*np.where(requested)):
                common = {'cohort': cohort, 'record_id': str(ids[idx]), 'group': str(groups[idx]),
                    'record_axis_index': int(idx), 'true_class': CLASSES[y[idx]],
                    'cached_predicted_class': CLASSES[pred[idx]], 'fp32_predicted_class': CLASSES[fp32_probs[idx].argmax()],
                    'cached_correct': bool(pred[idx] == y[idx]), 'prediction_precision_changed': bool(fp32_probs[idx].argmax() != pred[idx]),
                    'quantitative': bool(quantitative[idx]), 'showcase': bool(showcase[idx]),
                    'baseline': bname, 'target_class': CLASSES[target_class]}
                all_qc.append({**common, 'finite': bool(finite[bi, target_class, idx]),
                    'converged': bool(converged[bi, target_class, idx]), 'steps': int(steps[bi, target_class, idx]),
                    **{k: float(v[bi, target_class, idx]) for k, v in qc.items()}})
                for li, lname in enumerate(lead_names):
                    all_leads.append({**common, 'lead': lname,
                        **{k: float(v[bi, target_class, idx, li]) for k, v in leads.items()}})
        strata = [{'true_class': CLASSES[c], 'cached_correct': correct,
                   'candidate_count': int((primary & (cache['y'] == c) & ((full_pred == cache['y']) == correct)).sum()),
                   'quantitative_count': int((quantitative & (y == c) & ((pred == y) == correct)).sum()),
                   'showcase_count': int((showcase & (y == c) & ((pred == y) == correct)).sum())}
                  for c in range(4) for correct in (True, False)]
        co_summary = {'n_records': n, 'n_quantitative': int(quantitative.sum()), 'n_showcase': int(showcase.sum()),
            'n_showcase_only': int((showcase & ~quantitative).sum()), 'n_attributions': int(finite.sum()),
            'n_completeness_failed': int((finite & ~converged).sum()), 'n_doubled_node_audits': len(audit['map_convergence']),
            'prediction_precision': audit['prediction_precision'], 'strata': strata,
            'prediction_cache_sha256': h.sha256(reference / 'evaluations/frozen_test/predictions' / (cohort+'_predictions.npz')),
            'seconds': time.monotonic()-t0, 'finished_at_utc': now()}
        map_rows = audit['map_convergence']
        co_summary['map_convergence'] = {
            'n_maps': len(map_rows),
            'fine_completeness_failed': sum(r['fine_completeness_error'] > r['fine_completeness_tolerance'] for r in map_rows),
            'max_signed_raw_relative_l1': max(r['signed_raw_relative_l1'] for r in map_rows),
            'median_signed_raw_relative_l1': float(np.median([r['signed_raw_relative_l1'] for r in map_rows])),
            'min_signed_raw_cosine': min((r['signed_raw_cosine'] for r in map_rows
                                         if r['signed_raw_cosine'] is not None), default=None),
            'min_absolute_patch_spearman': min((r['absolute_patch_spearman'] for r in map_rows
                                              if r['absolute_patch_spearman'] is not None), default=None),
            'min_absolute_patch_top10_overlap': min((r['absolute_patch_top10_overlap'] for r in map_rows
                                                   if r['absolute_patch_top10_overlap'] is not None), default=None)}
        summary['cohorts'][cohort] = co_summary
        write_json(co / 'audit.json', audit)
        write_json(co / 'status.json', {'status': 'completed', **co_summary})
        write_json(output / 'summary.json', summary)
        write_csv(output / 'per_target_qc.csv', all_qc)
        write_csv(output / 'per_lead_summary.csv', all_leads)
        LOG.info('FULL_IG_COHORT_COMPLETE %s %s', cohort, json.dumps(co_summary))
        del dataset, x
    require(h.sha256(checkpoint) == expected_sha, 'Checkpoint changed during full IG')
    require(all(h.sha256(ROOT / p) == digest for p, digest in sources.items()), 'Source changed during full IG')
    summary.update(complete=True, status='completed', finished_at_utc=now(),
        n_total=sum(c['n_records'] for c in summary['cohorts'].values()),
        n_quantitative_total=sum(c['n_quantitative'] for c in summary['cohorts'].values()),
        n_attributions_total=sum(c['n_attributions'] for c in summary['cohorts'].values()),
        n_completeness_failed_total=sum(c['n_completeness_failed'] for c in summary['cohorts'].values()))
    summary.update(n_records=summary['n_total'], n_target_pairs=summary['n_attributions_total']//2,
                   completeness_failed=summary['n_completeness_failed_total'])
    write_json(output / 'summary.json', summary)
    LOG.info('FULL_IG_COMPLETE %s', json.dumps(summary))


def run(args, output):
    configure(args)
    device = torch.device(args.device)
    models, records = load_models(device)
    sources = {str(p.relative_to(ROOT)): h.sha256(p) for p in [Path(__file__), HERE/'run.slurm', HERE/'README.md', ROOT/'reproduce.py', ROOT/'tests/test_attribution_overlap.py']}
    for entry in records.values():
        sources.update(train.source_hashes(entry['config']))
        for filename in ('config.resolved.yaml','selection.json'):
            p = entry['run']/filename
            sources[str(p.relative_to(ROOT))] = h.sha256(p)
    plan = {'started_at_utc':now(), 'command':shlex.join(sys.argv), 'args':vars(args),
            'models':{k:{'name':MODELS[k], 'checkpoint_sha256':v['sha256'], 'selection':v['selection']} for k,v in records.items()},
            'target':'fixed true class; z_y - logsumexp(z_other); margin is log odds',
            'quadrature':'Gauss-Legendre in t with alpha=t^3 and Jacobian3t^2; unchanged IG path integral, more nodes near baseline; changed after pilot_v1 numerical failures, not based on overlap results',
            'baselines':['per-lead original-record temporal mean, fixed/detached along path', 'zero standardized input sensitivity'],
            'sampling':'lowest SHA256(seed:cohort:record_id) up to per_class in each true class; errors included; balanced-record estimand, not population prevalence',
            'source_sha256':sources, 'environment':{'python':sys.version, 'platform':platform.platform(),
            'packages':{p:importlib.metadata.version(p) for p in ('numpy','torch','scipy','matplotlib','scikit-learn')},
            'job_id':os.environ.get('SLURM_JOB_ID'), 'step_id':os.environ.get('SLURM_STEP_ID'),
            'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None},
            'scope':'frozen retrained models; no training, no attention/CKA or architecture intervention',
            'caveats':'one training seed; previously observed test cohorts; mean and zero baselines are low-information references, not physiological ECG; signed-support deletion may include negative evidence at larger budgets; random masks match patch count but not contiguous-run geometry'}
    write_json(output/'plan.json', plan)
    for name in sources:
        dest = output/'source_snapshot'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
    LOG.info('PLAN %s', json.dumps(plan,default=str))
    write_json(output/'bundle_verification.json', reproduce.verify_bundle())
    write_json(output/'input_verification.json', reproduce.verify_data(args))
    metadata, data = train.verify_data(records['C']['config'], args.data_dir)
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir,label_dir=args.label_dir,georgia_patient_map=None), data['stats_id'])
    training = h.load_split(args.data_dir,'train',data['split_hashes']['train'])
    training_y = training.tensors[1].numpy()
    training_ids = metadata['train']['record_id'].astype(str)
    ref_indices = []
    for cls in range(4):
        eligible = np.flatnonzero(training_y==cls)
        order = hash_order(training_ids[eligible],args.seed,'training_reference')
        ref_indices.append(int(eligible[order[0]]))
    references = training.tensors[0][ref_indices].numpy().copy()
    np.savez_compressed(output/'training_references.npz',x=references,source_indices=np.array(ref_indices),record_id=training_ids[ref_indices],y=training_y[ref_indices])
    del training
    audits, agreement = {}, {}
    for cohort in args.cohorts:
        t0 = time.monotonic()
        dataset, caches = get_cohort(cohort,args,metadata,data,external,records)
        cache = caches['C']
        selected = select_records(cache,cohort,args.per_class,args.seed)
        x = np.stack([dataset[int(i)][0].numpy() for i in selected])
        y = cache['y'][selected]
        ids, groups = cache['record_id'][selected].astype(str), cache['groups'][selected].astype(str)
        co = output/'cohorts'/cohort
        co.mkdir(parents=True)
        np.savez_compressed(co/'selected_inputs.npz', x=x,y=y,record_id=ids,groups=groups,source_indices=selected)
        write_csv(co/'selected_records.csv', [{'source_index':int(idx),'record_id':str(ids[j]),'group':str(groups[j]),'true_class':CLASSES[int(y[j])]} for j,idx in enumerate(selected)])
        mask = cache['primary']
        cp,tp = caches['C']['probabilities'][mask].argmax(1),caches['T']['probabilities'][mask].argmax(1)
        yy = cache['y'][mask]
        agreement[cohort] = {CLASSES[c] if c>=0 else 'all':{'n':int(m.sum()),'prediction_agreement':float((cp[m]==tp[m]).mean()),
             'both_correct':float(((cp[m]==yy[m])&(tp[m]==yy[m])).mean()),'both_wrong':float(((cp[m]!=yy[m])&(tp[m]!=yy[m])).mean())}
             for c,m in [(-1,np.ones(len(yy),bool))]+[(c,yy==c) for c in range(4)]}
        require(np.array_equal(y,np.array([int(dataset[int(i)][1]) for i in selected])), 'Selected labels mismatch')
        n = len(x)
        signed = np.empty((2,2,n,12,100),dtype=np.float32)
        absolute = np.empty_like(signed)
        errors = np.empty((2,2,n),dtype=np.float32)
        tolerances = np.empty_like(errors)
        score_deltas = np.empty_like(errors)
        signed_residuals = np.empty_like(errors)
        steps = np.empty((2,2,n),dtype=np.int32)
        logits_saved = np.empty((2,n,4),dtype=np.float32)
        raw = np.lib.format.open_memmap(co/'input_ig.npy',mode='w+',dtype=np.float32,shape=(2,2,n,12,2500))
        audits[cohort] = {'gradients':{},'map_convergence':[], 'prediction_precision':{}}
        LOG.info('COHORT_START %s n=%d classes=%s',cohort,n,np.bincount(y,minlength=4).tolist())
        for mi,(key,model) in enumerate(models.items()):
            xt = torch.as_tensor(x[:2],device=device)
            yt = torch.as_tensor(y[:2],device=device)
            audits[cohort]['gradients'][key] = gradient_checks(model,xt,yt)
            # FP32 can differ from historical BF16; report, never change targets.
            original = infer(model,torch.as_tensor(x,device=device),args.internal_batch).cpu().numpy()
            logits_saved[mi] = original
            cached = caches[key]['probabilities'][selected]
            p = torch.from_numpy(original).softmax(1).numpy()
            audits[cohort]['prediction_precision'][key] = {'fp32_vs_cached_bf16_probability_max_abs':float(np.max(np.abs(p-cached))),
                 'argmax_changes':int(np.sum(p.argmax(1)!=cached.argmax(1)))}
            for bi,bname in enumerate(('mean','zero')):
                for start in range(0,n,args.record_batch):
                    end = min(n,start+args.record_batch)
                    xx = torch.as_tensor(x[start:end],device=device)
                    target = torch.as_tensor(y[start:end],device=device)
                    baseline = xx.mean(2,keepdim=True).expand_as(xx).detach() if bname=='mean' else torch.zeros_like(xx)
                    attr,err,tol,ns,endpoint_delta = adaptive_ig(model,xx,baseline,target,args)
                    a = attr.cpu().numpy()
                    raw[bi,mi,start:end] = a
                    signed[bi,mi,start:end] = a.reshape(-1,12,100,25).sum(3)
                    absolute[bi,mi,start:end] = np.abs(a).reshape(-1,12,100,25).sum(3)
                    errors[bi,mi,start:end],tolerances[bi,mi,start:end],steps[bi,mi,start:end] = err.cpu().numpy(),tol.cpu().numpy(),ns.cpu().numpy()
                    score_deltas[bi,mi,start:end] = endpoint_delta.cpu().numpy()
                    signed_residuals[bi,mi,start:end] = (attr.flatten(1).sum(1)-endpoint_delta).cpu().numpy()
                    if start % 32 == 0 or end == n:
                        raw.flush()
                        LOG.info('IG %s model=%s baseline=%s progress=%d/%d residual_fail=%d max_steps=%d',cohort,key,bname,end,n,int((err>tol).sum()),int(ns.max()))
                # Numerical map convergence on fixed first records in every true-class stratum.
                pilot = np.concatenate([np.flatnonzero(y==c)[:args.audit_per_class] for c in range(4)])
                for idx in pilot:
                    xx = torch.as_tensor(x[idx:idx+1],device=device)
                    target = torch.as_tensor(y[idx:idx+1],device=device)
                    base = xx.mean(2,keepdim=True).expand_as(xx).detach() if bname=='mean' else torch.zeros_like(xx)
                    n2 = min(int(steps[bi,mi,idx])*2,args.max_steps*2)
                    fine = integrated_gradients(model,xx,base,target,n2,args.internal_batch).cpu().numpy()
                    fine_abs = np.abs(fine).reshape(1,12,100,25).sum(3).reshape(1,-1)
                    sim = similarities(absolute[bi,mi,idx:idx+1].reshape(1,-1),fine_abs)
                    audits[cohort]['map_convergence'].append({'model':key,'baseline':bname,'record_id':str(ids[idx]),'class':int(y[idx]),
                         'steps_original':int(steps[bi,mi,idx]),'steps_fine':n2,
                         'absolute_map_spearman':nullable(sim['spearman'][0]),'top10_overlap':nullable(sim['top10'][0]),
                         'relative_l1':float(np.abs(raw[bi,mi,idx]-fine[0]).sum()/max(np.abs(fine).sum(),1e-10))})
                write_json(output/'audit.json',audits)
        raw.flush()
        del raw
        audits[cohort]['sanity'] = reference_sanity(models,records,x,y,ids,absolute,signed,references,args,co)
        occ = occlusion(models,x,y,signed[0],absolute[0],ids,args)
        for mi in range(2):
            expected = score(torch.from_numpy(logits_saved[mi]),torch.from_numpy(y)).numpy()
            np.testing.assert_allclose(occ['occluded_margin'][:,:,mi,:,0],np.broadcast_to(expected,occ['occluded_margin'][:,:,mi,:,0].shape),atol=3e-5,rtol=3e-4)
        np.savez_compressed(co/'numerical.npz',record_id=ids,groups=groups,y=y,baseline_names=np.array(['mean','zero']),
             attribution_abs_patch=absolute,attribution_signed_patch=signed,original_logits=logits_saved,
             completeness_error=errors,completeness_tolerance=tolerances,ig_steps=steps,
             endpoint_score_delta=score_deltas,completeness_signed_residual=signed_residuals,**occ)
        write_json(output/'full_cache_agreement.json',agreement)
        write_json(output/'audit.json',audits)
        write_json(co/'status.json',{'status':'completed','n_records':n,'finished_at_utc':now(),'seconds':time.monotonic()-t0,
              'ig_completeness_failed':int((errors>tolerances).sum())})
        LOG.info('COHORT_COMPLETE %s seconds=%.1f completeness_failed=%d',cohort,time.monotonic()-t0,int((errors>tolerances).sum()))
    report(output,args.bootstrap,args.seed)

def report(output, bootstrap=1000, seed=20261208):
    """Rebuild selected-sample reports from saved numerical arrays; no model calls."""
    import csv
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    files = sorted((output / 'cohorts').glob('*/numerical.npz'))
    if not files:
        raise ValueError('No cohort numerical.npz files available for reporting')
    if bootstrap < 1:
        raise ValueError('bootstrap must be positive')
    expected = list(COHORTS)
    full_sizes = {'test': 1798, 'chapman_shaoxing': 8795, 'georgia': 8486}
    summary = {'report_seed': seed, 'bootstrap_repetitions': bootstrap, 'cohorts': {},
               'estimand': 'Equal-weight mean of available true-class means in the deterministically selected sample; not the original cohort prevalence-weighted mean.',
               'bootstrap': 'Shared paired cluster draws within patient class-signature strata; mixed-class patients remain intact. Georgia groups are records. Percentile 95% intervals condition on these fitted seed44 checkpoints and selected records.',
               'limitations': ['No training-seed uncertainty or multiplicity correction.',
                               'Previously inspected cohorts; exploratory evidence, not fresh blind validation.',
                               'Retrained-model input dependence does not establish isolated-operator equivalence.',
                               'Interpolation and baseline replacement are synthetic perturbations.']}
    audits = json.loads((output / 'audit.json').read_text()) if (output / 'audit.json').exists() else {}
    saved_plan = json.loads((output / 'plan.json').read_text()) if (output / 'plan.json').exists() else {}
    selection_seed = int(saved_plan.get('args', {}).get('seed', seed))
    summary['top_overlap_definition'] = 'Overlap divided by k, with k=round(D*0.10) or round(D*0.20); D=1200 lead-patch cells or D=100 time patches.'
    summary['example_selection'] = 'Lowest SHA256(original_selection_seed:cohort:record_id) within each available true class among saved selected records; no attribution or prediction-based selection.'
    per_records, curve_rows, plot_data = [], [], {}
    defaults = ['C_support', 'T_support', 'C_abs', 'T_abs', 'C_low', 'T_low', 'amplitude'] + [f'random_{j:02d}' for j in range(10)]

    def csv_out(path, rows):
        names = list(dict.fromkeys(k for row in rows for k in row))
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)

    def sim(a, b):
        values = similarities(a, b)
        return values if isinstance(values, dict) else dict(zip(('spearman', 'cosine', 'top10', 'top20'), values))

    def finite(value):
        return float(value) if np.isfinite(value) else None

    for file in files:
        cohort = file.parent.name
        LOG.info('REPORT cohort=%s path=%s', cohort, file)
        with np.load(file, allow_pickle=False) as archive:
            d = {key: archive[key] for key in archive.files}
        y, groups, ids = d['y'].astype(int), d['groups'].astype(str), d['record_id'].astype(str)
        n = len(y)
        if not n or len(np.unique(ids)) != n:
            raise ValueError(f'{cohort}: empty cohort or duplicate record IDs')
        labels = [int(c) for c in np.unique(y)]
        unique, inv = np.unique(groups, return_inverse=True)
        strata = {}
        for g in range(len(unique)):
            signature = tuple(np.unique(y[inv == g]).tolist())
            strata.setdefault(signature, []).append(g)
        salt = int.from_bytes(hashlib.sha256(f'{seed}:{cohort}:bootstrap'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(salt)
        group_weights = np.zeros((bootstrap, len(unique)), dtype=np.int32)
        for members in strata.values():
            members = np.asarray(members)
            draws = members[rng.integers(len(members), size=(bootstrap, len(members)))]
            np.add.at(group_weights, (np.arange(bootstrap)[:, None], draws), 1)
        weights = group_weights[:, inv].astype(float)
        masks = {'class_balanced': np.ones(n, dtype=bool)}
        masks.update({str(CLASSES[c]): y == c for c in labels})

        def stats(values, which='class_balanced'):
            values = np.asarray(values, dtype=float)
            eligible = masks[which] & np.isfinite(values)
            active_classes = labels if which == 'class_balanced' else [int(y[np.flatnonzero(masks[which])[0]])]
            means, draws = [], []
            for c in active_classes:
                take = eligible & (y == c)
                if not take.any():
                    continue
                means.append(float(values[take].mean()))
                denom = weights[:, take].sum(1)
                draws.append(np.divide(weights[:, take] @ values[take], denom, out=np.full(bootstrap, np.nan), where=denom > 0))
            valid_draws = np.mean(np.stack(draws), axis=0) if draws else np.full(bootstrap, np.nan)
            valid_draws = valid_draws[np.isfinite(valid_draws)]
            ci = np.quantile(valid_draws, [.025, .975]).tolist() if len(valid_draws) else [None, None]
            return {'mean': float(np.mean(means)) if means else None, 'ci95': ci,
                    'n_valid': int(eligible.sum()), 'n_total': int(masks[which].sum()),
                    'n_groups_valid': int(len(np.unique(groups[eligible]))), 'n_classes_valid': len(means),
                    'n_bootstrap_valid': len(valid_draws)}

        logits = d['original_logits'].astype(float)
        shifted = logits - logits.max(-1, keepdims=True)
        probabilities = np.exp(shifted); probabilities /= probabilities.sum(-1, keepdims=True)
        target_probability = probabilities[:, np.arange(n), y]
        other = np.where(np.arange(4)[None, None, :] == y[None, :, None], -np.inf, logits)
        mx = other.max(-1)
        target_margin = logits[:, np.arange(n), y] - mx - np.log(np.exp(other - mx[..., None]).sum(-1))
        correct = logits.argmax(-1) == y[None, :]
        rows = [{'cohort': cohort, 'record_id': ids[i], 'group': groups[i], 'true_class': str(CLASSES[y[i]]),
                 'C_correct': int(correct[0, i]), 'T_correct': int(correct[1, i])} for i in range(n)]
        result = {'records': n, 'groups': len(unique), 'full_primary_cohort_records': full_sizes.get(cohort),
                  'class_counts': {str(CLASSES[c]): int((y == c).sum()) for c in labels},
                  'bootstrap_unit': 'record' if cohort == 'georgia' else 'patient',
                  'class_signature_strata': {','.join(map(str, k)): len(v) for k, v in strata.items()},
                  'metrics': {}, 'numerical_file': str(file.relative_to(output))}

        def register(key, values, **meta):
            values = np.asarray(values, dtype=float)
            strata_stats = {name: stats(values, name) for name in masks}
            if meta.get('kind') in ('mismatched_record_control', 'paired_similarity_contrast'):
                reason = ('Descriptive only: a shuffled row depends on both its source and target patients; '
                          'source-group bootstrap does not account for the crossed source/target dependence. '
                          'No valid confidence interval is reported for this control or its matched-minus-control contrast.')
                meta['uncertainty_status'] = reason
                for value in strata_stats.values():
                    value['ci95'] = [None, None]
                    value['n_bootstrap_valid'] = 0
                    value['uncertainty_status'] = reason
            result['metrics'][key] = dict(meta, strata=strata_stats)
            for i, value in enumerate(values):
                rows[i][key] = finite(value)

        permutations = np.arange(n)
        shuffle_seed = int.from_bytes(hashlib.sha256(f'{seed}:{cohort}:shuffle'.encode()).digest()[:8], 'little')
        shuffle_rng = np.random.default_rng(shuffle_seed)
        for c in labels:
            indexes = np.flatnonzero(y == c)
            order = shuffle_rng.permutation(indexes)
            if len(order) > 1:
                permutations[order] = np.roll(order, 1)
        shuffle_valid = np.array([(y == c).sum() > 1 for c in y])
        result['shuffle_control'] = 'One deterministic within-true-class derangement; different records may share a patient. Singleton classes excluded. This is a mismatched-record descriptive control, not a full permutation test.'
        result['shuffle_seed'] = shuffle_seed
        csv_out(file.parent / 'shuffle_control.csv', [
            {'source_index': i, 'source_record_id': ids[i], 'source_group': groups[i],
             'target_index': int(permutations[i]), 'target_record_id': ids[permutations[i]],
             'target_group': groups[permutations[i]], 'true_class': str(CLASSES[y[i]]),
             'valid_derangement': bool(shuffle_valid[i])} for i in range(n)])
        baseline_names = d['baseline_names'].astype(str).tolist()
        for bi, baseline in enumerate(baseline_names):
            absolute = d['attribution_abs_patch'][bi]
            signed = d['attribution_signed_patch'][bi]
            for grid, maps in [('leadpatch', absolute.reshape(2, n, -1)), ('patch', absolute.sum(2))]:
                matched = sim(maps[0], maps[1]); shuffled = sim(maps[0], maps[1, permutations])
                for metric, values in matched.items():
                    control = np.asarray(shuffled[metric], dtype=float).copy(); control[~shuffle_valid] = np.nan
                    key = f'{baseline}_{grid}_{metric}'
                    register(key, values, kind='attribution_similarity', baseline=baseline, grid=grid)
                    register(key + '_shuffled', control, kind='mismatched_record_control')
                    register(key + '_minus_shuffled', np.asarray(values) - control, kind='paired_similarity_contrast')
                if baseline == 'mean' and grid == 'leadpatch':
                    control_rho = np.asarray(shuffled['spearman'], dtype=float).copy(); control_rho[~shuffle_valid] = np.nan
                    plot_data.setdefault(cohort, {})['similarity'] = (y, matched['spearman'], control_rho)
            register(f'{baseline}_signed_patch_cosine', sim(signed.sum(2)[0], signed.sum(2)[1])['cosine'], kind='signed_attribution_similarity')
        if 'mean' in baseline_names and 'zero' in baseline_names:
            mean_index, zero_index = baseline_names.index('mean'), baseline_names.index('zero')
            for mi, model in enumerate(('C', 'T')):
                mean_map = d['attribution_abs_patch'][mean_index, mi]
                zero_map = d['attribution_abs_patch'][zero_index, mi]
                for grid, left, right in [('leadpatch', mean_map.reshape(n, -1), zero_map.reshape(n, -1)),
                                          ('patch', mean_map.sum(1), zero_map.sum(1))]:
                    stability = sim(left, right)
                    for metric in ('spearman', 'top10'):
                        register(f'{model}_mean_vs_zero_{grid}_{metric}', stability[metric],
                                 kind='within_model_baseline_stability', model=model, grid=grid)
        sanity = audits.get(cohort, {}).get('sanity', {})
        sanity_rows = sanity.get('rows', []) if isinstance(sanity, dict) else []
        result['sanity'] = {'available': bool(sanity_rows), 'status': 'available_descriptive' if sanity_rows else 'not_available',
                            'randomization': sanity.get('randomization') if isinstance(sanity, dict) else None,
                            'training_references': sanity.get('training_references') if isinstance(sanity, dict) else None,
                            'models': {}}
        for model in ('C', 'T'):
            model_rows = [r for r in sanity_rows if r.get('model') == model]
            model_summary = {'n_records': len(model_rows), 'comparisons': {}}
            for comparison in ('randomized_vs_trained_mean', 'real_training_reference_vs_mean'):
                metric_summary = {}
                for metric in ('spearman', 'cosine', 'top10', 'top20'):
                    values = np.asarray([r.get(comparison, {}).get(metric) for r in model_rows], dtype=float)
                    values = values[np.isfinite(values)]
                    metric_summary[metric] = {'n_valid': len(values), 'mean': float(values.mean()) if len(values) else None,
                                               'median': float(np.median(values)) if len(values) else None}
                model_summary['comparisons'][comparison] = metric_summary
            for field in ('randomized_signed_leadpatch_cosine', 'training_reference_signed_leadpatch_cosine'):
                values = np.asarray([r.get(field) for r in model_rows], dtype=float)
                values = values[np.isfinite(values)]
                model_summary[field] = {'n_valid': len(values), 'mean': float(values.mean()) if len(values) else None,
                                        'median': float(np.median(values)) if len(values) else None,
                                        'uncertainty_status': 'Descriptive fixed audit subset; no confidence interval or pass threshold.'}
            random_checks = [(r.get('randomized_completeness_error'), r.get('randomized_tolerance')) for r in model_rows]
            reference_checks = [(v.get('absolute_error'), v.get('tolerance')) for r in model_rows for v in r.get('reference_completeness', [])]
            for name, pairs in [('randomized_completeness', random_checks), ('training_reference_completeness', reference_checks)]:
                valid_pairs = [(e, t) for e, t in pairs if e is not None and t is not None and np.isfinite(e) and np.isfinite(t)]
                model_summary[name] = {'available': bool(valid_pairs), 'n_checks': len(valid_pairs),
                                       'n_failed': sum(abs(e) > t for e, t in valid_pairs)}
            result['sanity']['models'][model] = model_summary
        input_file = file.parent / 'selected_inputs.npz'
        result['examples'] = {'available': input_file.exists(), 'selection_seed': selection_seed, 'records': [],
                              'display': 'Mean-baseline absolute 12-lead x 100-patch IG divided by each map\'s own L1 sum; raw attribution arrays are unchanged.'}
        if input_file.exists():
            with np.load(input_file, allow_pickle=False) as inputs:
                if not (np.array_equal(inputs['record_id'].astype(str), ids) and np.array_equal(inputs['y'], y)
                        and np.array_equal(inputs['groups'].astype(str), groups) and inputs['x'].shape == (n, 12, 2500)):
                    raise ValueError(f'{cohort}: selected input/attribution record alignment mismatch')
                examples = []
                for c in labels:
                    index = min(np.flatnonzero(y == c), key=lambda i: hashlib.sha256(f'{selection_seed}:{cohort}:{ids[i]}'.encode()).digest())
                    example = {'record_id': ids[index], 'true_class': c, 'C_predicted': int(logits[0, index].argmax()),
                               'T_predicted': int(logits[1, index].argmax()), 'source_index': int(index)}
                    result['examples']['records'].append(example)
                    examples.append(dict(example, waveform=inputs['x'][index, 1].copy(),
                                         maps=d['attribution_abs_patch'][baseline_names.index('mean'), :, index].copy()))
                plot_data.setdefault(cohort, {})['examples'] = examples
        error = np.abs(d['completeness_error']); tolerance = d['completeness_tolerance']
        result['integration'] = {'failed_completeness': int((error > tolerance).sum()), 'total': int(error.size),
                                 'max_absolute_error': finite(error.max()),
                                 'steps_histogram': {str(int(s)): int((d['ig_steps'] == s).sum()) for s in np.unique(d['ig_steps'])}}
        result['integration']['failure_rate'] = float(np.mean(error > tolerance))
        result['integration']['by_model_baseline'] = {}
        checks = audits.get(cohort, {}).get('map_convergence', [])
        result['integration']['map_convergence_audit'] = {'available': bool(checks), 'n_checks': len(checks)}
        for field in ('relative_l1', 'absolute_map_spearman', 'top10_overlap'):
            values = np.asarray([c[field] for c in checks if field in c], dtype=float)
            values = values[np.isfinite(values)]
            result['integration']['map_convergence_audit'][field] = ({'min': float(values.min()), 'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)), 'max': float(values.max())} if len(values) else None)
        for bi, baseline in enumerate(baseline_names):
            for mi, model in enumerate(('C', 'T')):
                result['integration']['by_model_baseline'][baseline + '_' + model] = {'failed': int((error[bi, mi] > tolerance[bi, mi]).sum()), 'total': n, 'failure_rate': float(np.mean(error[bi, mi] > tolerance[bi, mi]))}
                for i in range(n):
                    rows[i][f'{baseline}_{model}_completeness_error'] = float(error[bi, mi, i])
                    rows[i][f'{baseline}_{model}_ig_steps'] = int(d['ig_steps'][bi, mi, i])
        order_key = 'order_names' if 'order_names' in d else 'mask_names'
        names = d[order_key].astype(str).tolist() if order_key in d else defaults
        random_indexes = [i for i, name in enumerate(names) if name.startswith('random_')]
        if not random_indexes:
            raise ValueError('Occlusion random controls missing')
        fractions = d['fractions'].astype(float)
        replacements = d['replacement_names'].astype(str).tolist()
        for ri, replacement in enumerate(replacements):
            for score, original, key in [('margin', target_margin, 'occluded_margin'), ('probability', target_probability, 'occluded_probability')]:
                drops = original[None, :, :, None] - d[key][ri]
                result[f'{replacement}_{score}_zero_fraction_max_abs_drop'] = finite(np.abs(drops[..., 0]).max())
                for mi, model in enumerate(('C', 'T')):
                    other_model = 'T' if model == 'C' else 'C'
                    policies = {'own': drops[names.index(model + '_support'), mi],
                                'cross': drops[names.index(other_model + '_support'), mi],
                                'random': drops[random_indexes, mi].mean(0),
                                'low': drops[names.index(model + '_low'), mi],
                                'amplitude': drops[names.index('amplitude'), mi],
                                'own_abs': drops[names.index(model + '_abs'), mi],
                                'cross_abs': drops[names.index(other_model + '_abs'), mi]}
                    areas = {p: np.trapezoid(v, x=fractions, axis=1) / (fractions[-1] - fractions[0]) for p, v in policies.items()}
                    areas.update(cross_minus_random=areas['cross'] - areas['random'], cross_minus_own=areas['cross'] - areas['own'],
                                 cross_minus_amplitude=areas['cross']-areas['amplitude'], cross_minus_low=areas['cross']-areas['low'])
                    for policy, values in areas.items():
                        register(f'{replacement}_{score}_{model}_{policy}_aopc', values, kind='occlusion_aopc', replacement=replacement, score=score, recipient=model, policy=policy)
                    for policy, values in policies.items():
                        for which, take in masks.items():
                            means = np.mean([values[take & (y == c)].mean(0) for c in labels if np.any(take & (y == c))], axis=0)
                            for fi, fraction in enumerate(fractions):
                                curve_rows.append({'cohort': cohort, 'stratum': which, 'replacement': replacement, 'score': score, 'recipient': model,
                                                   'policy': policy, 'fraction': float(fraction), 'mean_drop': finite(means[fi]), 'n_records': int(take.sum())})
                    if replacement == 'interpolate' and score == 'probability':
                        plot_data.setdefault(cohort, {})[model] = (fractions, {p: np.mean([v[y == c].mean(0) for c in labels], axis=0) for p, v in policies.items()})
        per_records.extend(rows); summary['cohorts'][cohort] = result
    summary['missing_cohorts'] = [c for c in expected if c not in summary['cohorts']]
    summary['scope'] = ('pilot; ' if 'pilot' in str(output).lower() else '') + ('partial cohorts; ' if summary['missing_cohorts'] else '') + 'selected-record analysis'
    write_json(output / 'summary.json', summary)
    csv_out(output / 'per_record.csv', per_records); csv_out(output / 'curves.csv', curve_rows)
    figures = output / 'figures'; figures.mkdir(exist_ok=True)
    cohorts = list(summary['cohorts'])
    plot_occlusion_curves(curve_rows, figures)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(5 * len(cohorts), 4), squeeze=False, constrained_layout=True)
    for ax, cohort in zip(axes[0], cohorts):
        y, matched, shuffled = plot_data[cohort]['similarity']; labels = np.unique(y)
        for delta, values, color in [(-.16, matched, '#245a9b'), (.16, shuffled, '#b8b8b8')]:
            samples = [np.asarray(values)[(y == c) & np.isfinite(values)] for c in labels]
            boxes = ax.boxplot(samples, positions=np.arange(len(labels)) + delta, widths=.27, patch_artist=True, showfliers=False, manage_ticks=False)
            for patch in boxes['boxes']: patch.set_facecolor(color)
        ax.set_xticks(np.arange(len(labels)), [str(CLASSES[c]) for c in labels]); ax.set_ylim(-1, 1)
        ax.set(title=cohort, ylabel='Absolute lead×patch IG Spearman'); ax.axhline(0, color='.7', linewidth=.7)
    fig.suptitle('Mean baseline | blue: same ECG; gray: within-class mismatched ECG')
    for suffix in ('png', 'pdf'): fig.savefig(figures / f'attribution_similarity.{suffix}', dpi=180)
    plt.close(fig)
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    for cohort in cohorts:
        examples = plot_data[cohort].get('examples', [])
        if not examples:
            continue
        normalized = []
        for item in examples:
            mass = item['maps'].sum(axis=(1, 2), keepdims=True)
            normalized.append(np.divide(item['maps'], mass, out=np.zeros_like(item['maps']), where=mass > 0))
        vmax = max(float(m.max()) for m in normalized) or 1.0
        fig, axes = plt.subplots(4, 3, figsize=(15, 11.6), constrained_layout=True)
        for ax in axes.flat:
            ax.set_xlim(0, 5)
        displayed = {}
        image = None
        for item, maps in zip(examples, normalized):
            c = item['true_class']; displayed[c] = True
            ax = axes[c, 0]
            ax.plot(np.arange(2500) / 500, item['waveform'], color='#24495c', linewidth=.65)
            ax.set_title(f"True: {CLASSES[c]} | C: {CLASSES[item['C_predicted']]} | T: {CLASSES[item['T_predicted']]}", fontsize=10)
            ax.set_ylabel('Lead II (standardized)')
            ax.text(.01, .98, item['record_id'], transform=ax.transAxes, va='top', fontsize=7,
                    bbox={'facecolor': 'white', 'alpha': .8, 'edgecolor': 'none'})
            for mi, model in enumerate(('C', 'T')):
                ax = axes[c, mi + 1]
                image = ax.imshow(maps[mi], aspect='auto', interpolation='nearest', origin='upper',
                                  extent=(0, 5, 11.5, -.5), cmap='magma', vmin=0, vmax=vmax)
                ax.set_yticks(np.arange(12), leads, fontsize=7)
                note = ' | zero map' if item['maps'][mi].sum() == 0 else ''
                ax.set_title(f'{model}: absolute input IG, L1 normalized{note}', fontsize=10)
        for c in range(4):
            if c not in displayed:
                for ax in axes[c]:
                    ax.axis('off')
                axes[c, 0].text(.5, .5, f'{CLASSES[c]}: no selected record', transform=axes[c, 0].transAxes, ha='center')
            for ax in axes[c]:
                ax.set_xlabel('Time (s)')
        if image is not None:
            fig.colorbar(image, ax=axes[:, 1:].ravel().tolist(), fraction=.02, pad=.015,
                         label='Cell share of total absolute IG within its map')
        fig.suptitle(f'{cohort} | first hash per true class | mean baseline\n'
                     'C: CNN fusion only; T: Transformer fusion only. Each map normalized independently; raw values retained.', fontsize=12)
        for suffix in ('png', 'pdf'):
            fig.savefig(figures / f'input_ig_examples_{cohort}.{suffix}', dpi=180)
        plt.close(fig)
    def display(stats):
        if stats.get('uncertainty_status', '').startswith('Descriptive only:'):
            return 'undefined' if stats['mean'] is None else f"{stats['mean']:.4f} (descriptive)"
        return 'undefined' if stats['mean'] is None else f"{stats['mean']:.4f} [{stats['ci95'][0]:.4f}, {stats['ci95'][1]:.4f}]" if stats['ci95'][0] is not None else f"{stats['mean']:.4f} [CI undefined]"
    lines = ['# Input attribution and reciprocal occlusion', '', f"Scope: **{summary['scope']}**.", '', summary['estimand'], '', summary['bootstrap'], '',
             'C = no_transformer_fusion; T = no_cnn_fusion. Both retain the convolutional patch encoder. The common fixed target is the recorded true class, including misclassified records. Scores are true-class log odds and probabilities.', '',
             'Each attribution comparison uses the same original-input coordinates. Occlusion AOPC is the area-average signed score decrease over 0–40% masked patches; negative decreases are retained. Each random mask is inferred separately; its outcomes are averaged within each record before statistical bootstrap.', '',
             '| Cohort | Selected / primary records | Same-ECG absolute IG Spearman | Same minus mismatched Spearman |', '|---|---:|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        metric = result['metrics']; lines.append(f"| {cohort} | {result['records']} / {result['full_primary_cohort_records']} | {display(metric['mean_leadpatch_spearman']['strata']['class_balanced'])} | {display(metric['mean_leadpatch_spearman_minus_shuffled']['strata']['class_balanced'])} |")
    lines += ['', 'The mismatched-record control and same-minus-mismatched difference are descriptive only. Each shuffled comparison connects a source and target patient, while another row can reuse either patient. The source-patient bootstrap does not account for this crossed dependence, so no confidence interval is reported for these controls.', '']
    lines += ['', 'Within-model sensitivity to attribution baseline, on the common 12×100 input grid:', '',
              '| Cohort | Model | Mean versus zero Spearman | Mean versus zero top-10% overlap |', '|---|---|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        for model in ('C', 'T'):
            metrics = result['metrics']
            keys = [f'{model}_mean_vs_zero_leadpatch_{metric}' for metric in ('spearman', 'top10')]
            values = [display(metrics[key]['strata']['class_balanced']) if key in metrics else 'unavailable' for key in keys]
            lines.append('| ' + ' | '.join([cohort, model] + values) + ' |')
    lines += ['', 'Primary interpolation probability-drop AOPC; values are class-balanced mean [95% cluster CI]. Amplitude ranks centered raw-waveform magnitude; low ranks the recipient\'s lowest absolute IG. These controls match the masked patch count, not contiguous-run geometry or removed signal amplitude.', '', '| Cohort | Recipient | Own ranking | Cross ranking | Random | Amplitude | Low absolute IG |', '|---|---|---:|---:|---:|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        for model in ('C', 'T'):
            values = [display(result['metrics'][f'interpolate_probability_{model}_{policy}_aopc']['strata']['class_balanced']) for policy in ('own', 'cross', 'random', 'amplitude', 'low')]
            lines.append('| ' + ' | '.join([cohort, model] + values) + ' |')
    lines += ['', 'Within-recipient paired contrasts, calculated per record before bootstrap:', '',
              '| Cohort | Recipient | Cross − random | Cross − amplitude | Cross − low | Cross − own |', '|---|---|---:|---:|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        for model in ('C', 'T'):
            values = [display(result['metrics'][f'interpolate_probability_{model}_{policy}_aopc']['strata']['class_balanced']) for policy in ('cross_minus_random', 'cross_minus_amplitude', 'cross_minus_low', 'cross_minus_own')]
            lines.append('| ' + ' | '.join([cohort, model] + values) + ' |')
    lines += ['', 'Numerical diagnostics (the completeness residual alone does not establish attribution-map convergence):', '', '| Cohort | Completeness failures | Doubled-node checks | Relative L1 median / p95 |', '|---|---:|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        numeric = result['integration']; convergence = numeric['map_convergence_audit']; l1 = convergence['relative_l1']
        text = f"{l1['median']:.4f} / {l1['p95']:.4f}" if l1 else 'audit unavailable'
        lines.append(f"| {cohort} | {numeric['failed_completeness']}/{numeric['total']} ({numeric['failure_rate']:.1%}) | {convergence['n_checks']} | {text} |")
    lines += ['', 'Small fixed audit subsets: mean Spearman values below are descriptive, without confidence intervals or a pass threshold. Missing audits are explicitly unavailable.', '',
              '| Cohort | Model | Audited records | Random initialization versus trained | Real training references versus mean | Completeness failures: random / reference |',
              '|---|---|---:|---:|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        for model in ('C', 'T'):
            audited = result['sanity']['models'][model]
            values = []
            for comparison in ('randomized_vs_trained_mean', 'real_training_reference_vs_mean'):
                statistic = audited['comparisons'][comparison]['spearman']
                values.append(f"{statistic['mean']:.4f} (n={statistic['n_valid']})" if statistic['mean'] is not None else 'unavailable')
            checks = [audited[key] for key in ('randomized_completeness', 'training_reference_completeness')]
            failures = ' / '.join(f"{v['n_failed']}/{v['n_checks']}" if v['available'] else 'unavailable' for v in checks)
            lines.append('| ' + ' | '.join([cohort, model, str(audited['n_records'])] + values + [failures]) + ' |')
    lines += ['', 'The absolute-map correlations above compare locations of attribution mass. Signed lead×patch cosine below additionally retains positive versus negative class evidence; absolute and signed similarity need not agree.', '',
              '| Cohort | Model | Random initialization versus trained: signed cosine | Real training references versus mean: signed cosine |', '|---|---|---:|---:|']
    for cohort, result in summary['cohorts'].items():
        for model in ('C', 'T'):
            audited = result['sanity']['models'][model]
            values = []
            for field in ('randomized_signed_leadpatch_cosine', 'training_reference_signed_leadpatch_cosine'):
                statistic = audited[field]
                values.append(f"{statistic['mean']:.4f} (n={statistic['n_valid']})" if statistic['mean'] is not None else 'unavailable')
            lines.append('| ' + ' | '.join([cohort, model] + values) + ' |')
    lines += ['', 'Example grids use the first record by the original selection hash in each true class, irrespective of prediction or attribution appearance. Each grid aligns lead II and C/T input attribution on 0–5 seconds. Every 12×100 absolute map is divided by its own L1 sum only for display; colors represent relative within-map mass, not cross-model absolute contribution. Raw arrays remain unchanged. Example IDs and availability are saved in summary.json; grids are figures/input_ig_examples_<cohort>.png and .pdf.', '']
    lines += ['', 'Positive cross AOPC means that transferred masks lower the true-class score on average. Positive cross-minus-random means a larger decrease relative to random masks; it can also occur when both interventions increase the score, so this contrast alone does not establish a score decrease. Interpret the absolute cross effect together with random, amplitude, low, and own controls. Cross-minus-own quantifies transfer relative to the recipient’s own ranking; an interval spanning zero does not establish equivalence, particularly if both effects are near zero. No universal similarity threshold or redundancy claim is imposed.', '',
              'Per-class results and both replacement methods are in summary.json; class-specific curves are in curves.csv. Inspect class differences before interpreting the class-balanced mean. These analyses do not isolate attention from FFN or demonstrate redundancy inside the full trained model.', '',
              'Integration diagnostics are reported per cohort. Numerical validation and randomization/convergence audits are separate saved files; this report does not silently certify them. Confidence intervals have no multiplicity correction. Georgia uses records because true patient IDs are unavailable.', '',
              'Files: per_record.csv, curves.csv, summary.json, figures/reciprocal_occlusion.png, figures/attribution_similarity.png. Numeric source arrays remain in cohorts/<cohort>/numerical.npz.', '']
    (output / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    LOG.info('REPORT_COMPLETE cohorts=%d records=%d', len(cohorts), len(per_records))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','report','test','full-ig','internal-ig','cross-institution-ig'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--label-dir',type=Path,default=ROOT/'data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--cohorts',nargs='+',choices=COHORTS,default=COHORTS)
    parser.add_argument('--per-class',type=int,default=128)
    parser.add_argument('--per-stratum',type=int,default=50,help='Full IG: cap per cohort/true-class/cached-correctness stratum')
    parser.add_argument('--pilot-only',action='store_true',help='Full IG: original 24 showcase examples only, no quantitative sample')
    parser.add_argument('--showcase-run',type=Path,default=ROOT/'gradcam/runs/main_v2_predicted_class_20261208_deterministic')
    parser.add_argument('--input-ig-run',type=Path,default=HERE/'runs/main_v2_input_ig_v1',help='Internal IG: frozen run supplying quantitative normalized inputs')
    parser.add_argument('--steps',type=int,default=128)
    parser.add_argument('--max-steps',type=int,default=None,help='Default: 1024 for full-ig; 512 for legacy modes')
    parser.add_argument('--atol',type=float,default=.01)
    parser.add_argument('--rtol',type=float,default=.01)
    parser.add_argument('--record-batch',type=int,default=4)
    parser.add_argument('--internal-batch',type=int,default=64)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--audit-per-class',type=int,default=4)
    parser.add_argument('--random-orders',type=int,default=10)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20261208)
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = 2048 if args.command in ('internal-ig','cross-institution-ig') else 1024 if args.command == 'full-ig' else 512
    if args.command == 'test':
        import unittest
        configure(args)
        suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_attribution_overlap.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        require(result.testsRun>0 and result.wasSuccessful() and not result.skipped,'Numerical tests failed/skipped')
        return
    require(args.output is not None,'--output required')
    output = args.output.resolve()
    allowed_output_roots = [(HERE/'runs').resolve()]
    if args.command in ('internal-ig','cross-institution-ig'):
        allowed_output_roots.append((ROOT.parent/'IG'/'runs').resolve())
    require(any(output.is_relative_to(root) for root in allowed_output_roots),
            'Output must be within attribution_overlap/runs, or IG/runs for internal-ig')
    if args.command in ('run', 'full-ig', 'internal-ig','cross-institution-ig'):
        if args.command != 'internal-ig':
            require(args.data_dir is not None,'--data-dir required')
        require(args.steps>=8 and args.max_steps>=args.steps and args.per_class>0,'Bad sampling/integration settings')
        require(args.per_stratum > 0 and args.record_batch > 0 and args.internal_batch > 0 and args.threads > 0,
                'Bad sampling/batch/resource settings')
        output.mkdir(parents=True,exist_ok=False)
    else:
        require((output/'plan.json').exists(),'Existing run required')
        manifest_path = output/'manifest.json'
        require(manifest_path.exists(),'Completed manifest required for report replay')
        saved_manifest = h.read_json(manifest_path)
        for name,entry in saved_manifest['files'].items():
            path = output/name
            require(path.is_file() and h.sha256(path)==entry['sha256'],'Existing result hash mismatch: '+name)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(output/('execution.log' if args.command in ('run','full-ig','internal-ig','cross-institution-ig') else 'report.log')),logging.StreamHandler(sys.stdout)])
    write_json(output/(args.command+'_status.json'),{'status':'running','started_at_utc':now(),'command':shlex.join(sys.argv)})
    try:
        if args.command == 'run':
            run(args,output)
        elif args.command == 'full-ig':
            full_ig(args,output)
        elif args.command in ('internal-ig','cross-institution-ig'):
            internal_ig(args,output)
        else:
            revision = output/'report_revisions'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            revision.mkdir(parents=True,exist_ok=False)
            shutil.copy2(output/'manifest.json',revision/'previous_manifest.json')
            with tarfile.open(revision/'previous_report.tar.gz','w:gz') as archive:
                for name in ('RESULTS.md','summary.json','per_record.csv','curves.csv','figures'):
                    if (output/name).exists():
                        archive.add(output/name,arcname=name)
            for name in ('analyze.py','run.slurm'):
                shutil.copy2(HERE/name,revision/name)
            write_json(revision/'provenance.json',{
                'started_at_utc':now(),'command':shlex.join(sys.argv),
                'job_id':os.environ.get('SLURM_JOB_ID'),'step_id':os.environ.get('SLURM_STEP_ID'),
                'previous_manifest_sha256':h.sha256(revision/'previous_manifest.json'),
                'sources':{name:h.sha256(revision/name) for name in ('analyze.py','run.slurm')},
                'environment':{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__},
                'scope':'Report replay only; saved inference arrays and original source_snapshot are unchanged.'})
            LOG.info('REPORT_REVISION %s',revision)
            report(output,args.bootstrap,args.seed)
        files = {str(p.relative_to(output)):{'sha256':h.sha256(p),'bytes':p.stat().st_size}
                  for p in output.rglob('*') if p.is_file() and p.name not in ('manifest.json','execution.log','report.log','run_status.json','report_status.json','full-ig_status.json','internal-ig_status.json','cross-institution-ig_status.json')}
        write_json(output/'manifest.json',{'completed_at_utc':now(),'files':files})
        write_json(output/(args.command+'_status.json'),{'status':'completed','finished_at_utc':now(),'exit_status':0})
    except BaseException:
        LOG.exception('FAILED')
        write_json(output/(args.command+'_status.json'),{'status':'failed','finished_at_utc':now(),'exit_status':1,'traceback':traceback.format_exc()})
        raise

if __name__ == '__main__':
    main()
