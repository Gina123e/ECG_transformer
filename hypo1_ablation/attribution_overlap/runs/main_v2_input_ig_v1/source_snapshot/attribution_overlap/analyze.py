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
    parser.add_argument('command',choices=['run','report','test','full-ig'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--label-dir',type=Path,default=ROOT/'data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--cohorts',nargs='+',choices=COHORTS,default=COHORTS)
    parser.add_argument('--per-class',type=int,default=128)
    parser.add_argument('--per-stratum',type=int,default=50,help='Full IG: cap per cohort/true-class/cached-correctness stratum')
    parser.add_argument('--pilot-only',action='store_true',help='Full IG: original 24 showcase examples only, no quantitative sample')
    parser.add_argument('--showcase-run',type=Path,default=ROOT/'gradcam/runs/main_v2_predicted_class_20261208_deterministic')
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
        args.max_steps = 1024 if args.command == 'full-ig' else 512
    if args.command == 'test':
        import unittest
        configure(args)
        suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_attribution_overlap.py')
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        require(result.testsRun>0 and result.wasSuccessful() and not result.skipped,'Numerical tests failed/skipped')
        return
    require(args.output is not None,'--output required')
    output = args.output.resolve()
    require(output.is_relative_to(HERE/'runs'),'Output must be within attribution_overlap/runs')
    if args.command in ('run', 'full-ig'):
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
        handlers=[logging.FileHandler(output/('execution.log' if args.command in ('run','full-ig') else 'report.log')),logging.StreamHandler(sys.stdout)])
    write_json(output/(args.command+'_status.json'),{'status':'running','started_at_utc':now(),'command':shlex.join(sys.argv)})
    try:
        if args.command == 'run':
            run(args,output)
        elif args.command == 'full-ig':
            full_ig(args,output)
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
                  for p in output.rglob('*') if p.is_file() and p.name not in ('manifest.json','execution.log','report.log','run_status.json','report_status.json','full-ig_status.json')}
        write_json(output/'manifest.json',{'completed_at_utc':now(),'files':files})
        write_json(output/(args.command+'_status.json'),{'status':'completed','finished_at_utc':now(),'exit_status':0})
    except BaseException:
        LOG.exception('FAILED')
        write_json(output/(args.command+'_status.json'),{'status':'failed','finished_at_utc':now(),'exit_status':1,'traceback':traceback.format_exc()})
        raise

if __name__ == '__main__':
    main()
