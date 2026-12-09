#!/usr/bin/env python3
"""Paired input IG and reciprocal occlusion of frozen retrained fusion ablations."""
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
    fig, axes = plt.subplots(len(cohorts), 2, figsize=(10, 3.1 * len(cohorts)), squeeze=False, constrained_layout=True)
    colors = {'own': '#245a9b', 'cross': '#b35228', 'random': '#68747b', 'amplitude': '#7b5b9d'}
    for row, cohort in enumerate(cohorts):
        for col, model in enumerate(('C', 'T')):
            ax = axes[row, col]; fraction, policies = plot_data[cohort][model]
            for policy in ('own', 'cross', 'random', 'amplitude'):
                ax.plot(100 * fraction, policies[policy], marker='o', label=policy, color=colors[policy])
            ax.axhline(0, color='.7', linewidth=.7); ax.set_title(f'{cohort} | recipient {model}')
            ax.set(xlabel='Masked time patches (%)', ylabel='True-class probability drop'); ax.legend(frameon=False)
    fig.suptitle('Interpolation deletion | class-balanced selected-sample means')
    for suffix in ('png', 'pdf'): fig.savefig(figures / f'reciprocal_occlusion.{suffix}', dpi=180)
    plt.close(fig)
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
    parser.add_argument('command',choices=['run','report','test'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--label-dir',type=Path,default=ROOT/'data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--cohorts',nargs='+',choices=COHORTS,default=COHORTS)
    parser.add_argument('--per-class',type=int,default=128)
    parser.add_argument('--steps',type=int,default=128)
    parser.add_argument('--max-steps',type=int,default=512)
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
    if args.command == 'run':
        require(args.data_dir is not None,'--data-dir required')
        require(args.steps>=8 and args.max_steps>=args.steps and args.per_class>0,'Bad sampling/integration settings')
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
        handlers=[logging.FileHandler(output/('execution.log' if args.command=='run' else 'report.log')),logging.StreamHandler(sys.stdout)])
    write_json(output/(args.command+'_status.json'),{'status':'running','started_at_utc':now(),'command':shlex.join(sys.argv)})
    try:
        if args.command == 'run':
            run(args,output)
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
                  for p in output.rglob('*') if p.is_file() and p.name not in ('manifest.json','execution.log','report.log','run_status.json','report_status.json')}
        write_json(output/'manifest.json',{'completed_at_utc':now(),'files':files})
        write_json(output/(args.command+'_status.json'),{'status':'completed','finished_at_utc':now(),'exit_status':0})
    except BaseException:
        LOG.exception('FAILED')
        write_json(output/(args.command+'_status.json'),{'status':'failed','finished_at_utc':now(),'exit_status':1,'traceback':traceback.format_exc()})
        raise

if __name__ == '__main__':
    main()
