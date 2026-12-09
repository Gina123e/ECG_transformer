#!/usr/bin/env python3
"""Compare same-class logit gradient maps at CNN and MHA outputs; no training."""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, logging, os, platform, sys, traceback
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import rankdata

RUN = Path('model/runs/main_v2/main_v2_valf1_earlystop_seed44')
DEFAULT_OUT = Path('baseline_bench/comparisons/main_v2_ablation_v1/sensitivity')
CHECKPOINT_SHA = '6b814eab3d147f32ac5967f529929d50a88682e04702a315ae0bd8549d1f21d7'
CONFIG_SHA = '4b9702113083db05da3ae0e3c46d6822063dd59c571863209479418373e4049c'
COHORTS = ('test', 'chapman_shaoxing', 'georgia')
NAMES = ('PTB-XL', 'Chapman', 'Georgia')
CLASSES = ('Normal', 'CD', 'STTC', 'HYP')
COUNTS = (1798, 8795, 8486)
COHORT_SHA = {'chapman_shaoxing':'640a5275637611b87960f76d9c59b36176690dac6e72d5e599fca982a6e72b80', 'georgia':'85129aff8bebbfbee053733fcbe55aee7388a4e88b443b9b425e9cc1684a34d6'}

def now(): return dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)
def require(ok, message):
    if not ok: raise RuntimeError(message)
def log(**v): print(json.dumps(dict(time_chicago=now(), **v)), flush=True)

def similarities(maps):
    """maps [records,3,100]; Spearman uses average ranks including tied zeros."""
    ranked = rankdata(maps, axis=2, method='average')
    ranked -= ranked.mean(2, keepdims=True)
    def compare(a, b):
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        return np.divide((a*b).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
    spearman = np.stack([compare(ranked[:,0], ranked[:,j]) for j in (1,2)], 1)
    cosine = np.stack([compare(maps[:,0], maps[:,j]) for j in (1,2)], 1)
    return spearman, cosine

def mean_ci(values, groups, seed):
    valid = np.isfinite(values); values, groups = values[valid], groups[valid]
    if not len(values): return dict(n_valid=0, mean=None, median=None, ci95=None)
    _, inv = np.unique(groups.astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=values); counts = np.bincount(inv)
    rng = np.random.default_rng(seed); draws = np.empty(1000)
    for i in range(1000):
        selected = rng.integers(0, len(counts), len(counts))
        draws[i] = sums[selected].sum() / counts[selected].sum()
    return dict(n_valid=len(values), n_groups=len(counts), mean=float(values.mean()),
                median=float(np.median(values)), ci95=np.quantile(draws, [.025,.975]).tolist())

def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []; all_scores = []
    fig, axes = plt.subplots(2, 3, figsize=(12,6), constrained_layout=True)
    for ci, (cohort, display) in enumerate(zip(COHORTS, NAMES)):
        with np.load(out/(cohort+'_sensitivity.npz'), allow_pickle=False) as z:
            # Load each compressed array once, before the per-record CSV loop.
            z = {key: z[key] for key in z.files}
            maps, y, groups = z['maps'].astype(float), z['y'], z['groups']
            s, c = similarities(maps)
            require(np.allclose(s, z['spearman'], atol=1e-12, equal_nan=True), 'Saved Spearman mismatch')
            require(np.allclose(c, z['cosine'], atol=1e-12, equal_nan=True), 'Saved cosine mismatch')
            require(maps.shape == (COUNTS[ci],3,100), 'Wrong sensitivity array shape')
            all_scores.append(s)
            with (out/(cohort+'_record_scores.csv')).open('w', newline='') as f:
                w=csv.writer(f); w.writerow(['record_id','group','class','attention_layer','spearman','cosine','cnn_raw_norm_sum','attention_raw_patch_norm_sum','attention_cls_norm'])
                for i in range(len(y)):
                    for layer in range(2):
                        w.writerow([z['record_id'][i],groups[i],CLASSES[y[i]],layer+1,
                          float(s[i,layer]) if np.isfinite(s[i,layer]) else '',float(c[i,layer]) if np.isfinite(c[i,layer]) else '',
                          z['raw_norms'][i,0].sum(),z['raw_norms'][i,layer+1].sum(),z['cls_norms'][i,layer]])
            for cl in range(-1,4):
                mask = np.ones(len(y),bool) if cl==-1 else y==cl
                for layer in range(2):
                    row = dict(dataset=display, target_class='All' if cl==-1 else CLASSES[cl], attention_layer=layer+1,
                               n_records=int(mask.sum()),
                               zero_cnn_maps=int((z['raw_norms'][mask,0].sum(1)==0).sum()),
                               zero_attention_maps=int((z['raw_norms'][mask,layer+1].sum(1)==0).sum()))
                    for metric, vals in [('spearman',s),('cosine',c)]:
                        row[metric] = mean_ci(vals[mask,layer],groups[mask],4200+ci*100+(cl+1)*10+layer)
                    rows.append(row)
            ax=axes[0,ci]
            for j,label in enumerate(['CNN','Attention 1','Attention 2']):
                ax.plot((np.arange(100)+.5)*.05,maps[:,j].mean(0),label=label,lw=1.5)
            ax.set(title=display,xlabel='Time (s)',ylabel='Normalized sensitivity')
            ax.legend(fontsize=8); ax.grid(alpha=.15)
            ax=axes[1,ci]
            for layer,color in [(0,'#df851a'),(1,'#289e77')]:
                vals=s[:,layer]; vals=vals[np.isfinite(vals)]
                ax.hist(vals,bins=np.linspace(-1,1,41),density=True,histtype='step',lw=1.5,
                        label='Attention '+str(layer+1),color=color)
            ax.set(xlabel='Per-record Spearman correlation',ylabel='Density',xlim=(-1,1)); ax.legend(fontsize=8)
    fig.savefig(out/'sensitivity_comparison.png',dpi=180)
    fig.savefig(out/'sensitivity_comparison.pdf'); plt.close(fig)
    write(out/'summary.json', dict(target='true-class pre-softmax logit', n_bootstrap=1000,
       interval='Percentile cluster bootstrap of record-mean similarity; PTB patient, Chapman patient, Georgia record; conditional fixed checkpoint; unadjusted.', rows=rows))
    lines=['# CNN versus attention: patch sensitivity', '',
      'One frozen V2 checkpoint (best epoch11, seed44), eval mode, FP32; no model fitting. Each record uses its true-class pre-softmax logit. At the CNN fusion output and each attention output (after out_proj, before residual), compute channel-L2 gradient norms for100patch positions and divide each map by its sum. CLS gradients and raw norms are saved separately. This measures local sensitivity to internal feature perturbations, not raw attention weights.', '',
      '## Overall similarity', '', '| Dataset | Attention layer | Mean Spearman (95% CI) | Median Spearman | Mean cosine (95% CI) | Valid / total |', '|---|---:|---|---:|---|---:|']
    def fmt(d): return 'undefined' if d['mean'] is None else f"{d['mean']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]"
    def median_fmt(d): return 'undefined' if d['median'] is None else f"{d['median']:.4f}"
    for r in rows:
        if r['target_class']=='All':
            lines.append(f"| {r['dataset']} | {r['attention_layer']} | {fmt(r['spearman'])} | {median_fmt(r['spearman'])} | {fmt(r['cosine'])} | {r['spearman']['n_valid']}/{r['n_records']} |")
    lines += ['', '## By true class', '', '| Dataset | Class | Attention layer | Mean Spearman (95% CI) | Mean cosine (95% CI) | Valid / total |', '|---|---|---:|---|---|---:|']
    for r in rows:
        if r['target_class']!='All':
            lines.append(f"| {r['dataset']} | {r['target_class']} | {r['attention_layer']} | {fmt(r['spearman'])} | {fmt(r['cosine'])} | {r['spearman']['n_valid']}/{r['n_records']} |")
    lines += ['', '![Sensitivity comparison](sensitivity_comparison.png)', '',
      '95% CIs use1000percentile cluster-bootstrap resamples of record-level mean similarity: patient clusters for PTB/Chapman; records for Georgia. Constant rank maps have undefined Spearman and are excluded with their valid denominator reported, never replaced by zero. Cosine on nonnegative norms can be high even without matching rankings. Mean maps are descriptive; the inference uses per-record similarities.', '',
      'These two internal locations have different downstream paths. The CNN gradient includes residual, FFN, attention, CLS and head paths; the attention gradient measures a residual-branch output. Parameterization, shared readout and skip paths affect gradients. Similarity supports overlapping positional sensitivity, not proof of identical features, equivalence, or causal redundancy. FP32 analysis predictions may differ from earlier BF16 metrics and do not replace them.', '',
      'Reproduce on an idle allocated A100,8CPUs, approximately20GBRAM: `bash baseline_bench/run_patch_sensitivity.sh compute` from repository root. Restore the saved maps and run `python baseline_bench/patch_sensitivity.py summarize` for CPU-only report reproduction. Source and input SHA256, environment, preflight, IDs and output SHA256 are in manifest.json; console.log retains every progress/exit. Results are exploratory on previously inspected test cohorts.', '']
    (out/'SUMMARY.md').write_text('\n'.join(lines))
    return rows

def analyze(args, out):
    import torch
    from torch.utils.data import DataLoader
    from model.common import protocol as h
    from model.train import build_model
    require(torch.cuda.is_available(), 'An allocated GPU is required')
    torch.set_num_threads(8); torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    h.seed_all(44)
    run=ROOT/RUN; evaldir=run/'evaluations/frozen_test'; checkpoint=run/'checkpoints/best.pt'
    config=read(ROOT/'model/configs/best_hyperpara.yaml'); plan=read(evaldir/'evaluation_plan.json')
    selection=read(run/'selection.json'); ev=read(evaldir/'manifest.json')
    require(sha(ROOT/'model/configs/best_hyperpara.yaml')==CONFIG_SHA,'Best config changed')
    require(sha(checkpoint)==CHECKPOINT_SHA==selection['best_checkpoint_sha256'],'Checkpoint identity mismatch')
    require(sha(run/'selection.json')==plan['selection_sha256'],'Selection changed')
    require(ev['status']=='completed' and ev['checkpoint_sha256']==CHECKPOINT_SHA,'Frozen evaluation incomplete')
    sources=dict(plan['sources'])
    for p, expected in sources.items(): require(sha(ROOT/p)==expected,'Frozen source changed: '+p)
    sources.update({str(Path(__file__).relative_to(ROOT)):sha(__file__), 'baseline_bench/run_patch_sensitivity.sh':sha(ROOT/'baseline_bench/run_patch_sensitivity.sh')})
    inputs={str(checkpoint.relative_to(ROOT)):CHECKPOINT_SHA,'model/configs/best_hyperpara.yaml':CONFIG_SHA,
            str((run/'selection.json').relative_to(ROOT)):sha(run/'selection.json'),str((evaldir/'evaluation_plan.json').relative_to(ROOT)):sha(evaldir/'evaluation_plan.json')}
    metadata,data=h.inspect_data(args.data_dir)
    for key in ('manifest_sha256','stats_id','split_hashes'): require(data[key]==plan['data'][key],'Data identity differs: '+key)
    model=build_model(config).cuda().float().eval()
    state=h.load_checkpoint(checkpoint,'cpu')
    require(state['epoch']==11 and state['run_fingerprint']==selection['run_fingerprint'],'Wrong checkpoint epoch/run')
    model.load_state_dict(state['model'],strict=True); del state
    env=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,
             device=torch.cuda.get_device_name(),host=platform.node(),job=os.getenv('SLURM_JOB_ID'),step=os.getenv('SLURM_STEP_ID'),
             precision='float32',autocast=False,tf32=False,grad_enabled=True,threads=8,batch_size=args.batch_size)
    write(out/'request.json',dict(started_chicago=now(),sources=sources,inputs=inputs,environment=env,argv=sys.argv,
          target='true-class logit',maps='channel L2 gradient norm, L1 across100patch positions',cohorts=dict(zip(COHORTS,COUNTS))))
    log(event='START',environment=env,sources=sources)
    def measure(x,y):
        captured={}; handles=[]
        def hook(name, attn=False):
            def retain(module, inp, result):
                require(name not in captured,'Hook fired twice: '+name)
                captured[name]=result[0] if attn else result
            return retain
        handles.append(model.cnn_fusion.register_forward_hook(hook('cnn')))
        for j,layer in enumerate(model.transformer_encoder.layers):
            handles.append(layer.self_attn.register_forward_hook(hook('attn'+str(j+1),True)))
        try:
            logits=model(x)
            tensors=[captured[k] for k in ('cnn','attn1','attn2')]
            require([tuple(t.shape[1:]) for t in tensors]==[(256,100),(101,256),(101,256)],'Wrong hooked shape')
            gradients=torch.autograd.grad(logits.gather(1,y[:,None]).sum(),tensors)
            raw=torch.stack([gradients[0].norm(dim=1),gradients[1][:,1:].norm(dim=2),gradients[2][:,1:].norm(dim=2)],1)
            cls=torch.stack([g[:,0].norm(dim=1) for g in gradients[1:]],1)
            require(bool(torch.isfinite(raw).all() and torch.isfinite(cls).all() and torch.isfinite(logits).all()),'Nonfinite gradients/logits')
            return raw.detach().cpu().numpy().astype(np.float64),cls.detach().cpu().numpy().astype(np.float64),logits.detach().cpu().numpy()
        finally:
            for handle in handles: handle.remove()
    preflight=None
    for cohort, expected_n in zip(COHORTS,COUNTS):
        cache=evaldir/'predictions'/(cohort+'_predictions.npz')
        require(sha(cache)==ev['cohorts'][cohort]['prediction_sha256'],'Frozen prediction bytes changed')
        inputs[str(cache.relative_to(ROOT))]=sha(cache)
        with np.load(cache,allow_pickle=False) as z:
            require(z['checkpoint_sha256'].item()==CHECKPOINT_SHA and z['run_fingerprint'].item()==selection['run_fingerprint'],'Cache identity mismatch')
            ids,groups,primary,truth=[z[k].copy() for k in ('record_id','groups','primary','y')]
        require(int(primary.sum())==expected_n,'Cohort mismatch')
        if cohort=='test':
            require(np.array_equal(ids,metadata['test']['record_id']) and np.array_equal(groups,metadata['test']['patient_id']),'PTB identifiers differ')
            dataset=h.load_split(args.data_dir,'test',data['split_hashes']['test'])
        else:
            cp=evaldir/(cohort+'_cohort.json')
            require(sha(cp)==COHORT_SHA[cohort], 'Frozen selection metadata changed')
            frozen=read(cp); selected=frozen['selected']
            require(np.array_equal(ids,np.array([r['record_id'] for r in selected])) and np.array_equal(truth,np.array([r['y'] for r in selected])),'External cohort differs')
            require(np.array_equal(primary,np.array([not r['all_indicators_zero'] for r in selected])),'Primary mask differs')
            inputs[str(cp.relative_to(ROOT))]=sha(cp)
            source='external1_ecg_arrhythmia' if cohort=='chapman_shaoxing' else 'external2_georgia'
            require(sha(args.data_dir/source/'records.jsonl')==frozen['audit']['records_sha256'],'External source record order changed')
            for f in ('manifest.json','records.jsonl'):
                inputs[str((args.data_dir/source/f).relative_to(ROOT))]=sha(args.data_dir/source/f)
            dataset=h.ExternalDataset(args.data_dir,source,selected)
        loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
        raw_list=[]; cls_list=[]; logits_list=[]; offset=0
        for bi,(x,y) in enumerate(loader):
            require(np.array_equal(y.numpy(),truth[offset:offset+len(y)]),'Labels/order changed')
            x=x.cuda(); y=y.cuda()
            if preflight is None:
                bx,by=x[:4],y[:4]
                original=model(bx).detach().cpu().numpy()
                br,bc,bl=measure(bx,by)
                single=[measure(bx[i:i+1],by[i:i+1]) for i in range(len(by))]
                sr=np.concatenate([v[0] for v in single]); sc=np.concatenate([v[1] for v in single])
                require(np.array_equal(original,bl),'Hooks changed FP32 forward')
                # Batch kernels can differ in last-bit FP32 accumulation; record actual error.
                require(np.allclose(br,sr,atol=2e-6,rtol=5e-3) and np.allclose(bc,sc,atol=2e-6,rtol=5e-3),'Batch/individual gradients differ')
                preflight=dict(hooked_logits_maxabs=float(np.max(abs(original-bl))),batch_gradient_maxabs=float(np.max(abs(br-sr))),
                    cls_gradient_maxabs=float(np.max(abs(bc-sc))),n_records=len(by),status='passed')
                write(out/'preflight.json',preflight);log(event='PREFLIGHT_PASS',**preflight)
            raw,cls,logits=measure(x,y)
            raw_list.append(raw); cls_list.append(cls); logits_list.append(logits);offset+=len(y)
            if bi%10==0 or offset==len(dataset): log(event='SENSITIVITY_PROGRESS',cohort=cohort,records=offset,total=len(dataset))
        raw=np.concatenate(raw_list)[primary]; cls=np.concatenate(cls_list)[primary]; logits=np.concatenate(logits_list)[primary]
        sums=raw.sum(2,keepdims=True); maps=np.divide(raw,sums,out=np.zeros_like(raw),where=sums>0)
        s,c=similarities(maps)
        np.savez_compressed(out/(cohort+'_sensitivity.npz'),maps=maps,raw_norms=raw,cls_norms=cls,spearman=s,cosine=c,
                 record_id=ids[primary],groups=groups[primary],y=truth[primary],logits_fp32=logits,
                 checkpoint_sha256=np.array(CHECKPOINT_SHA))
        log(event='COHORT_COMPLETE',cohort=cohort,n_records=expected_n,mean_spearman=np.nanmean(s,axis=0).tolist())
        del dataset,loader
    rows=summarize(out)
    require(sha(checkpoint)==CHECKPOINT_SHA,'Checkpoint changed during analysis')
    outputs={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ('manifest.json','console.log','launcher.log','failure.json')}
    write(out/'manifest.json',dict(status='completed',completed_chicago=now(),exit_code=0,environment=env,inputs=inputs,sources=sources,
          preflight=preflight,output_sha256=outputs,checkpoint_sha256=CHECKPOINT_SHA,analysis='gradient sensitivity only; no training or selection'))
    log(event='COMPLETED',output=str(out),rows=len(rows))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['analyze','summarize'])
    p.add_argument('--data-dir',type=Path,default=ROOT/'data_normalized_500hz');p.add_argument('--output',type=Path,default=ROOT/DEFAULT_OUT)
    p.add_argument('--batch-size',type=int,default=32);args=p.parse_args();out=args.output.resolve()
    if args.mode=='summarize':
        log(event='CPU_SUMMARY_START',argv=sys.argv,source_sha256=sha(__file__))
        summarize(out)
        write(out/'summary_manifest.json',dict(status='completed',completed_chicago=now(),exit_code=0,
            source_sha256=sha(__file__),python=sys.version,numpy=np.__version__,
            map_sha256={c+'_sensitivity.npz':sha(out/(c+'_sensitivity.npz')) for c in COHORTS},
            output_sha256={n:sha(out/n) for n in ['summary.json','SUMMARY.md','sensitivity_comparison.png','sensitivity_comparison.pdf']+[c+'_record_scores.csv' for c in COHORTS]}))
        log(event='CPU_SUMMARY_COMPLETED',output=str(out));return
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json');require(m['status']=='completed','Existing incomplete manifest')
        for n,v in m['output_sha256'].items(): require(sha(out/n)==v,'Completed output changed: '+n)
        for n,v in m['sources'].items():require(sha(ROOT/n)==v,'Completed source changed: '+n)
        log(event='REUSED_COMPLETED',output=str(out));return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'analysis.started.json').open('x') as f: json.dump(dict(started_chicago=now(),argv=sys.argv),f)
    try: analyze(args,out)
    except BaseException as e:
        write(out/'failure.json',dict(time_chicago=now(),error=repr(e),traceback=traceback.format_exc(),exit_code=1));raise
if __name__=='__main__': main()
