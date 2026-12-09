#!/usr/bin/env python3
"""Reuse frozen CD amplitude statistics; extract four reproducibly selected ECGs.

One main program: prepare, extract four examples, cohort-moments (server),
and render. No inference, relabelling, filtering or clinical diagnosis.
"""
import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'subgroup_analysis'
RESULTS = TASK / 'results'
LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
DISPLAY = [1,6,10]  # Display II, V1, V5; tabulate all 12 leads.
COLORS = ['#0072B2','#D55E00']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def project_input(name):
    path=ROOT/name
    if path.exists():return path
    if str(name)=='data/manifests/ptbxl_database.csv':
        return ROOT/'data/1.data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv'
    prefix='transformer_eeg_normalization/results/signal_distributions_500hz/'
    if str(name).startswith(prefix):
        return ROOT/'1_data_check/signal_distributions_500hz'/str(name)[len(prefix):]
    return path


def archive_dir():
    candidates = [ROOT/'transformer_eeg_normalization/results/signal_distributions_500hz/run_3646354',
                  ROOT/'1_data_check/signal_distributions_500hz/run_3646354']
    return next(p for p in candidates if (p/'record_features.npz').exists())


def frozen_check():
    m = json.loads((RESULTS/'manifest.json').read_text())
    for n,h in m['outputs'].items():
        assert sha(TASK/n) == h, 'Frozen output changed: '+n
    return len(m['outputs'])


def prepare():
    old = archive_dir()
    status = json.loads((old/'run_status.json').read_text())
    for n in ['record_features.npz','distributions.npz','included_records.csv']:
        assert sha(old/n) == status['outputs_sha256'][n], 'Historical artifact changed: '+n
    features = dict(np.load(old/'record_features.npz', allow_pickle=False))
    included = {r['record_id']:r for r in read_csv(old/'included_records.csv')}
    stats_path = ROOT/'data/manifests/original/data_normalized_500hz/normalization_stats.json'
    stats = json.loads(stats_path.read_text())
    ptb_path = project_input('data/manifests/ptbxl_database.csv')
    ptb = {'ptbxl/'+r['ecg_id']:r for r in read_csv(ptb_path)}
    ext_path = ROOT/'data/manifests/original/data_normalized_500hz/external1_ecg_arrhythmia/records.jsonl'
    ext = {r['record_id']:r for r in map(json.loads, ext_path.open())}
    predictions = {r['record_id']:r for r in read_csv(RESULTS/'joined_records.csv')}
    groups, selected = [], []
    for ci,source in enumerate(['ptbxl_train','external1_ecg_arrhythmia']):
        indices = np.array([i for i,r in enumerate(features['record_id'])
                            if included[r]['source']==source and features['y'][i]==1])
        assert len(indices)==[1383,1145][ci]
        assert np.all(features['n_samples'][indices]==5000)
        if ci==1:
            expected = {r['record_id'] for r in predictions.values()
                        if r['dataset']=='chapman_shaoxing' and r['primary']=='True' and r['true_class']=='CD'}
            assert set(features['record_id'][indices])==expected
        svt = []
        for i in indices:
            rid = str(features['record_id'][i])
            if ci==0:
                assert int(ptb[rid]['strat_fold'])<=8
                svt.append('SVTAC' in ast.literal_eval(ptb[rid]['scp_codes']))
            else:
                dx = next(v.split(':',1)[1] for v in ext[rid]['header_comments'] if v.startswith('Dx:'))
                svt.append('426761007' in {v.strip() for v in dx.split(',')})
        svt = np.array(svt)
        assert int(svt.sum())==[8,508][ci]
        groups.append({'cohort': ['PTB-XL train','Chapman'][ci], 'source':source,
                       'indices':indices.tolist(), 'n':len(indices),'svt_n':int(svt.sum())})
        for present in [False,True]:
            subset = indices[svt==present]
            logstd = np.log(np.maximum(features['std'][subset],1e-12))
            median = np.median(logstd,axis=0)
            mad = np.median(np.abs(logstd-median),axis=0)
            distance = np.mean(np.abs(logstd-median)/np.maximum(mad,1e-8),axis=1)
            rank = sorted(range(len(subset)),key=lambda j:(float(distance[j]),str(features['record_id'][subset[j]])))
            i = int(subset[rank[0]]);rid = str(features['record_id'][i])
            raw = ptb[rid] if ci==0 else ext[rid]
            selected.append({'cohort':groups[-1]['cohort'],'cohort_index':ci,'source':source,
                'svt_code':present,'stratum_n':len(subset),'record_id':rid,
                'original_index':int(included[rid]['original_index']),
                'normalized_std_12':features['std'][i].tolist(),
                'selection_distance':float(distance[rank[0]]),
                'diagnoses':ast.literal_eval(raw['scp_codes']) if ci==0 else raw['header_comments'],
                'prediction':None if ci==0 else predictions[rid]['predicted_class'],
                'prediction_used_for_selection':False})
    dist = dict(np.load(old/'distributions.npz',allow_pickle=False))
    assert dist['dataset_names'][3]=='PTB-XL train'
    summaries=[]
    for li,lead in enumerate(LEADS):
        values=[features['std'][g['indices'],li]*stats['std'][li] for g in groups]
        grid=np.sort(np.concatenate(values))
        ecdfs=[np.searchsorted(np.sort(v),grid,side='right')/len(v) for v in values]
        item={'lead':lead,'ks_distance_descriptive':float(np.max(np.abs(ecdfs[0]-ecdfs[1])))}
        for ci,g in enumerate(groups):
            mu=dist['mean_sum'][1,[3,1][ci],1,li]/g['n']
            second=dist['second_sum'][1,[3,1][ci],1,li]/g['n']
            item[['ptb','chapman'][ci]]={'n':g['n'], 'std_mV_q25_median_q75':np.quantile(values[ci],[.25,.5,.75]).tolist(),
                'first5_pooled_amplitude_std_mV':float(np.sqrt(second-mu*mu)*stats['std'][li])}
        summaries.append(item)
    inputs={str(p.relative_to(ROOT)):sha(p) for p in [old/'record_features.npz',old/'distributions.npz',
        old/'included_records.csv',old/'run_status.json',old/'provenance.json',stats_path,ptb_path,ext_path,RESULTS/'joined_records.csv']}
    result={'selection_method':'Within each cohort x SVT-code group, minimize mean absolute distance from the 12-lead log amplitude-SD median, scaled by within-group MAD (floor 1e-8). Tie by record ID. No prediction or visual review used.',
            'groups':groups,'selected':selected,'all_lead_statistics':summaries,'input_sha256':inputs,
            'source_provenance':json.loads((old/'provenance.json').read_text()),'stats':stats,
            'scope':'Frozen CD; PTB official train folds1-8 and exact primary Chapman cohort; all recordings 10 s; descriptive record-weighted statistics, no p values or causal inference.',
            'feature_archive':str(old.relative_to(ROOT))}
    write_json(RESULTS/'cd_waveform_comparison.json',result)
    print('PREPARED', [(s['record_id'],s['stratum_n']) for s in selected],flush=True)


def extract(data_root):
    audit=json.loads((RESULTS/'cd_waveform_comparison.json').read_text())
    assert sha(data_root/'normalization_stats.json')==audit['source_provenance']['normalization_stats_sha256']
    sources={};arrays=[]; ids=[];checks=[]
    for s in audit['selected']:
        source=s['source']
        if source not in sources:
            p=data_root/source;m=json.loads((p/'manifest.json').read_text());pr=audit['source_provenance'][source]
            assert sha(p/'manifest.json')==pr['manifest_sha256']
            assert sha(p/'records.jsonl')==pr['records_sha256']
            assert sha(p/'offsets.npy')==m['sha256']['offsets.npy']
            assert m['complete'] and m['sampling_rate']==500 and m['stats_id']==audit['stats']['stats_id']
            assert m['canonical_leads']==LEADS
            # Read only requested NPY byte ranges. Mapping the entire 10 GB file
            # exceeds the login node's virtual-memory limit even for four slices.
            handle=(p/'signals.npy').open('rb');version=np.lib.format.read_magic(handle)
            assert version in [(1,0),(2,0)]
            reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,fortran,dtype=reader(handle)
            assert not fortran and dtype==np.dtype('float32') and list(shape)==m['shape']
            sources[source]=(handle,handle.tell(),np.load(p/'offsets.npy',allow_pickle=False),
                             list(map(json.loads,(p/'records.jsonl').open())))
        handle,data_offset,offsets,meta=sources[source];i=s['original_index']
        assert meta[i]['record_id']==s['record_id']
        a,b=int(offsets[i]),int(offsets[i+1]);assert b-a==5000
        handle.seek(data_offset+a*12*4)
        x=np.fromfile(handle,dtype=np.float32,count=(b-a)*12).reshape(b-a,12)
        assert x.shape==(5000,12) and np.isfinite(x).all()
        assert np.allclose(x.astype(np.float64).std(axis=0),s['normalized_std_12'],rtol=1e-7,atol=1e-9)
        arrays.append(x);ids.append(s['record_id'])
        checks.append({'record_id':s['record_id'],'normalized_float32_slice_sha256':hashlib.sha256(x.tobytes()).hexdigest(),
                       'archived_12_lead_std_match':True})
    out=RESULTS/'cd_selected_traces.npz'
    np.savez_compressed(out,normalized=np.stack(arrays),record_id=np.array(ids),sampling_rate=np.array(500))
    write_json(RESULTS/'cd_trace_extraction.json',{'source_root':str(data_root),'selection_sha256':sha(RESULTS/'cd_waveform_comparison.json'),
        'artifact_sha256':sha(out),'checks':checks,'source_file_hashes':'Recorded full waveform hashes reused from historical manifests; full 15 GB arrays not rescanned. Metadata/offset hashes verified, selected slices newly hashed and checked against archived features.',
        'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'exit_status':0})
    print('EXTRACTED four original 10-second, 12-lead ECGs; archived feature match passed',flush=True)


def cohort_moments(data_root):
    """Stream all frozen CD recordings; mean and SD across records at each time.

    Alignment is recording start, NOT R peaks. Use population SD (ddof=0).
    All samples/records retained. Validate each record against archived moments.
    """
    audit=json.loads((RESULTS/'cd_waveform_comparison.json').read_text())
    old=archive_dir();features=dict(np.load(old/'record_features.npz',allow_pickle=False))
    assert sha(old/'record_features.npz')==json.loads((old/'run_status.json').read_text())['outputs_sha256']['record_features.npz']
    included={r['record_id']:r for r in read_csv(old/'included_records.csv')}
    assert sha(data_root/'normalization_stats.json')==audit['source_provenance']['normalization_stats_sha256']
    means=[];sds=[];checks=[]
    for g in audit['groups']:
        p=data_root/g['source'];m=json.loads((p/'manifest.json').read_text());pr=audit['source_provenance'][g['source']]
        assert sha(p/'manifest.json')==pr['manifest_sha256']
        assert sha(p/'records.jsonl')==pr['records_sha256']
        assert sha(p/'offsets.npy')==m['sha256']['offsets.npy']
        assert m['complete'] and m['sampling_rate']==500 and m['canonical_leads']==LEADS
        assert m['stats_id']==audit['stats']['stats_id']
        offsets=np.load(p/'offsets.npy',allow_pickle=False)
        meta=list(map(json.loads,(p/'records.jsonl').open()))
        mean=np.zeros((5000,12));m2=np.zeros_like(mean);count=0;record_hasher=hashlib.sha256()
        with (p/'signals.npy').open('rb') as handle:
            version=np.lib.format.read_magic(handle);assert version in [(1,0),(2,0)]
            reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,fortran,dtype=reader(handle);data_offset=handle.tell()
            assert not fortran and dtype==np.dtype('float32') and list(shape)==m['shape']
            for fi in g['indices']:
                rid=str(features['record_id'][fi]);i=int(included[rid]['original_index'])
                assert meta[i]['record_id']==rid and included[rid]['source']==g['source']
                a,b=int(offsets[i]),int(offsets[i+1]);assert b-a==5000
                handle.seek(data_offset+a*12*4)
                raw=np.fromfile(handle,dtype=np.float32,count=5000*12).reshape(5000,12)
                x=raw.astype(np.float64);assert np.isfinite(x).all()
                assert np.allclose(x.mean(axis=0),features['mean'][fi],rtol=1e-7,atol=1e-9),rid
                assert np.allclose(x.std(axis=0),features['std'][fi],rtol=1e-7,atol=1e-9),rid
                record_hasher.update(rid.encode()+b'\0'+raw.tobytes())
                count+=1;delta=x-mean;mean+=delta/count;m2+=delta*(x-mean)
                if count%250==0:print('COHORT_PROGRESS',g['cohort'],count,g['n'],flush=True)
            assert count==g['n']
        scale=np.array(audit['stats']['std']);offset=np.array(audit['stats']['mean'])
        mean_mv=mean*scale+offset;sd_mv=np.sqrt(np.maximum(m2/count,0))*scale
        expected=features['mean'][g['indices']].mean(axis=0)*scale+offset
        assert np.allclose(mean_mv.mean(axis=0),expected,rtol=1e-7,atol=1e-9)
        means.append(mean_mv);sds.append(sd_mv)
        checks.append({'cohort':g['cohort'],'n':count,'all_record_mean_sd_match_archive':True,
                       'ordered_id_and_slice_sha256':record_hasher.hexdigest(),
                       'time_average_matches_archived_record_mean':True})
        print('COHORT_COMPLETE',g['cohort'],count,flush=True)
    out=RESULTS/'cd_cohort_time_moments.npz'
    np.savez_compressed(out,mean_mV=np.stack(means),sd_mV=np.stack(sds),time_s=np.arange(5000)/500.,
                        cohort=np.array([g['cohort'] for g in audit['groups']]),n=np.array([g['n'] for g in audit['groups']]))
    write_json(RESULTS/'cd_cohort_time_moments.json',{'artifact_sha256':sha(out),
        'selection_sha256':sha(RESULTS/'cd_waveform_comparison.json'),'feature_sha256':sha(old/'record_features.npz'),
        'alignment':'Recording start; no R-peak/beat alignment. Not a typical heartbeat template.',
        'method':'Streaming float64 Welford mean and population SD (ddof=0) across equally weighted records at each sample; inverse shared normalization to mV; no centering/filtering/outlier exclusion.',
        'checks':checks,'source_sha256':sha(Path(__file__)),'frozen_outputs_unchanged':frozen_check(),
        'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'exit_status':0})


def render():
    os.environ.setdefault('MPLCONFIGDIR',str(TASK/'logs/matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    print('MATPLOTLIB',matplotlib.__version__,flush=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    audit=json.loads((RESULTS/'cd_waveform_comparison.json').read_text())
    for n,h in audit['input_sha256'].items():assert sha(project_input(n))==h
    extraction=json.loads((RESULTS/'cd_trace_extraction.json').read_text())
    assert extraction['selection_sha256']==sha(RESULTS/'cd_waveform_comparison.json')
    assert extraction['artifact_sha256']==sha(RESULTS/'cd_selected_traces.npz')
    z=dict(np.load(RESULTS/'cd_selected_traces.npz',allow_pickle=False))
    x=z['normalized'].astype(float)*np.array(audit['stats']['std'])+np.array(audit['stats']['mean'])
    t=np.arange(5000)/500.;y=x[:,:,DISPLAY]-np.median(x[:,:,DISPLAY],axis=1,keepdims=True)
    gap=max(2.,float(np.ceil(2*np.max(np.abs(y))+.25)))
    offsets=np.array([2*gap,gap,0.]);fig,axes=plt.subplots(2,2,figsize=(12,6.5),sharex=True,sharey=True)
    for i,s in enumerate(audit['selected']):
        row=int(s['svt_code']);col=s['cohort_index'];ax=axes[row,col]
        for j,li in enumerate(DISPLAY):
            line,=ax.plot(t,y[i,:,j]+offsets[j],color=COLORS[col],lw=.65)
            assert np.array_equal(line.get_ydata(),y[i,:,j]+offsets[j])
        short=s['record_id'].split('/')[-1]
        letter='abcd'[row*2+col]
        sub='SVT code present' if row else 'No SVT code'
        ax.set_title(f'({letter}) {s["cohort"]} | {sub}\n{short} · stratum n = {s["stratum_n"]:,}',loc='left',fontsize=10,pad=9)
        ax.set_yticks(offsets, [LEADS[j] for j in DISPLAY]);ax.set_xlim(0,10)
        ax.set_ylim(-gap*.8,gap*2.65);ax.set_xticks(np.arange(0,11,2))
        ax.grid(axis='x',color='#e8e8e8',lw=.5)
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        bar_y=-gap*.65;ax.plot([9.25,9.25],[bar_y,bar_y+1],color='#333',lw=1.2)
        ax.text(9.4,bar_y+.5,'1 mV',va='center',fontsize=8)
        if row:ax.set_xlabel('Time (s)')
    fig.subplots_adjust(left=.055,right=.985,top=.9,bottom=.08,hspace=.5,wspace=.1)
    outputs=[]
    def save(fig,stem):
        for suffix in ['png','pdf','svg']:
            p=TASK/'figures'/f'{stem}.{suffix}';fig.savefig(p,dpi=400,bbox_inches='tight',facecolor='white');outputs.append(p)
    save(fig,'11_cd_ecg_traces_paper');plt.close(fig)
    old=project_input(audit['feature_archive']+'/record_features.npz').parent
    features=dict(np.load(old/'record_features.npz',allow_pickle=False))
    dist=dict(np.load(old/'distributions.npz',allow_pickle=False))
    summaries=[]
    for li,lead in enumerate(LEADS):
        entry={'lead':lead}
        for feature in ['mean','std']:
            values=[features[feature][g['indices'],li]*audit['stats']['std'][li]
                    +(audit['stats']['mean'][li] if feature=='mean' else 0) for g in audit['groups']]
            grid=np.sort(np.concatenate(values))
            cdf=[np.searchsorted(np.sort(v),grid,side='right')/len(v) for v in values]
            entry[feature]={'ecdf_distance':float(np.max(np.abs(cdf[0]-cdf[1])))}
            for ci,g in enumerate(audit['groups']):
                v=values[ci]
                entry[feature][['ptb','chapman'][ci]]={'n':len(v),'across_record_mean_mV':float(v.mean()),
                    'across_record_sd_mV':float(v.std(ddof=0)),
                    'q25_median_q75_mV':np.quantile(v,[.25,.5,.75]).tolist(),'min_mV':float(v.min()),'max_mV':float(v.max())}
        entry['pooled']={}
        for ci,g in enumerate(audit['groups']):
            for mode,window in enumerate(['full10s','first5s']):
                mu=dist['mean_sum'][mode,[3,1][ci],1,li]/g['n']
                second=dist['second_sum'][mode,[3,1][ci],1,li]/g['n']
                entry['pooled'][['ptb','chapman'][ci]+'_'+window]={
                    'mean_mV':float(mu*audit['stats']['std'][li]+audit['stats']['mean'][li]),
                    'sd_mV':float(np.sqrt(max(0,second-mu*mu))*audit['stats']['std'][li])}
        summaries.append(entry)
    moment_stats=RESULTS/'cd_mean_sd_statistics.json'
    write_json(moment_stats,{'selection_sha256':sha(RESULTS/'cd_waveform_comparison.json'),
        'feature_sha256':sha(old/'record_features.npz'),'distribution_sha256':sha(old/'distributions.npz'),
        'method':'Per-record temporal mean and population SD over 5000 samples; inverse shared normalization; all records retained. Across-record summary uses population SD; pooled summaries weight records equally.',
        'all_leads':summaries});outputs.append(moment_stats)
    fig,axes=plt.subplots(2,3,figsize=(11.4,6.0),sharey=True)
    for row,feature in enumerate(['mean','std']):
        for col,li in enumerate(DISPLAY):
            ax=axes[row,col]
            for ci,g in enumerate(audit['groups']):
                v=np.sort(features[feature][g['indices'],li]*audit['stats']['std'][li]
                          +(audit['stats']['mean'][li] if feature=='mean' else 0))
                ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=COLORS[ci],lw=1.5,
                        label=f'{g["cohort"]} (n={g["n"]:,})')
            if row:
                ax.set_xscale('log');ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
            else:
                ax.set_xscale('symlog',linthresh=.001);ax.axvline(0,color='#999',lw=.6,ls=':')
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position:f'{value:g}'))
            ax.tick_params(axis='x',labelsize=8);ax.set_ylim(0,1.02)
            ax.set_xlabel('Per-record '+('mean (mV, symmetric log)' if row==0 else 'SD (mV, log scale)'))
            ax.set_title(f'({"abcdef"[row*3+col]}) Lead {LEADS[li]} — '+('Mean' if row==0 else 'SD'),loc='left',fontsize=10)
            ax.grid(alpha=.18)
            if col==0:ax.set_ylabel('Fraction of CD records')
    axes[1,2].legend(loc='lower right',frameon=False,fontsize=8)
    fig.subplots_adjust(left=.065,right=.99,top=.94,bottom=.10,wspace=.22,hspace=.48)
    save(fig,'12_cd_waveform_distributions_paper');plt.close(fig)
    time_audit=json.loads((RESULTS/'cd_cohort_time_moments.json').read_text())
    assert time_audit['selection_sha256']==sha(RESULTS/'cd_waveform_comparison.json')
    assert time_audit['artifact_sha256']==sha(RESULTS/'cd_cohort_time_moments.npz')
    time_stats=dict(np.load(RESULTS/'cd_cohort_time_moments.npz',allow_pickle=False))
    for ci,cohort in enumerate(['ptb','chapman']):
        for li,s in enumerate(summaries):
            mu=time_stats['mean_mV'][ci,:,li];sd=time_stats['sd_mV'][ci,:,li]
            pooled=s['pooled'][cohort+'_full10s']
            assert np.isclose(mu.mean(),pooled['mean_mV'],rtol=1e-6,atol=1e-8)
            assert np.isclose(np.sqrt(np.mean(sd**2+mu**2)-mu.mean()**2),pooled['sd_mV'],rtol=1e-6,atol=1e-8)
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.15),sharex=True)
    for col,li in enumerate(DISPLAY):
        ax=axes[col]
        for ci,g in enumerate(audit['groups']):
            mean=time_stats['mean_mV'][ci,:,li];sd=time_stats['sd_mV'][ci,:,li]
            ax.fill_between(time_stats['time_s'],mean-sd,mean+sd,color=COLORS[ci],alpha=.16,lw=0)
            ax.plot(time_stats['time_s'],mean,color=COLORS[ci],lw=1.0,label=g['cohort'])
        ax.set_title(f'({"abc"[col]}) Lead {LEADS[li]}',loc='left',fontsize=10)
        ax.set_xlim(0,10);ax.set_xlabel('Time from recording start (s)');ax.grid(alpha=.15)
        if col==0:ax.set_ylabel('Amplitude (mV)')
    axes[2].legend(frameon=False,fontsize=8,loc='upper right')
    fig.subplots_adjust(left=.065,right=.99,top=.88,bottom=.20,wspace=.28)
    save(fig,'14_cd_mean_waveform_paper');plt.close(fig)
    captions={
      '11_cd_ecg_traces_paper':('ECG examples labeled CD in PTB-XL training and Chapman–Shaoxing.',
      'Ten-second recordings are shown in leads II, V1 and V5 at identical time and amplitude scales. Columns denote datasets; rows separate records with and without the SVT diagnosis code. One record per stratum was selected by minimum robust distance to its 12-lead log amplitude-SD median, without using predictions or visual inspection. Stored normalization was inverted to mV; leads were median-centered and vertically offset for display, with no filtering. Stratum sizes are 1,375/8 for PTB-XL and 637/508 for Chapman. The four examples illustrate waveforms and do not estimate population distributions or establish the cause of misclassification. SVT denotes code presence; its absence does not imply a clinically excluded diagnosis. CD refers to the frozen benchmark target; the SVT-code groups are not clinical CD subtypes.'),
      '12_cd_waveform_distributions_paper':('Distribution shift in per-record ECG amplitude mean and standard deviation.',
      'Empirical cumulative distributions compare all 1,383 PTB-XL training CD records (folds 1–8) with 1,145 Chapman CD records. Each 10-s record contributes one temporal amplitude mean (a–c) and one temporal amplitude SD (d–f) per lead. The shared normalization is inverted to mV without per-record centering or outlier removal. Mean axes use a symmetric logarithmic scale, linear within ±0.001 mV; SD axes are logarithmic. All records receive equal weight. These are distributions of record-level features, not average ECG traces. Differences demonstrate shift in these features but do not establish that shift caused errors. All 12 leads and first-5-s pooled mean/SD are tabulated separately.'),
      '14_cd_mean_waveform_paper':('Recording-start-aligned mean ECG waveforms and between-record standard deviation.',
      'Solid lines show the pointwise mean across 1,383 PTB-XL training CD records and 1,145 Chapman CD records; shaded bands show ±1 population SD across records at each time point. All 10-s recordings are aligned at recording start, without R-peak alignment, filtering, centering or outlier exclusion, after inversion of the shared normalization to mV. Heartbeats occur at different times and can cancel in the average; these curves are not typical-heartbeat templates. Shading describes between-record variation and is not a confidence interval. The curves describe waveform moments, not label differences or causal effects.')}
    lines=['# CD ECG waveform comparison and E07455 clarification','',
           'Fixed frozen CD targets; PTB-XL training folds1–8 versus the exact Chapman primary cohort. No model inference or label changes.','',
           '## Figures','']
    for stem,(title,caption) in captions.items():
        p=TASK/'figures'/f'{stem}.txt';p.write_text('Title: '+title+'\n\nCaption: '+caption+'\n');outputs.append(p)
        lines += [f'**{title}**','',f'![{title}](figures/{stem}.png)','',caption,'']
    lines+=['## Mean and SD: definitions and all-lead results','',
        'Two different operations are reported. Figure 12 first computes a temporal mean and temporal SD within each ECG, then compares their distributions across records. Figure 14 computes the mean and SD across ECGs separately at every time sample. Its records are aligned only at recording start, so it is not a mean heartbeat morphology. Both use population SD (ddof=0), all records, and physical mV units; no baseline centering or outlier exclusion is applied to these statistics.','',
        'In the table below, each cell is the across-record mean ± across-record SD of the named per-record feature. Thus the SD-feature column summarizes each ECG’s temporal SD, not a confidence interval.','',
        '| Lead | Temporal mean: PTB-XL (mV) | Temporal mean: Chapman (mV) | Temporal SD: PTB-XL (mV) | Temporal SD: Chapman (mV) |',
        '|---|---:|---:|---:|---:|']
    for s in summaries:
        cells=[f'{s[f][c]["across_record_mean_mV"]:.5f} ± {s[f][c]["across_record_sd_mV"]:.5f}' for f in ['mean','std'] for c in ['ptb','chapman']]
        lines.append('| '+s['lead']+' | '+' | '.join(cells)+' |')
    lines+=['','Mean voltage mainly reflects signed amplitude/baseline offset; it is not an ECG diagnosis. For lead V1, a retained PTB training CD record has a temporal mean of 5.88861 mV and strongly affects the across-record SD of means. No record was removed after viewing the results; medians/IQRs and ranges are retained in results/cd_mean_sd_statistics.json. A near-zero average does not imply identical waveforms or absence of distribution shift.','',
        '### Pooled amplitude moments in the model input window','',
        'The following mean ± SD pools the first 5 s of amplitude samples with equal record weights, matching model input duration. It is different from the feature summaries above. Full-10-s equivalents are retained in the JSON.','',
        '| Lead | PTB-XL first 5 s (mV) | Chapman first 5 s (mV) |','|---|---:|---:|']
    for s in summaries:
        cells=[f'{s["pooled"][c+"_first5s"]["mean_mV"]:.5f} ± {s["pooled"][c+"_first5s"]["sd_mV"]:.5f}' for c in ['ptb','chapman']]
        lines.append('| '+s['lead']+' | '+' | '.join(cells)+' |')
    lines+=['','## Whole-cohort SD distribution and diagnosis-code evidence','',
        'SVT-code prevalence is 8/1,383 (0.58%) in PTB-XL training CD versus 508/1,145 (44.37%) in Chapman CD. Table entries are median [25th, 75th percentile] of each record’s 10-s amplitude SD, in mV. The ECDF distance is descriptive, with no independence-based p value. Repeated PTB patients are not treated as independent subjects for inference.','',
        '| Lead | PTB-XL train | Chapman | ECDF distance | First-5-s pooled SD: PTB / Chapman (mV) |',
        '|---|---:|---:|---:|---:|']
    for s in audit['all_lead_statistics']:
        def fmt(c):
            q=c['std_mV_q25_median_q75'];return f'{q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]'
        lines.append(f'| {s["lead"]} | {fmt(s["ptb"])} | {fmt(s["chapman"])} | {s["ks_distance_descriptive"]:.3f} | {s["ptb"]["first5_pooled_amplitude_std_mV"]:.3f} / {s["chapman"]["first5_pooled_amplitude_std_mV"]:.3f} |')
    lines += ['', 'The first-5-s column is the pooled amplitude SD from the archived record-weighted distribution, not the median of per-record SDs. It describes the exact input duration used by the model. The 10-s table quantifies amplitude variability; it cannot establish conduction morphology, isolate device effects, or demonstrate that shift caused CD-to-STTC errors. Differences in diagnosis-code prevalence may also reflect annotation practices.','',
        '## What E07455 means','',
        'E07455 identifies one observed Georgia ECG recording (12 leads, 10 s), not a verified person shared with PTB-XL. The original header contains two diagnoses: IVCD (698252002) and sinus tachycardia (427084000). Georgia benchmark rules yield Normal + Other; only Normal remains among the four target classes, and the frozen target is Normal. The model predicts CD. Applying PTB rules counterfactually to the same two Georgia diagnosis codes yields Normal + CD. This is a comparison of mapping rules, not two ECGs from the same person. No cross-dataset patient link is available, so the number or labels of this person’s PTB ECGs, or other Georgia recordings, are unknown. Normal is a benchmark category, not a declaration of clinical normality.','',
        '## Reproduction and validation','',
        'Use `bash subgroup_analysis/run_cd_waveforms.sh prepare`, then `bash subgroup_analysis/run_cd_waveforms.sh extract --data-root /path/to/data_normalized_500hz` for four examples, then `bash subgroup_analysis/run_cd_waveforms.sh cohort-moments --data-root /path/to/data_normalized_500hz` for all CD waveforms, then `bash subgroup_analysis/run_cd_waveforms.sh render`. Set PYTHON_BIN to Python with NumPy and Matplotlib. Re-rendering existing results requires only the render stage. One CPU, no GPU, 4 GB RAM, 10 minutes per stage. Streaming cohort-moments uses float64 Welford updates, reading about 607 MB through NPY byte ranges without mapping the entire waveform files. All 2,528 record means and SDs match the historical features; time-wise pooled moments match the independently archived distributions for all 12 leads. Metadata/offset hashes and ordered waveform-slice hashes are recorded. Full waveform files are not rehashed. Record selections and source provenance remain in results/cd_waveform_comparison.json and results/cd_trace_extraction.json; new moments are in results/cd_cohort_time_moments.{npz,json} and results/cd_mean_sd_statistics.json. Historical artifact hashes match original run_3646354. Timestamped logs preserve commands, environment, source hashes, progress and exit status.','',
        'Label differences are analyzed separately in LABEL_DIFFERENCES.md and Figure 13. Same diagnosis codes are processed differently by the benchmark’s dataset-specific mappings; no physical ECG or patient has been identified as shared between these datasets. These waveform figures support feature-distribution comparisons only.','',
        'The fixed-model predictions and all 30 original subgroup outputs remain unchanged. The earlier failure-cause analysis remains exploratory; these figures add waveform amplitude evidence without converting association into causation.','']
    report=TASK/'CD_WAVEFORM_COMPARISON.md';report.write_text('\n'.join(lines));outputs.append(report)
    write_json(TASK/'figures/cd_waveform_plot_manifest.json',{'status':'complete','outputs_sha256':{str(p.relative_to(TASK)):sha(p) for p in outputs},
        'selection_sha256':sha(RESULTS/'cd_waveform_comparison.json'),'trace_sha256':sha(RESULTS/'cd_selected_traces.npz'),
        'cohort_time_moments_sha256':sha(RESULTS/'cd_cohort_time_moments.npz'),
        'all_12_lead_pooled_moments_match_archive':True,
        'trace_vertices_match':True,'time_seconds':[float(t[0]),float(t[-1])],
        'display_leads':[LEADS[k] for k in DISPLAY],'common_lead_offset_mV':gap,
        'frozen_outputs_unchanged':frozen_check(),'source_sha256':sha(Path(__file__))})
    print('RENDERED 3 figures, separate English titles/captions, all-12-lead mean/SD tables, identity clarification',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','extract','cohort-moments','render'])
    p.add_argument('--data-root',type=Path,default=ROOT/'data_normalized_500hz');a=p.parse_args()
    print('ENV',sys.version,platform.platform(),'NumPy',np.__version__,flush=True)
    frozen_check()
    if a.stage=='prepare':prepare()
    elif a.stage=='extract':extract(a.data_root)
    elif a.stage=='cohort-moments':cohort_moments(a.data_root)
    else:render()
    print('FROZEN_OUTPUTS_UNCHANGED',frozen_check(),flush=True)


if __name__=='__main__':main()
