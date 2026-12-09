#!/usr/bin/env bash
# Read-only aggregation of frozen predictions. Resources: one CPU, no GPU.
# Inputs: subgroup results and frozen HPO metadata; no training or bootstrap.
# Outputs: this directory, uniquely timestamped JSON and execution log.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
audit_stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
audit_log="subgroup_analysis/logs/imbalance_failure_audit_${audit_stamp}.log"
audit_json="subgroup_analysis/logs/imbalance_failure_audit_${audit_stamp}.json"
echo "LOG=$audit_log"
exec >> "$audit_log" 2>&1
trap 'audit_status=$?; date -u +END_UTC=%Y-%m-%dT%H:%M:%SZ; echo EXIT_STATUS=$audit_status' EXIT
date -u +START_UTC=%Y-%m-%dT%H:%M:%SZ
echo 'COMMAND=bash subgroup_analysis/logs/audit_imbalance_failure_modes_20261208.sh'
echo 'RESOURCES=CPU:1 GPU:0 JOB_ID:local_descriptive_audit'
python3 - "$audit_json" <<'PY'
import collections, csv, datetime, hashlib, json, pathlib, platform, sys
root = pathlib.Path.cwd()
base = root / 'subgroup_analysis/results'
campaign = root / 'hypersearch_bench/campaigns/main_v2_valf1_43_runs'
read_csv = lambda p: list(csv.DictReader(p.open()))
inputs = [base/'joined_records.csv', base/'confusion_rates.csv', base/'class_distribution.csv', base/'manifest.json', campaign/'reports/leaderboard.csv']
for run in ['run_023','run_043']:
    inputs += [campaign/'runs'/run/f for f in ['config.resolved.yaml','selection.json','manifest.json','history.csv']]
inputs.append(root/'subgroup_analysis/logs/audit_imbalance_failure_modes_20261208.sh')
data = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'environment': {'python':sys.version, 'platform':platform.platform()},
        'method':'Descriptive counts of frozen primary V2 predictions. Existing directed-rate bootstrap CIs reused unchanged; new subset counts have no new CI. single_target means positive_target_count==1. no_original_Normal means indicator_Normal==0. No inference, bootstrap, labels, or original results modified.',
        'sources_sha256':{str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'cohorts':{}}
rows = [r for r in read_csv(inputs[0]) if r['primary']=='True']
confusion = read_csv(inputs[1])
def stats(rs):
    n=len(rs); k=sum(r['predicted_class']=='Normal' for r in rs)
    return {'n':n,'predicted_Normal_n':k,'predicted_Normal_rate':k/n if n else None,
            'Normal_indicator_also_positive_among_predictions_n':sum(r['predicted_class']=='Normal' and r['indicator_Normal']=='1' for r in rs)}
for ds, expected_n in [('test',1798),('chapman_shaoxing',8795),('georgia',8486)]:
    rr=[r for r in rows if r['dataset']==ds]
    assert len(rr)==expected_n
    abnormal=[r for r in rr if r['true_class']!='Normal']
    cohort={'n':len(rr), 'true_Normal_n':sum(r['true_class']=='Normal' for r in rr),
            'predicted_Normal_n':sum(r['predicted_class']=='Normal' for r in rr),
            'all_abnormal':stats(abnormal),
            'single_target_abnormal':stats([r for r in abnormal if r['positive_target_count']=='1']),
            'no_original_Normal_abnormal':stats([r for r in abnormal if r['indicator_Normal']=='0']),
            'by_class':{}}
    for cls in ['CD','STTC','HYP']:
        cr=[r for r in abnormal if r['true_class']==cls]
        existing=next(r for r in confusion if r['dataset']==ds and r['analysis']=='primary' and r['dimension']=='overall' and r['true_class']==cls and r['predicted_class']=='Normal')
        current=stats(cr)
        assert current['n']==int(existing['class_support']) and current['predicted_Normal_n']==int(existing['count'])
        assert abs(current['predicted_Normal_rate']-float(existing['rate']))<1e-12
        cohort['by_class'][cls]={'all':current,
            'existing_95pct_ci':[float(existing['ci_low']),float(existing['ci_high'])],
            'bootstrap_unit':existing['bootstrap_unit'], 'bootstrap_repetitions':int(existing['n_valid_bootstrap']),
            'single_target':stats([r for r in cr if r['positive_target_count']=='1']),
            'no_original_Normal':stats([r for r in cr if r['indicator_Normal']=='0']),
            'all_error_destinations':dict(collections.Counter(r['predicted_class'] for r in cr if r['predicted_class']!=cls))}
    data['cohorts'][ds]=cohort
hpo=read_csv(campaign/'reports/leaderboard.csv')
a=next(r for r in hpo if r['run_id']=='run_023'); b=next(r for r in hpo if r['run_id']=='run_043')
ca=json.loads((campaign/'runs/run_023/config.resolved.yaml').read_text()); cb=json.loads((campaign/'runs/run_043/config.resolved.yaml').read_text())
assert ca['architecture']==cb['architecture'] and ca['data']==cb['data']
assert all(a[k]==b[k] for k in ['seed','lr','weight_decay','dropout','feedforward'])
train_differences={k:[ca['training'].get(k),cb['training'].get(k)] for k in ca['training'] if ca['training'].get(k)!=cb['training'].get(k)}
data['class_weights_review']={'training_counts':cb['loss_weighting']['training_counts'],
   'current_weights':cb['training']['loss_weights'],
   'all_candidate_weight_vectors':sorted({r['loss_weights'] for r in hpo}),
   'unweighted_candidates':sum(json.loads(r['loss_weights'])==[1,1,1,1] for r in hpo),
   'same_seed_architecture_hyperparameters_pair':[a,b],
   'training_config_differences':train_differences,
   'limitation':'Matched weight pair available for validation aggregate metrics; no existing run_023 prediction/confusion file found locally. This comparison cannot establish effects on abnormal-to-Normal directed errors. No unweighted matched counterfactual in 43-run roster.'}
data['conclusion']='Abnormal-to-Normal errors recur, especially HYP-to-Normal. Class imbalance remains a possible contributor, not established cause: global predicted Normal share is below true Normal share in all three cohorts; current training uses class weights; and many internal HYP-to-Normal errors also carry an original Normal indicator. Single-target and no-original-Normal subsets expose different error composition but are descriptive, with small PTB supports.'
data['ended_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat(); data['status']='COMPLETE'; data['exit_code']=0
out=root/sys.argv[1]; out.write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=2))
print('OUTPUT='+str(out))
PY
