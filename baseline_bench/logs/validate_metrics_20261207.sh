#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${TASK_ROOT}"
TASK_PYTHON="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=$rc"' EXIT
printf 'START_UTC=%s JOB_ID=local CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)"
printf 'COMMAND=%q %q\n' bash "${BASH_SOURCE[0]}"
"${TASK_PYTHON}" - <<'PY'
import ast, hashlib, importlib.util, json, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, average_precision_score, confusion_matrix
spec=importlib.util.spec_from_file_location('bench','baseline_bench/benchmark.py')
bench=importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
print('ENV',json.dumps({'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__}))
print('SOURCE_SHA256',bench.sha256('baseline_bench/benchmark.py'))
def engine_source(path):
 text=Path(path).read_text(); node=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='MetricEngine'); return ast.get_source_segment(text,node)
assert engine_source('3_benchmarking/finalize_benchmark.py') == engine_source('baseline_bench/benchmark.py')
print('PASS exact MetricEngine copied from audited historical report')
rng=np.random.default_rng(1234)
for case in range(12):
 y=np.tile(np.arange(4),100)
 prob=rng.integers(1,8,size=(len(y),4)).astype(np.float32)
 prob/=prob.sum(1,keepdims=True)
 weights=rng.integers(0,5,size=len(y)).astype(float)
 value,cm=bench.MetricEngine(y,prob).evaluate(weights)
 pred=prob.argmax(1)
 p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],sample_weight=weights,zero_division=0)
 auc=np.array([roc_auc_score(y==i,prob[:,i],sample_weight=weights) for i in range(4)])
 ap=np.array([average_precision_score(y==i,prob[:,i],sample_weight=weights) for i in range(4)])
 acc=accuracy_score(y,pred,sample_weight=weights)
 expected=np.r_[[acc,acc,r.mean(),p.mean(),r.mean(),f.mean(),auc.mean(),ap.mean()],np.nan,np.array([p,r,f,auc,ap]).T.ravel()]
 mask=np.isfinite(expected)
 np.testing.assert_allclose(value[mask],expected[mask],rtol=0,atol=1e-12)
 np.testing.assert_allclose(cm,confusion_matrix(y,pred,labels=[0,1,2,3],sample_weight=weights))
print('PASS weighted precision/recall/F1/accuracy/OVR-AUC/AP/confusion agree with sklearn; tied scores and zero-weight records included; 12 cases')
for seed in (42,43,44):
 root=Path(f'model/runs/d256_w2/weights_5a508720514921fd_seed{seed}/evaluations/selected_test/legacy')
 for cohort in bench.COHORTS:
  cache=np.load(root/f'{cohort}_predictions.npz',allow_pickle=False)
  mask=cache['primary']; y,prob=cache['y'][mask],cache['probabilities'][mask]
  values,_=bench.MetricEngine(y,prob).evaluate(np.ones(len(y)))
  expected=roc_auc_score(y,prob,multi_class='ovr',average='macro',labels=[0,1,2,3])
  np.testing.assert_allclose(values[bench.METRIC_KEYS.index(('all','macro_auroc'))],expected,rtol=0,atol=1e-12)
print('PASS all nine real main-cache macroROC-AUC match sklearn')
# Statistical aggregation must use identical cluster draws for all three checkpoints.
refs=json.loads(Path('baseline_bench/protocols/main_interim_runs.json').read_text())['runs']
protocol=json.loads(Path('baseline_bench/protocols/matched.yaml').read_text())
bundles,hashes,evidence=bench.load_runs(refs,Path.cwd(),protocol)
alignment=bench.align_cohorts(bundles)
assert [alignment[c]['primary_records'] for c in bench.COHORTS]==[1798,8795,8486]
print('PASS checkpoint/cache hashes, training protocol, patient groups and record alignment validated')
# Deliberate mismatches fail rather than silently entering the matched table.
config=json.loads(Path(refs[0]['training_config']).read_text()); config['identity']['training']['batch_size']=128
try: bench.check_protocol(config,'d256_w2',42,protocol)
except ValueError: pass
else: raise AssertionError('Mismatched batch accepted')
bundles[('d256_w2',43)]['test']['y'][0] = (bundles[('d256_w2',43)]['test']['y'][0]+1)%4
try: bench.align_cohorts(bundles)
except ValueError: pass
else: raise AssertionError('Mismatched label accepted')
print('PASS deliberately changed batch size and target labels rejected')
PY
