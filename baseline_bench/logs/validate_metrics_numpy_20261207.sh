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
import ast, importlib.util, json, platform, tempfile
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('bench','baseline_bench/benchmark.py')
bench=importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
print('ENV',json.dumps({'python':platform.python_version(),'numpy':np.__version__}))
print('SOURCE_SHA256',bench.sha256('baseline_bench/benchmark.py'))
def engine_source(path):
 text=Path(path).read_text(); node=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='MetricEngine'); return ast.get_source_segment(text,node)
assert engine_source('3_benchmarking/finalize_benchmark.py') == engine_source('baseline_bench/benchmark.py')
print('PASS exact MetricEngine preserved from historical report')
def pair_auc(y,score,w):
 pos,neg=np.flatnonzero(y),np.flatnonzero(~y)
 numerator=0.
 for start in range(0,len(pos),128):
  p=pos[start:start+128]
  comparisons=(score[p,None]>score[None,neg]).astype(float)+.5*(score[p,None]==score[None,neg])
  numerator+=np.sum(comparisons*w[p,None]*w[None,neg])
 return numerator/(w[pos].sum()*w[neg].sum())
def threshold_ap(y,score,w):
 result=0.
 for threshold in np.unique(score):
  at=score==threshold; selected=score>=threshold
  pos=w[y&at].sum()
  if pos>0: result+=pos/w[y].sum()*w[y&selected].sum()/w[selected].sum()
 return result
rng=np.random.default_rng(1234)
for case in range(12):
 y=np.tile(np.arange(4),100); prob=rng.integers(1,8,size=(len(y),4)).astype(np.float32);prob/=prob.sum(1,keepdims=True)
 weights=rng.integers(0,5,size=len(y)).astype(float)
 values,cm=bench.MetricEngine(y,prob).evaluate(weights); pred=prob.argmax(1)
 reference=[]
 for i in range(4):
  tp=weights[(y==i)&(pred==i)].sum(); support=weights[y==i].sum(); predicted=weights[pred==i].sum()
  p,r=tp/predicted,tp/support;f=2*tp/(support+predicted)
  reference.extend([p,r,f,pair_auc(y==i,prob[:,i],weights),threshold_ap(y==i,prob[:,i],weights)])
 np.testing.assert_allclose(values[len(bench.GLOBAL_METRICS):],reference,rtol=0,atol=1e-12)
print('PASS 12 weighted cases (ties and zero weights): precision/recall/F1 against weighted masks; AUC against independent positive-negative pair comparisons; AP against direct score-threshold definition')
for seed in (42,43,44):
 root=Path(f'model/runs/d256_w2/weights_5a508720514921fd_seed{seed}/evaluations/selected_test/legacy')
 for cohort in bench.COHORTS:
  cache=np.load(root/f'{cohort}_predictions.npz',allow_pickle=False);mask=cache['primary'];y,prob=cache['y'][mask],cache['probabilities'][mask]
  values,_=bench.MetricEngine(y,prob).evaluate(np.ones(len(y)))
  reference=np.mean([pair_auc(y==i,prob[:,i],np.ones(len(y))) for i in range(4)])
  np.testing.assert_allclose(values[bench.METRIC_KEYS.index(('all','macro_auroc'))],reference,rtol=0,atol=1e-12)
print('PASS all nine real main-cache macroROC-AUC against independent pairwise ranking definition')
refs=json.loads(Path('baseline_bench/protocols/main_interim_runs.json').read_text())['runs'];protocol=json.loads(Path('baseline_bench/protocols/matched.yaml').read_text())
bundles,hashes,evidence=bench.load_runs(refs,Path.cwd(),protocol);alignment=bench.align_cohorts(bundles)
assert [alignment[c]['primary_records'] for c in bench.COHORTS]==[1798,8795,8486]
print('PASS all frozen checkpoint/cache identities, main settings and cohort alignment')
config=json.loads(Path(refs[0]['training_config']).read_text()); config['identity']['training']['batch_size']=128
try: bench.check_protocol(config,'d256_w2',42,protocol)
except ValueError: pass
else: raise AssertionError('Mismatched batch accepted')
bundles[('d256_w2',43)]['test']['y'][0]=(bundles[('d256_w2',43)]['test']['y'][0]+1)%4
try: bench.align_cohorts(bundles)
except ValueError: pass
else: raise AssertionError('Mismatched target accepted')
print('PASS deliberate wrong batch-size and target label rejected')
# Validate the new trainer directory format using unchanged real frozen caches.
with tempfile.TemporaryDirectory(prefix='format_check_',dir='baseline_bench/comparisons') as td:
 d=Path(td); (d/'predictions').mkdir(); original=Path(refs[0]['evaluation_dir'])
 for name in ['test_predictions.npz','chapman_shaoxing_predictions.npz','georgia_predictions.npz','evaluation.json']:
  (d/'predictions'/name).symlink_to((original/name).resolve())
 (d/'metrics.json').symlink_to((original/'metrics.json').resolve())
 selected=json.loads(Path(refs[0]['selection']).read_text())
 bench.write_json(d/'manifest.json',{'status':'completed','checkpoint_sha256':selected['best_checkpoint_sha256'],'model_id':'d256_w2','seed':42})
 cfg=json.loads(Path(refs[0]['training_config']).read_text())
 bench.write_json(d/'evaluation_plan.json',{'run_fingerprint':selected['run_fingerprint'],'checkpoint_sha256':selected['best_checkpoint_sha256'],'config':cfg})
 for location in [d,d/'predictions']:
  test_ref={**refs[0],'evaluation_dir':str(location.resolve())}
  bench.load_runs([test_ref],Path.cwd(),protocol)
print('PASS new trainer nested prediction/audit format from both evaluation and predictions directory references')
PY
