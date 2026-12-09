#!/usr/bin/env bash
# V2 patch25 / seed44: validation-loss stopping and per-epoch loss diagnostics.
# train JOB: one existing idle A100, 8 CPUs, BS64/BF16, max100/patience12.
# plot: local 1 CPU, no model inference; reads completed run metadata/history.
# Inputs: pinned request + config, existing normalized 500Hz data and BenchMD labels.
# Outputs: model/runs/main_v2/main_v2_validation_earlystop_seed44 and model/reports/.
set -Eeuo pipefail
task_root="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
task_python="${PYTHON_BIN:-python3}"
cd "$task_root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$task_python" - "$@" <<'PY'
import csv, datetime as dt, hashlib, json, math, os, shlex, subprocess, sys, tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path.cwd()
prefix = root/'model/configs/main_v2_validation_earlystop'
logpath = root/'model/logs/main_v2_validation_earlystop_2026-12-07.log'
run = root/'model/runs/main_v2/main_v2_validation_earlystop_seed44'
script = root/'model/run_main_v2_validation_earlystop.sh'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def now(): return dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()
def log(s):
    line = now()+' '+s
    print(line, flush=True)
    with logpath.open('a') as f: f.write(line+'\n')
def require(ok, text):
    if not ok: raise RuntimeError(text)
def exclusive(p, data):
    with Path(p).open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def command(argv, timeout=30):
    log('COMMAND='+shlex.join(argv))
    result = subprocess.run(argv,text=True,capture_output=True,timeout=timeout)
    log('EXIT='+str(result.returncode)+' STDOUT='+repr(result.stdout)+' STDERR='+repr(result.stderr))
    return result

try:
    log('START '+shlex.join(['bash',str(script.relative_to(root)),*sys.argv[1:]])+' scriptSHA='+sha(script)+' python='+sys.version)
    request = read(str(prefix)+'.request.json')
    args = sys.argv[1:]
    if len(args)==2 and args[0]=='train':
        for path, expected in request['files_sha256'].items():
            require(sha(root/path)==expected,'Registered source changed: '+path)
        require(request['validation']['passed'] and request['validation']['skipped_tests']==0,'Synthetic validation not passed')
        allocation = args[1];require(allocation.isdigit(),'Numeric allocation required')
        require(not run.exists(),'Run exists; inspect instead of submitting again')
        require(not Path(str(prefix)+'.submission.json').exists(),'Submission receipt exists; reconcile before retry')
        state=command(['squeue','-h','-j',allocation,'-o','%T'])
        require(state.returncode==0 and state.stdout.strip()=='RUNNING','Allocation not running')
        steps=command(['squeue','--steps','-h','-j',allocation,'-o','%i|%j'])
        require(steps.returncode==0 and not any(x.split('|')[0].rsplit('.',1)[-1].isdigit() for x in steps.stdout.splitlines()),'Allocation has active compute steps')
        session=command(['tmux','has-session','-t','ecg_matched_'+allocation])
        require(session.returncode!=0,'Launcher already exists')
        argv=['bash','model/train.slurm','--on-allocation',allocation,'train','--config',str(prefix.relative_to(root))+'.yaml',
              '--seed','44','--device','cuda','--run-dir',str(run.relative_to(root)),
              '--data-dir',str(root/'data_normalized_500hz'),
              '--label-dir',str(root/'1_data_check/normalization_input_audit/benchmd_labels'),
              '--evaluation-id','frozen_test','--evaluate-after']
        pending={'status':'submission_pending','allocation':allocation,'command':argv,'request_sha256':sha(str(prefix)+'.request.json'),'started_at_chicago':now()}
        exclusive(str(prefix)+'.submission.json',pending)
        try:
            result=command(argv,60)
            exclusive(str(prefix)+'.submission.outcome.json',dict(pending,status='launcher_succeeded' if result.returncode==0 else 'launcher_failed',
                exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,ended_at_chicago=now()))
            require(result.returncode==0,'Launcher failed; inspect evidence, do not blindly retry')
        except subprocess.TimeoutExpired as error:
            exclusive(str(prefix)+'.submission.outcome.json',dict(pending,status='unknown',error=str(error),ended_at_chicago=now()));raise
        log('SUBMITTED; actual compute step and progress still require verification')
    elif args==['plot']:
        from reportlab.graphics import renderPDF, renderSVG
        from reportlab.graphics.charts.lineplots import LinePlot
        from reportlab.graphics.shapes import Drawing, Rect, Line
        from reportlab.lib.colors import HexColor
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import reportlab
        sys.path.insert(0,str(root/'model'))
        from plot_ptbxl_partitions import text
        log('ENV reportlab='+reportlab.Version+' CPU_THREADS=1 MODEL_INFERENCE=none')
        config=read(run/'config.resolved.yaml');selection=read(run/'selection.json');manifest=read(run/'manifest.json')
        require(manifest['status']=='completed','Wait for training and selected-checkpoint evaluation completion')
        require(config==read(str(prefix)+'.yaml'),'Run/config mismatch')
        require(selection['run_fingerprint']==manifest['run_fingerprint'],'Selection identity mismatch')
        require(sha(run/'checkpoints/best.pt')==selection['best_checkpoint_sha256'],'Checkpoint changed')
        rows=list(csv.DictReader((run/'history.csv').open()))
        best=100.;bad=0;stop_epoch=None;f1best=-1.;chosen=0;replay=[]
        for i,row in enumerate(rows,1):
            require(int(row['epoch'])==i,'Epochs not contiguous')
            require(stop_epoch is None,'Training continued past stop')
            values={k:float(row[k]) for k in ('train_loss','train_eval_loss','validation_loss','test_loss','validation_macro_f1')}
            require(all(math.isfinite(v) for v in values.values()),'Nonfinite history')
            if values['validation_loss']<best: best=values['validation_loss'];bad=0
            else: bad+=1
            if values['validation_macro_f1']>f1best:f1best=values['validation_macro_f1'];chosen=i
            if bad==12 or i==100:stop_epoch=i
            replay.append({'epoch':i,'best_validation_loss':best,'bad_epochs':bad})
        require(stop_epoch==len(rows) and chosen==selection['best_epoch'],'Stop/checkpoint replay differs')
        require(abs(selection['best_validation_loss']-best)<1e-12,'Minimum validation loss mismatch')
        require(selection['test_access'] is True and selection['test_used_for_selection'] is False,'Diagnostic access not disclosed')
        output=root/'model/reports/main_v2_validation_earlystop'
        for name,file in [('Arial','Arial.ttf'),('Arial-Bold','Arial Bold.ttf')]:
            pdfmetrics.registerFont(TTFont(name,str(Path('/System/Library/Fonts/Supplemental')/file)))
        drawing=Drawing(1120,650);drawing.add(Rect(0,0,1120,650,fillColor=HexColor('#FFFFFF'),strokeColor=None))
        ink=HexColor('#172B40');muted=HexColor('#556779')
        text(drawing,60,605,'V2: recorded loss by epoch',27,bold=True)
        text(drawing,60,575,f'Patch25 | Seed44 | Stopped at epoch {len(rows)} | Selected by validation F1: epoch {chosen}',14,color=muted)
        keys=['train_eval_loss','validation_loss','test_loss','train_loss']
        colors=['#1976B9','#E08C22','#C33C55','#7DA7C7']
        labels=['Train: epoch-end eval mode','Validation: fold9','Test: fold10, observation only','Train: online weighted objective']
        chart=LinePlot();chart.x=85;chart.y=170;chart.width=950;chart.height=345
        chart.data=[[(int(r['epoch']),float(r[k])) for r in rows] for k in keys]
        chart.xValueAxis.valueMin=1;chart.xValueAxis.valueMax=max(2,len(rows));chart.xValueAxis.valueSteps=sorted(set([1,len(rows)]+list(range(5,len(rows),5))))
        ymax=max(float(r[k]) for r in rows for k in keys);top=max(1,math.ceil(ymax*1.12*2)/2)
        chart.yValueAxis.valueMin=0;chart.yValueAxis.valueMax=top
        chart.yValueAxis.valueSteps=[top*i/5 for i in range(6)]
        for axis in [chart.xValueAxis,chart.yValueAxis]:
            axis.labels.fontName='Arial';axis.labels.fontSize=11;axis.labels.fillColor=muted;axis.strokeColor=HexColor('#A5B4C2')
        chart.xValueAxis.tickDown=4;chart.yValueAxis.tickLeft=4;chart.yValueAxis.visibleGrid=True;chart.yValueAxis.gridStrokeColor=HexColor('#E7ECF0')
        for i,c in enumerate(colors):chart.lines[i].strokeColor=HexColor(c);chart.lines[i].strokeWidth=2.5
        chart.lines[3].strokeDashArray=[5,3];drawing.add(chart)
        marker=85+(chosen-1)/(max(2,len(rows))-1)*950
        drawing.add(Line(marker,170,marker,515,strokeColor=ink,strokeDashArray=[3,4]))
        text(drawing,marker+5,522,f'Selected epoch {chosen}',11,color=ink)
        text(drawing,85,538,'Cross-entropy loss',12,color=muted);text(drawing,515,140,'Epoch',12,color=muted)
        for i,(label,color) in enumerate(zip(labels,colors)):
            xx=85+(i%2)*490;yy=110-(i//2)*25
            drawing.add(Line(xx,yy+4,xx+27,yy+4,strokeColor=HexColor(color),strokeWidth=3,strokeDashArray=[5,3] if i==3 else None))
            text(drawing,xx+36,yy,label,12,color=muted)
        text(drawing,60,43,'Solid curves: unweighted CE, same epoch-end checkpoint and eval mode. No smoothing.',11,color=muted)
        text(drawing,60,24,'Stop: strict global validation-loss minimum; patience12; initial best100. Test never controls stopping or selection.',11,color=muted)
        renderSVG.drawToFile(drawing,str(output)+'.svg')
        renderer=os.environ.get('ECG_PDFTOPPM','/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm')
        with tempfile.TemporaryDirectory() as td:
            pdf=Path(td)/'loss.pdf';renderPDF.drawToFile(drawing,str(pdf))
            result=command([renderer,'-png','-singlefile','-scale-to','2200',str(pdf),str(output)],60);require(result.returncode==0,'PNG rendering failed')
        paths=[run/'history.csv',run/'selection.json',run/'manifest.json',run/'config.resolved.yaml',script,Path(str(prefix)+'.request.json')]
        payload={'completed_at_chicago':now(),'run_fingerprint':manifest['run_fingerprint'],'seed':44,'epochs':len(rows),'selected_epoch':chosen,
            'stop_rule_replayed':True,'stopping_reason':selection['stopping_reason'],'replay':replay,
            'loss_definitions':{'train_loss':'Online train-mode weighted CE [1,2,5,2]','train_eval_loss':'Epoch-end unweighted CE in eval mode on train','validation_loss':'Epoch-end unweighted CE in eval mode on fold9','test_loss':'Epoch-end unweighted CE in eval mode on fold10; observation only'},
            'input_sha256':{str(p.relative_to(root)):sha(p) for p in paths},
            'output_sha256':{str(Path(str(output)+ext).relative_to(root)):sha(str(output)+ext) for ext in ('.png','.svg')}}
        Path(str(output)+'.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
        log('PLOT_COMPLETE '+json.dumps({k:payload[k] for k in ('epochs','selected_epoch','stopping_reason','output_sha256')}))
    else: raise RuntimeError('Usage: train ALLOCATION | plot')
except Exception as error:
    log('END exit_code=1 error='+repr(error));raise
log('END exit_code=0')
PY
