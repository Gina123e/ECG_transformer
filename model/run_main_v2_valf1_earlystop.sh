#!/usr/bin/env bash
# V2 patch25 / seed44: validation-F1 stopping/checkpoint selection and per-epoch diagnostics.
# train JOB: one existing idle A100, 8 CPUs, BS64/BF16, max100/patience12.
# plot: local 1 CPU, no model inference; records loss + validation F1 panels.
# Inputs: pinned request + config, existing normalized 500Hz data and BenchMD labels.
# Outputs: model/runs/main_v2/main_v2_valf1_earlystop_seed44 and model/reports/.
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
prefix = root/'model/configs/main_v2_valf1_earlystop'
logpath = root/'model/logs/main_v2_valf1_earlystop_2026-12-07.log'
run = root/'model/runs/main_v2/main_v2_valf1_earlystop_seed44'
script = root/'model/run_main_v2_valf1_earlystop.sh'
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
    registered_config=read(str(prefix)+'.yaml')
    policy={'monitor':'validation_macro_f1','mode':'max'}
    training=registered_config['training']
    require(training['early_stopping']==policy and training['checkpoint_monitor']==policy,'Expected matching strict validation-F1 policies')
    require(training['patience']==12 and training['epochs']==100 and training['seed']==44,'Stopping/seed configuration changed')
    require('min_delta' not in training and 'delta_loss' not in training,'Delta thresholds are not allowed')
    require(registered_config['epoch_loss_diagnostics']=={'enabled':True,'purpose':'observation_only','test_split':'test','train_eval':True},'Expected observational epoch diagnostics')
    require(request['config']==str(prefix.relative_to(root))+'.yaml' and request['run_dir']==str(run.relative_to(root)) and request['seed']==44,'Request targets another configuration/run')
    args = sys.argv[1:]
    if len(args)==2 and args[0]=='train':
        required_files={str(script.relative_to(root)),str(prefix.relative_to(root))+'.yaml','model/train.py','model/train.slurm'}
        require(required_files.issubset(request['files_sha256']),'Request does not pin the entry/config/trainer')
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
        from reportlab.graphics.shapes import Drawing, Rect, Line, Circle
        from reportlab.lib.colors import HexColor
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import reportlab
        sys.path.insert(0,str(root/'model'))
        from plot_ptbxl_partitions import text
        log('ENV reportlab='+reportlab.Version+' CPU_THREADS=1 MODEL_INFERENCE=none')
        config=read(run/'config.resolved.yaml');selection=read(run/'selection.json');manifest=read(run/'manifest.json')
        require(manifest['status']=='completed','Wait for training and selected-checkpoint evaluation completion')
        require(config==registered_config,'Run/config mismatch')
        require(manifest['config_sha256']==sha(run/'config.resolved.yaml'),'Manifest/config hash mismatch')
        require(selection['run_fingerprint']==manifest['run_fingerprint'],'Selection identity mismatch')
        require(sha(run/'checkpoints/best.pt')==selection['best_checkpoint_sha256'],'Checkpoint changed')
        require(manifest['checkpoint_sha256']==selection['best_checkpoint_sha256'],'Manifest/checkpoint mismatch')
        require(selection['early_stopping']==policy and selection['checkpoint_monitor']==policy,'Selection monitor policy differs')
        require(selection['selection_metric']=='validation_macro_f1' and selection['selection_mode']=='max','Selection metric differs')
        require(selection['checkpoint_tie_rule']=='earlier epoch','Checkpoint tie rule differs')
        require(selection['final_model_restored_from_best'] is True,'Final model was not restored from the best checkpoint')
        require(selection['restore_final_best_epoch']==selection['best_epoch'],'Restored model epoch differs from selection')
        require(selection['restore_final_best_checkpoint_sha256']==selection['best_checkpoint_sha256'],'Restored checkpoint hash differs')
        rows=list(csv.DictReader((run/'history.csv').open()))
        require(rows,'No recorded epochs')
        require({'best_f1','best_validation_macro_f1','best_epoch','bad_epochs'}.issubset(rows[0]),'History is missing per-epoch F1 stopping state')
        bad=0;stop_epoch=None;f1best=-1.;chosen=0;replay=[]
        for i,row in enumerate(rows,1):
            require(int(row['epoch'])==i,'Epochs not contiguous')
            require(stop_epoch is None,'Training continued past stop')
            values={k:float(row[k]) for k in ('train_loss','train_eval_loss','validation_loss','test_loss','validation_macro_f1')}
            require(all(math.isfinite(v) for v in values.values()),'Nonfinite history')
            require(all(v>=0 for k,v in values.items() if k.endswith('loss')) and 0<=values['validation_macro_f1']<=1,'Invalid history metric')
            if values['validation_macro_f1']>f1best:
                f1best=values['validation_macro_f1'];chosen=i;bad=0
            else: bad+=1
            require(bad==i-chosen,'F1 patience must count epochs since the last strict global maximum')
            for key,expected in [('bad_epochs',bad),('best_epoch',chosen)]:
                if key in row:require(int(row[key])==expected,'History '+key+' differs from replay')
            for key in ('best_f1','best_validation_macro_f1'):
                if key in row:require(float(row[key])==f1best,'History '+key+' differs from replay')
            if bad==12 or i==100:stop_epoch=i
            replay.append({'epoch':i,'validation_macro_f1':values['validation_macro_f1'],
                           'best_validation_macro_f1':f1best,'best_epoch':chosen,'bad_epochs':bad})
        require(stop_epoch==len(rows) and chosen==selection['best_epoch'],'Stop/checkpoint replay differs')
        require(selection['epochs_completed']==len(rows),'Selected epoch count differs')
        require(selection['best_validation_macro_f1']==f1best and selection['selected_validation_macro_f1']==f1best,'Selected global maximum F1 differs')
        require(selection['selected_validation_loss']==float(rows[chosen-1]['validation_loss']),'Selected checkpoint loss differs')
        reason='patience' if bad==12 else 'epoch_limit'
        require(selection['stopping_reason']==reason,'Stopping reason differs')
        if reason=='patience':require(stop_epoch-chosen==12,'Patience stopping must follow the best epoch by exactly 12 epochs')
        else:require(stop_epoch==100 and bad<12,'Only the epoch100 hard limit may bypass patience')
        if 'bad_epochs' in selection:require(selection['bad_epochs']==bad,'Selection patience counter differs')
        require(selection['test_access'] is True and selection['test_used_for_selection'] is False
                and selection['test_used_for_early_stopping'] is False,'Diagnostic access/selection policy not disclosed')
        output=root/'model/reports/main_v2_valf1_earlystop'
        fonts=[]
        for name,file in [('Arial','Arial.ttf'),('Arial-Bold','Arial Bold.ttf')]:
            font=Path('/System/Library/Fonts/Supplemental')/file;fonts.append(font)
            pdfmetrics.registerFont(TTFont(name,str(font)))
        drawing=Drawing(1120,1020);drawing.add(Rect(0,0,1120,1020,fillColor=HexColor('#FFFFFF'),strokeColor=None))
        ink=HexColor('#172B40');muted=HexColor('#556779')
        text(drawing,60,975,'V2: recorded loss and validation Macro-F1',26,bold=True)
        text(drawing,60,946,f'Patch25 | Seed44 | Best epoch {chosen} | Stopped at epoch {stop_epoch} ({reason.replace("_"," ")})',14,color=muted)
        keys=['train_eval_loss','validation_loss','test_loss','train_loss']
        colors=['#1976B9','#E08C22','#C33C55','#7DA7C7']
        labels=['Train: epoch-end eval mode','Validation: fold9','Test: fold10, observation only','Train: online weighted objective']
        xmax=max(2,len(rows));tick_step=5 if len(rows)<=30 else 10
        xsteps=sorted(set([1,len(rows)]+list(range(tick_step,len(rows),tick_step))))
        def panel(data,y,height,top,steps):
            chart=LinePlot();chart.x=85;chart.y=y;chart.width=950;chart.height=height;chart.data=data
            chart.xValueAxis.valueMin=1;chart.xValueAxis.valueMax=xmax;chart.xValueAxis.valueSteps=xsteps
            chart.yValueAxis.valueMin=0;chart.yValueAxis.valueMax=top;chart.yValueAxis.valueSteps=steps
            for axis in [chart.xValueAxis,chart.yValueAxis]:
                axis.labels.fontName='Arial';axis.labels.fontSize=11;axis.labels.fillColor=muted;axis.strokeColor=HexColor('#A5B4C2')
            chart.xValueAxis.tickDown=4;chart.yValueAxis.tickLeft=4;chart.yValueAxis.visibleGrid=True;chart.yValueAxis.gridStrokeColor=HexColor('#E7ECF0')
            return chart
        def xpos(epoch):return 85+(epoch-1)/(xmax-1)*950
        def markers(y,height):
            drawing.add(Line(xpos(chosen),y,xpos(chosen),y+height,strokeColor=ink,strokeDashArray=[3,4]))
            drawing.add(Line(xpos(stop_epoch),y,xpos(stop_epoch),y+height,strokeColor=HexColor('#707E89'),strokeDashArray=[1,3]))
        ymax=max(float(r[k]) for r in rows for k in keys);top=max(1,math.ceil(ymax*1.12*2)/2)
        chart=panel([[(int(r['epoch']),float(r[k])) for r in rows] for k in keys],600,270,top,[top*i/5 for i in range(6)])
        for i,c in enumerate(colors):chart.lines[i].strokeColor=HexColor(c);chart.lines[i].strokeWidth=2.5
        chart.lines[3].strokeDashArray=[5,3];drawing.add(chart);markers(600,270)
        text(drawing,85,893,'A. Cross-entropy loss',13,bold=True,color=ink)
        text(drawing,1035,893,f'Best: {chosen}   |   Stop: {stop_epoch}',11,color=muted,anchor='end')
        text(drawing,550,568,'Epoch',11,color=muted,anchor='middle')
        for i,(label,color) in enumerate(zip(labels,colors)):
            xx=85+(i%2)*490;yy=536-(i//2)*24
            drawing.add(Line(xx,yy+4,xx+27,yy+4,strokeColor=HexColor(color),strokeWidth=3,strokeDashArray=[5,3] if i==3 else None))
            text(drawing,xx+36,yy,label,12,color=muted)
        f1color=HexColor('#137F78')
        f1chart=panel([[(int(r['epoch']),float(r['validation_macro_f1'])) for r in rows]],235,220,1,[i/5 for i in range(6)])
        f1chart.lines[0].strokeColor=f1color;f1chart.lines[0].strokeWidth=2.5
        drawing.add(f1chart);markers(235,220)
        drawing.add(Circle(xpos(chosen),235+f1best*220,4.5,strokeColor=ink,fillColor=f1color))
        text(drawing,85,478,'B. Validation Macro-F1: fold9',13,bold=True,color=ink)
        text(drawing,1035,478,f'Global best {f1best:.4f} at epoch {chosen}',11,color=muted,anchor='end')
        text(drawing,550,203,'Epoch',11,color=muted,anchor='middle')
        drawing.add(Line(85,177,112,177,strokeColor=f1color,strokeWidth=3));text(drawing,121,173,'Validation Macro-F1',12,color=muted)
        drawing.add(Line(420,177,447,177,strokeColor=ink,strokeDashArray=[3,4]));text(drawing,456,173,f'Best checkpoint: epoch {chosen}',12,color=muted)
        drawing.add(Line(775,177,802,177,strokeColor=HexColor('#707E89'),strokeDashArray=[1,3]));text(drawing,811,173,f'Stop: epoch {stop_epoch}',12,color=muted)
        text(drawing,60,115,'Solid loss curves: unweighted CE, same epoch-end model and eval mode. No smoothing.',11,color=muted)
        text(drawing,60,92,'Stop and save: strictly higher global validation Macro-F1; ties count as no improvement; patience12; max100.',11,color=muted)
        text(drawing,60,69,'Test is PTB-XL fold10, observed each epoch only; it never controls stopping or checkpoint selection.',11,color=muted)
        boundary=f'Patience audit: stop {stop_epoch} - best {chosen} = 12.' if reason=='patience' else f'Epoch100 limit: use recorded best epoch {chosen}; do not subtract patience.'
        text(drawing,60,46,boundary+f' Saved best restored: epoch {chosen}.',11,color=muted)
        renderSVG.drawToFile(drawing,str(output)+'.svg')
        renderer=os.environ.get('ECG_PDFTOPPM','/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin/override/pdftoppm')
        with tempfile.TemporaryDirectory() as td:
            pdf=Path(td)/'loss.pdf';renderPDF.drawToFile(drawing,str(pdf))
            result=command([renderer,'-png','-singlefile','-scale-to','2200',str(pdf),str(output)],60);require(result.returncode==0,'PNG rendering failed')
        paths=[run/'history.csv',run/'selection.json',run/'manifest.json',run/'config.resolved.yaml',run/'checkpoints/best.pt',script,
               root/'model/plot_ptbxl_partitions.py',Path(str(prefix)+'.yaml'),Path(str(prefix)+'.request.json')]
        payload={'completed_at_chicago':now(),'run_fingerprint':manifest['run_fingerprint'],'seed':44,'epochs':len(rows),'selected_epoch':chosen,
            'stop_epoch':stop_epoch,'best_validation_macro_f1':f1best,'final_bad_epochs':bad,
            'stop_rule_replayed':True,'stopping_reason':reason,'replay':replay,
            'early_stopping':policy,'checkpoint_monitor':policy,'checkpoint_tie_rule':'earlier epoch',
            'final_model_restored_from_best':selection['final_model_restored_from_best'],
            'restore_final_best_epoch':selection['restore_final_best_epoch'],
            'restore_final_best_checkpoint_sha256':selection['restore_final_best_checkpoint_sha256'],
            'patience_boundary_checked':reason=='patience','patience_epoch_difference':stop_epoch-chosen,
            'test_used_for_early_stopping':False,'test_used_for_selection':False,
            'metric_definitions':{'validation_macro_f1':'PTB-XL fold9; macro average over four fixed classes; argmax; zero division=0; raw unrounded values control stopping and selection'},
            'loss_definitions':{'train_loss':'Online train-mode weighted CE [1,2,5,2]','train_eval_loss':'Epoch-end unweighted CE in eval mode on train','validation_loss':'Epoch-end unweighted CE in eval mode on fold9','test_loss':'Epoch-end unweighted CE in eval mode on fold10; observation only'},
            'input_sha256':{str(p.relative_to(root)):sha(p) for p in paths},
            'rendering':{'reportlab_version':reportlab.Version,'font_sha256':{str(p):sha(p) for p in fonts},'renderer':renderer},
            'output_sha256':{str(Path(str(output)+ext).relative_to(root)):sha(str(output)+ext) for ext in ('.png','.svg')}}
        Path(str(output)+'.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
        log('PLOT_COMPLETE '+json.dumps({k:payload[k] for k in ('epochs','selected_epoch','stopping_reason','output_sha256')}))
    else: raise RuntimeError('Usage: train ALLOCATION | plot')
except Exception as error:
    log('END exit_code=1 error='+repr(error));raise
log('END exit_code=0')
PY
