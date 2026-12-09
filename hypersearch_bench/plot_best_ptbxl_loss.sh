#!/usr/bin/env bash
# Plot only: one local CPU, no GPU, Torch, training, inference or data access.
# Input: the archived user-designated best run and its real epoch history.
# Output: reports/best_ptbxl_loss.{png,svg,json} within the 43-run archive.
# With --paper: reports/best_ptbxl_loss_paper.{png,pdf,svg,json} and caption.
# With --paper --metrics: reports/best_ptbxl_training_metrics_paper.* (loss/F1 panels).
# With --paper --compare-baselines: baseline_bench/comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper.*
# Add --stacked for vertically stacked, full-width panels and *_stacked.* outputs.
# Add --smooth instead for loss small multiples, colored F1, raw traces and a 3-epoch mean.
# Dependencies: Python3.9+, ReportLab, Poppler pdftoppm; no model packages.
# Reproduce: PYTHON_BIN=/path/to/python bash hypersearch_bench/plot_best_ptbxl_loss.sh
set -Eeuo pipefail
task_root="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
task_python="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$task_root"
"$task_python" - "$@" <<'PY'
import argparse, csv, datetime as dt, hashlib, importlib.util, json, math, os
from pathlib import Path
import platform, shlex, shutil, subprocess, sys, tempfile, traceback
from zoneinfo import ZoneInfo

root = Path.cwd()
script = root / 'hypersearch_bench/plot_best_ptbxl_loss.sh'
logpath = root / 'hypersearch_bench/logs' / ('best_ptbxl_loss_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + str(os.getpid()) + '.log')
logpath.parent.mkdir(parents=True, exist_ok=True)
def now():
    return dt.datetime.now(ZoneInfo('America/Chicago')).isoformat()
def log(message):
    line = now() + ' ' + message
    print(line, flush=True)
    with logpath.open('a', encoding='utf-8') as f:
        f.write(line + '\n')
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics_drawing(epochs, series, actual, audit):
    """Two panels, preserving the different recorded train-metric definitions."""
    from reportlab.graphics.shapes import Drawing, Rect, Line, PolyLine, Circle, String, Group
    from reportlab.lib.colors import HexColor
    width, height = 518.4, 244.8
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=HexColor('#FFFFFF'), strokeColor=None))
    ink, gray = HexColor('#20252B'), HexColor('#666666')
    colors = {key: ('#0072B2' if key.startswith('train') else '#D55E00') for key in series}
    panels = [
        {'x':42., 'y':36., 'w':201., 'h':152., 'ymin':.4, 'ymax':1.4,
         'ticks':[.4,.6,.8,1.,1.2,1.4], 'keys':['train_eval_loss','validation_loss'],
         'title':'(a) Cross-entropy loss', 'ylabel':'Loss', 'train_label':'Train (eval)'},
        {'x':305., 'y':36., 'w':201., 'h':152., 'ymin':.3, 'ymax':.7,
         'ticks':[.3,.4,.5,.6,.7], 'keys':['train_macro_f1','validation_macro_f1'],
         'title':'(b) Macro-F1', 'ylabel':'Macro-F1', 'train_label':'Train (online)'}]
    def label(cx, cy, value, size=8.5, anchor='middle'):
        drawing.add(String(cx, cy, value, fontName='PaperSerif', fontSize=size, fillColor=ink, textAnchor=anchor))
    for panel in panels:
        x,y,w,h = [panel[k] for k in ['x','y','w','h']]
        px = lambda value: x+(value-1)/23*w
        py = lambda value: y+(value-panel['ymin'])/(panel['ymax']-panel['ymin'])*h
        label(x+w/2, 231, panel['title'], 10)
        label(x+w/2, 8, 'Epoch', 9)
        ylabel = Group(String(0,0,panel['ylabel'],fontName='PaperSerif',fontSize=9,fillColor=ink,textAnchor='middle'))
        ylabel.transform = (0,1,-1,0,x-31,y+h/2)
        drawing.add(ylabel)
        for value in panel['ticks']:
            cy = py(value)
            drawing.add(Line(x,cy,x+w,cy,strokeColor=HexColor('#E5E5E5'),strokeWidth=.35))
            drawing.add(Line(x-3,cy,x,cy,strokeColor=ink,strokeWidth=.6))
            label(x-6,cy-2.7,f'{value:.1f}',anchor='end')
        for value in [1,5,10,15,20,23]:
            cx = px(value)
            drawing.add(Line(cx,y-3,cx,y,strokeColor=ink,strokeWidth=.6))
            label(cx,y-13,str(value))
        drawing.add(Line(x,y,x,y+h,strokeColor=ink,strokeWidth=.65))
        drawing.add(Line(x,y,x+w,y,strokeColor=ink,strokeWidth=.65))
        drawing.add(Line(px(actual['best_epoch']),y,px(actual['best_epoch']),y+h,strokeColor=gray,strokeWidth=.7,strokeDashArray=[1.2,2.4]))
        drawing.add(Line(px(actual['stop_epoch']),y,px(actual['stop_epoch']),y+h,strokeColor=gray,strokeWidth=.8,strokeDashArray=[4,2.5]))
        label(px(actual['best_epoch']),y+h+7,'Best: 11',8)
        label(x+w,y+h+7,'Early stop: 23',8,anchor='end')
        for i,key in enumerate(panel['keys']):
            audit.require(all(panel['ymin'] <= v <= panel['ymax'] for v in series[key]), 'Plot would clip '+key)
            points=[coord for epoch,value in zip(epochs,series[key]) for coord in (px(epoch),py(value))]
            drawing.add(PolyLine(points,strokeColor=HexColor(colors[key]),strokeWidth=1.1,fillColor=None,
                                 strokeDashArray=[4,2] if i else None))
            if i:
                for epoch,value in zip(epochs,series[key]):
                    if epoch%2:
                        drawing.add(Circle(px(epoch),py(value),1.5,fillColor=HexColor('#FFFFFF'),strokeColor=HexColor(colors[key]),strokeWidth=.8))
            lx=x+(104 if i else 2)
            drawing.add(Line(lx,213,lx+15,213,strokeColor=HexColor(colors[key]),strokeWidth=1.1,
                             strokeDashArray=[4,2] if i else None))
            if i:
                drawing.add(Circle(lx+7.5,213,1.5,fillColor=HexColor('#FFFFFF'),strokeColor=HexColor(colors[key]),strokeWidth=.8))
            label(lx+20,210.3,'Validation' if i else panel['train_label'],8.5,anchor='start')
    return drawing, colors, panels

def comparison_data(audit, inputs):
    """Read the registered matched comparison, retaining each actual run length."""
    prefix = root/'baseline_bench/protocols/matched_best_hyperpara_valf1'
    request_path = Path(str(prefix)+'.request.json')
    request = audit.read(request_path)
    refs_path, protocol_path = Path(str(prefix)+'_runs.json'), Path(str(prefix)+'.yaml')
    for p in [refs_path, protocol_path]:
        audit.require(sha(p) == request['artifacts_sha256'][str(p.relative_to(root))], 'Comparison registration changed')
    protocol = audit.read(protocol_path)
    refs = {r['model']:r for r in audit.read(refs_path)['runs']}
    audit.require(set(refs) == {'main_v2','resnet','bilstm'}, 'Unexpected comparison models')
    inputs.update({str(p.relative_to(root)):sha(p) for p in [request_path,refs_path,protocol_path]})
    settings = [('main_v2','Main model (V2)','circle',None),
                ('resnet','ResNet','square',[4,2]), ('bilstm','BiLSTM','triangle',[5,2,1,2])]
    records=[]
    for model,name,marker,dash in settings:
        run = audit.safe(root,refs[model]['selection']).parent
        cfg, sel, manifest, progress = [audit.read(run/n) for n in ['config.resolved.yaml','selection.json','manifest.json','progress.json']]
        audit.require(sel['model_id'] == model and sel['seed'] == refs[model]['seed'] == 44, 'Wrong model/seed')
        audit.require(cfg['training'] == protocol['training'] and cfg['data'] == protocol['data'], 'Unmatched training/data')
        audit.require(sha(run/'config.resolved.yaml') == manifest['config_sha256'], 'Config hash mismatch')
        audit.require(manifest['status'] in ['completed','training_completed'] and manifest['exit_code']==0, 'Incomplete run')
        audit.require(sel['run_fingerprint'] == manifest['run_fingerprint'], 'Run identity mismatch')
        paths=[run/n for n in ['history.csv','selection.json','config.resolved.yaml','manifest.json','progress.json']]
        for rel,wanted in manifest['source_sha256'].items():
            p=audit.safe(run/'source_snapshot',rel)
            audit.require(sha(p)==wanted, 'Frozen training source changed')
            paths.append(p)
        inputs.update({str(p.relative_to(root)):sha(p) for p in paths})
        rows=list(csv.DictReader((run/'history.csv').open(encoding='utf-8',newline='')))
        best,best_epoch,bad=-1.,0,0
        for epoch,row in enumerate(rows,1):
            audit.require(int(row['epoch'])==epoch,'History gap')
            value=float(row['validation_macro_f1'])
            audit.require(math.isfinite(value) and 0 <= value <= 1,'Invalid validation macro-F1')
            if value>best: best,best_epoch,bad=value,epoch,0
            else: bad+=1
            audit.require(int(row['best_epoch'])==best_epoch and int(row['bad_epochs'])==bad,'Stopping counter mismatch')
            audit.require(float(row['best_validation_macro_f1'])==best and float(row['best_f1'])==best,'Best F1 mismatch')
            audit.require(epoch==len(rows) or bad<12,'Continued after early stop')
        audit.require(bad==12 and sel['stopping_reason']=='patience' and len(rows)-best_epoch==12,'Incorrect stop')
        audit.require(sel['epochs_completed']==progress['epoch']==len(rows) and progress['status']=='completed','Epoch count mismatch')
        audit.require(sel['best_epoch']==sel['restore_final_best_epoch']==best_epoch and sel['selected_validation_macro_f1']==best,'Wrong selected checkpoint')
        audit.require(sel['epoch_loss_diagnostics']['train_eval'] and not sel['test_used_for_selection'],'Wrong loss/selection protocol')
        series={k:[float(r[k]) for r in rows] for k in ['train_eval_loss','validation_loss','validation_macro_f1']}
        audit.require(all(math.isfinite(v) and v>=0 for values in series.values() for v in values),'Invalid observation')
        records.append({'model':model,'name':name,'marker':marker,'line_dash':dash,'seed':44,
            'source_run':str(run.relative_to(root)),'epochs':list(range(1,len(rows)+1)), 'series':series,
            'best_epoch':best_epoch,'early_stop_epoch':len(rows),'best_validation_macro_f1':best,
            'history_sha256':sha(run/'history.csv'),'training_job_id':manifest['job_id'],'training_step_id':manifest['step_id']})
        log('COMPARISON_INPUT model='+model+' epochs='+str(len(rows))+' best='+str(best_epoch)+' stop='+str(len(rows)))
    audit.require([(r['best_epoch'],r['early_stop_epoch']) for r in records]==[(11,23),(28,40),(40,52)],'Unexpected registered run')
    return records

def comparison_drawing(models, audit, stacked=False):
    from reportlab.graphics.shapes import Drawing, Rect, Line, PolyLine, Circle, Polygon, String, Group
    from reportlab.lib.colors import HexColor
    height=460.8 if stacked else 273.6  # 7.2 inches wide; 6.4 or 3.8 inches tall.
    drawing=Drawing(518.4,height)
    drawing.add(Rect(0,0,518.4,height,fillColor=HexColor('#FFFFFF'),strokeColor=None))
    colors={'train_eval_loss':'#0072B2','validation_loss':'#D55E00','validation_macro_f1':'#D55E00'}
    ink,gray=HexColor('#20252B'),HexColor('#777777')
    def label(cx,cy,value,size=8.5,anchor='middle'):
        drawing.add(String(cx,cy,value,fontName='PaperSerif',fontSize=size,fillColor=ink,textAnchor=anchor))
    def marker(shape,cx,cy,color,r=1.6,filled=False):
        style={'strokeColor':color,'fillColor':color if filled else HexColor('#FFFFFF'),'strokeWidth':.7}
        if shape=='circle':drawing.add(Circle(cx,cy,r,**style))
        elif shape=='square':drawing.add(Rect(cx-r,cy-r,2*r,2*r,**style))
        else:drawing.add(Polygon([cx,cy+r*1.2,cx-r*1.1,cy-r,cx+r*1.1,cy-r],**style))
    legend_y=450 if stacked else 259
    for lx,model in zip([84,267,400],models):
        drawing.add(Line(lx-24,legend_y,lx-4,legend_y,strokeColor=ink,strokeWidth=.9,strokeDashArray=model['line_dash']))
        marker(model['marker'],lx-14,legend_y,ink,1.8)
        label(lx,legend_y-2.7,model['name'],anchor='start')
    panels=[{'x':42.,'y':36.,'w':201.,'h':160.,'xmin':1.,'xmax':54.,'ymin':.4,'ymax':1.4,
             'ticks':[.4,.6,.8,1.,1.2,1.4],'keys':['train_eval_loss','validation_loss'],
             'title':'(a) Cross-entropy loss','ylabel':'Loss'},
            {'x':305.,'y':36.,'w':201.,'h':160.,'xmin':1.,'xmax':54.,'ymin':.3,'ymax':.55,
             'ticks':[.30,.35,.40,.45,.50,.55],'keys':['validation_macro_f1'],
             'title':'(b) Validation macro-F1','ylabel':'Macro-F1'}]
    if stacked:
        for panel,base_y in zip(panels,[256.,36.]):
            panel.update({'x':44.,'y':base_y,'w':461.4,'h':152.})
    for panel in panels:
        x,y,w,h=[panel[k] for k in ['x','y','w','h']]
        px=lambda value:x+(value-panel['xmin'])/(panel['xmax']-panel['xmin'])*w
        py=lambda value:y+(value-panel['ymin'])/(panel['ymax']-panel['ymin'])*h
        label(x if stacked else x+w/2,y+h+22 if stacked else 235,panel['title'],10,
              anchor='start' if stacked else 'middle')
        label(x+w/2,y-28 if stacked else 8,'Epoch',9)
        yl=Group(String(0,0,panel['ylabel'],fontName='PaperSerif',fontSize=9,fillColor=ink,textAnchor='middle'))
        yl.transform=(0,1,-1,0,x-32,y+h/2);drawing.add(yl)
        if len(panel['keys'])==2:
            color_legend_y=y+h+25 if stacked else 216
            for lx,key,name in [(x+(286 if stacked else 20),'train_eval_loss','Train'),
                                (x+(378 if stacked else 112),'validation_loss','Validation')]:
                drawing.add(Line(lx,color_legend_y,lx+18,color_legend_y,strokeColor=HexColor(colors[key]),strokeWidth=1.1))
                label(lx+23,color_legend_y-2.7,name,anchor='start')
        else:label(x+w if stacked else x+w/2,y+h+22 if stacked else 213.3,
                   'Filled markers: best epoch',8,anchor='end' if stacked else 'middle')
        for value in panel['ticks']:
            cy=py(value)
            drawing.add(Line(x,cy,x+w,cy,strokeColor=HexColor('#E5E5E5'),strokeWidth=.35))
            drawing.add(Line(x-3,cy,x,cy,strokeColor=ink,strokeWidth=.6))
            label(x-6,cy-2.7,format(value,'.1f' if len(panel['keys'])==2 else '.2f'),anchor='end')
        for value in [1,10,20,30,40,52]:
            drawing.add(Line(px(value),y-3,px(value),y,strokeColor=ink,strokeWidth=.6))
            label(px(value),y-13,str(value))
        drawing.add(Line(x,y,x,y+h,strokeColor=ink,strokeWidth=.65))
        drawing.add(Line(x,y,x+w,y,strokeColor=ink,strokeWidth=.65))
        for model in models:
            stop=model['early_stop_epoch']
            drawing.add(Line(px(stop),y,px(stop),y+h,strokeColor=HexColor('#AAAAAA'),strokeWidth=.55,strokeDashArray=[3,3]))
            label(px(stop),y+h+6,'Stop '+str(stop),7.4)
        for model in reversed(models):
            for key in panel['keys']:
                values=model['series'][key]
                audit.require(all(panel['ymin']<=v<=panel['ymax'] for v in values),'Data clipped')
                points=[coord for epoch,value in zip(model['epochs'],values) for coord in (px(epoch),py(value))]
                drawing.add(PolyLine(points,strokeColor=HexColor(colors[key]),strokeWidth=.85,strokeDashArray=model['line_dash'],fillColor=None))
                marked=set(model['epochs'][::2]+[model['best_epoch'],model['early_stop_epoch']])
                model['marked_epochs']=sorted(marked)
                for epoch,value in zip(model['epochs'],values):
                    if epoch in marked:marker(model['marker'],px(epoch),py(value),HexColor(colors[key]))
                if key=='validation_macro_f1':
                    epoch=model['best_epoch'];cy=py(model['best_validation_macro_f1']);cx=px(epoch)
                    marker(model['marker'],cx,cy,HexColor(colors[key]),2.5,filled=True)
                    drawing.add(Line(cx,cy+4,cx,cy+13,strokeColor=gray,strokeWidth=.5))
                    label(cx,cy+16,'Best '+str(epoch),7.4)
    return drawing,colors,panels

def smoothed_drawing(models, audit):
    """Display-only smoothing; retain every raw observation and raw selection marker."""
    from reportlab.graphics.shapes import Drawing, Rect, Line, PolyLine, Circle, Polygon, String, Group
    from reportlab.lib.colors import HexColor, Color
    drawing=Drawing(518.4,460.8)
    drawing.add(Rect(0,0,518.4,460.8,fillColor=HexColor('#FFFFFF'),strokeColor=None))
    colors={'train_eval_loss':'#0072B2','validation_loss':'#D55E00',
            'main_v2':'#0072B2','resnet':'#D55E00','bilstm':'#009E73'}
    ink,gray=HexColor('#20252B'),HexColor('#777777')
    def label(x,y,text,size=8.5,anchor='middle'):
        drawing.add(String(x,y,text,fontName='PaperSerif',fontSize=size,fillColor=ink,textAnchor=anchor))
    def marker(shape,x,y,color,r=1.7,filled=False):
        style={'strokeColor':color,'fillColor':color if filled else HexColor('#FFFFFF'),'strokeWidth':.8}
        if shape=='circle':drawing.add(Circle(x,y,r,**style))
        elif shape=='square':drawing.add(Rect(x-r,y-r,2*r,2*r,**style))
        else:drawing.add(Polygon([x,y+1.2*r,x-1.1*r,y-r,x+1.1*r,y-r],**style))
    def faint(color):
        return Color(*[.22*v+.78 for v in (color.red,color.green,color.blue)])
    for model in models:
        model['smoothed_series']={key:[sum(values[max(0,i-1):min(len(values),i+2)])/len(values[max(0,i-1):min(len(values),i+2)])
            for i in range(len(values))] for key,values in model['series'].items()}
        model['smoothed_marker_epochs']=sorted(set(model['epochs'][::4]+[model['early_stop_epoch']]))
    label(44,440,'(a) Training and validation loss',10,anchor='start')
    for lx,key,name in [(328,'train_eval_loss','Train'),(420,'validation_loss','Validation')]:
        drawing.add(Line(lx,443,lx+18,443,strokeColor=HexColor(colors[key]),strokeWidth=1.4))
        label(lx+23,440,name,anchor='start')
    label(44,200,'(b) Validation macro-F1',10,anchor='start')
    label(505.4,200,'Bold: 3-epoch mean; faint: raw',8,anchor='end')
    for lx,model in zip([84,267,400],models):
        c=HexColor(colors[model['model']])
        drawing.add(Line(lx-24,184,lx-4,184,strokeColor=c,strokeWidth=1.4,strokeDashArray=model['line_dash']))
        marker(model['marker'],lx-14,184,c)
        label(lx,181.3,model['name'],anchor='start')
    panels=[]
    for lx,model in zip([44.,210.,376.],models):
        panels.append({'x':lx,'y':250.,'w':129.4,'h':140.,'xmin':1.,'xmax':54.,'ymin':.4,'ymax':1.4,
            'ticks':[.4,.6,.8,1.,1.2,1.4],'models':[model['model']],
            'keys':['train_eval_loss','validation_loss'],'ylabel':'Loss','title':model['name']})
    panels.append({'x':44.,'y':36.,'w':461.4,'h':124.,'xmin':1.,'xmax':54.,'ymin':.3,'ymax':.55,
        'ticks':[.30,.35,.40,.45,.50,.55],'models':[m['model'] for m in models],
        'keys':['validation_macro_f1'],'ylabel':'Macro-F1','title':'Validation macro-F1'})
    for j,panel in enumerate(panels):
        x,y,w,h=[panel[k] for k in ['x','y','w','h']]
        px=lambda value:x+(value-1)/53*w
        py=lambda value:y+(value-panel['ymin'])/(panel['ymax']-panel['ymin'])*h
        is_loss=len(panel['keys'])==2
        if is_loss:label(x+w/2,414,panel['title'],9)
        label(x+w/2,y-28,'Epoch',9)
        if j in [0,3]:
            yl=Group(String(0,0,panel['ylabel'],fontName='PaperSerif',fontSize=9,fillColor=ink,textAnchor='middle'))
            yl.transform=(0,1,-1,0,x-32,y+h/2);drawing.add(yl)
        for value in panel['ticks']:
            cy=py(value)
            drawing.add(Line(x,cy,x+w,cy,strokeColor=HexColor('#E7E7E7'),strokeWidth=.35))
            drawing.add(Line(x-3,cy,x,cy,strokeColor=ink,strokeWidth=.6))
            label(x-6,cy-2.7,format(value,'.1f' if is_loss else '.2f'),8,anchor='end')
        for value in [1,10,20,30,40,52]:
            drawing.add(Line(px(value),y-3,px(value),y,strokeColor=ink,strokeWidth=.6))
            label(px(value),y-13,str(value),8)
        drawing.add(Line(x,y,x,y+h,strokeColor=ink,strokeWidth=.65))
        drawing.add(Line(x,y,x+w,y,strokeColor=ink,strokeWidth=.65))
        chosen=[m for m in models if m['model'] in panel['models']]
        for model in chosen:
            stop=model['early_stop_epoch']
            drawing.add(Line(px(stop),y,px(stop),y+h,strokeColor=HexColor('#B4B4B4'),strokeWidth=.5,strokeDashArray=[3,3]))
            label(px(stop),y+h+6,'Stop '+str(stop),7.5)
        # Draw all pale raw traces behind all emphasized smoothed curves.
        for smoothed in [False,True]:
            for model in chosen:
                for key in panel['keys']:
                    color=HexColor(colors[key] if is_loss else colors[model['model']])
                    values=model['smoothed_series' if smoothed else 'series'][key]
                    audit.require(all(panel['ymin']<=v<=panel['ymax'] for v in values),'Clipped smoothing display')
                    points=[coordinate for epoch,value in zip(model['epochs'],values) for coordinate in (px(epoch),py(value))]
                    drawing.add(PolyLine(points,strokeColor=color if smoothed else faint(color),
                        strokeWidth=1.35 if smoothed else .6,fillColor=None,
                        strokeDashArray=(None if is_loss else model['line_dash']) if smoothed else None))
                    if smoothed:
                        for epoch,value in zip(model['epochs'],values):
                            if epoch in model['smoothed_marker_epochs']:marker(model['marker'],px(epoch),py(value),color)
        if not is_loss:
            for model in chosen:
                cx=px(model['best_epoch']);cy=py(model['best_validation_macro_f1']);color=HexColor(colors[model['model']])
                marker(model['marker'],cx,cy,color,2.7,filled=True)
                drawing.add(Line(cx,cy+4,cx,cy+13,strokeColor=gray,strokeWidth=.5))
                label(cx,cy+16,'Raw best '+str(model['best_epoch']),7.5)
    return drawing,colors,panels

def main():
    parser = argparse.ArgumentParser(description='Draw the recorded best V2 PTB-XL losses, without running a model.')
    parser.add_argument('--archive', type=Path, default=root/'hypersearch_bench/campaigns/main_v2_valf1_43_runs')
    parser.add_argument('--pdftoppm', default=os.environ.get('ECG_PDFTOPPM', 'pdftoppm'))
    parser.add_argument('--paper', action='store_true', help='600-dpi, 7.2-inch paper figure with legend and epoch annotations')
    parser.add_argument('--metrics', action='store_true', help='With --paper, draw train/validation loss and macro-F1 panels')
    parser.add_argument('--compare-baselines', action='store_true', help='With --paper, draw V2/ResNet/BiLSTM loss and validation-only macro-F1')
    parser.add_argument('--stacked', action='store_true', help='With --compare-baselines, stack two full-width panels vertically')
    parser.add_argument('--smooth', action='store_true', help='With --compare-baselines, show raw traces and centered 3-epoch means in separated loss panels')
    parser.add_argument('--font', type=Path, help='Regular serif TrueType font for the paper figure (embedded in PDF)')
    args = parser.parse_args()
    if (args.metrics or args.compare_baselines) and not args.paper:
        parser.error('--metrics/--compare-baselines requires --paper')
    if args.metrics and args.compare_baselines:
        parser.error('Choose --metrics or --compare-baselines')
    if args.stacked and not args.compare_baselines:
        parser.error('--stacked requires --compare-baselines')
    if args.smooth and (not args.compare_baselines or args.stacked):
        parser.error('--smooth requires --compare-baselines and uses its own layout (omit --stacked)')
    archive = args.archive.resolve()
    log('START command=' + shlex.join(['bash', str(script), *sys.argv[1:]]) + ' resources=1CPU/no_GPU/no_inference')
    log('SCRIPT_SHA256=' + sha(script) + ' python=' + repr(sys.version) + ' platform=' + platform.platform())
    import reportlab
    from reportlab.graphics.shapes import Drawing, Rect, Line, PolyLine, Circle, String, Group
    from reportlab.graphics import renderSVG, renderPDF
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    log('DEPENDENCY reportlab=' + reportlab.Version)

    # Reuse the existing complete history/identity/strict-F1 stopping audit.
    audit_program = root / 'hypersearch_bench/v2_training_archive.py'
    spec = importlib.util.spec_from_file_location('archive_audit', audit_program)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    pointer = archive/'best/selection.json'
    chosen = audit.read(pointer)
    run = audit.safe(archive, chosen['run_path'])
    actual = audit.audit_run(run)
    for key, value in actual.items():
        audit.require(chosen[key] == value, 'Best pointer/history identity mismatch: ' + key)
    manifest = audit.read(archive/'artifact_manifest.json')['files']
    evidence = [pointer, archive/'run_index.json', run/'history.csv', run/'selection.json', run/'config.resolved.yaml']
    for path in evidence:
        audit.require(sha(path) == manifest[str(path.relative_to(archive))]['sha256'], 'Archived identity changed')
    index = audit.read(archive/'run_index.json')
    audit.require(index['best_run_id'] == chosen['run_id'], 'Wrong best run')
    audit.require((actual['seed'], actual['best_epoch'], actual['stop_epoch']) == (44, 11, 23), 'Unexpected designated best')
    audit.require(actual['stopping_reason'] == 'patience', 'No patience early stop to mark')
    rows = list(csv.DictReader((run/'history.csv').open(encoding='utf-8', newline='')))
    keys = ['train_eval_loss', 'test_loss', 'validation_loss']
    if args.metrics:
        keys = ['train_eval_loss', 'validation_loss', 'train_macro_f1', 'validation_macro_f1']
    epochs = [int(r['epoch']) for r in rows]
    series = {k: [float(r[k]) for r in rows] for k in keys}
    inputs = {str(p.relative_to(root)): sha(p) for p in evidence + [audit_program, script]}

    if args.paper:
        log('MODE=paper metrics=' + str(args.metrics) + ' job_id=local/no_scheduler source=run_043 epochs=1..23 smoothing=' + ('centered_mean_window3' if args.smooth else 'none'))
        audit.require(epochs == list(range(1, 24)), 'Missing or repeated recorded epochs')
        audit.require(all(math.isfinite(v) and v >= 0 for values in series.values() for v in values), 'Invalid loss')
        candidates = [args.font] if args.font else [
            Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf'),
            Path('/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'),
            Path('/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf')]
        font_path = next((p.resolve() for p in candidates if p and p.is_file()), None)
        audit.require(font_path is not None, 'Supply a serif TrueType font with --font')
        pdfmetrics.registerFont(TTFont('PaperSerif', str(font_path)))
        inputs[str(font_path)] = sha(font_path)
        best, stop = actual['best_epoch'], actual['stop_epoch']
        if args.compare_baselines:
            models = comparison_data(audit, inputs)
            drawing, colors, panels = smoothed_drawing(models, audit) if args.smooth else comparison_drawing(models, audit, args.stacked)
        elif args.metrics:
            drawing, colors, panels = metrics_drawing(epochs, series, actual, audit)
        else:
            width, height = 518.4, 244.8  # 7.2 x 3.4 inches, suitable for two columns.
            x, y, w, h = 44.0, 34.0, 461.4, 162.0
            xmin, xmax, ymin, ymax = 1.0, 24.0, 0.4, 1.4
            px = lambda value: x + (value-xmin)/(xmax-xmin)*w
            py = lambda value: y + (value-ymin)/(ymax-ymin)*h
            ink, gray = HexColor('#20252B'), HexColor('#666666')
            colors = {'train_eval_loss':'#0072B2', 'validation_loss':'#D55E00', 'test_loss':'#009E73'}
            drawing = Drawing(width, height)
            drawing.add(Rect(0, 0, width, height, fillColor=HexColor('#FFFFFF'), strokeColor=None))
            def label(cx, cy, value, size=8.5, anchor='middle'):
                drawing.add(String(cx, cy, value, fontName='PaperSerif', fontSize=size, fillColor=ink, textAnchor=anchor))
            label(x+w/2, 8, 'Epoch', 9)
            ylabel = Group(String(0, 0, 'Cross-entropy loss', fontName='PaperSerif', fontSize=9, fillColor=ink, textAnchor='middle'))
            ylabel.transform = (0, 1, -1, 0, 11, y+h/2)
            drawing.add(ylabel)
            for value in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]:
                cy = py(value)
                drawing.add(Line(x, cy, x+w, cy, strokeColor=HexColor('#E5E5E5'), strokeWidth=0.35))
                drawing.add(Line(x-3, cy, x, cy, strokeColor=ink, strokeWidth=0.6))
                label(x-6, cy-2.7, f'{value:.1f}', anchor='end')
            for value in [1, 5, 10, 15, 20, 23]:
                cx = px(value)
                drawing.add(Line(cx, y-3, cx, y, strokeColor=ink, strokeWidth=0.6))
                label(cx, y-13, str(value))
            drawing.add(Line(x, y, x, y+h, strokeColor=ink, strokeWidth=0.65))
            drawing.add(Line(x, y, x+w, y, strokeColor=ink, strokeWidth=0.65))
            best, stop = actual['best_epoch'], actual['stop_epoch']
            drawing.add(Line(px(best), y, px(best), y+h, strokeColor=gray, strokeWidth=0.7, strokeDashArray=[1.2, 2.4]))
            drawing.add(Line(px(stop), y, px(stop), y+h, strokeColor=gray, strokeWidth=0.8, strokeDashArray=[4, 2.5]))
            label(px(best), y+h+9, f'Best checkpoint (epoch {best})')
            label(x+w, y+h+9, f'Early stop (epoch {stop})', anchor='end')
            def marker(key, cx, cy):
                if key == 'validation_loss':
                    drawing.add(Circle(cx, cy, 1.6, fillColor=HexColor('#FFFFFF'), strokeColor=HexColor(colors[key]), strokeWidth=0.8))
                elif key == 'test_loss':
                    drawing.add(Rect(cx-1.5, cy-1.5, 3, 3, fillColor=HexColor('#FFFFFF'), strokeColor=HexColor(colors[key]), strokeWidth=0.8))
            for key in ['train_eval_loss', 'validation_loss', 'test_loss']:
                audit.require(all(ymin <= v <= ymax for v in series[key]), 'Plot would clip observed data')
                points = [coord for epoch, value in zip(epochs, series[key]) for coord in (px(epoch), py(value))]
                drawing.add(PolyLine(points, strokeColor=HexColor(colors[key]), strokeWidth=1.15,
                    strokeDashArray=[4, 2] if key == 'test_loss' else None, fillColor=None))
            for i, epoch in enumerate(epochs):
                key = 'validation_loss' if epoch % 2 else 'test_loss'
                marker(key, px(epoch), py(series[key][i]))
            legends = [(58, 'train_eval_loss', 'Train (folds 1-8)'),
                       (216, 'validation_loss', 'Validation (fold 9)'),
                       (386, 'test_loss', 'Test (fold 10)')]
            for lx, key, name in legends:
                drawing.add(Line(lx, 229, lx+20, 229, strokeColor=HexColor(colors[key]), strokeWidth=1.15,
                    strokeDashArray=[4, 2] if key == 'test_loss' else None))
                marker(key, lx+10, 229)
                label(lx+25, 226.3, name, anchor='start')
        out = archive/('reports/best_ptbxl_training_metrics_paper' if args.metrics else 'reports/best_ptbxl_loss_paper')
        if args.compare_baselines:
            out = root/'baseline_bench/comparisons/matched_best_hyperpara_valf1/reports/learning_curves_paper'
            if args.stacked:
                out=out.with_name(out.name+'_stacked')
            if args.smooth:
                out=out.with_name(out.name+'_smoothed')
        out.parent.mkdir(parents=True, exist_ok=True)
        pdf, svg, png = [Path(str(out)+ext) for ext in ('.pdf', '.svg', '.png')]
        renderPDF.drawToFile(drawing, str(pdf))
        renderSVG.drawToFile(drawing, str(svg))
        # SVG keeps editable labels; the PDF embeds the exact font used above.
        svg.write_text(svg.read_text().replace('font-family: PaperSerif;', 'font-family: Times New Roman, Liberation Serif, serif;'), encoding='utf-8')
        renderer = shutil.which(args.pdftoppm)
        audit.require(renderer is not None, 'Set ECG_PDFTOPPM or --pdftoppm to Poppler')
        version = subprocess.run([renderer, '-v'], capture_output=True, text=True, timeout=10)
        log('RENDERER_VERSION=' + repr(version.stdout+version.stderr))
        command = [renderer, '-singlefile', '-r', '600', '-png', str(pdf), str(out)]
        log('RENDER_COMMAND=' + shlex.join(command))
        rendered = subprocess.run(command, capture_output=True, text=True, timeout=60)
        log('RENDER_EXIT=' + str(rendered.returncode) + ' stdout=' + repr(rendered.stdout) + ' stderr=' + repr(rendered.stderr))
        audit.require(rendered.returncode == 0, 'Paper figure rendering failed')
        import struct, xml.etree.ElementTree as ET
        dimensions = list(struct.unpack('>II', png.read_bytes()[16:24]))
        expected_dimensions=([4320,3840] if args.stacked or args.smooth else [4320,2280]) if args.compare_baselines else [4320,2040]
        audit.require(dimensions == expected_dimensions, 'Unexpected 600-dpi PNG dimensions')
        texts = [''.join(n.itertext()) for n in ET.parse(svg).iter() if n.tag.endswith('}text') or n.tag == 'text']
        required_labels = (['(a) Cross-entropy loss', '(b) Macro-F1', 'Train (eval)', 'Train (online)',
                            'Validation', 'Best: 11', 'Early stop: 23'] if args.metrics else
                           ['Train (folds 1-8)', 'Validation (fold 9)', 'Test (fold 10)',
                            'Best checkpoint (epoch 11)', 'Early stop (epoch 23)'])
        if args.compare_baselines:
            required_labels=['Main model (V2)','ResNet','BiLSTM','Train','Validation','(b) Validation macro-F1',
                             'Stop 23','Stop 40','Stop 52','Best 11','Best 28','Best 40']
            if args.smooth:
                required_labels=['Main model (V2)','ResNet','BiLSTM','Train','Validation','(b) Validation macro-F1',
                    'Stop 23','Stop 40','Stop 52','Raw best 11','Raw best 28','Raw best 40','Bold: 3-epoch mean; faint: raw']
        for required in required_labels:
            audit.require(required in texts, 'Missing paper label: '+required)
        caption = ('Training dynamics of the selected V2 model on PTB-XL. Unweighted cross-entropy '
            'was evaluated in evaluation mode at the end of each epoch on the training (folds 1-8), '
            'validation (fold 9), and test (fold 10) sets. The dotted line marks the checkpoint selected '
            'by the highest validation macro-F1 (epoch 11; 0.4955). The dashed line marks early stopping '
            'at epoch 23 after 12 consecutive epochs without a strict improvement in validation macro-F1. '
            'Test loss was monitored for diagnostic purposes and was not used for model selection or '
            'early stopping. All recorded observations are shown without smoothing.')
        if args.metrics:
            caption = ('Training dynamics of the selected V2 model on PTB-XL using folds 1-8 for training '
                'and fold 9 for validation. (a) Unweighted cross-entropy evaluated on both splits using '
                'the end-of-epoch model in evaluation mode. (b) Training and validation macro-F1. '
                'Training macro-F1 is computed from predictions accumulated during the training epoch '
                '(online, training mode); validation macro-F1 is evaluated with the end-of-epoch model. '
                'The dotted lines mark the selected checkpoint at epoch 11, which achieved the highest '
                'validation macro-F1 (0.4955). The dashed lines mark early stopping at epoch 23, after '
                '12 consecutive epochs without a strict improvement in validation macro-F1. '
                'All recorded observations are shown without smoothing.')
        if args.compare_baselines:
            caption=('Learning curves of the main V2 model and the matched ResNet and BiLSTM baselines on PTB-XL '
                '(seed 44). Training uses folds 1-8 and validation uses fold 9. (a) Training and validation '
                'unweighted cross-entropy, evaluated using the end-of-epoch model in evaluation mode. '
                'Blue and orange denote training and validation, respectively; circles, squares, and triangles '
                'denote V2, ResNet, and BiLSTM. Model-specific line styles provide an additional visual cue. '
                '(b) Validation macro-F1 only, with the same model markers and validation color. Filled markers '
                'indicate the selected checkpoints at epochs 11, 28, and 40 for V2, ResNet, and BiLSTM, respectively. '
                'Dashed vertical lines mark their early stops at epochs 23, 40, and 52 after 12 consecutive epochs '
                'without a strict improvement in validation macro-F1. All recorded epoch values are connected '
                'without smoothing, truncation, or extension; markers are displayed every other epoch and at '
                'each best and stopping epoch.')
            if args.stacked:
                caption += ' The loss panel is above the validation macro-F1 panel; both use the same aligned epoch scale.'
            if args.smooth:
                caption=('Learning curves for the main V2 model and matched ResNet and BiLSTM baselines on PTB-XL '
                    '(seed 44; training folds 1-8, validation fold 9). (a) Training (blue) and validation (orange) '
                    'unweighted cross-entropy, evaluated using each epoch-end model. The three model panels use '
                    'identical axis limits. (b) Validation macro-F1, with blue circles for V2, orange squares for '
                    'ResNet, and green triangles for BiLSTM. Faint thin lines show all raw epoch values; bold lines '
                    'show centered three-epoch arithmetic moving averages, using two-epoch windows at the first '
                    'and last epoch of each run. Smoothing is applied independently to each curve for visualization '
                    'only. Hollow markers sample the smoothed curves every four epochs and at the actual stop. '
                    'Filled markers labeled Raw best show the original, unsmoothed validation macro-F1 at the '
                    'selected checkpoints (epochs 11, 28, and 40 for V2, ResNet, and BiLSTM). Vertical dashed lines '
                    'mark their actual stops at epochs 23, 40, and 52. Checkpoint selection and early stopping '
                    '(patience 12) use the original validation macro-F1, not the smoothed curves. No epochs are '
                    'added or removed, and the original unsmoothed figure is retained.')
        caption_path = Path(str(out)+'_caption.md')
        caption_path.write_text('# PTB-XL main V2 training dynamics\n\n'+caption+'\n\n'
            'The training loss curve uses `train_eval_loss`, which has the same unweighted cross-entropy '
            'definition as validation. The separately saved `train_loss` is the online, '
            'class-weighted optimization objective and is not shown. The selected checkpoint is '
            'determined by validation macro-F1, not by minimum loss.\n', encoding='utf-8')
        audit.require(all(sha(Path(p) if Path(p).is_absolute() else root/p) == value for p, value in inputs.items()), 'Plot modified an input')
        metadata = {'status':'completed', 'completed_at_chicago':now(), 'run_id':chosen['run_id'],
            'source_run_dir':chosen['original_run_dir'], 'seed':actual['seed'],
            'validation_macro_f1':actual['validation_macro_f1'], 'best_epoch':best, 'early_stop_epoch':stop,
            'selection_criterion':'Strict global maximum validation macro-F1; patience=12; no min_delta',
            'split':{'train_folds':list(range(1, 9)), 'validation_fold':9, 'test_fold':10},
            'series':series, 'epochs':epochs, 'number_of_plotted_observations':sum(map(len, series.values())),
            'loss_definition':'Unweighted cross-entropy, eval mode, same end-of-epoch checkpoint for the displayed splits.',
            'not_plotted_online_weighted_train_loss':[float(r['train_loss']) for r in rows],
            'test_use':'Observed each epoch; not used for selection or early stopping.',
            'no_smoothing':True, 'figure_text':texts, 'colors':colors, 'caption':caption,
            'width_inches':7.2, 'height_inches':3.4, 'dpi':600, 'png_dimensions':dimensions,
            'input_sha256':inputs,
            'output_sha256':{str(p.relative_to(root)):sha(p) for p in [png, pdf, svg, caption_path]},
            'environment':{'python':sys.version, 'python_executable':sys.executable,
                'reportlab':reportlab.Version, 'renderer':renderer, 'font':str(font_path)},
            'log':str(logpath.relative_to(root)), 'job_id':'local CPU plot; no scheduler submission',
            'model_computation':False}
        Path(str(out)+'.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        if args.metrics:
            metadata.update({'figure_type':'train_validation_loss_and_macro_f1', 'panels':panels,
                'split':{'train_folds':list(range(1,9)), 'validation_fold':9},
                'macro_f1_definition':'Arithmetic mean across four fixed classes; zero_division=0.',
                'train_macro_f1_mode':'Online training-mode predictions pooled across the training epoch; model parameters change between batches.',
                'validation_macro_f1_mode':'End-of-epoch model in evaluation mode.',
                'train_eval_macro_f1_saved':False, 'test_plotted':False})
            Path(str(out)+'.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        if args.compare_baselines:
            for key in ['run_id','source_run_dir','validation_macro_f1','best_epoch','early_stop_epoch','series','epochs',
                        'not_plotted_online_weighted_train_loss','test_use']:
                metadata.pop(key,None)
            metadata.update({'figure_type':'three_model_loss_and_validation_macro_f1', 'models':models, 'panels':panels,
                'number_of_plotted_observations':sum(len(m['epochs'])*3 for m in models),
                'number_of_recorded_model_epochs':sum(len(m['epochs']) for m in models),
                'height_inches':6.4 if args.stacked or args.smooth else 3.8,
                'layout':'stacked' if args.stacked else 'side_by_side',
                'split':{'train_folds':list(range(1,9)),'validation_fold':9},
                'train_loss_field':'train_eval_loss','macro_f1_field':'validation_macro_f1',
                'test_plotted':False,'training_macro_f1_plotted':False,'no_padding_or_truncation':True,
                'marker_policy':'Every other epoch plus each model best/stop; lines contain all observations.'})
            if args.smooth:
                metadata.update({'layout':'loss_small_multiples_above_validation_f1','no_smoothing':False,
                    'smoothing':{'method':'centered_arithmetic_moving_average','window_epochs':3,
                        'boundary':'Clip to recorded samples; 2 values at first/last epoch, 3 elsewhere.',
                        'independent_per_curve':True,'visualization_only':True,'selection_uses_raw_values':True},
                    'number_of_smoothed_values':345,'number_of_polyline_points':690,
                    'raw_traces_displayed':True,'raw_color_blend':{'original_color':.22,'white':.78},
                    'marker_policy':'Hollow: smoothed every4epochs plus stop; filled: raw selected validation F1.',
                    'loss_color_encoding':'split','validation_f1_color_encoding':'model'})
            Path(str(out)+'.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        log('OUTPUT=' + str(out) + ' observations=' + str(metadata['number_of_plotted_observations']) + ' best_epoch=11 early_stop_epoch=23 outputs=' + json.dumps(metadata['output_sha256']))
        log('END EXIT_STATUS=0')
        return

    # Only title, axes and ticks are text; no legend, captions or annotations.
    # The curves use observed epoch values without smoothing or offsets.
    fonts = {'normal': 'Helvetica', 'bold': 'Helvetica-Bold'}
    font_root = Path('/System/Library/Fonts/Supplemental')
    if (font_root/'Arial.ttf').is_file() and (font_root/'Arial Bold.ttf').is_file():
        for kind, filename, registered in [('normal','Arial.ttf','PlotArial'),('bold','Arial Bold.ttf','PlotArialBold')]:
            path = font_root/filename
            pdfmetrics.registerFont(TTFont(registered, str(path)))
            fonts[kind] = registered
            inputs[str(path)] = sha(path)
    width, height = 900, 620
    x, y, w, h = 110, 85, 750, 455
    xmin, xmax, ymin, ymax = 1.0, 24.0, 0.4, 1.4
    px = lambda value: x + (value-xmin)/(xmax-xmin)*w
    py = lambda value: y + (value-ymin)/(ymax-ymin)*h
    ink, gray = HexColor('#20252B'), HexColor('#545C66')
    colors = {'train_eval_loss':'#0072B2', 'test_loss':'#009E73', 'validation_loss':'#D55E00'}
    drawing = Drawing(width,height)
    drawing.add(Rect(0,0,width,height,fillColor=HexColor('#FFFFFF'),strokeColor=None))
    def text(cx,cy,value,size=18,anchor='middle',bold=False):
        drawing.add(String(cx,cy,value,fontName=fonts['bold' if bold else 'normal'],fontSize=size,fillColor=ink,textAnchor=anchor))
    text(x+w/2,575,'PTB-XL',28,bold=True)
    text(x+w/2,24,'Epoch',21)
    ylabel = Group(String(0,0,'Loss (cross-entropy)',fontName=fonts['normal'],fontSize=21,fillColor=ink,textAnchor='middle'))
    ylabel.rotate(90);ylabel.translate(31,y+h/2)
    # Set affine transform explicitly so translation is in drawing coordinates.
    ylabel.transform = (0,1,-1,0,31,y+h/2)
    drawing.add(ylabel)
    for value in [0.4,0.6,0.8,1.0,1.2,1.4]:
        cy = py(value)
        drawing.add(Line(x,cy,x+w,cy,strokeColor=HexColor('#E6E8EB'),strokeWidth=0.65))
        drawing.add(Line(x-6,cy,x,cy,strokeColor=ink,strokeWidth=1))
        text(x-13,cy-6,f'{value:.1f}',17,anchor='end')
    for value in [1,5,10,15,20,23]:
        cx = px(value)
        drawing.add(Line(cx,y-6,cx,y,strokeColor=ink,strokeWidth=1))
        text(cx,y-29,str(value),17)
    drawing.add(Line(x,y,x,y+h,strokeColor=ink,strokeWidth=1.2))
    drawing.add(Line(x,y,x+w,y,strokeColor=ink,strokeWidth=1.2))
    # One vertical dashed line marks actual stopping, not the restored best epoch.
    stop = actual['stop_epoch']
    drawing.add(Line(px(stop),y,px(stop),y+h,strokeColor=gray,strokeWidth=1.5,strokeDashArray=[7,5]))
    for key in ['train_eval_loss','validation_loss','test_loss']:
        audit.require(all(ymin <= v <= ymax for v in series[key]), 'Plot would clip observed data')
        points = [coord for epoch,value in zip(epochs,series[key]) for coord in (px(epoch),py(value))]
        drawing.add(PolyLine(points,strokeColor=HexColor(colors[key]),strokeWidth=2.4,fillColor=None))
    # Alternating markers distinguish the nearly overlapping test/validation lines.
    for i, epoch in enumerate(epochs):
        if epoch % 2:
            drawing.add(Circle(px(epoch),py(series['validation_loss'][i]),3.2,fillColor=HexColor('#FFFFFF'),strokeColor=HexColor(colors['validation_loss']),strokeWidth=1.6))
        else:
            drawing.add(Rect(px(epoch)-3,py(series['test_loss'][i])-3,6,6,fillColor=HexColor('#FFFFFF'),strokeColor=HexColor(colors['test_loss']),strokeWidth=1.6))
    out = archive/'reports/best_ptbxl_loss'
    out.parent.mkdir(parents=True, exist_ok=True)
    renderSVG.drawToFile(drawing,str(out)+'.svg')
    # SVG uses real platform fonts rather than private PDF registration aliases.
    svg = Path(str(out)+'.svg')
    svg.write_text(svg.read_text().replace('font-family: PlotArialBold;', 'font-family: Arial; font-weight: bold;').replace('font-family: PlotArial;', 'font-family: Arial;'), encoding='utf-8')
    renderer = shutil.which(args.pdftoppm)
    audit.require(renderer is not None, 'Set ECG_PDFTOPPM or --pdftoppm to the Poppler executable')
    version = subprocess.run([renderer,'-v'],capture_output=True,text=True,timeout=10)
    log('RENDERER_VERSION ' + repr(version.stdout+version.stderr))
    with tempfile.TemporaryDirectory(prefix='best_ptbxl_loss_') as tmp:
        pdf = Path(tmp)/'figure.pdf'
        renderPDF.drawToFile(drawing,str(pdf))
        command = [renderer,'-singlefile','-r','240','-png',str(pdf),str(out)]
        log('RENDER_COMMAND=' + shlex.join(command))
        rendered = subprocess.run(command,capture_output=True,text=True,timeout=60)
        log('RENDER_EXIT=' + str(rendered.returncode) + ' stdout=' + repr(rendered.stdout) + ' stderr=' + repr(rendered.stderr))
        audit.require(rendered.returncode == 0, 'Rendering failed')
    # Check that only the three requested labels and numeric ticks are present.
    import xml.etree.ElementTree as ET
    texts = [''.join(n.itertext()) for n in ET.parse(svg).iter() if n.tag.endswith('}text') or n.tag == 'text']
    words = [s for s in texts if any(c.isalpha() for c in s)]
    audit.require(sorted(words) == sorted(['PTB-XL','Epoch','Loss (cross-entropy)']), 'Unexpected figure text')
    audit.require(all(sha(Path(p) if Path(p).is_absolute() else root/p) == value for p,value in inputs.items()), 'Plot modified an input')
    metadata = {'status':'completed','completed_at_chicago':now(),'title':'PTB-XL',
        'run_id':chosen['run_id'],'source_run_dir':chosen['original_run_dir'],
        'seed':actual['seed'],'validation_macro_f1':actual['validation_macro_f1'],
        'best_epoch':actual['best_epoch'],'early_stop_epoch':stop,'dashed_line_x':stop,
        'series':series,'epochs':epochs,'colors':colors,
        'loss_definition':'All three plotted curves are ordinary unweighted CE evaluated using each end-of-epoch model in eval mode. Train curve is train_eval_loss, not online weighted train_loss.',
        'not_plotted_online_weighted_train_loss':[float(r['train_loss']) for r in rows],
        'test_use':'Observed PTB fold10 loss only; not used for early stopping or model selection.',
        'figure_text':texts,'no_legend_or_in_plot_annotation':True,'no_smoothing':True,
        'input_sha256':inputs,'output_sha256':{str(Path(str(out)+ext).relative_to(root)):sha(str(out)+ext) for ext in ('.png','.svg')},
        'environment':{'python':sys.version,'reportlab':reportlab.Version,'renderer':renderer,'fonts':fonts},
        'log':str(logpath.relative_to(root)),'model_computation':False}
    Path(str(out)+'.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    log('OUTPUT=' + str(out) + ' best_epoch=11 early_stop_epoch=23 outputs=' + json.dumps(metadata['output_sha256']))
    log('END EXIT_STATUS=0')
try:
    main()
except BaseException:
    log('FAILED ' + traceback.format_exc())
    log('END EXIT_STATUS=1')
    raise
PY
