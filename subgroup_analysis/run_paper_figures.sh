#!/usr/bin/env bash
# Paper figure layout only: 1 CPU, suggested 4 GB RAM / 10 minutes; no GPU.
# Inputs: completed result tables, existing plotting function and FIGURE_CAPTIONS.md.
# Outputs: figures/*_paper.{png,pdf,txt}, PAPER_FIGURES.html and paper figure ZIP.
# Environment: Python 3, NumPy, Matplotlib. No inference or bootstrap is performed.
set -Eeuo pipefail
TASK_PROJECT="${ECG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TASK_DIR="$TASK_PROJECT/subgroup_analysis"
TASK_PYTHON="${PYTHON_BIN:-python3}"
TASK_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$TASK_DIR/logs/matplotlib_cache"
mkdir -p "$TASK_DIR/logs" "$MPLCONFIGDIR"
run_paper_figures() (
  trap 'rc=$?; printf "END_UTC=%s EXIT_STATUS=%s\n" "$(date -u +%FT%TZ)" "$rc"' EXIT
  cd "$TASK_PROJECT"
  printf 'START_UTC=%s JOB_ID=%s HOST=%s PID=%s CPU_THREADS=1 GPU=none\n' "$(date -u +%FT%TZ)" "${SLURM_JOB_ID:-local}" "$(hostname)" "$$"
  printf 'INPUT=frozen_statistics_and_captions OUTPUT=%s/figures/*_paper.*\nCOMMAND=' "$TASK_DIR"
  printf '%q ' "$TASK_PYTHON" "$TASK_DIR/render_paper_figures.py" "$@"
  printf '\n'
  "$TASK_PYTHON" - "$TASK_DIR" <<'PY'
from pathlib import Path
import hashlib,sys,platform
r=Path(sys.argv[1])
print('PYTHON_VERSION',sys.version.replace('\n',' '),'PLATFORM',platform.platform())
for name in ['render_paper_figures.py','run_paper_figures.sh','analyze.py','FIGURE_CAPTIONS.md']:
    print('SOURCE_SHA256',name,hashlib.sha256((r/name).read_bytes()).hexdigest())
PY
  "$TASK_PYTHON" -u "$TASK_DIR/render_paper_figures.py" "$@"
  # The optional evidence figure is independent of the existing nine-figure ZIP.
  for task_argument in "$@"; do
    if [[ "$task_argument" == "--failure-modes" ]]; then
      return 0
    fi
  done
  "$TASK_PYTHON" - "$TASK_DIR" <<'PY'
from pathlib import Path
import datetime,hashlib,html,json,re,sys,zipfile
r=Path(sys.argv[1])
caption_text=(r/'FIGURE_CAPTIONS.md').read_text()
blocks=re.split(r'^##\s+(?=\d{2}\b)',caption_text,flags=re.M)[1:]
assert len(blocks)>=9, f'Expected at least nine captions, found {len(blocks)}'
stems=['01_cohort_confusion','02_age_error','03_age_recall','04_sex_error','05_sex_recall',
       '06_quality_annotations','07_site','08_device','09_label_multiplicity']
if (r/'figures/10_failure_modes_evidence_paper.png').is_file():
    stems.append('10_failure_modes_evidence')
    assert len(blocks)>=10, 'Missing failure-modes caption'
cards=[];individual=[]
for i,(block,stem) in enumerate(zip(blocks,stems),1):
    assert block.startswith(f'{i:02d}'),stem
    def field(label):
        match=re.search(r'\*\*'+re.escape(label)+r'\*\*\s*(.*?)(?=\n\s*\*\*|\n##|\Z)',block,re.S)
        assert match, f'Missing {label} in {stem}'
        return match.group(1).strip()
    title,caption,zh=field('Title:'),field('Caption:'),field('中文说明：')
    txt=f'{title}\n\n{caption}\n\n中文说明：\n{zh}\n'
    text_path=r/'figures'/f'{stem}_paper.txt';text_path.write_text(txt)
    individual.append(str(text_path.relative_to(r)))
    for ext in ['png','pdf']:assert (r/'figures'/f'{stem}_paper.{ext}').is_file(),stem
    links=' · '.join(f'<a href="figures/{stem}_paper.{ext}" download>{label}</a>' for ext,label in [('png','PNG (600 dpi)'),('pdf','Vector PDF'),('txt','Title & caption')])
    cards.append(f'<section id="figure-{i}"><h2>Figure {i}. {html.escape(title)}</h2><img src="figures/{stem}_paper.png" alt="{html.escape(title)}"><p class="caption">{html.escape(caption)}</p><p class="links">{links}</p><details><summary>中文说明</summary><p>{html.escape(zh)}</p></details></section>')
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ECG subgroup analysis — paper figures</title><style>
body{margin:0;color:#17283b;background:#f4f6f8;font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}main{max-width:1200px;margin:auto;padding:32px 28px}h1{font-size:30px}h2{font-size:20px;line-height:1.4;margin:0 0 22px}section{background:white;border:1px solid #dce2e7;border-radius:8px;padding:28px;margin:30px 0}img{display:block;width:100%;height:auto}.caption{font-family:Georgia,"Times New Roman",serif;font-size:16px;line-height:1.6}.links,a{color:#255d87}details{color:#526273;font-size:14px}nav{display:flex;gap:14px;flex-wrap:wrap}.note{font-size:14px;color:#526273}@media(max-width:650px){main{padding:18px 10px}section{padding:15px}h1{font-size:25px}h2{font-size:18px}}@media print{body{background:white}main{padding:0}section{border:0;padding:0;break-before:page}.links,nav,details{display:none}h2{font-size:16px}.caption{font-size:12px}img{max-height:23cm;object-fit:contain}}
</style></head><body><main><h1>ECG error and subgroup analysis</h1><p>Paper figures with separate titles and captions.</p><p class="note">Original estimates, sample sizes and 95% confidence intervals are unchanged. The signal-quality figure uses four panels in a single row. Figure footnotes and overall titles are placed in the captions, outside the images.</p><nav><a href="FIGURE_CAPTIONS.md">All titles and captions</a><a href="results/subgroup_tables.xlsx">Excel tables</a><a href="results/subgroup_paper_figures.zip">Download paper figure package</a></nav>'''+''.join(cards)+'</main></body></html>'
(r/'PAPER_FIGURES.html').write_text(page)
required=['PAPER_FIGURES.html','FIGURE_CAPTIONS.md','README.md','render_paper_figures.py',
          'run_paper_figures.sh','analyze.py','results/subgroup_tables.xlsx',
          'results/subgroup_metrics.csv','results/confusion_matrices.json','results/manifest.json',
          'figures/paper_plot_manifest.json']+individual
required += [f'figures/{s}_paper.{ext}' for s in stems for ext in ['png','pdf']]
files={rel:hashlib.sha256((r/rel).read_bytes()).hexdigest() for rel in required}
original=json.loads((r/'results/manifest.json').read_text())
for rel,want in original['outputs'].items():assert hashlib.sha256((r/rel).read_bytes()).hexdigest()==want,rel
manifest={'status':'complete','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'purpose':'Publication layout only; original model statistics and original figures preserved.',
          'original_outputs_unchanged':len(original['outputs']),'files':files,
          'bundle':'results/subgroup_paper_figures.zip'}
manifest_path=r/'results/paper_figure_manifest.json'
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(r/manifest['bundle'],'w',compression=zipfile.ZIP_DEFLATED) as z:
    for rel in required+['results/paper_figure_manifest.json']:z.write(r/rel,arcname=rel)
with zipfile.ZipFile(r/manifest['bundle']) as z:
    assert z.testzip() is None
    for rel,want in files.items():assert hashlib.sha256(z.read(rel)).hexdigest()==want,rel
print('PAPER_PACKAGE_PASS',len(files),'files plus manifest; original',len(original['outputs']),'outputs unchanged')
print('BUNDLE_SHA256',hashlib.sha256((r/manifest['bundle']).read_bytes()).hexdigest())
PY
)
run_paper_figures "$@" 2>&1 | tee -a "$TASK_DIR/logs/paper_figures_${TASK_STAMP}.log"
