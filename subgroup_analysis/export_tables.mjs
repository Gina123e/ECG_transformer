#!/usr/bin/env node
// Presentation export only: consumes the frozen result CSVs and reuses the frozen figures.
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import os from 'node:os';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const started = new Date().toISOString();
const stamp = started.replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
const logPath = path.join(root, 'logs', `table_export_${stamp}_${process.pid}.log`);
const log = async (message) => { console.log(message); await fs.appendFile(logPath, `${new Date().toISOString()} ${message}\n`); };
const hash = (bytes) => crypto.createHash('sha256').update(bytes).digest('hex');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = (value) => value === '' || value == null || value === 'nan' ? null : Number(value);
const val = (value) => value == null || !Number.isFinite(value) ? 'n.a.' : value;
const cohorts = ['test', 'chapman_shaoxing', 'georgia'];
const cohortLabel = {test:'PTB-XL', chapman_shaoxing:'Chapman/Shaoxing', georgia:'Georgia'};
const groupLabel = {Male:'Male',Female:'Female',Unknown:'Unknown','>=80':'≥80',single_target:'Single target',multiple_targets:'Multiple targets',zero_targets:'Zero targets',artifact_annotated:'Artifact annotated',no_artifact_annotation:'No artifact annotation'};
const labels = ['Normal','CD','STTC','HYP'];
const sources = ['subgroup_metrics.csv','subgroup_support.csv','subgroup_differences.csv','confusion_rates.csv','label_difference_summary.csv'];

async function main() {
  await log(`START command=${JSON.stringify([process.execPath,...process.argv.slice(1)])} cwd=${process.cwd()} pid=${process.pid} host=${os.hostname()}`);
  await log(`ENV node=${process.version} platform=${process.platform} arch=${process.arch} ARTIFACT_MODULE_PATH=${process.env.ARTIFACT_MODULE_PATH || ''}`);
  const modulePath = process.env.ARTIFACT_MODULE_PATH;
  if (!modulePath) throw new Error('Set ARTIFACT_MODULE_PATH to the bundled @oai/artifact-tool/dist/artifact_tool.mjs');
  const {Workbook, SpreadsheetFile, FileBlob} = await import(pathToFileURL(modulePath).href);
  const manifestBytes = await fs.readFile(path.join(root,'results/manifest.json'));
  const manifest = JSON.parse(manifestBytes);
  if (manifest.status !== 'complete') throw new Error('Frozen analysis manifest is not complete');
  for (const [relative, expected] of Object.entries(manifest.outputs)) {
    if (hash(await fs.readFile(path.join(root,relative))) !== expected) throw new Error(`Frozen artifact mismatch: ${relative}`);
  }
  const records = {};
  const sourceHashes = {};
  for (const name of sources) {
    const bytes = await fs.readFile(path.join(root,'results',name));
    sourceHashes[name] = hash(bytes);
    const imported = await Workbook.fromCSV(bytes.toString('utf8'), {sheetName:'Source'});
    const [headers,...rows] = imported.worksheets.getItemAt(0).getUsedRange().values;
    records[name] = rows.filter(r=>r[0] != null && r[0] !== '').map(r => Object.fromEntries(headers.map((h,i)=>[h,r[i] ?? ''])));
  }
  await log(`INPUT frozen_outputs_verified=${Object.keys(manifest.outputs).length} csv_rows=${JSON.stringify(Object.fromEntries(Object.entries(records).map(([k,v])=>[k,v.length])))}`);
  const metrics = records['subgroup_metrics.csv'];
  const support = records['subgroup_support.csv'];
  const differences = records['subgroup_differences.csv'];
  const confusion = records['confusion_rates.csv'];
  const labelDiff = records['label_difference_summary.csv'];
  const find = (rows, key) => { const found=rows.filter(r=>Object.entries(key).every(([k,v])=>String(r[k])===String(v))); if(found.length !== 1)throw new Error(`Expected unique result ${JSON.stringify(key)}, got ${found.length}`); return found[0]; };
  const metric = (dataset,dimension,group,metricName='error_rate',cls='all',analysis='primary')=>find(metrics,{dataset,analysis,dimension,group,metric:metricName,class:cls});
  const supp = (dataset,dimension,group,analysis='primary')=>find(support,{dataset,analysis,dimension,group});
  const triple = (r, field='estimate', scale=1)=>[field,'ci_low','ci_high'].map(k=>val(number(r[k]) == null ? null : number(r[k])*scale));
  const flag = v => String(v).toLowerCase()==='true';
  const status = r => number(r.n_records)===0 ? 'Empty group' : [flag(r.sparse)?'N<50':'',flag(r.class_sparse)?'Class N<20':'',!flag(r.all_four_classes_present)?'Class absent':'',r.ci_status!=='stable'?'No CI':''].filter(Boolean).join('; ') || '—';
  const tables = {};
  function table(id,title,headers,formats,rows,note,source) { tables[id]={id,title,headers,formats,rows,note,source}; return tables[id]; }
  const p='0.00%', n='#,##0', f='0.0000', pp='0.00', text='@';
  table('overall','总体表现', ['Dataset','N','Errors','Error rate','CI lower','CI upper','Macro-F1','CI lower','CI upper'],[text,n,n,p,p,p,f,f,f],cohorts.map(d=>{const s=supp(d,'overall','All');return [cohortLabel[d],number(s.n_records),number(s.n_errors),...triple(metric(d,'overall','All')),...triple(metric(d,'overall','All','macro_f1'))];}), '错误率越低越好；Macro-F1 越高越好。Georgia 主队列排除 58 条七项标签均为零的记录。','subgroup_metrics.csv; subgroup_support.csv');
  table('balanced','Balanced accuracy', ['Dataset','N','Balanced accuracy','CI lower','CI upper','Bootstrap units','Unit'],[text,n,p,p,p,n,text],cohorts.map(d=>{const r=metric(d,'overall','All','balanced_accuracy');return [cohortLabel[d],number(r.n_records),...triple(r),number(r.n_bootstrap_units),r.bootstrap_unit];}), 'PTB 按患者聚类重采样；两个外部数据集按记录重采样。','subgroup_metrics.csv');
  table('class_recall','按类别 Recall', ['Dataset','Class','Class N','Recall','CI lower','CI upper','Status'],[text,text,n,p,p,p,text],cohorts.flatMap(d=>labels.map(c=>{const r=metric(d,'overall','All','recall',c);return [cohortLabel[d],c,number(r.class_support),...triple(r),status(r)];})), 'Recall 越高越好。类别 N 是真实类别的记录数；无真实类别时 Recall 为 n.a.。','subgroup_metrics.csv');
  function groupRows(dimension, allowed=()=>true) {
    return cohorts.flatMap(d=>support.filter(s=>s.dataset===d && s.analysis==='primary' && s.dimension===dimension && allowed(s)).map(s=>{const r=metric(d,dimension,s.group);return [cohortLabel[d],groupLabel[s.group]||s.group,number(s.n_records),number(s.n_errors),...triple(r),status(r)];}));
  }
  const groupHeaders=['Dataset','Group','N','Errors','Error rate','CI lower','CI upper','Status'];
  const groupFormats=[text,text,n,n,p,p,p,text];
  table('age','年龄组',groupHeaders,groupFormats,groupRows('age_group'),'年龄未知记录单列；PTB 中 22 条脱敏高龄记录归入 ≥80。年龄与类别构成相关，组间差异不作因果解释。','subgroup_metrics.csv; subgroup_support.csv');
  table('sex','性别',groupHeaders,groupFormats,groupRows('sex'),'按数据提供的 sex 字段分组；缺失值保留 Unknown，不推断。','subgroup_metrics.csv; subgroup_support.csv');
  table('sex_difference','女性减男性：错误率差值', ['Dataset','Female N','Male N','Difference (pp)','CI lower (pp)','CI upper (pp)','CI status'],[text,n,n,pp,pp,pp,text],cohorts.map(d=>{const r=find(differences,{dataset:d,analysis:'primary',dimension:'sex',group:'Female',reference_group:'Male',class:'all',metric:'error_rate'});return [cohortLabel[d],number(r.n_records),number(r.reference_n_records),...triple(r,'estimate',100),r.ci_status];}), '差值单位为百分点（pp）。CI 使用共享重采样权重；未作多重比较校正。','subgroup_differences.csv');
  for (const [dimension,id,title] of [['age_group','age_recall','年龄组的类别 Recall'],['sex','sex_recall','性别组的类别 Recall']]) {
    table(id,title,['Dataset','Group','Class','Class N','Recall','CI lower','CI upper','Status'],[text,text,text,n,p,p,p,text],cohorts.flatMap(d=>support.filter(s=>s.dataset===d && s.analysis==='primary' && s.dimension===dimension && number(s.n_records)>0).flatMap(s=>labels.map(c=>{const r=metric(d,dimension,s.group,'recall',c);return [cohortLabel[d],groupLabel[s.group]||s.group,c,number(r.class_support),...triple(r),status(r)];}))), '类别样本数 <20 标记为稀疏；n.a. 不等于 0。未知年龄单列，无样本组的 Recall 不展示。','subgroup_metrics.csv');
  }
  table('quality','PTB 信号质量标注',groupHeaders,groupFormats,groupRows('quality'),'任一 baseline drift、static noise、burst noise 或 electrode problem 标注即进入 annotated 组。无标注不等于干净信号；标注可能不在输入前 5 秒内。','subgroup_metrics.csv; subgroup_support.csv');
  table('quality_difference','有标注减无标注：错误率差值', ['Dataset','Annotated N','Unannotated N','Difference (pp)','CI lower (pp)','CI upper (pp)','CI status'],[text,n,n,pp,pp,pp,text],(()=>{const r=find(differences,{dataset:'test',analysis:'primary',dimension:'quality',group:'artifact_annotated',class:'all',metric:'error_rate'});return [['PTB-XL',number(r.n_records),number(r.reference_n_records),...triple(r,'estimate',100),r.ci_status]];})(),'差值的 95% CI 跨 0，未显示标注组错误率更高。','subgroup_differences.csv');
  table('artifact_types','具体质量标注', ['Annotation','N','Errors','Error rate','CI lower','CI upper','Status'],[text,n,n,p,p,p,text],['baseline_drift','static_noise','burst_noise','electrodes_problems'].map(t=>{const s=supp('test',`quality_${t}`,'annotated'),r=metric('test',`quality_${t}`,'annotated');return [t,number(s.n_records),number(s.n_errors),...triple(r),status(r)];}), '标注组可重叠，N 不应相加；极小样本组仅描述，不作排名。','subgroup_metrics.csv; subgroup_support.csv');
  table('site','PTB site（N ≥100）',groupHeaders,groupFormats,groupRows('site',s=>number(s.n_records)>=100),'原始 site 代码作为标识保留；所有非缺失测试 site 在训练集出现过。小组完整数据见原始 CSV。','subgroup_metrics.csv; subgroup_support.csv');
  table('device','PTB device（N ≥100）',groupHeaders,groupFormats,groupRows('device',s=>number(s.n_records)>=100),'设备名称保留原始空格；这些是未调整的关联，不能归因于设备本身。','subgroup_metrics.csv; subgroup_support.csv');
  table('failure_modes','两种重复错误模式', ['Dataset','True class','Predicted class','Errors','True class N','Rate','CI lower','CI upper'],[text,text,text,n,n,p,p,p],cohorts.flatMap(d=>['Normal','HYP'].map(c=>{const r=find(confusion,{dataset:d,analysis:'primary',dimension:'overall',group:'All',true_class:c,predicted_class:'STTC'});return [cohortLabel[d],c,'STTC',number(r.count),number(r.class_support),...triple(r,'rate')];})), '分母为真实类别 N。Normal 是冻结单标签，不等同于临床完全正常。HYP 在三个数据集的 Recall 均最低。','confusion_rates.csv');
  table('multiplicity','标签多重性',groupHeaders,groupFormats,groupRows('label_multiplicity'),'按四个目标标签阳性个数分组；Single=1，Multiple≥2，Zero=0。N=0 的组保留且比率记为 n.a.。','subgroup_metrics.csv; subgroup_support.csv');
  table('alternate','错误中预测也是另一原始阳性目标', ['Dataset','Numerator','All errors','Fraction','CI lower','CI upper','CI status'],[text,n,n,p,p,p,text],cohorts.map(d=>{const r=find(labelDiff,{dataset:d,analysis:'primary',metric:'alternate_positive_among_errors'});return [cohortLabel[d],number(r.numerator),number(r.denominator),...triple(r),r.ci_status];}), '该比例提示单标签压缩的影响；不能直接将这些预测改判为正确，也不能证明原始标注错误。','label_difference_summary.csv');
  table('sensitivity','Georgia 全记录敏感性分析', ['Cohort','N','Errors','Error rate','CI lower','CI upper','Macro-F1','CI lower','CI upper'],[text,n,n,p,p,p,f,f,f],['primary','secondary_all'].map(a=>{const s=supp('georgia','overall','All',a);return [a==='primary'?'Primary':'All records',number(s.n_records),number(s.n_errors),...triple(metric('georgia','overall','All','error_rate','all',a)),...triple(metric('georgia','overall','All','macro_f1','all',a))];}), 'All records 包含主分析排除的 58 条记录；这与 58 条年龄未知记录是不同的筛选条件。','subgroup_metrics.csv; subgroup_support.csv');

  const workbook = Workbook.create();
  const sheets = [
    {name:'Overall',title:'ECG 错误与子组分析',ids:['overall','balanced','class_recall']},
    {name:'Demographics',title:'年龄与性别',ids:['age','sex','sex_difference','age_recall','sex_recall']},
    {name:'Acquisition',title:'质量、站点与设备',ids:['quality','quality_difference','artifact_types','site','device']},
    {name:'Failures',title:'重复错误与标签差异',ids:['failure_modes','multiplicity','alternate','sensitivity']}
  ];
  const locations=[];
  const colName = x => {let s='';while(x){x--;s=String.fromCharCode(65+x%26)+s;x=Math.floor(x/26);}return s;};
  for(const spec of sheets) {
    const sheet=workbook.worksheets.add(spec.name);sheet.showGridLines=false;
    sheet.tabColor = spec.name==='Overall'?'#243B53':'#70889D';
    sheet.getRange('A1').format.columnWidth=3;
    sheet.getRange('B2').values=[[spec.title]];sheet.getRange('B2').format.font={name:'Arial',size:16,bold:true,color:'#243B53'};
    sheet.getRange('B3:J3').format.borders={bottom:{style:'thin',color:'#9FB3C8'}};
    sheet.getRange('B4').values=[['固定 V2 seed44 · 1,000 次 bootstrap · 95% CI · 2026-12-08']];sheet.getRange('B4').format.font={name:'Arial',size:10,italic:true,color:'#52616B'};
    let row=6;
    for(const id of spec.ids) {
      const t=tables[id],c=t.headers.length;
      sheet.getCell(row-1,1).values=[[t.title]];
      sheet.getRangeByIndexes(row-1,1,1,c).format={fill:'#E9EFF5',font:{name:'Arial',size:11,bold:true,color:'#243B53'},rowHeight:24};
      row++;
      const headerRow=row;
      const matrix=[t.headers,...t.rows];
      sheet.getRangeByIndexes(row-1,1,matrix.length,c).values=matrix;
      const area=sheet.getRangeByIndexes(row-1,1,matrix.length,c);
      area.format.font={name:'Arial',size:11,color:'#1F2933'};area.format.rowHeight=24;area.format.verticalAlignment='center';
      const head=sheet.getRangeByIndexes(row-1,1,1,c);
      head.format={fill:'#243B53',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'},horizontalAlignment:'center',verticalAlignment:'center',rowHeight:34,wrapText:true};
      head.format.borders={insideVertical:{style:'thin',color:'#FFFFFF'}};
      for(let j=0;j<c;j++) {
        const data=sheet.getRangeByIndexes(row,1+j,t.rows.length,1);
        data.setNumberFormat(t.formats[j]);data.format.horizontalAlignment=t.formats[j]==='@'?'left':'right';
      }
      for(let i=0;i<t.rows.length;i++)if(i%2===1)sheet.getRangeByIndexes(row+i,1,1,c).format.fill='#F3F6F9';
      const statusCol=t.headers.indexOf('Status');
      if(statusCol>=0)for(let i=0;i<t.rows.length;i++)if(String(t.rows[i][statusCol]).length>15){
        sheet.getRangeByIndexes(row+i,1+statusCol,1,1).format.wrapText=true;
        sheet.getRangeByIndexes(row+i,1,1,c).format.rowHeight=38;
      }
      sheet.tables.add(`B${row}:${colName(c+1)}${row+t.rows.length}`,true,`Table_${id}`).showFilterButton=true;
      locations.push({id,sheet:spec.name,range:`B${row}:${colName(c+1)}${row+t.rows.length}`,dataRange:`B${row+1}:${colName(c+1)}${row+t.rows.length}`,headerRow,rows:t.rows.length,columns:c});
      row+=matrix.length+1;
      sheet.getCell(row-1,1).values=[[t.note]];
      sheet.getCell(row-1,1).format.font={name:'Arial',size:10,color:'#52616B'};
      // Notes use a separate unmerged line and may overflow into empty cells.
      row++;
      sheet.getCell(row-1,1).values=[['Source: '+t.source]];sheet.getCell(row-1,1).format.font={name:'Arial',size:10,italic:true,color:'#52616B'};
      row+=3;
    }
    sheet.getRange(`B1:B${row}`).format.columnWidth=25;
    sheet.getRange(`C1:C${row}`).format.columnWidth=27;
    sheet.getRange(`D1:J${row}`).format.columnWidth=16;
    // Text columns within the long class tables need no multi-line rows.
    if(spec.name==='Demographics')sheet.getRange(`D1:D${row}`).format.columnWidth=17;
    sheet.freezePanes.freezeRows(7);
    sheet.freezePanes.freezeColumns(2);
    if(spec.name==='Overall') {
      const lines=[
        '方法：使用冻结预测，四类 argmax；所有数值直接导出自已完成的统计结果，不重新拟合或重采样。',
        '划分：PTB folds 1–8 train、9 validation、10 test。外部测试使用各自固定主队列。',
        'CI：1,000 次整队列 bootstrap。PTB 按患者聚类，外部按记录；有效重复比例至少 95%。',
        '缺失与稀疏：N<50 或类别 N<20 标记；n.a. 是未定义/不可用，不是零。有效 CI 不保证小样本可靠。',
        '解释：年龄、性别、site/device 差异均未调整类别构成或其他混杂因素，不作因果结论。',
        '数据来源：本分析的冻结统计 CSV；结果校验清单 results/manifest.json。',
        `Checkpoint SHA256: ${manifest.model_selection.checkpoint_sha256}`,
        `Analysis manifest SHA256: ${hash(manifestBytes)}`
      ];
      for(const line of lines){sheet.getCell(row-1,1).values=[[line]];sheet.getCell(row-1,1).format.font={name:'Arial',size:10,color:'#52616B'};row+=2;}
    }
  }
  workbook.recalculate();
  const inspections=[];
  for(const spec of sheets) inspections.push({sheet:spec.name,inspection:(await workbook.inspect({kind:'table',range:`${spec.name}!B6:J14`,include:'values,formulas',tableMaxRows:9,tableMaxCols:9,maxChars:3000})).ndjson});
  const errorScan=(await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:50},summary:'Formula error scan'})).ndjson;
  const xlsxPath=path.join(root,'results/subgroup_tables.xlsx');
  await (await SpreadsheetFile.exportXlsx(workbook)).save(xlsxPath);
  const reopened=await SpreadsheetFile.importXlsx(await FileBlob.load(xlsxPath));
  // Artifact Tool writes an import diagnostic beside XLSX; keep support material in logs.
  const importDiagnostic=xlsxPath+'.inspect.ndjson';
  await fs.rename(importDiagnostic,path.join(root,'logs/subgroup_tables.inspect.ndjson')).catch(e=>{if(e.code!=='ENOENT')throw e;});
  let checkedCells=0,numericCells=0;
  for(const loc of locations) {
    const actual=reopened.worksheets.getItem(loc.sheet).getRange(loc.dataRange).values;
    const expected=tables[loc.id].rows;
    for(let r=0;r<expected.length;r++)for(let c=0;c<expected[r].length;c++) {
      const a=actual[r]?.[c],e=expected[r][c];
      if(typeof e==='number'){numericCells++;if(typeof a!=='number'||Math.abs(a-e)>1e-12)throw new Error(`Numeric export mismatch ${loc.id} ${r},${c}: ${a} != ${e}`);}
      else if(a!==e)throw new Error(`Text export mismatch ${loc.id} ${r},${c}: ${a} != ${e}`);
      checkedCells++;
    }
  }
  await log(`CHECK exported workbook reread; ${checkedCells} cells matched; ${numericCells} numeric cells retained`);
  const previews=[];
  for(const spec of sheets) {
    const png=path.join(root,'logs',`table_preview_${spec.name}.png`);
    const blob=await workbook.render({sheetName:spec.name,range:'B2:J25',scale:1.6,format:'png'});
    await fs.writeFile(png,new Uint8Array(await blob.arrayBuffer()));previews.push(path.relative(root,png));
  }

  const fmt=(v,format)=>typeof v!=='number'?esc(v):format.includes('%')?(v*100).toFixed(2)+'%':format===n?v.toLocaleString('en-US'):v.toFixed(format===f?4:2);
  const htmlTable = id => {const t=tables[id];return `<div class="table-wrap"><table><caption>${esc(t.title)}</caption><thead><tr>${t.headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(row=>`<tr>${row.map((v,i)=>`<td class="${typeof v==='number'?'number':'text'}">${fmt(v,t.formats[i])}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="note">${esc(t.note)}</p><p class="source">Source: ${esc(t.source)}</p>`;};
  const figure=(stem,alt)=>`<figure><img src="figures/${stem}.png" alt="${esc(alt)}" loading="lazy"><figcaption>${esc(alt)} <span><a href="figures/${stem}.png" download>PNG</a> · <a href="figures/${stem}.pdf" download>PDF</a></span></figcaption></figure>`;
  const sections=[
    ['overall','总体与类别',htmlTable('overall')+htmlTable('balanced')+figure('01_cohort_confusion','三个主队列的混淆矩阵；每格显示记录数和按真实类别归一化的百分比。')+htmlTable('class_recall')],
    ['age','年龄',figure('02_age_error','年龄组总体错误率与 95% CI。')+htmlTable('age')+figure('03_age_recall','年龄组各类别 Recall 与 95% CI；空心点表示样本稀疏。')+`<details><summary>展开年龄组各类别 Recall 表</summary>${htmlTable('age_recall')}</details>`],
    ['sex','性别',figure('04_sex_error','性别组总体错误率与 95% CI。')+htmlTable('sex')+htmlTable('sex_difference')+figure('05_sex_recall','性别组各类别 Recall 与 95% CI。')+`<details><summary>展开性别组各类别 Recall 表</summary>${htmlTable('sex_recall')}</details>`],
    ['quality','信号质量',figure('06_quality_annotations','PTB 质量标注组比较；无标注不等于干净。')+htmlTable('quality')+htmlTable('quality_difference')+htmlTable('artifact_types')],
    ['site-device','站点与设备',figure('07_site','PTB site 总体错误率、类别 Recall 与 95% CI；图仅列 N≥100 的组。')+htmlTable('site')+figure('08_device','PTB device 总体错误率、类别 Recall 与 95% CI；图仅列 N≥100 的组。')+htmlTable('device')],
    ['failures','重复错误与标签差异',htmlTable('failure_modes')+figure('09_label_multiplicity','按四个目标标签阳性数量分组的错误率。')+htmlTable('multiplicity')+htmlTable('alternate')+htmlTable('sensitivity')]
  ];
  const html=`<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ECG 错误与子组分析：图表</title><style>
  :root{--ink:#203449;--muted:#5f6e7a;--line:#dbe4eb;--accent:#275e8d}*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",Arial,sans-serif}main{max-width:1180px;margin:auto;padding:36px 32px 70px}header{padding:16px 0 25px;border-bottom:2px solid var(--ink)}h1{font-size:34px;line-height:1.3;margin:8px 0 12px}h2{font-size:25px;margin:0 0 22px}p{margin:10px 0}a{color:var(--accent);text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:10px 24px;margin:22px 0}nav a{text-decoration:none;font-weight:600}.downloads{display:flex;gap:22px;flex-wrap:wrap}.meta,.note,.source{color:var(--muted);font-size:14px}.source{font-size:12px}section{background:#fff;border:1px solid var(--line);border-radius:9px;padding:26px;margin:28px 0}figure{margin:22px 0 28px}img{display:block;width:100%;height:auto}figcaption{margin-top:8px;color:var(--muted);font-size:14px}figcaption span{white-space:nowrap;margin-left:15px}.table-wrap{overflow-x:auto;margin:20px 0 8px}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.45}caption{text-align:left;font-weight:650;font-size:17px;margin-bottom:10px}th{background:#243b53;color:#fff;font-weight:600;text-align:center;padding:12px 9px;white-space:nowrap}td{padding:10px 9px;border-bottom:1px solid #e5ebf0;white-space:pre}tr:nth-child(even) td{background:#f3f6f9}.number{text-align:right;font-variant-numeric:tabular-nums}.text{text-align:left}details{margin:20px 0;border-top:1px solid var(--line);padding-top:14px}summary{cursor:pointer;color:var(--accent);font-weight:600}.method{font-size:14px}.method p{margin:8px 0}footer{font-size:12px;color:var(--muted);overflow-wrap:anywhere}@media(max-width:680px){main{padding:20px 12px}h1{font-size:27px}section{padding:16px 12px}}@media print{body{background:#fff}main{max-width:none;padding:0}section{border:0;padding:0;margin:25px 0;break-before:page}section:first-of-type{break-before:auto}nav,.downloads{display:none}figure,table{break-inside:avoid}thead{display:table-header-group}details{display:block}details>summary{display:none}details>*{display:block!important}a{color:inherit;text-decoration:none}.table-wrap{overflow:visible}h2{font-size:21px}table{font-size:10px}th,td{padding:6px}img{max-height:22cm;object-fit:contain}footer{font-size:10px}}
  </style></head><body><main><header><p class="meta">冻结模型 V2 seed44 · 2026-12-08</p><h1>ECG 错误与子组分析</h1><p>逐类、年龄、性别、信号质量、站点和设备的图表汇总。点估计与 95% CI 直接来自已完成的固定预测分析。</p><p class="downloads"><a href="results/subgroup_tables.xlsx" download>下载完整 Excel 表格</a><a href="REPORT.md">查看完整报告</a><a href="README.md">方法与复现说明</a></p></header><nav>${sections.map(([id,title])=>`<a href="#${id}">${title}</a>`).join('')}</nav><div class="method"><p><strong>统计口径：</strong>PTB-XL 测试集、Chapman/Shaoxing 与 Georgia 主队列；1,000 次 bootstrap。PTB 按患者聚类，外部数据按记录；差值使用共享重采样权重。</p><p><strong>读取图表：</strong>错误率越低越好，Recall 与 Macro-F1 越高越好。N&lt;50 或类别 N&lt;20 标记稀疏。n.a. 表示无定义或 CI 不可用，不能当作 0。</p><p><strong>解释范围：</strong>组间结果未调整类别构成或其他混杂因素；年龄、性别和设备差异均不能直接解释为因果关系。质量、site/device 的可用分组仅限 PTB。</p></div>${sections.map(([id,title,body])=>`<section id="${id}"><h2>${title}</h2>${body}</section>`).join('')}<footer><p>统计来源：${sources.map(esc).join('；')}。图保留原始科学绘图版本，未重跑 bootstrap。</p><p>Analysis manifest SHA256: ${hash(manifestBytes)}</p><p>生成时间（UTC）：${started}</p></footer></main></body></html>`;
  const htmlPath=path.join(root,'FIGURES_AND_TABLES.html');await fs.writeFile(htmlPath,html);
  const qa={status:'numerical_pass_visual_review_pending',started_at_utc:started,ended_at_utc:new Date().toISOString(),node:process.version,host:os.hostname(),artifact_module_path:modulePath,builder_sha256:hash(await fs.readFile(fileURLToPath(import.meta.url))),analysis_manifest_sha256:hash(manifestBytes),source_hashes:sourceHashes,frozen_outputs_verified:Object.keys(manifest.outputs).length,checked_cells:checkedCells,numeric_cells:numericCells,table_count:locations.length,sheets:sheets.map(s=>s.name),table_locations:locations,inspections,error_scan:errorScan,previews,outputs:{'results/subgroup_tables.xlsx':hash(await fs.readFile(xlsxPath)),'FIGURES_AND_TABLES.html':hash(await fs.readFile(htmlPath))},html_figure_count:(html.match(/<img /g)||[]).length};
  await fs.writeFile(path.join(root,'logs/table_export_validation.json'),JSON.stringify(qa,null,2)+'\n');
  await log(`COMPLETE tables=${locations.length} sheets=${sheets.length} figures=${qa.html_figure_count} output=results/subgroup_tables.xlsx,FIGURES_AND_TABLES.html exit=0`);
}
await fs.mkdir(path.join(root,'logs'),{recursive:true});
try {await main();} catch(error) {await log(`ERROR ${error.stack || error} exit=1`);process.exitCode=1;}
