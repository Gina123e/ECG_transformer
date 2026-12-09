#!/usr/bin/env node
// Audited presentation of frozen V2 search results. This program does not train models.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const project = path.dirname(root);
const archive = path.resolve(process.env.HPO_ARCHIVE || path.join(project, 'hypersearch_bench/campaigns/main_v2_valf1_43_runs'));
const started = new Date().toISOString();
const reportDate = new Intl.DateTimeFormat('en-CA', {timeZone:'America/Chicago', year:'numeric', month:'2-digit', day:'2-digit'}).format(new Date(started));
const stamp = started.replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z') + '_' + process.pid;
const logFile = path.join(root, 'logs', `hyperparameter_tables_builder_${stamp}.log`);
const sha = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const requireValue = (ok, message) => { if (!ok) throw new Error(message); };
const equal = (a, b, message) => requireValue(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`);
const sourceHashes = {};
const log = async text => {console.log(text); await fs.appendFile(logFile, `${new Date().toISOString()} ${text}\n`);};
const json = async relative => {const bytes = await readSource(relative); return JSON.parse(bytes.toString('utf8'));};
async function readSource(relative, expected) {
  requireValue(!path.isAbsolute(relative) && !relative.split('/').includes('..'), 'Unsafe archive path');
  const bytes = await fs.readFile(path.join(archive, relative));
  const actual = sha(bytes);
  if (expected) equal(actual, expected, `SHA256 ${relative}`);
  sourceHashes[relative] = actual;
  return bytes;
}
const csvCell = value => /[",\r\n]/.test(String(value)) ? '"' + String(value).replace(/"/g, '""') + '"' : String(value);
const csv = (headers, rows) => [headers, ...rows].map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n';
const mdCell = value => String(value).replace(/\|/g, '\\|').replace(/\n/g, '<br>');
const mdTable = (headers, rows) => ['| ' + headers.join(' | ') + ' |', '| ' + headers.map(() => '---').join(' | ') + ' |', ...rows.map(row => '| ' + row.map(mdCell).join(' | ') + ' |')].join('\n');
const display = x => Number.isInteger(x) ? String(x) : Math.abs(x) >= 0.01 ? x.toFixed(6).replace(/0+$/, '').replace(/\.$/, '') : String(x);
const stageLabels = {r1_fresh:'R1 LR/WD', r2_dropout:'R2 dropout', r3_feedforward:'R3 FFN', hp_confirmation:'HP seed confirmation', weight_grid:'Class-weight grid', weight_confirmation:'Weight seed confirmation', prior:'Prior retraining'};
const stageOrder = ['r1_fresh', 'r2_dropout', 'r3_feedforward', 'hp_confirmation', 'weight_grid', 'weight_confirmation'];

async function main() {
  await log(`START command=${JSON.stringify([process.execPath, ...process.argv.slice(1)])} archive=${archive} job_id=${process.env.SLURM_JOB_ID || 'none (local)'} host=${os.hostname()} pid=${process.pid}`);
  requireValue(process.argv.length === 2, 'No positional arguments supported. Set HPO_ARCHIVE to change the input archive.');
  const modulePath = process.env.ARTIFACT_MODULE_PATH;
  requireValue(modulePath, 'ARTIFACT_MODULE_PATH must point to the bundled @oai/artifact-tool module.');
  const {Workbook, SpreadsheetFile, FileBlob} = await import(pathToFileURL(modulePath).href);
  const artifactPackage = JSON.parse(await fs.readFile(path.resolve(path.dirname(modulePath), '..', 'package.json'), 'utf8'));
  await log(`ENV node=${process.version} artifact_tool=${artifactPackage.version} platform=${process.platform} arch=${process.arch}`);
  const evidence = await json('artifact_manifest.json');
  const index = await json('run_index.json');
  const protocol = await json('protocol.json');
  const dataContract = await json('data_contract.json');
  for (const file of ['run_index.json', 'protocol.json', 'data_contract.json']) equal(sourceHashes[file], evidence.files[file].sha256, `Archive manifest hash ${file}`);
  equal(index.rows.length, 43, 'Run count');
  equal(index.rows.map(row => row.run_id).sort(), Array.from({length:43}, (_, i) => `run_${String(i + 1).padStart(3, '0')}`), 'Stable run identifiers');
  const stageByTask = new Map();
  const stageCounts = {};
  for (const stage of stageOrder) {
    const relative = `provenance/hpo42/stages/${stage}_plan.json`;
    const plan = JSON.parse((await readSource(relative, evidence.files[relative].sha256)).toString('utf8'));
    equal(plan.stage, stage, 'Stage name');
    stageCounts[stage] = plan.new_task_keys.length;
    for (const key of plan.new_task_keys) {
      requireValue(!stageByTask.has(key), `New task assigned twice: ${key}`);
      const task = plan.tasks.find(task => task.task_key === key);
      requireValue(task, `New task absent from plan: ${key}`);
      stageByTask.set(key, {stage, task});
    }
  }
  equal(stageByTask.size, 42, 'Fresh stage assignments');
  const audited = [];
  let totalEpochs = 0;
  for (const row of [...index.rows].sort((a, b) => a.run_id.localeCompare(b.run_id))) {
    const base = row.run_path;
    const configBytes = await readSource(`${base}/config.resolved.yaml`, row.config_sha256);
    await readSource(row.config_path, row.config_sha256);
    const config = JSON.parse(configBytes.toString('utf8'));
    const selection = JSON.parse((await readSource(`${base}/selection.json`, row.selection_sha256)).toString('utf8'));
    const manifest = JSON.parse((await readSource(`${base}/manifest.json`, evidence.files[`${base}/manifest.json`].sha256)).toString('utf8'));
    const historyBytes = await readSource(`${base}/history.csv`, row.history_sha256);
    const sourceBook = await Workbook.fromCSV(historyBytes.toString('utf8'), {sheetName:'History'});
    const [headers, ...historyRows] = sourceBook.worksheets.getItemAt(0).getUsedRange().values;
    const history = historyRows.filter(r => r[0] !== null && r[0] !== '').map(r => Object.fromEntries(headers.map((h, i) => [h, r[i]])));
    const hp = {dropout:config.architecture.kwargs.dropout, feedforward:config.architecture.kwargs.feedforward, lr:config.training.lr, weight_decay:config.training.weight_decay};
    equal(hp, row.hyperparameters, `${row.run_id} hyperparameters`);
    equal(config.training.loss_weights, row.loss_weights, `${row.run_id} loss weights`);
    equal(config.loss_weighting.weights, row.loss_weights, `${row.run_id} loss-weight metadata`);
    equal(config.seed, row.seed, `${row.run_id} seed`);
    equal(config.training.seed, row.seed, `${row.run_id} training seed`);
    equal(config.model_id, 'main_v2', `${row.run_id} model family`);
    equal(config.architecture.module, 'model.architectures.main_model_v2_search', `${row.run_id} architecture`);
    equal(config.architecture.kwargs.window_patches, 2, `${row.run_id} window size`);
    equal(config.data.folds, {train:[1,2,3,4,5,6,7,8], validation:[9]}, `${row.run_id} splits`);
    equal(config.data.split_counts, {train:14204, validation:1787}, `${row.run_id} split N`);
    for (const [key, value] of Object.entries({optimizer:'AdamW', batch_size:64, precision:'bf16', patience:12, epochs:100})) equal(config.training[key], value, `${row.run_id} fixed ${key}`);
    equal(selection.selection_metric, 'validation_macro_f1', `${row.run_id} selection metric`);
    equal(selection.test_used_for_selection, false, `${row.run_id} test selection`);
    equal(selection.test_used_for_early_stopping, false, `${row.run_id} test stopping`);
    equal(manifest.exit_code, 0, `${row.run_id} exit status`);
    equal(selection.best_validation_macro_f1, row.validation_macro_f1, `${row.run_id} selected F1`);
    equal(selection.selected_validation_macro_f1, row.validation_macro_f1, `${row.run_id} selected F1 alias`);
    equal(selection.best_epoch, row.best_epoch, `${row.run_id} best epoch`);
    equal(selection.epochs_completed, row.stop_epoch, `${row.run_id} stop epoch`);
    equal(history.length, row.stop_epoch, `${row.run_id} history length`);
    equal(selection.best_checkpoint_sha256, row.checkpoint_sha256, `${row.run_id} checkpoint reference`);
    equal(manifest.source_sha256, protocol.shared_training_sources, `${row.run_id} fixed source code`);
    let best = -1, bestEpoch = 0, badEpochs = 0;
    for (let i = 0; i < history.length; i++) {
      const point = history[i], score = Number(point.validation_macro_f1), epoch = i + 1;
      equal(Number(point.epoch), epoch, `${row.run_id} sequential epoch`);
      requireValue(Number.isFinite(score) && score >= 0 && score <= 1, `${row.run_id} invalid F1`);
      if (score > best) {best = score; bestEpoch = epoch; badEpochs = 0;} else badEpochs++;
      equal(Number(point.best_epoch), bestEpoch, `${row.run_id} history best epoch`);
      equal(Number(point.best_validation_macro_f1), best, `${row.run_id} history best F1`);
      equal(Number(point.bad_epochs), badEpochs, `${row.run_id} history patience`);
      requireValue(badEpochs < 12 || i === history.length - 1, `${row.run_id} history continued past patience`);
    }
    equal(best, row.validation_macro_f1, `${row.run_id} history maximum`);
    equal(bestEpoch, row.best_epoch, `${row.run_id} first maximum epoch`);
    requireValue(row.stop_epoch === 100 || badEpochs === 12, `${row.run_id} invalid stop condition`);
    let stage = 'prior';
    if (row.origin_kind === 'fresh_hpo') {
      const entry = stageByTask.get(row.original_task_key);
      requireValue(entry, `${row.run_id} stage missing`);
      stage = entry.stage;
      equal(entry.task.hyperparameters, hp, `${row.run_id} plan HP`);
      equal(entry.task.loss_weights, row.loss_weights, `${row.run_id} plan weights`);
      equal(entry.task.seed, row.seed, `${row.run_id} plan seed`);
    } else equal(row.run_id, 'run_043', 'Prior retraining identifier');
    totalEpochs += history.length;
    audited.push({...row, stage});
  }
  equal(totalEpochs, index.counts.recorded_epochs, 'Total epoch count');
  const best = [...audited].sort((a, b) => b.validation_macro_f1 - a.validation_macro_f1)[0];
  const freshBest = [...audited].filter(r => r.origin_kind === 'fresh_hpo').sort((a, b) => b.validation_macro_f1 - a.validation_macro_f1)[0];
  equal(best.run_id, index.best_run_id, 'Best collection run');
  const reference = audited.find(r => r.run_id === 'run_004');
  const changes = row => {
    if (row.run_id === reference.run_id) return 'Reference configuration';
    const parts = [];
    for (const [key, label] of [['lr','LR'], ['weight_decay','WD'], ['dropout','Dropout'], ['feedforward','FFN']]) if (row.hyperparameters[key] !== reference.hyperparameters[key]) parts.push(`${label}: ${display(reference.hyperparameters[key])} to ${display(row.hyperparameters[key])}`);
    if (JSON.stringify(row.loss_weights) !== JSON.stringify(reference.loss_weights)) parts.push(`Weights: (${reference.loss_weights.map(display).join(', ')}) to (${row.loss_weights.map(display).join(', ')})`);
    if (row.seed !== reference.seed) parts.push(`Seed: ${reference.seed} to ${row.seed}`);
    return parts.join('; ') || 'Same parameters; independent run';
  };
  const table1 = {
    name:'Table 1 Macro-F1', title:'表 1  模型编号与 Macro-F1',
    headers:['模型编号', '验证集 Macro-F1', 'Seed', '来源', 'Best epoch', 'Stop epoch'],
    csvHeaders:['model_id','validation_macro_f1','seed','origin','best_epoch','stop_epoch'],
    rows:audited.map(r => [r.run_id, r.validation_macro_f1, r.seed, r.origin_kind === 'fresh_hpo' ? 'Fresh HPO' : 'Prior retraining', r.best_epoch, r.stop_epoch]),
    formats:['@','0.000000','0','@','0','0'], widths:[16,23,11,23,17,17],
    notes:['Macro-F1：PTB-XL fold 9 最佳 epoch 的四类宏平均 F1，范围 0–1。', '共 43 次独立训练：42 次本轮 HPO，run_043 为此前兼容重训。', '各 seed 单独列出；未汇总成均值或置信区间。']
  };
  const table2 = {
    name:'Table 2 Hyperparameters', title:'表 2  模型变化与超参数组合',
    headers:['模型编号','搜索阶段','比较基准','相对基准的变化','Seed','Learning rate','Weight decay','Dropout','FFN dim','w Normal','w CD','w STTC','w HYP'],
    csvHeaders:['model_id','search_stage','comparison_reference','changes_from_reference','seed','learning_rate','weight_decay','dropout','feedforward_dim','weight_Normal','weight_CD','weight_STTC','weight_HYP'],
    rows:audited.map(r => [r.run_id,stageLabels[r.stage],reference.run_id,changes(r),r.seed,r.hyperparameters.lr,r.hyperparameters.weight_decay,r.hyperparameters.dropout,r.hyperparameters.feedforward,...r.loss_weights]),
    formats:['@','@','@','@','0','0.0000','0.000','0.0','0','0.000000','0.000000','0.000000','0.000000'], widths:[16,27,16,80,9,17,17,13,13,15,15,15,15],
    notes:['43 个模型均为 V2；变化列列出超参数与 seed 的差异。', '统一与 run_004 比较是报告约定，不表示真实搜索父子关系。', '权重顺序：Normal、CD、STTC、HYP。阶段仅按 new_task_keys 归属。']
  };
  await log(`AUDIT passed runs=${audited.length} epochs=${totalEpochs} sources_hashed=${Object.keys(sourceHashes).length} stages=${JSON.stringify(stageCounts)}`);
  const workbook = Workbook.create();
  const tables = [table1, table2];
  const locations = [];
  for (const [index, table] of tables.entries()) {
    const sheet = workbook.worksheets.add(table.name);
    sheet.showGridLines = false;
    sheet.tabColor = index === 0 ? '#243B53' : '#70889D';
    sheet.getRange('A1:A55').format.columnWidth = 3;
    sheet.getRange('B2').values = [[table.title]];
    sheet.getRange('B2').format.font = {name:'Arial', size:16, bold:true, color:'#243B53'};
    sheet.getRangeByIndexes(2,1,1,table.headers.length).format.borders = {bottom:{style:'thin',color:'#9FB3C8'}};
    table.notes.forEach((text, i) => {const cell = sheet.getCell(i + 3, 1); cell.values = [[text]]; cell.format.font = {name:'Arial',size:11,color:'#52616B'}; cell.format.rowHeight = 24;});
    const top = 8, bottom = top + table.rows.length;
    const matrix = [table.headers, ...table.rows];
    const area = sheet.getRangeByIndexes(top-1,1,matrix.length,table.headers.length);
    area.values = matrix;
    area.format = {font:{name:'Arial',size:11,color:'#1F2933'},verticalAlignment:'center',rowHeight:26};
    const header = sheet.getRangeByIndexes(top-1,1,1,table.headers.length);
    header.format = {fill:'#243B53',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'},horizontalAlignment:'center',verticalAlignment:'center',rowHeight:38,wrapText:true};
    header.format.borders = {insideVertical:{style:'thin',color:'#FFFFFF'}};
    for (let c = 0; c < table.headers.length; c++) {
      sheet.getRangeByIndexes(0,c+1,55,1).format.columnWidth = table.widths[c];
      const cells = sheet.getRangeByIndexes(top,c+1,table.rows.length,1);
      cells.setNumberFormat(table.formats[c]);
      cells.format.horizontalAlignment = table.headers[c] === 'Seed' ? 'center' : table.formats[c] === '@' ? 'left' : 'right';
    }
    for (let r = 0; r < table.rows.length; r++) {
      const cells = sheet.getRangeByIndexes(top+r,1,1,table.headers.length);
      if (r % 2 === 1) cells.format.fill = '#F3F6F9';
      if (index === 1) {
        sheet.getCell(top+r,4).format.wrapText = true;
        const lines = Math.ceil(table.rows[r][3].length / 85);
        cells.format.rowHeight = Math.max(32, lines * 17 + 8);
      }
    }
    const lastCol = String.fromCharCode(65 + table.headers.length);
    const range = `B${top}:${lastCol}${bottom}`;
    sheet.tables.add(range,true,`HyperparameterTable${index+1}`).showFilterButton = true;
    sheet.freezePanes.freezeRows(top);
    sheet.freezePanes.freezeColumns(2);
    sheet.getCell(bottom+2,1).values = [['来源：main_v2_valf1_43_runs 冻结档案；精确路径、校验和与方法见随附报告。']];
    sheet.getCell(bottom+2,1).format.font = {name:'Arial',size:10,color:'#52616B',italic:true};
    locations.push({sheet:table.name,range,dataRange:`B${top+1}:${lastCol}${bottom}`,rowCount:table.rows.length,columnCount:table.headers.length});
  }
  workbook.recalculate();
  const inspections = [];
  for (const loc of locations) inspections.push({sheet:loc.sheet,inspection:(await workbook.inspect({kind:'table',range:`${loc.sheet}!${loc.range}`,include:'values,formulas',tableMaxRows:6,tableMaxCols:13,maxChars:5000})).ndjson});
  const errorScan = (await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:50},summary:'Final error scan'})).ndjson;
  const xlsx = path.join(root,'results/hyperparameter_tables.xlsx');
  await (await SpreadsheetFile.exportXlsx(workbook)).save(xlsx);
  const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(xlsx));
  await fs.rename(xlsx+'.inspect.ndjson',path.join(root,'logs',`hyperparameter_tables_import_${stamp}.ndjson`)).catch(e => {if(e.code!=='ENOENT')throw e;});
  let checkedCells = 0, numericCells = 0;
  for (const [i,loc] of locations.entries()) {
    const sheet = reopened.worksheets.getItem(loc.sheet);
    equal(sheet.getRange(loc.range).values[0], tables[i].headers, `Exported ${loc.sheet} headers`);
    const values = sheet.getRange(loc.dataRange).values;
    for (let r=0;r<tables[i].rows.length;r++) for (let c=0;c<tables[i].rows[r].length;c++) {
      const want = tables[i].rows[r][c], actual = values[r]?.[c];
      if (typeof want === 'number') {numericCells++; requireValue(typeof actual === 'number' && Math.abs(actual-want)<1e-14,`Exported numeric cell ${loc.sheet} row=${r} col=${c}`);} else equal(actual,want,`Exported text ${loc.sheet} row=${r} col=${c}`);
      checkedCells++;
    }
  }
  await log(`XLSX_REREAD matched_cells=${checkedCells} numeric_cells=${numericCells}`);
  const previewSpecs = [{sheet:table1.name,range:'B2:G54',stem:'table1_full'},{sheet:table2.name,range:'B2:N20',stem:'table2_top'},{sheet:table2.name,range:'B32:N51',stem:'table2_weights'}];
  const previews = [];
  for (const spec of previewSpecs) {
    const relative = `logs/hyperparameter_tables_${spec.stem}_${stamp}.png`;
    const blob = await workbook.render({sheetName:spec.sheet,range:spec.range,scale:1.5,format:'png'});
    await fs.writeFile(path.join(root,relative),new Uint8Array(await blob.arrayBuffer()));
    previews.push({path:relative,sheet:spec.sheet,range:spec.range});
  }
  const outputs = {};
  for (const [relative,content] of [['results/table1_model_macro_f1.csv',csv(table1.csvHeaders,table1.rows)],['results/table2_model_hyperparameters.csv',csv(table2.csvHeaders,table2.rows)]]) {await fs.writeFile(path.join(root,relative),content);outputs[relative]=sha(Buffer.from(content));}
  const note = `# V2 超参数搜索：模型结果与参数组合\n\n生成日期：${reportDate}（America/Chicago）。档案：\`hypersearch_bench/campaigns/main_v2_valf1_43_runs\`。\n\n## 范围与定义\n\n- 保留原始编号 run_001–run_043，按编号排序。run_001–run_042 为本轮 fresh HPO；run_043 是此前兼容的 seed44 重训，不能称为本轮新增第 43 个 HPO trial。\n- 表 1 的 Macro-F1 是 PTB-XL fold 9 验证集、该次训练最佳 epoch 的四类宏平均 F1（argmax，zero_division=0，范围 0–1）。每个 seed 是独立记录，未计算多 seed 均值或 CI。\n- 训练使用 folds 1–8（14,204 条记录），验证使用 fold 9（1,787 条）。fold 10 的每 epoch loss 仅被观测，未用于早停、排序或 checkpoint 选择。这里未将验证 F1 当作测试 F1。\n- 全部使用同一 V2 模型家族和相同代码：CNN fusion 后接 Transformer fusion，256 维接口，window_patches=2。表 2 的“模型变化”表示 dropout、FFN 宽度、优化器超参数、类别损失权重或 seed 的变化，未做架构家族消融。\n- 固定设置：AdamW，batch size=64，BF16，最多 100 epochs，patience=12。严格创新高的验证 Macro-F1 同时保存 checkpoint 并重置 patience；相同 F1 保留较早 epoch，结束后恢复最佳 checkpoint。\n- 表 2 统一使用 run_004 作为差异比较基准，这是报告约定，不代表真实的搜索父子关系。完整数值保留在数字列，变化列用于阅读。权重顺序为 Normal、CD、STTC、HYP。\n- 阶段取自各 stage plan 的 \`new_task_keys\`，避免把后续阶段复用的任务错误归到多个阶段。新增数：${Object.entries(stageCounts).map(([k,v])=>`${k}=${v}`).join('；')}。\n- Excel 与本报告中 Macro-F1 显示 6 位小数；CSV 与 Excel 底层数值保留来源精度。权重在本报告中最多显示 6 位小数，复现以 CSV 或冻结 config 为准。\n\n## 结果\n\n43 次训练中最高：**${best.run_id}，${best.validation_macro_f1.toFixed(6)}**（此前兼容重训）。仅本轮 42 次 HPO 中最高：**${freshBest.run_id}，${freshBest.validation_macro_f1.toFixed(6)}**。\n\n### 表 1：模型编号与 Macro-F1\n\n${mdTable(table1.headers,table1.rows.map(r=>r.map((v,c)=>c===1?v.toFixed(6):v)))}\n\n### 表 2：模型变化与超参数组合\n\n${mdTable(table2.headers,table2.rows.map(r=>r.map(v=>typeof v==='number'?display(v):v)))}\n\n## 来源与核对\n\n主来源为档案中的 \`run_index.json\`、每个 \`runs/run_NNN/config.resolved.yaml\`、\`selection.json\`、\`history.csv\`、\`manifest.json\`，以及 \`provenance/hpo42/stages/*_plan.json\`。完整输入 SHA256、原训练作业号、每行 provenance 和输出 SHA256 见 \`results/hyperparameter_tables_manifest.json\`。本次运行日志保存在 \`logs/hyperparameter_tables_*.log\`。\n\n复核覆盖 43 条记录与 ${totalEpochs} 个 epoch：配置、索引、selection、history 的 F1 和最佳/停止 epoch 一致，验证分数最大值与最早平分规则一致，严格 patience 轨迹通过，阶段无重复归属，输出重新导入后 ${checkedCells} 个数据单元格与输入一致（${numericCells} 个数字单元格）。现有 Python archive verifier 另外校验冻结档案元数据哈希。此表导出不加载或重算模型权重。\n\n## 复现\n\n从项目根目录执行：\n\n\`\`\`bash\nbash subgroup_analysis/run_hyperparameter_tables.sh\n\`\`\`\n\n默认使用已安装的 Codex bundled Node 和 artifact-tool；可用 \`NODE_BIN\`、\`PYTHON_BIN\`、\`ARTIFACT_MODULE_PATH\`、\`HPO_ARCHIVE\` 指定已有环境与档案。1 个 CPU 进程，建议 4 GB RAM、10 分钟，无 GPU，无新训练、数据划分、bootstrap 或模型选择。输出复用 \`subgroup_analysis/results/\`，原始训练与子组分析产物保持不变。\n`;
  await fs.writeFile(path.join(root,'HYPERPARAMETER_TABLES.md'),note);
  outputs['HYPERPARAMETER_TABLES.md']=sha(Buffer.from(note));
  outputs['results/hyperparameter_tables.xlsx']=sha(await fs.readFile(xlsx));
  const audit = {status:'numerical_pass_visual_review_pending',started_at_utc:started,ended_at_utc:new Date().toISOString(),node:process.version,artifact_tool_version:artifactPackage.version,host:os.hostname(),job_id:process.env.SLURM_JOB_ID || null,archive,scope:'42 fresh HPO runs plus one prior compatible retraining',metric:'best fold9 validation macro-F1; single run',comparison_reference:'run_004; reporting convention, not search ancestry',counts:{runs:audited.length,epochs:totalEpochs,stages:stageCounts,checked_cells:checkedCells,numeric_cells:numericCells},best_run:{run_id:best.run_id,validation_macro_f1:best.validation_macro_f1},best_fresh_hpo:{run_id:freshBest.run_id,validation_macro_f1:freshBest.validation_macro_f1},script_hashes:{'export_hyperparameter_tables.mjs':sha(await fs.readFile(fileURLToPath(import.meta.url))),'run_hyperparameter_tables.sh':sha(await fs.readFile(path.join(root,'run_hyperparameter_tables.sh')))},source_hashes:sourceHashes,data_contract:dataContract,checkpoint_payloads_checked:false,rows:audited.map(r=>({run_id:r.run_id,origin:r.origin_kind,stage:r.stage,original_task_key:r.original_task_key,original_run_dir:r.original_run_dir,training_job_id:r.job_id,training_step_id:r.step_id,config_path:r.config_path,run_path:r.run_path,checkpoint_sha256:r.checkpoint_sha256})),table_locations:locations,previews,inspections,error_scan:errorScan,outputs};
  await fs.writeFile(path.join(root,'results/hyperparameter_tables_manifest.json'),JSON.stringify(audit,null,2)+'\n');
  await fs.writeFile(path.join(root,'logs',`hyperparameter_tables_validation_${stamp}.json`),JSON.stringify(audit,null,2)+'\n');
  await log(`COMPLETE runs=43 best=${best.run_id}:${best.validation_macro_f1} fresh_best=${freshBest.run_id}:${freshBest.validation_macro_f1} exit=0`);
}
await fs.mkdir(path.join(root,'logs'),{recursive:true});
await fs.mkdir(path.join(root,'results'),{recursive:true});
try {await main();} catch (error) {await log(`ERROR ${error.stack || error} exit=1`);process.exitCode=1;}
