#!/usr/bin/env node
// Render the consolidated validation benchmark. Data assembly belongs to the Python report.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const inputPath = process.argv[2] || path.join(here, 'd256_w2_hyperparameter_benchmark.json');
const outputPath = process.argv[3] || path.join(here, 'd256_w2_hyperparameter_benchmark.xlsx');
const previewDir = path.join(here, 'logs', 'hparam_workbook_preview');
const dependencyRoot = process.env.CODEX_ARTIFACT_NODE_MODULES || '/Users/s441944/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const runtimeDir = '/private/tmp/d256_hparam_workbook';
await fs.mkdir(runtimeDir, { recursive: true });
try { await fs.symlink(dependencyRoot, path.join(runtimeDir, 'node_modules'), 'dir'); }
catch (error) { if (error.code !== 'EEXIST') throw error; }
const runtimeRequire = createRequire(path.join(runtimeDir, 'runtime.mjs'));
const { Workbook, SpreadsheetFile } = await import(runtimeRequire.resolve('@oai/artifact-tool'));
const data = JSON.parse(await fs.readFile(inputPath, 'utf8'));
if (data.validation.status !== 'PASS') throw new Error('The input validation must pass.');
if (data.configs.length !== 36 || data.runs.length !== 42 || data.finalists.length !== 3) {
  throw new Error('Unexpected consolidated search dimensions.');
}
await fs.mkdir(previewDir, { recursive: true });
const workbook = Workbook.create();
const summary = workbook.worksheets.add('Summary');
const configs = workbook.worksheets.add('Configurations');
const runs = workbook.worksheets.add('Runs');
const palette = { ink: '#213047', navy: '#26435D', subtle: '#607086', line: '#C7D1DC', pale: '#EFF3F7', selected: '#E6F1E8' };
const configEnd = 5 + data.configs.length;
const runEnd = 5 + data.runs.length;
const configRows = new Map(data.configs.map((row, index) => [row.config_id, index + 6]));
const runRows = new Map(data.runs.map((row, index) => [`${row.config_id}:${row.seed}`, index + 6]));
const fullWidth = (sheet, range) => {
  sheet.showGridLines = false;
  sheet.getRange(range).format.font = { name: 'Arial', size: 10, color: palette.ink };
  sheet.getRange(range).format.rowHeight = 23;
  sheet.getRange(range).format.verticalAlignment = 'center';
};
const header = (sheet, range) => {
  sheet.getRange(range).format = {
    fill: palette.navy,
    font: { name: 'Arial', size: 10, bold: true, color: '#FFFFFF' },
    horizontalAlignment: 'center', verticalAlignment: 'center', wrapText: true,
  };
  sheet.getRange(range).format.rowHeight = 36;
};
const title = (sheet, text, lastColumn) => {
  sheet.getRange('A2').values = [[text]];
  sheet.getRange('A2').format.font = { name: 'Arial', size: 16, bold: true, color: palette.ink };
  sheet.getRange(`A2:${lastColumn}2`).format.rowHeight = 28;
  sheet.getRange(`A2:${lastColumn}2`).format.borders = { bottom: { style: 'thin', color: palette.line } };
};
const note = (sheet, cell, text) => {
  sheet.getRange(cell).values = [[text]];
  sheet.getRange(cell).format.font = { name: 'Arial', size: 10, color: palette.subtle, italic: true };
};
const widths = (sheet, map) => {
  for (const [column, px] of Object.entries(map)) sheet.getRange(`${column}1:${column}60`).format.columnWidthPx = px;
};
const stripe = (sheet, range) => sheet.getRange(range).conditionalFormats.addCustom('=MOD(ROW(),2)=0', { fill: '#F4F6F9' });

// Original independent training observations. Reused reference records are absent.
fullWidth(runs, `A1:M${runEnd}`);
title(runs, 'Independent training runs', 'K');
note(runs, 'A3', 'One row per trained configuration and seed. The three reused baseline references are removed. Times are UTC.');
const runHeaders = ['Configuration ID', 'Search', 'Source ID', 'Seed', 'Validation Macro-F1', 'Best epoch', 'Epochs trained', 'Started (UTC)', 'Completed (UTC)', 'Checkpoint SHA256', 'Run fingerprint'];
runs.getRange('A5:K5').values = [runHeaders];
runs.getRange(`A6:K${runEnd}`).values = data.runs.map(r => [
  r.config_id, r.source_search.includes('loss_weight') ? 'Loss weights' : 'Model hyperparameters', r.source_id, r.seed, r.score, r.best_epoch, r.epochs_completed,
  r.started_at_utc ? new Date(r.started_at_utc) : null,
  r.completed_at_utc ? new Date(r.completed_at_utc) : null,
  r.best_checkpoint_sha256, r.run_fingerprint,
]);
runs.getRange('M5').values = [['Source record']];
runs.getRange(`M6:M${runEnd}`).values = data.runs.map(r => [`Source: ${r.source_search}, ${r.source_id}, selection.json`]);
const runTable = runs.tables.add(`A5:K${runEnd}`, true, 'IndependentRuns');
runTable.showFilterButton = true;
header(runs, 'A5:K5');
stripe(runs, `A6:K${runEnd}`);
widths(runs, { A: 235, B: 180, C: 280, D: 60, E: 125, F: 85, G: 100, H: 164, I: 164, J: 475, K: 475, L: 24, M: 740 });
runs.getRange(`D6:G${runEnd}`).setNumberFormat('0');
runs.getRange(`E6:E${runEnd}`).setNumberFormat('0.0000');
runs.getRange(`H6:I${runEnd}`).setNumberFormat('yyyy-mm-dd hh:mm:ss');
runs.freezePanes.freezeRows(5);
runs.freezePanes.freezeColumns(1);

// Configuration-level calculations link to the independent observations above.
fullWidth(configs, `A1:U${configEnd}`);
title(configs, 'All configurations', 'U');
note(configs, 'A3', 'Sorted by seed 42 screening score. A blank seed means it was not trained. Final means and ranks require all three seeds.');
const configHeaders = ['Seed 42 rank', 'Configuration', 'First stage', 'Learning rate', 'Weight decay', 'Dropout', 'FFN width', 'Normal weight', 'CD weight', 'STTC weight', 'HYP weight', 'Seeds', 'Seed 42', 'Seed 43', 'Seed 44', '3-seed mean', 'Sample SD', 'Final rank', 'Configuration ID', 'Stages', 'Source IDs'];
configs.getRange('A5:U5').values = [configHeaders];
configs.getRange(`A6:U${configEnd}`).values = data.configs.map(c => [
  null, c.label || c.config_id, c.first_stage, c.lr, c.weight_decay, c.dropout, c.feedforward,
  c.weight_Normal, c.weight_CD, c.weight_STTC, c.weight_HYP, null,
  null, null, null, null, null, null, c.config_id, c.stages.join(', '), c.source_ids.join(', '),
]);
for (const c of data.configs) {
  const r = configRows.get(c.config_id);
  const links = [42, 43, 44].map(seed => {
    const sourceRow = runRows.get(`${c.config_id}:${seed}`);
    return sourceRow ? `='Runs'!E${sourceRow}` : '';
  });
  configs.getRange(`M${r}:O${r}`).formulas = [links];
  configs.getRange(`A${r}`).formulas = [[`=COUNTIFS($M$6:$M$${configEnd},">"&M${r})+1`]];
  configs.getRange(`L${r}`).formulas = [[`=COUNT(M${r}:O${r})`]];
  configs.getRange(`P${r}:R${r}`).formulas = [[
    `=IF(L${r}=3,AVERAGE(M${r}:O${r}),"")`,
    `=IF(L${r}=3,STDEV(M${r}:O${r}),"")`,
    `=IF(L${r}=3,COUNTIFS($P$6:$P$${configEnd},">"&P${r})+1,"")`,
  ]];
}
const configTable = configs.tables.add(`A5:U${configEnd}`, true, 'SearchConfigurations');
configTable.showFilterButton = true;
header(configs, 'A5:U5');
stripe(configs, `A6:U${configEnd}`);
configs.getRange(`A6:U${configEnd}`).conditionalFormats.addCustom('=$R6=1', { fill: palette.selected, font: { bold: true } });
widths(configs, { A: 74, B: 290, C: 104, D: 100, E: 100, F: 76, G: 86, H: 94, I: 94, J: 94, K: 94, L: 62, M: 100, N: 100, O: 100, P: 104, Q: 100, R: 80, S: 238, T: 260, U: 460 });
configs.getRange(`D6:D${configEnd}`).setNumberFormat('0.0E+00');
configs.getRange(`E6:E${configEnd}`).setNumberFormat('0.000');
configs.getRange(`F6:F${configEnd}`).setNumberFormat('0.00');
configs.getRange(`G6:G${configEnd}`).setNumberFormat('0');
configs.getRange(`H6:K${configEnd}`).setNumberFormat('0.0000');
configs.getRange(`M6:Q${configEnd}`).setNumberFormat('0.0000');
configs.freezePanes.freezeRows(5);
configs.freezePanes.freezeColumns(2);

// The output view links finished calculations rather than rebuilding them.
const parameterStart = 19;
const parameterEnd = parameterStart + data.fixed_parameters.length - 1;
const stageStart = parameterEnd + 4;
const stageEnd = stageStart + data.stages.length;
const limitsStart = stageEnd + 3;
const conciseLimits = [
  'Final ranking uses all three validation scores. SD is sample SD (ddof = 1), not a confidence interval.',
  'All 36 configurations have seed 42. Only three have seeds 43 and 44. Single-seed scores are screening results.',
  'Loss weights were searched only at the selected model settings. The sequential search does not establish a global optimum.',
  `Mean gain: +${(data.selection.delta_vs_original_baseline * 100).toFixed(4)} percentage points. Seeds 43/44 decreased and SD increased; a consistent improvement is not established.`,
  'No new training or test evaluation was performed. Historical model/test comparisons are excluded from this selection.',
];
const summaryEnd = limitsStart + conciseLimits.length + 1;
fullWidth(summary, `A1:G${summaryEnd}`);
summary.tabColor = palette.navy;
title(summary, 'D256 W2 hyperparameter benchmark', 'G');
note(summary, 'A3', 'PTB-XL fold 9 validation Macro-F1 (0–1). Final comparison uses seeds 42, 43 and 44 with sample standard deviation.');
summary.getRange('A5:G5').values = [['Three-seed candidate', 'Seed 42', 'Seed 43', 'Seed 44', 'Mean', 'Sample SD', 'Δ mean vs baseline']];
for (let i = 0; i < data.finalists.length; i++) {
  const c = data.finalists[i];
  const r = i + 6;
  const cr = configRows.get(c.config_id);
  summary.getRange(`A${r}`).formulas = [[`='Configurations'!B${cr}`]];
  summary.getRange(`B${r}:F${r}`).formulas = [[...['M', 'N', 'O', 'P', 'Q'].map(col => `='Configurations'!${col}${cr}`)]];
  const baseline = data.finalists.find(x => x.config_id === 'cfg_8297a439ab5f4435');
  summary.getRange(`G${r}`).formulas = [[`=E${r}-'Configurations'!P${configRows.get(baseline.config_id)}`]];
}
header(summary, 'A5:G5');
summary.getRange('A6:G6').format.fill = palette.selected;
summary.getRange('A6:G6').format.font.bold = true;
summary.getRange('B6:F8').setNumberFormat('0.0000');
summary.getRange('G6:G8').setNumberFormat('+0.0000;-0.0000;0.0000');
summary.getRange('A10').values = [['Selected configuration']];
summary.getRange('B10').values = [[data.selection.config_id]];
summary.getRange('A11').values = [['Unique configurations / independent runs']];
summary.getRange('B11').formulas = [[`=COUNT('Configurations'!D6:D${configEnd})`]];
summary.getRange('C11').formulas = [[`=COUNT('Runs'!D6:D${runEnd})`]];
note(summary, 'A13', `${data.counts.reused_records_removed} reused baseline records are counted once. The other 33 configurations have only seed 42 and are screening results.`);
note(summary, 'A14', 'The selected mean is slightly higher; its seed variation is larger. These results do not establish a significant or consistent improvement.');
note(summary, 'A15', 'No fold 10, Chapman or Georgia test result is used in this comparison.');
summary.getRange('A17').values = [['Selected full parameter set']];
summary.getRange('A17').format.font.bold = true;
summary.getRange('A18:C18').values = [['Parameter', 'Value', 'Status']];
summary.getRange(`A${parameterStart}:C${parameterEnd}`).values = data.fixed_parameters.map(p => [p.parameter, p.value, p.role]);
header(summary, 'A18:C18');
summary.getRange(`A${parameterStart}:C${parameterEnd}`).format.rowHeight = 25;
summary.getRange(`A${parameterStart}:C${parameterEnd}`).format.wrapText = true;
summary.getRange(`C${parameterStart}:C${parameterEnd}`).format.horizontalAlignment = 'center';
for (let i = 0; i < data.fixed_parameters.length; i++) {
  const p = data.fixed_parameters[i];
  if (typeof p.value === 'number') summary.getRange(`B${parameterStart + i}`).setNumberFormat(Number.isInteger(p.value) ? '0' : '0.0000');
}
summary.getRange(`A${stageStart - 1}`).values = [['Search stages']];
summary.getRange(`A${stageStart - 1}`).format.font.bold = true;
summary.getRange(`A${stageStart}:E${stageStart}`).values = [['Stage', 'Candidates', 'New configs', 'New runs', "Winner's seed 42"]];
summary.getRange(`A${stageStart + 1}:E${stageEnd}`).values = data.stages.map(s => [s.stage, s.candidates, s.new_configurations, s.new_training_runs, s.winner_seed42]);
summary.getRange(`E${stageStart + 1}:E${stageEnd}`).setNumberFormat('0.0000');
header(summary, `A${stageStart}:E${stageStart}`);
summary.getRange(`A${limitsStart}`).values = [['Interpretation']];
summary.getRange(`A${limitsStart}`).format.font.bold = true;
for (let i = 0; i < conciseLimits.length; i++) note(summary, `A${limitsStart + 1 + i}`, conciseLimits[i]);
widths(summary, { A: 294, B: 160, C: 124, D: 104, E: 104, F: 104, G: 154 });
summary.getRange(`A${parameterStart}:A${parameterEnd}`).format.wrapText = false;
summary.getRange(`B${parameterStart}:C${parameterEnd}`).format.autofitRows();
summary.getRange(`A${stageStart + 1}:A${stageEnd}`).format.wrapText = true;
summary.getRange(`A${stageStart + 1}:A${stageEnd}`).format.autofitRows();

workbook.recalculate();
const verification = { input: inputPath, output: outputPath, checked_at_utc: new Date().toISOString(), config_count: data.configs.length, run_count: data.runs.length, checks: [] };
const near = (actual, expected, label) => {
  if (typeof actual !== 'number' || Math.abs(actual - expected) > 1e-12) throw new Error(`${label}: ${actual} != ${expected}`);
  verification.checks.push(label);
};
for (const c of data.configs) {
  const r = configRows.get(c.config_id);
  const values = configs.getRange(`L${r}:R${r}`).values[0];
  near(values[0], c.n_seeds, `${c.config_id} n_seeds`);
  near(values[1], c.seed42, `${c.config_id} seed42`);
  if (c.n_seeds === 3) {
    near(values[4], c.mean, `${c.config_id} mean`);
    near(values[5], c.std, `${c.config_id} sample SD`);
    near(values[6], c.final_rank, `${c.config_id} final rank`);
  } else if (values.slice(2).some(x => x !== '' && x !== null)) {
    throw new Error(`${c.config_id}: untrained seeds or final summary must be blank.`);
  }
}
near(summary.getRange('E6').values[0][0], data.selection.mean, 'Selected mean');
near(summary.getRange('F6').values[0][0], data.selection.std, 'Selected SD');
near(summary.getRange('G6').values[0][0], data.selection.delta_vs_original_baseline, 'Selected delta');
const inspection = await workbook.inspect({ kind: 'table', range: 'Summary!A5:G8', include: 'values,formulas', tableMaxRows: 4, tableMaxCols: 7, maxChars: 5000 });
const errors = await workbook.inspect({ kind: 'match', searchTerm: '#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!', options: { useRegex: true, maxResults: 100 }, summary: 'Formula error scan' });
await fs.writeFile(path.join(previewDir, 'inspection.ndjson'), `${inspection.ndjson}\n${errors.ndjson}\n`);
verification.formula_error_scan = errors.ndjson;
const renderSpecs = [
  ['summary', 'Summary', 'A1:G16'],
  ['parameters', 'Summary', `A17:C${parameterEnd}`],
  ['stages', 'Summary', `A${stageStart - 1}:G${summaryEnd}`],
  ['configurations', 'Configurations', 'A1:R16'],
  ['runs', 'Runs', 'A1:I16'],
];
for (const [name, sheetName, range] of renderSpecs) {
  const preview = await workbook.render({ sheetName, range, format: 'png', scale: 1.5 });
  await fs.writeFile(path.join(previewDir, `${name}.png`), new Uint8Array(await preview.arrayBuffer()));
}
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
try { await fs.rename(`${outputPath}.inspect.ndjson`, path.join(previewDir, 'export_inspection.ndjson')); }
catch (error) { if (error.code !== 'ENOENT') throw error; }
verification.status = 'PASS';
verification.rendered_ranges = renderSpecs;
await fs.writeFile(path.join(previewDir, 'verification.json'), JSON.stringify(verification, null, 2) + '\n');
console.log(JSON.stringify({ workbook: outputPath, checks: verification.checks.length, configurations: data.configs.length, runs: data.runs.length, status: verification.status }));
