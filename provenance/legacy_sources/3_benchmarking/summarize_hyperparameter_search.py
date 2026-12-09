#!/usr/bin/env python3
"""Consolidate two frozen D256/W2 validation searches; never open test artifacts."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-prefix', default='d256_w2_hyperparameter_benchmark')
    args = parser.parse_args()
    root = args.project_dir.resolve()
    out = root / '3_benchmarking'
    prefix = out / args.output_prefix
    inputs = {}

    def read(path):
        path = Path(path)
        inputs[str(path.relative_to(root))] = sha(path)
        return json.loads(path.read_text())

    a = root / 'models/results/patch25_v10_w2_weighted_search'
    b = root / 'models/results/patch25_v10_w2_loss_weight_search'
    checks = [read(p / 'completion_validation.json') for p in (a, b)]
    assert checks[0]['status'] == 'PASS' and checks[1]['passed'] is True
    selections = [read(p / 'selection.json') for p in (a, b)]
    assert all(s['complete'] and s['validation_only'] and not s['test_evaluation_performed'] for s in selections)
    boards = [read(p / 'leaderboard.json')['rows'] for p in (a, b)]
    configs, by_key, runs, by_run, reused, identities = {}, {}, [], {}, [], []
    stages, membership = [], {}
    for n, new in [(1, 9), (2, 6), (3, 4)]:
        plan = read(a / f'round{n}_plan.json')
        choice = read(a / f'round{n}_selection.json')
        for c in plan['configurations']:
            membership.setdefault(c['config_id'], []).append(f'R{n}')
        best = choice['ranking'][0]
        stages.append(dict(stage=f'R{n}', description={1:'Learning rate × weight decay',2:'Dropout on R1 top two',3:'FFN on R2 top two'}[n],
                           candidates=len(plan['configurations']), new_configurations=new, new_training_runs=new,
                           winner_id=best['config_id'], winner_seed42=best['best_validation_macro_f1']))

    for search_index, (directory, board) in enumerate(zip((a, b), boards)):
        for row in board:
            source_id = row.get('config_id', row.get('weight_id'))
            seed = row['seed']
            # Map only an explicit validation selection path into the local mirror.
            rel = Path(row['selection_path'].split('/transformer.EEG/', 1)[1])
            assert rel.parts[:2] == ('models', 'results') and rel.name == 'selection.json'
            assert rel.parts[2] in {a.name, b.name}
            selection_path = root / rel
            trial_selection = read(selection_path)
            config = read(selection_path.with_name('config.json'))
            identity = config['identity']
            identities.append(identity)
            assert not identity['test_access'] and not trial_selection['test_access']
            assert identity['data']['folds'] == {'train': list(range(1, 9)), 'validation': [9]}
            hp = identity.get('hyperparameters', identity.get('fixed_hyperparameters'))
            weights = identity.get('loss_weights', identity.get('class_weights', {}).get('weights'))
            assert len(weights) == 4 and weights[0] == 1 and all(w > 1 for w in weights[1:])
            key = json.dumps([hp, weights], sort_keys=True)
            cid = by_key.setdefault(key, source_id)
            if cid not in configs:
                configs[cid] = dict(config_id=cid, label='', first_stage=membership.get(cid, ['Loss weights'])[0],
                                    stages=list(membership.get(cid, [])), **hp,
                                    **dict(zip(['weight_Normal','weight_CD','weight_STTC','weight_HYP'], weights)),
                                    source_ids=[], seed42=None, seed43=None, seed44=None)
            c = configs[cid]
            if source_id not in c['source_ids']:
                c['source_ids'].append(source_id)
            if search_index == 1 and 'Loss weights' not in c['stages']:
                c['stages'].append('Loss weights')
            for f in ['best_checkpoint_sha256','best_epoch','best_validation_macro_f1','epochs_completed','seed']:
                assert row[f] == trial_selection[f], (source_id, seed, f)
            assert seed in [42, 43, 44] and seed == identity['seed']
            run = dict(config_id=cid, source_search=directory.name, source_id=source_id, seed=seed,
                       score=row['best_validation_macro_f1'], best_epoch=row['best_epoch'], epochs_completed=row['epochs_completed'],
                       started_at_utc=config['started_at_utc'], completed_at_utc=trial_selection['completed_at_utc'],
                       selection_path=str(rel), best_checkpoint_sha256=row['best_checkpoint_sha256'],
                       run_fingerprint=trial_selection['run_fingerprint'])
            runkey = (cid, seed)
            if runkey in by_run:
                old = by_run[runkey]
                for f in ['score','best_epoch','epochs_completed','best_checkpoint_sha256','run_fingerprint']:
                    assert old[f] == run[f], (runkey, f)
                assert search_index == 1 and row['origin'] == 'frozen_reference' and not row['trained_in_this_search']
                reused.append(run)
            else:
                by_run[runkey] = run
                runs.append(run)
                c[f'seed{seed}'] = run['score']

    data = identities[0]['data']
    model_sha = identities[0]['frozen_model_sha256']
    for ident in identities:
        assert ident['data'] == data and ident['frozen_model_sha256'] == model_sha
        arch, tr = ident['architecture'], ident['training']
        assert [arch[k] for k in ['d_model','layers','heads','window_patches','patches','pooling']] == [identities[0]['architecture'][k] for k in ['d_model','layers','heads','window_patches','patches','pooling']]
        for k in ['batch_size','betas','epochs','patience','min_delta','precision','optimizer','scheduler','augmentation','grad_clip','sampling']:
            assert tr[k] == identities[0]['training'][k], k
    assert len(configs) == 36 and len(runs) == 42 and len(reused) == 3
    assert sum(r['epochs_completed'] for r in runs) == 1195
    for c in configs.values():
        scores = [c[f'seed{s}'] for s in [42,43,44] if c[f'seed{s}'] is not None]
        c.update(n_seeds=len(scores), mean=statistics.mean(scores) if len(scores)==3 else None,
                 std=statistics.stdev(scores) if len(scores)==3 else None, final_rank=None)
    config_list = sorted(configs.values(), key=lambda c:(-c['seed42'], c['config_id']))
    for rank, c in enumerate(config_list, 1):
        c['seed42_rank'] = rank
    finalists = sorted((c for c in config_list if c['n_seeds']==3), key=lambda c:(-c['mean'], c['config_id']))
    assert len(finalists) == 3
    for rank, c in enumerate(finalists, 1):
        c['final_rank'] = rank
        c['label'] = {1:'Selected class weights', 2:'Original frequency ratios', 3:'Alternative FFN512'}[rank]
    winner = finalists[0]
    assert winner['config_id'] == selections[1]['selected_weight_id']
    assert abs(winner['mean'] - selections[1]['mean_validation_macro_f1']) < 1e-14
    baseline = configs[selections[0]['selected_config_id']]
    stages.append(dict(stage='HP seed confirmation',description='Top two of all 19 HP configurations, add seeds43/44', candidates=2,new_configurations=0,new_training_runs=4,winner_id=baseline['config_id'],winner_seed42=baseline['seed42']))
    loss_choice = read(b / 'seed42_selection.json')
    stages.append(dict(stage='Loss weights',description='18 weight vectors; original baseline reused', candidates=18,new_configurations=17,new_training_runs=17,winner_id=winner['config_id'],winner_seed42=winner['seed42']))
    stages.append(dict(stage='Weight seed confirmation',description='Top two; baseline seeds43/44 reused',candidates=2,new_configurations=0,new_training_runs=2,winner_id=winner['config_id'],winner_seed42=winner['seed42']))
    checkpoints = []
    for r in runs:
        if r['config_id'] == winner['config_id']:
            path = (root / r['selection_path']).with_name('best.pt')
            digest = sha(path)
            assert digest == r['best_checkpoint_sha256']
            checkpoints.append(dict(seed=r['seed'], path=str(path.relative_to(root)), sha256=digest, best_epoch=r['best_epoch']))
    checkpoints.sort(key=lambda x:x['seed'])
    weights = [winner[f'weight_{c}'] for c in ['Normal','CD','STTC','HYP']]
    fixed = [
        ('Learning rate',winner['lr'],'Selected R1'),('Weight decay',winner['weight_decay'],'Selected R1'),
        ('Dropout',winner['dropout'],'Selected R2'),('FFN dimension',winner['feedforward'],'Selected R3'),
        ('Normal loss weight',weights[0],'Fixed'),('CD loss weight',weights[1],'Selected loss search'),
        ('STTC loss weight',weights[2],'Selected loss search'),('HYP loss weight',weights[3],'Selected loss search'),
        ('Embedding dimension',256,'Fixed'),('Patch tokens',100,'Fixed'),('Window size (patches)',2,'Fixed'),
        ('Window grouping','50 fixed non-overlapping pairs; no shift','Fixed'),('Encoder blocks',2,'Fixed'),('Attention heads',4,'Fixed'),
        ('Pooling','Concatenate CLS and temporal Max','Fixed'),('Position encoding','Sinusoidal + learned global scale','Fixed'),
        ('CNN stem','Conv k51/s25/p25:12→64; Conv k7/s1/p3:64→256; BN/GELU + SE','Fixed'),
        ('Classifier','LayerNorm512 → Linear128 → GELU → Dropout → Linear4','Fixed'),
        ('Optimizer','AdamW; betas=(0.9,0.999)','Fixed'),('Batch size',64,'Fixed'),('Precision','BF16','Fixed'),
        ('Maximum epochs',100,'Fixed'),('Early stopping patience',12,'Fixed'),('Early stopping min_delta',0.0001,'Fixed'),
        ('Train / validation','PTB-XL folds1–8 / fold9','Fixed'),('Input','12 leads × 2,500 samples; 5 s at 500 Hz','Fixed'),
        ('Training loss','Weighted CE: sum(w[y] × NLL) / sum(w[y])','Fixed formula'),
        ('Seeds retained','42, 43, 44; no best-seed selection','Fixed'),
        ('Checkpoint selection','Highest fold9 Macro-F1; earlier epoch on ties','Fixed'),
        ('Augmentation / scheduler / gradient clipping','None / None / None','Fixed'),
        ('Sampling','Ordinary shuffled training; no balanced sampling','Fixed')]
    limits = [
        'Final ranking uses fold9 validation Macro-F1 mean over seeds42/43/44. SD is sample SD (ddof=1), not a confidence interval.',
        'All 36 configurations have seed42; only three have seeds43/44. Single-seed screening scores are not mixed into the final mean ranking.',
        'Sequential searches: loss weights varied only at the selected model/optimizer setting. This is not a full joint factorial search or a global optimum guarantee.',
        'The selected mean is higher by 0.2933 percentage points than the original-ratio baseline, but seeds43/44 are lower and variability is greater; no stable or significant improvement is established.',
        'No new training or test evaluation was performed. Historical architecture/test comparisons in the existing README are separate and do not enter this selection.'
    ]
    sources = [dict(name=a.name,directory=str(a.relative_to(root)),job_id=checks[0]['job_id'],elapsed_seconds=checks[0]['elapsed_seconds'],started_at_utc=checks[0]['started_at_utc'],ended_at_utc=checks[0]['ended_at_utc']),
               dict(name=b.name,directory=str(b.relative_to(root)),job_id=checks[1]['job']['step'],elapsed_seconds=checks[1]['job']['elapsed_seconds'],started_at_utc=checks[1]['job']['step_started_utc'],ended_at_utc=checks[1]['job']['step_ended_utc'])]
    result = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),counts=dict(unique_configurations=36,unique_training_runs=42,source_result_rows=45,reused_records_removed=3,three_seed_configurations=3,training_epochs=1195),
                  fixed_parameters=[dict(parameter=p,value=v,role=r) for p,v,r in fixed],configs=config_list,finalists=finalists,runs=sorted(runs,key=lambda r:(configs[r['config_id']]['seed42_rank'],r['seed'])),stages=stages,
                  selection=dict(config_id=winner['config_id'],hyperparameters={k:winner[k] for k in ['lr','weight_decay','dropout','feedforward']},loss_weights=weights,mean=winner['mean'],std=winner['std'],delta_vs_original_baseline=winner['mean']-baseline['mean'],checkpoints=checkpoints),
                  limits=limits,sources=sources,removed_duplicate_references=reused,data=data,
                  validation=dict(status='PASS',source_completion_audits_pass=True,matching_data_and_protocol=True,deduplication_verified=True,selected_local_checkpoint_hashes_verified=True),
                  provenance=dict(python=sys.version,platform=platform.platform(),command=sys.argv,program_sha256=sha(Path(__file__)),input_sha256=inputs))
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    for suffix, rows in [('configs',config_list),('trials',result['runs'])]:
        with Path(str(prefix)+f'_{suffix}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows({k:'; '.join(v) if isinstance(v,list) else v for k,v in r.items()} for r in rows)
    text = ['# D256/W2 超参数搜索统一比较','',
            '汇总两轮已完成搜索：模型/优化器分轮搜索，以及随后固定最佳设置的类别损失权重搜索。只按 PTB-XL fold9 validation Macro-F1 选择，训练为 folds1–8。',
            '', '**去重后：36组完整参数，42次独立配置×seed训练，1,195个训练epochs。** 原始45条记录中3条为原基准seed42/43/44的只读重复引用。19组模型超参 + 18组权重 − 1组共同基准 = 36组。',
            '', '## 最终选择与三seed排名','',
            '| 排名 | 配置 | lr / WD / dropout / FFN | 权重 Normal / CD / STTC / HYP | seed42 | seed43 | seed44 | 均值 ± 样本SD |',
            '|---:|---|---|---|---:|---:|---:|---:|']
    for c in finalists:
        w='/'.join(f'{c[f"weight_{k}"]:.6g}' for k in ['Normal','CD','STTC','HYP'])
        text.append(f'| {c["final_rank"]} | {c["config_id"]} | {c["lr"]:g} / {c["weight_decay"]:g} / {c["dropout"]:g} / {c["feedforward"]} | {w} | {c["seed42"]:.6f} | {c["seed43"]:.6f} | {c["seed44"]:.6f} | {c["mean"]:.6f} ± {c["std"]:.6f} |')
    text += ['', '选择 **'+winner['config_id']+'**，保留三个seed检查点，不挑选单个最优seed。比原比例基准的均值高 **0.002932896（0.2933个百分点）**；但seed43/44均低于原基准、标准差更大，不能称为稳定或显著提升。',
             '', '## 完整最终参数','', '| 参数 | 值 | 固定或搜索 |','|---|---|---|']
    text += [f'| {p} | {v} | {r} |' for p,v,r in fixed]
    text += ['', '## 各轮搜索范围','', '| 阶段 | 比较候选数 | 新增配置 | 新训练 | 规则/内容 |','|---|---:|---:|---:|---|']
    text += [f'| {s["stage"]} | {s["candidates"]} | {s["new_configurations"]} | {s["new_training_runs"]} | {s["description"]} |' for s in stages]
    text += ['', '- R1: lr ∈ {1e-4, 3e-4, 1e-3}，WD ∈ {0.001, 0.01, 0.05}。',
             '- R2: R1前两名 × dropout ∈ {0.1, 0.2, 0.3, 0.4}，复用两组已训练配置。',
             '- R3: R2前两名 × FFN ∈ {512, 1024, 2048}，复用两组已训练配置。',
             '- 权重轮: Normal=1；CD ∈ {2,5,9249/1383}；STTC ∈ {2,5,9249/1630}；HYP ∈ {2,9249/1942}。所有异常权重>1。',
             '- 模型超参19组的seed42前二补43/44；其均值胜者固定后搜索权重。权重轮18组seed42前二与原基准的并集按三seed均值决定最终权重。',
             '', '## 全部36组seed42筛选成绩','', '下面按seed42排序，仅用于展现筛选过程；最终排名见上方三seed均值表。缺少seed43/44的配置不补零、不按单次分数挑战三seed均值。',
             '', '| seed42排名 | 配置 | 初次阶段 | lr | WD | dropout | FFN | CD | STTC | HYP | seed42 Macro-F1 | seeds数 |','|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in config_list:
        text.append(f'| {c["seed42_rank"]} | {c["config_id"]} | {c["first_stage"]} | {c["lr"]:g} | {c["weight_decay"]:g} | {c["dropout"]:g} | {c["feedforward"]} | {c["weight_CD"]:.6f} | {c["weight_STTC"]:.6f} | {c["weight_HYP"]:.6f} | {c["seed42"]:.6f} | {c["n_seeds"]} |')
    text += ['', '## 解释边界','']+[f'- {l}' for l in limits]
    text += ['', '## 来源与复现','', '这是本地只读统计汇总，无新增GPU训练；原两作业均COMPLETED / 0:0。源身份、全部输入SHA256、去重记录、完整训练明细、选中三个checkpoint SHA256见同名前缀JSON。原训练时长分别35m51s与39m22s，总计75m13s；不代表当前汇总耗时。', '', '```bash','bash 3_benchmarking/summarize_hyperparameter_search.sh --project-dir "$PWD"','```','',
             '默认生成JSON、36配置CSV、42训练CSV、此报告；安装artifact-tool的本地环境可加 `--workbook` 生成Excel。主程序不读取任何test预测或指标文件，不修改冻结搜索产物。','']
    prefix.with_suffix('.md').write_text('\n'.join(text))
    print(json.dumps({'status':'PASS','counts':result['counts'],'selected':result['selection'],'output_prefix':str(prefix)},ensure_ascii=False))


if __name__ == '__main__':
    main()
