#!/usr/bin/env python3
"""Evaluate the frozen D256/W2 selected setting, all three seeds, on three cohorts.

No fitting, parameter selection, seed selection, ensemble or normalization.
Reuse the original normalized-data loaders and atomic prediction-cache helper.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import shlex
import statistics
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.utils.data import DataLoader

CLASSES = ('Normal', 'CD', 'STTC', 'HYP')
SEEDS = (42, 43, 44)
COHORTS = ('test', 'chapman_shaoxing', 'georgia')
NAMES = dict(zip(COHORTS, ('PTB-XL fold 10', 'Chapman-Shaoxing', 'Georgia')))
EXPECTED_COUNTS = {'test':1798, 'chapman_shaoxing':8795, 'georgia':8486}
EXPECTED_EXTERNAL_CLASSES = {'chapman_shaoxing':[5616,1145,1239,795], 'georgia':[3641,1137,2225,1483]}
WINNER = 'weights_5a508720514921fd'
HP = {'lr':0.0003, 'weight_decay':0.01, 'dropout':0.3, 'feedforward':2048}
WEIGHTS = [1.0, 5.0, 2.0, 9249/1942]
FINAL_SELECTION_SHA = '5452d31451ea88e86c26f25dfc323e572571639fdd12489dbd7f8f0bca4fbeb2'
FROZEN_SHA = {
    'patch25_transformer_v10.py':'4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6',
    'train_cnn_transformer_nope.py':'782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441',
    'cnn_transformer_nope.py':'7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29',
}
LOG = logging.getLogger('selected_test')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fingerprint(value):
    return hashlib.sha256(h.canonical(value).encode()).hexdigest()


def immutable(path, value):
    value = json.loads(h.canonical(value))
    if path.exists():
        require(h.read_json(path) == value, 'Frozen evaluation artifact changed: '+str(path))
    else:
        h.write_json(path, value)


def write_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    h.atomic_write(path, lambda f:f.write(stream.getvalue().encode()))


def establish(args, output, device):
    search = args.project_dir/'models/results/patch25_v10_w2_loss_weight_search'
    final_path = search/'selection.json'
    require(sha(final_path) == FINAL_SELECTION_SHA, 'Frozen final selection changed')
    final = h.read_json(final_path)
    require(final['complete'] and final['selected_weight_id'] == WINNER and final['selected_loss_weights'] == WEIGHTS
            and final['fixed_hyperparameters'] == HP and final['selected_seed_set'] == list(SEEDS)
            and final['selected_seed'] is None, 'Expected validation-selected parameter setting and all three seeds')
    references = {}
    identities = []
    for seed in SEEDS:
        directory = search/'trials'/f'{WINNER}_seed{seed}'
        config, sel = (h.read_json(directory/name) for name in ('config.json','selection.json'))
        ident = config['identity']
        ref = next(r for r in final['selected_checkpoints'] if r['seed']==seed)
        require(config['run_fingerprint'] == sel['run_fingerprint'] == fingerprint(ident), 'Training fingerprint mismatch')
        require(sel['seed'] == ident['seed'] == seed and sel['weight_id'] == ident['weight_id'] == WINNER,
                'Wrong seed or setting')
        require(ident['fixed_hyperparameters'] == HP and ident['loss_weights'] == sel['loss_weights'] == WEIGHTS,
                'Wrong model settings or training weights')
        require(sha(directory/'selection.json') == ref['selection_sha256'], 'Trial selection changed')
        require(sha(directory/'best.pt') == ref['sha256'] == sel['best_checkpoint_sha256'], 'Selected checkpoint changed')
        require(ident['frozen_model_sha256'] == FROZEN_SHA['patch25_transformer_v10.py'], 'Different model source')
        require(sel['best_epoch'] == {42:19,43:9,44:3}[seed], 'Unexpected selected epoch')
        identities.append(ident)
        references[seed] = {'seed':seed, 'training_directory':str(directory), 'checkpoint':str(directory/'best.pt'),
                            'config_sha256':sha(directory/'config.json'), 'selection_sha256':sha(directory/'selection.json'),
                            'selection':sel}
    require(all(i['data'] == identities[0]['data'] for i in identities), 'Training data identities differ')
    metadata, data = h.inspect_data(args.data_dir)
    frozen_data = identities[0]['data']
    require(data['manifest_sha256'] == frozen_data['manifest_sha256'] and data['stats_id'] == frozen_data['stats_id'],
            'Normalization or internal manifest changed')
    require(all(data['split_hashes'][s] == frozen_data['recorded_split_sha256'][s] for s in ('train','validation')),
            'Recorded train/validation split hashes changed')
    require(data['patient_splits_disjoint'] and data['patient_counts']['test'] == 1604, 'Internal patient split changed')
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir,label_dir=args.label_dir,georgia_patient_map=None),data['stats_id'])
    cohort_identity = {}
    for name, entry in external.items():
        mask = entry['primary']
        require(int(mask.sum()) == EXPECTED_COUNTS[name], 'External primary count changed: '+name)
        require(len(entry['selected']) == (8544 if name=='georgia' else 8795), 'External selected count changed')
        counts = np.bincount([r['y'] for j,r in enumerate(entry['selected']) if mask[j]],minlength=4).tolist()
        require(counts == EXPECTED_EXTERNAL_CLASSES[name], 'External class mapping changed')
        cohort_identity[name] = {'source':entry['source'],'metadata_sha256':entry['metadata'],
                                 'label_csv_sha256':entry['csv_sha256'],'audit':entry['audit']}
        immutable(output/(name+'_cohort.json'),{'selected':entry['selected'],'excluded':entry['excluded'],'audit':entry['audit']})
    sources = {name:{'path':str(args.project_dir/'models'/name),'sha256':sha(args.project_dir/'models'/name)}
               for name in (*FROZEN_SHA,Path(__file__).name,Path(__file__).with_suffix('.slurm').name)}
    identity = {'experiment':'frozen_selected_D256_W2_three_seed_test','weight_id':WINNER,'fixed_hyperparameters':HP,
                'training_loss_weights':WEIGHTS,'class_names':list(CLASSES),'seeds':list(SEEDS),
                'model_architecture':model_module.architecture(2),'final_selection_sha256':FINAL_SELECTION_SHA,
                'references':[references[s] for s in SEEDS],'data':data,'external_cohorts':cohort_identity,'sources':sources,
                'evaluation':{'cohorts':list(COHORTS),'batch_size':args.batch_size,'precision':args.precision,
                    'workers':args.workers,'threads':args.threads,'prediction':'four logits -> float32 softmax -> argmax',
                    'macro_f1':'arithmetic mean of four per-class F1; zero division=0; no class weights',
                    'aggregation':'mean and sample SD (ddof=1) across seeds42/43/44; no seed selection or ensemble',
                    'normalization':'reuse existing normalized first 5-second crop; no new normalization',
                    'selection':'frozen fold9 selection; test results never choose settings/checkpoints/seeds',
                    'test_history':'These cohorts were used in earlier architecture exploration; not claimed to be previously unseen holdouts.'}}
    identity = json.loads(h.canonical(identity))
    identity_sha = fingerprint(identity)
    plan_path = output/'evaluation_plan.json'
    if plan_path.exists():
        plan = h.read_json(plan_path)
        require(args.resume and plan['identity']==identity and plan['evaluation_fingerprint']==identity_sha,
                'Resume requires exactly the same frozen evaluation plan')
    else:
        require(not args.resume, 'No evaluation plan to resume')
        plan = {'identity':identity,'evaluation_fingerprint':identity_sha,'started_at_utc':h.utcnow(),
                'command':shlex.join(sys.argv),'environment':h.environment(device)}
        h.write_json(plan_path, plan)
    snapshot = output/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for name, info in sources.items():
        target = snapshot/name
        if target.exists():
            require(sha(target)==info['sha256'], 'Evaluation source snapshot changed')
        else:
            h.atomic_write(target,lambda f, info=info:f.write(Path(info['path']).read_bytes()))
    LOG.info('PLAN_FROZEN fingerprint=%s seeds=%s selected=%s expected_primary=%s',identity_sha,SEEDS,WINNER,EXPECTED_COUNTS)
    return references,metadata,data,external,plan


def cache_read(path, selection, ids, groups, mask, expected_y):
    with np.load(path,allow_pickle=False) as z:
        require(z['checkpoint_sha256'].item()==selection['best_checkpoint_sha256']
                and z['run_fingerprint'].item()==selection['run_fingerprint'],'Cache/checkpoint identity mismatch')
        for field, expected in [('record_id',ids),('groups',groups),('primary',mask),('y',expected_y)]:
            require(np.array_equal(z[field],expected),'Prediction cohort mismatch: '+field)
        y, prob = z['y'].copy(), z['probabilities'].copy()
    require(prob.shape==(len(y),4) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
            and np.allclose(prob.sum(1),1,atol=1e-5),'Invalid probabilities')
    return y,prob


def execute(args, output, device):
    refs,metadata,data,external,plan = establish(args,output,device)
    require(not (output/'summary.json').exists(), 'Evaluation is already complete; read existing summary instead of resubmitting')
    rows = []
    expected_internal_y = None
    # Labels are read only after the complete checkpoint/cohort plan is frozen.
    with np.load(args.data_dir/'test.npz',allow_pickle=False) as z:
        expected_internal_y = z['y'].copy()
    common = dict(batch_size=args.batch_size,num_workers=args.workers,pin_memory=True,persistent_workers=False)
    for seed in SEEDS:
        ref = refs[seed];sel = ref['selection']
        seed_dir = output/f'seed{seed}';seed_dir.mkdir(exist_ok=True)
        immutable(seed_dir/'checkpoint_reference.json',ref)
        h.seed_all(seed)
        selected = h.load_checkpoint(ref['checkpoint'],'cpu')
        require(selected['run_fingerprint']==sel['run_fingerprint'] and selected['epoch']==sel['best_epoch']
                and selected['validation_macro_f1']==sel['best_validation_macro_f1'],'Checkpoint embedded selection mismatch')
        model = model_module.build_model(2)
        model.load_state_dict(selected['model'],strict=True)
        require(sum(p.numel() for p in model.parameters())==2868773,'Model parameter count changed')
        model = model.to(device);model.eval();del selected
        metrics = {}
        for cohort in COHORTS:
            if cohort=='test':
                ids,groups = metadata['test']['record_id'],metadata['test']['patient_id']
                mask = np.ones(EXPECTED_COUNTS[cohort],dtype=bool)
                expected_y = expected_internal_y
                factory = lambda:DataLoader(h.load_split(args.data_dir,'test',data['split_hashes']['test']),shuffle=False,**common)
            else:
                entry = external[cohort]
                ids,groups,mask = entry['record_id'],entry['groups'],entry['primary']
                expected_y = np.asarray([r['y'] for r in entry['selected']],dtype=np.int64)
                factory = lambda entry=entry:DataLoader(h.ExternalDataset(args.data_dir,entry['source'],entry['selected']),shuffle=False,**common)
            h.write_json(output/'progress.json',{'status':'running','seed':seed,'cohort':cohort,'completed_evaluations':len(rows),
                                               'planned_evaluations':9,'updated_at_utc':h.utcnow()})
            h.cache_evaluation(model,factory,seed_dir,cohort,sel,ids,groups,mask,device,args.precision)
            cache = seed_dir/(cohort+'_predictions.npz')
            y,prob = cache_read(cache,sel,ids,groups,mask,expected_y)
            truth,prediction = y[mask],prob[mask].argmax(1)
            require(len(truth)==EXPECTED_COUNTS[cohort],'Wrong primary metric denominator')
            values = h.quick_metrics(truth,prediction)
            cm = np.bincount(4*truth+prediction,minlength=16).reshape(4,4)
            support,predicted = cm.sum(1),cm.sum(0)
            f1 = np.divide(2*cm.diagonal(),support+predicted,out=np.zeros(4),where=support+predicted>0)
            require(abs(values['macro_f1']-float(f1.mean()))<1e-14,'Independent confusion matrix F1 mismatch')
            metrics[cohort] = dict(values,n_records=len(truth),n_cached=len(y),excluded_nonprimary=int((~mask).sum()),
                                  class_counts=support.tolist(),confusion_matrix=cm.tolist(),
                                  per_class_f1=dict(zip(CLASSES,f1.tolist())),prediction_sha256=sha(cache),
                                  checkpoint_sha256=sel['best_checkpoint_sha256'])
            rows.append({'dataset':NAMES[cohort],'cohort':cohort,'seed':seed,'n_records':len(truth),
                         'macro_f1':values['macro_f1'],'accuracy':values['accuracy'],'best_epoch':sel['best_epoch'],
                         'checkpoint_sha256':sel['best_checkpoint_sha256'],'prediction_sha256':sha(cache)})
            LOG.info('TEST_RESULT seed=%s cohort=%s records=%s macro_f1=%.10f',seed,cohort,len(truth),values['macro_f1'])
        h.write_json(seed_dir/'metrics.json',{'seed':seed,'selection':sel,'cohorts':metrics,'complete':True})
        del model;torch.cuda.empty_cache()
    require(len(rows)==9 and len({(r['cohort'],r['seed']) for r in rows})==9,'Expected nine independent evaluations')
    summary = []
    for cohort in COHORTS:
        values = [next(r['macro_f1'] for r in rows if r['cohort']==cohort and r['seed']==seed) for seed in SEEDS]
        summary.append({'dataset':NAMES[cohort],'cohort':cohort,'n_records':EXPECTED_COUNTS[cohort],
                        **{f'seed{seed}_macro_f1':v for seed,v in zip(SEEDS,values)},
                        'mean_macro_f1':statistics.mean(values),'sample_std_macro_f1':statistics.stdev(values),'n_seeds':3})
    # Training selections/checkpoints remain byte-identical after inference.
    require(sha(args.project_dir/'models/results/patch25_v10_w2_loss_weight_search/selection.json')==FINAL_SELECTION_SHA,
            'Final selection mutated during evaluation')
    for ref in refs.values():
        require(sha(ref['checkpoint'])==ref['selection']['best_checkpoint_sha256'],'Source checkpoint mutated')
    write_csv(output/'per_seed_metrics.csv',rows)
    write_csv(output/'macro_f1_summary.csv',summary)
    result = {'complete':True,'evaluation_fingerprint':plan['evaluation_fingerprint'],'selected_weight_id':WINNER,
              'fixed_hyperparameters':HP,'training_loss_weights':WEIGHTS,'class_names':list(CLASSES),'seeds':list(SEEDS),
              'n_evaluations':9,'per_seed':rows,'summary':summary,'completed_at_utc':h.utcnow(),
              'test_used_for_selection':False,'retraining_performed':False,'ensemble_performed':False,
              'std_definition':'sample SD across three training seeds (ddof=1), not a confidence interval',
              'historical_test_exposure':plan['identity']['evaluation']['test_history']}
    text = ['# 冻结最佳D256/W2参数：三个测试集评估','',
            '最佳配置由fold9 validation Macro-F1的三seed均值预先选定。评估全部seed42/43/44，不按测试结果选择参数、checkpoint或seed。',
            '', 'D256 / W2 / 2 encoders / 4 heads / FFN2048 / dropout0.3 / CLS+Max；训练AdamW lr3e-4、weight_decay0.01、batch64；训练损失权重Normal/CD/STTC/HYP=[1,5,2,9249/1942]。训练folds1–8，fold9选模，PTB-XL测试为fold10。',
            '', '| 测试集 | 主分析记录数 | seed42 | seed43 | seed44 | 均值 ± 样本标准差 |',
            '|---|---:|---:|---:|---:|---:|']
    for row in summary:
        text.append(f'| {row["dataset"]} | {row["n_records"]:,} | {row["seed42_macro_f1"]:.6f} | {row["seed43_macro_f1"]:.6f} | {row["seed44_macro_f1"]:.6f} | {row["mean_macro_f1"]:.6f} ± {row["sample_std_macro_f1"]:.6f} |')
    text += ['', '指标为四类等权Macro-F1，取argmax，zero_division=0；训练损失权重不用于加权测试指标。±是三个训练seed的样本标准差，不是置信区间，未进行模型集成。',
             '', '数据沿用既有500 Hz、12×2500已归一化信号及既有标签。Chapman 8,795条；Georgia缓存8,544条，主分析按既有规则排除58条全零标签指示记录后为8,486条。PTB-XL 1,798条来自1,604患者，与训练/验证患者不重叠。三个seed使用相同记录顺序、标签与primary mask。',
             '', '这些测试队列曾用于较早的模型结构探索，因此本报告不将它们描述为从未查看过的独立最终留出集。本次评估在冻结最佳配置后执行，未据本次测试修改模型。',
             '', '复现：`bash models/evaluate_patch25_v10_w2_selected.slurm --on-allocation <active_job_id>`。完成结果直接读取；仅中断且原步骤已结束时可加`--resume`恢复相同计划。',
             '', '审计：evaluation_plan.json记录输入、源码与checkpoint身份；source_snapshot保存复现代码；seed*/保存每个cohort的概率、标签、ID、primary mask、混淆矩阵和逐类F1；summary.json与两个CSV保存汇总。未复制或改写训练checkpoint。', '']
    h.atomic_write(output/'final_report.md',lambda f:f.write('\n'.join(text).encode()))
    h.write_json(output/'progress.json',{'status':'complete','completed_evaluations':9,'planned_evaluations':9,'updated_at_utc':h.utcnow()})
    h.write_json(output/'summary.json',result)
    LOG.info('COMPLETE summary=%s',h.canonical(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=Path,required=True)
    parser.add_argument('--device',choices=['cuda'],default='cuda')
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--precision',choices=['bf16'],default='bf16')
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    require((args.batch_size,args.workers,args.threads)==(64,0,8),'Fixed evaluation resource protocol changed')
    args.project_dir = args.project_dir.resolve()
    args.data_dir = args.project_dir/'data_normalized_500hz'
    args.label_dir = args.project_dir/'1_data_check/normalization_input_audit/benchmd_labels'
    output = args.project_dir/'models/results/patch25_v10_w2_selected_test'
    output.mkdir(exist_ok=True)
    require(args.resume or not any(output.iterdir()),'Nonempty evaluation requires explicit --resume')
    logs = output/'logs';logs.mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(logs/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f'_{os.getpid()}.log'))])
    torch.set_num_threads(args.threads)
    require(torch.cuda.is_available(),'CUDA required on allocated A100')
    device = torch.device(args.device)
    for name, expected in FROZEN_SHA.items():
        require(sha(args.project_dir/'models'/name)==expected,'Frozen helper/model changed: '+name)
    global h, model_module
    h = module(args.project_dir/'models/train_cnn_transformer_nope.py','frozen_ecg_eval_helpers')
    model_module = module(args.project_dir/'models/patch25_transformer_v10.py','frozen_w2_model')
    try:
        execute(args,output,device)
    except BaseException as error:
        LOG.exception('EVALUATION_FAILED')
        h.write_json(output/'failure.json',{'error':repr(error),'at_utc':h.utcnow(),'command':shlex.join(sys.argv)})
        raise


if __name__=='__main__':
    main()
