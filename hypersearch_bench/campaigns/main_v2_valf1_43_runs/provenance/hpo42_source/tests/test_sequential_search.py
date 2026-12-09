"""Standard-library metadata/recovery tests; no Torch, waveforms, or GPU jobs."""
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'hypersearch_bench/sequential_search.py'
FROZEN_SOURCE = SOURCE.parent/'campaigns/main_v2_loss_earlystop_search/source_snapshot/hypersearch_bench/sequential_search.py'
HELPER2_SOURCE = SOURCE.parent/'campaigns/main_v2_loss_earlystop_search/runtime_extensions/worker2_v1/sequential_search.py'
spec = importlib.util.spec_from_file_location('sequential_search_tested', SOURCE)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


class SequentialSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ecg_search_metadata_')
        self.root = Path(self.tmp.name).resolve()
        self.root_patch = patch.object(search, 'ROOT', self.root)
        self.root_patch.start()
        self.campaign = self.root / 'hypersearch_bench/campaigns/test_campaign'
        self.campaign.mkdir(parents=True)
        self.base = {'model_id':'main_v2', 'architecture': {'module':'model.architectures.main_model_v2','factory':'build_model','kwargs':{'window_patches':2}},
                     'training':{'seed':42,'batch_size':64,'epochs':100,'patience':12,'min_delta':.0001,
                                 'lr':.001,'weight_decay':.01,'loss_weights':search.RATIO},
                     'data':{'folds':{'train':list(range(1,9)),'validation':[9]},'manifest_sha256':'manifest','stats_id':'stats',
                             'recorded_split_sha256':{'train':'trainhash','validation':'valhash'},'patient_counts':{'train':12,'validation':3}},
                     'seeds':[42]}
        self.plan = {'base_config':self.base,'adapter_training_sources':{},'r1_training_sources':{},'protocol':search.protocol()}
        search.write(self.campaign/'plan.json',self.plan)
        self.state={'tasks':{},'next_training_index':0,'stage':'r1_import','claims':{},'workers':{},'failure':None,
                    'plan_sha256':search.sha(self.campaign/'plan.json')}

    def tearDown(self):
        self.root_patch.stop()
        self.tmp.cleanup()

    def test_metadata_lock_serializes_two_processes_without_lost_updates(self):
        # Independent interpreters model separate worker hosts: all coordination
        # must go through the shared filesystem, not process-local state.
        shared = self.campaign / 'concurrent_updates.json'
        search.write(shared, {'counter': 0, 'workers': {}})
        child = r'''
import importlib.util, json, pathlib, sys, time
source, directory, index = sys.argv[1:]
spec = importlib.util.spec_from_file_location('concurrent_search', source)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)
campaign = pathlib.Path(directory)
(campaign / ('ready_' + index)).write_text('ready')
deadline = time.monotonic() + 10
while not (campaign / 'start_workers').exists():
    if time.monotonic() > deadline:
        raise TimeoutError('Test worker start barrier timed out')
    time.sleep(.005)
for _ in range(30):
    with search.locked(campaign, timeout_seconds=5):
        value = search.read(campaign / 'concurrent_updates.json')
        time.sleep(.003)
        value['counter'] += 1
        value['workers'][index] = value['workers'].get(index, 0) + 1
        search.write(campaign / 'concurrent_updates.json', value)
'''
        processes = [subprocess.Popen([sys.executable, '-c', child, str(SOURCE), str(self.campaign), str(index)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for index in (0, 1)]
        try:
            deadline = time.monotonic() + 10
            while not all((self.campaign / ('ready_' + str(index))).exists() for index in (0, 1)):
                self.assertLess(time.monotonic(), deadline, 'Workers did not reach the start barrier')
                self.assertTrue(all(process.poll() is None for process in processes), 'Worker exited before barrier')
                time.sleep(.005)
            (self.campaign / 'start_workers').write_text('start')
            for process in processes:
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stdout + stderr)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate()
        self.assertEqual(search.read(shared), {'counter': 60, 'workers': {'0': 30, '1': 30}})
        self.assertFalse((self.campaign / 'campaign.metadata.lock').exists())

    def test_metadata_lock_timeout_preserves_current_owner(self):
        lock = self.campaign / 'campaign.metadata.lock'
        with search.locked(self.campaign):
            self.assertTrue(lock.is_dir())
            inode = lock.stat().st_ino
            owner_files = {path.name: path.read_bytes() for path in lock.iterdir() if path.is_file()}
            self.assertTrue(owner_files, 'Lock must record its owner')
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                with search.locked(self.campaign, timeout_seconds=.05):
                    self.fail('Contender acquired an already-owned lock')
            self.assertLess(time.monotonic() - start, 1.0)
            self.assertEqual(lock.stat().st_ino, inode)
            self.assertEqual({path.name: path.read_bytes() for path in lock.iterdir() if path.is_file()}, owner_files)
        self.assertFalse(lock.exists())

    def test_metadata_lock_releases_when_body_fails(self):
        lock = self.campaign / 'campaign.metadata.lock'
        with self.assertRaisesRegex(RuntimeError, 'simulated transition failure'):
            with search.locked(self.campaign):
                self.assertTrue(lock.is_dir())
                raise RuntimeError('simulated transition failure')
        self.assertFalse(lock.exists())
        with search.locked(self.campaign, timeout_seconds=.05):
            self.assertTrue(lock.is_dir())

    def test_runtime_revision_preserves_training_sources_and_both_snapshots(self):
        frozen, replacement = {}, {}
        for relative in (*search.RUNTIME_FILES, 'model/train.py'):
            source = self.root / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            original = '# original source: ' + relative + '\n'
            source.write_text(original)
            frozen[relative] = search.sha(source)
            snapshot = self.campaign / 'source_snapshot' / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_text(original)
            if relative in search.RUNTIME_FILES:
                source.write_text('# scheduler-only correction: ' + relative + '\n')
                replacement[relative] = search.sha(source)
                revised_snapshot = self.campaign / 'runtime_source_snapshot' / relative
                revised_snapshot.parent.mkdir(parents=True, exist_ok=True)
                revised_snapshot.write_bytes(source.read_bytes())
        plan = {**self.plan, 'frozen_sources': frozen}
        search.write(self.campaign / 'plan.json', plan)
        revision = {'plan_sha256': search.sha(self.campaign / 'plan.json'),
                    'original_sources': {key: frozen[key] for key in search.RUNTIME_FILES},
                    'replacement_sources': replacement}
        revision_path = self.campaign / 'runtime_revision.json'
        search.write(revision_path, revision)
        search.check_runtime_sources(self.campaign, plan)

        # A scheduler repair cannot authorize changing the training algorithm.
        forbidden = copy.deepcopy(revision)
        forbidden['replacement_sources']['model/train.py'] = frozen['model/train.py']
        search.write(revision_path, forbidden)
        with self.assertRaisesRegex(ValueError, 'only scheduler files'):
            search.check_runtime_sources(self.campaign, plan)
        search.write(revision_path, revision)

        # Retained replacement source must match its declared checksum as well
        # as the live source; neither snapshot is an unchecked escape hatch.
        revised_snapshot = self.campaign / 'runtime_source_snapshot' / search.RUNTIME_FILES[0]
        revised_snapshot.write_text('# altered runtime snapshot\n')
        with self.assertRaisesRegex(ValueError, 'Runtime source snapshot changed'):
            search.check_runtime_sources(self.campaign, plan)
        revised_snapshot.write_bytes((self.root / search.RUNTIME_FILES[0]).read_bytes())
        original_snapshot = self.campaign / 'source_snapshot' / search.RUNTIME_FILES[0]
        original_snapshot.write_text('# altered original snapshot\n')
        with self.assertRaisesRegex(ValueError, 'Original scheduler snapshot changed'):
            search.check_runtime_sources(self.campaign, plan)

    def enable_training_loss(self, fresh=False):
        self.base['training'].pop('min_delta', None)
        self.base['training'].update(early_stopping={'monitor':'train_loss','mode':'min'},
                                    checkpoint_monitor={'monitor':'validation_macro_f1','mode':'max'})
        self.plan['protocol'] = search.protocol(fresh_r1=fresh, train_loss_stop=True)
        if fresh:
            self.plan.update(fresh_r1=True, training_protocol_id='main_v2_train_loss_earlystop_search_v1')
            self.state['stage'] = 'r1_fresh'
        search.write(self.campaign/'plan.json', self.plan)
        self.state['plan_sha256'] = search.sha(self.campaign/'plan.json')

    def initialize_r1(self, fresh=False):
        if fresh:
            self.enable_training_loss(fresh=True)
        keys=[]
        for lr in search.LRS:
            for wd in search.DECAYS:
                hp=search.hp_value(lr,wd)
                external={'config_path':'external.yaml','config_sha256':'externalhash','run_dir':'external/'+str(len(keys)),
                          'origin':'new_fit','candidate_id':str(len(keys))}
                key,_=search.add_task(self.campaign,self.plan,self.state,hp,search.RATIO,42,None if fresh else external,
                                     origin='fresh_R1_fit' if fresh else 'new_sequential_fit')
                keys.append(key)
        self.state['stage_task_keys']=keys
        self.state['stage_plan_sha256']='initial-stage-sha'
        self.fill_results()
        return keys

    def fill_results(self, overrides=None):
        overrides=overrides or {}
        for key in self.state['stage_task_keys']:
            path=self.campaign/'trial_results'/(key+'.json')
            if not path.exists():
                task=self.state['tasks'][key]
                value=overrides.get(key,.4+int(search.digest(task['hyperparameters'])[:5],16)/0xfffff*.1)
                search.write(path,{**task,'validation_macro_f1':value})

    def advance(self):
        search.advance(self.campaign,self.plan,self.state)
        self.fill_results()

    def test_canonical_frozen_roundtrip_and_historical_ties(self):
        value={'seeds':search.SEEDS,'protocol':search.protocol()}
        path=self.campaign/'frozen.json'
        search.write(path,value,frozen=True);search.write(path,value,frozen=True)
        self.assertEqual(search.read(path)['protocol'],search.protocol())
        rows=[{'hyperparameters':search.hp_value(lr,.01),'loss_weights':weights,'validation_macro_f1':.5}
              for lr,weights in zip(search.LRS,search.weight_vectors()[:3])]
        self.assertEqual([search.digest(r['hyperparameters']) for r in search.rank_single(rows)], sorted(search.digest(r['hyperparameters']) for r in rows))
        self.assertEqual([search.digest(r['loss_weights']) for r in search.rank_single(rows,'weights')], sorted(search.digest(r['loss_weights']) for r in rows))
        self.assertEqual(len(search.weight_vectors()),18)
        self.assertIn(search.RATIO,search.weight_vectors())

    def test_stage_barriers_replay_and_no_r1_dispatch(self):
        r1keys=self.initialize_r1()
        self.assertEqual(self.state['next_training_index'],0)
        self.assertTrue(all(self.state['tasks'][k]['worker_index'] is None for k in r1keys))
        missing=self.campaign/'trial_results'/(r1keys[0]+'.json');saved=search.read(missing);missing.unlink()
        before=copy.deepcopy(self.state)
        search.advance(self.campaign,self.plan,self.state)
        self.assertEqual(self.state,before)
        search.write(missing,saved)
        before=copy.deepcopy(self.state)
        search.advance(self.campaign,self.plan,self.state)
        expected=copy.deepcopy(self.state)
        # Simulate crash after immutable next-stage artifacts but before mutable state commit.
        replay=copy.deepcopy(before)
        search.advance(self.campaign,self.plan,replay)
        for value in (expected,replay): value.pop('updated_at_utc',None)
        self.assertEqual(expected,replay)
        self.assertEqual(len(self.state['tasks']),15)
        self.assertEqual(self.state['next_training_index'],6)
        self.assertEqual({t['worker_index'] for t in self.state['tasks'].values() if t['origin']=='new_sequential_fit'},{0,1})
        task=next(t for t in self.state['tasks'].values() if t['origin']=='new_sequential_fit')
        cfg=search.read(self.root/task['config_path'])
        self.assertEqual(cfg['architecture']['kwargs'],{'window_patches':2,'dropout':task['hyperparameters']['dropout'],'feedforward':2048})
        self.assertNotIn('training_Normal_count',cfg['training']['training_loss'])

    def run_to_weight_confirmation(self, ratio_in_top_two, fresh=False):
        self.initialize_r1(fresh=fresh)
        for expected in ('r2_dropout','r3_feedforward','hp_confirmation','weight_grid'):
            self.advance();self.assertEqual(self.state['stage'],expected)
        self.assertEqual(len(self.state['tasks']),40)
        # Assign a frozen synthetic validation ranking for the independent weight phase.
        keys=self.state['stage_task_keys']
        ratio_key=search.task_key(self.state['selected_hp'],search.RATIO,42)
        other=[k for k in keys if k != ratio_key]
        for key in keys:
            row=search.read(self.campaign/'trial_results'/(key+'.json'))
            row['validation_macro_f1']=.3
            if key==ratio_key:row['validation_macro_f1']=.9 if ratio_in_top_two else .5
            if key==other[0]:row['validation_macro_f1']=.95
            if key==other[1]:row['validation_macro_f1']=.8
            search.write(self.campaign/'trial_results'/(key+'.json'),row)
        self.advance()
        self.assertEqual(self.state['stage'],'weight_confirmation')
        return ratio_key

    def test_ratio_inside_top2_produces42_results(self):
        self.run_to_weight_confirmation(True)
        self.assertEqual(len(self.state['tasks']),42)
        self.assertEqual(self.state['next_training_index'],33)
        self.assertEqual(len(self.state['weight_finalists']),2)
        self.advance();self.assertEqual(self.state['stage'],'final_audit')
        before=copy.deepcopy(self.state)
        search.advance(self.campaign,self.plan,self.state)
        self.assertEqual(before,self.state)
        self.assertEqual(len({(search.digest(t['hyperparameters']),search.digest(t['loss_weights'])) for t in self.state['tasks'].values()}),36)

    def test_ratio_outside_top2_produces44_results_and_retains_ratio(self):
        self.run_to_weight_confirmation(False)
        self.assertEqual(len(self.state['tasks']),44)
        self.assertEqual(self.state['next_training_index'],35)
        self.assertEqual(len(self.state['weight_finalists']),3)
        self.assertIn(search.RATIO,self.state['weight_finalists'])
        self.advance()
        self.assertEqual(len(self.state['final_ranking']),3)
        self.assertTrue(all(len(row['task_keys'])==3 for row in self.state['final_ranking']))

    def check_fresh_finalization(self, ratio_in_top_two, expected_count, finalizer=None):
        self.run_to_weight_confirmation(ratio_in_top_two, fresh=True)
        self.advance()
        self.assertEqual(self.state['stage'], 'final_audit')
        self.assertEqual(self.state['next_training_index'], expected_count)
        self.assertEqual(sum(t['origin']=='fresh_R1_fit' for t in self.state['tasks'].values()), 9)
        self.assertTrue(all(t['worker_index'] in (0,1) for t in self.state['tasks'].values()))
        for task in self.state['tasks'].values():
            path = self.campaign/'trial_results'/(task['task_key']+'.json')
            result = search.read(path)
            result.update(best_epoch=1, epochs_completed=13, selection_sha256='selection-hash',
                          checkpoint_path=task['run_dir']+'/checkpoints/best.pt', checkpoint_sha256='checkpoint-hash',
                          run_fingerprint='run-fingerprint', history_sha256='history-hash',
                          selected_validation_loss=.9, best_train_loss=.5, early_stopping_monitor='train_loss',
                          selection_metric='validation_macro_f1', selection_mode='max')
            search.write(path, result)
        attempt = {'worker_index':0, 'attempt_id':'final-metadata-test'}
        self.state['finalizer'] = attempt
        search.write(self.campaign/'state.json', self.state)
        finalizer=finalizer or search
        with patch.object(finalizer, 'heartbeat'), patch.object(finalizer, 'audit_trial', side_effect=lambda task, plan:
                search.read(self.campaign/'trial_results'/(task['task_key']+'.json'))):
            finalizer.finalize(self.campaign, self.plan, attempt)
        selected, state = search.read(self.campaign/'selection.json'), search.read(self.campaign/'state.json')
        self.assertEqual(state['stage'], 'complete')
        self.assertEqual(selected['imported_R1_results'], 0)
        self.assertEqual(selected['fresh_R1_fits'], 9)
        self.assertEqual(selected['new_training_fits'], expected_count)
        self.assertEqual(selected['distinct_configuration_seed_results'], expected_count)
        self.assertEqual(selected['unique_configurations'], 36)
        self.assertEqual(selected['selected_seed_set'], [42,43,44])
        self.assertIsNone(selected['selected_seed'])
        self.assertEqual(selected['early_stopping']['monitor'], 'train_loss')
        self.assertEqual(selected['checkpoint_monitor']['monitor'], 'validation_macro_f1')
        for name, expected in state['artifacts_sha256'].items():
            self.assertEqual(search.sha(self.campaign/name), expected)
        report=(self.campaign/'RESULTS.md').read_text()
        self.assertIn('nine fresh R1 fits', report)
        self.assertNotIn('minimum-validation-loss', report)

    def test_fresh_ratio_inside_top2_finalizes42_new_results(self):
        self.check_fresh_finalization(True, 42)

    def test_fresh_ratio_outside_top2_finalizes44_new_results(self):
        self.check_fresh_finalization(False, 44)

    def test_hp_confirmation_pool_includes_all19_not_only_r3(self):
        original=self.initialize_r1()
        self.advance();self.advance()
        self.assertEqual(self.state['stage'],'r3_feedforward')
        outside=next(key for key in original if key not in self.state['stage_task_keys'])
        value=search.read(self.campaign/'trial_results'/(outside+'.json'))
        value['validation_macro_f1']=.999
        search.write(self.campaign/'trial_results'/(outside+'.json'),value)
        self.advance()
        self.assertIn(value['hyperparameters'],self.state['hp_finalists'])
        ranking=search.read(self.campaign/'stages/hp_all19_selection.json')['ranking']
        self.assertEqual(len(ranking),19)
        self.assertEqual(ranking[0]['task_key'],outside)

    def test_new_campaign_namespace_and_immutable_trial_config(self):
        hp=search.hp_value(.001,.01)
        first,_=search.add_task(self.campaign,self.plan,self.state,hp,search.RATIO,43)
        self.assertEqual(search.read(self.root/self.state['tasks'][first]['config_path'])['seeds'],[43])
        count=self.state['next_training_index']
        second,fresh=search.add_task(self.campaign,self.plan,self.state,hp,search.RATIO,43)
        self.assertFalse(fresh);self.assertEqual(first,second);self.assertEqual(count,self.state['next_training_index'])
        alternate=self.root/'hypersearch_bench/campaigns/alternate';alternate.mkdir()
        alternate_state={'tasks':{},'next_training_index':0}
        key,_=search.add_task(alternate,self.plan,alternate_state,hp,search.RATIO,43)
        self.assertNotEqual(self.state['tasks'][first]['run_dir'],alternate_state['tasks'][key]['run_dir'])
        path=self.root/self.state['tasks'][first]['config_path'];altered=search.read(path);altered['training']['lr']=99
        with self.assertRaises(ValueError):search.write(path,altered,frozen=True)

    def test_resume_lease_and_failure_reset_keep_other_worker_waiting(self):
        dead={'attempt_id':'dead','worker_index':0,'pid':9999999,'hostname':'old','job_id':'1','step_id':'2','status':'failed'}
        self.state.update(failure={'error':'old failure'},workers={'0':dead,'1':{**dead,'attempt_id':'peer','worker_index':1}},claims={'task':{**dead}})
        search.write(self.campaign/'state.json',self.state)
        attempt={**dead,'attempt_id':'new','pid':123,'hostname':'newhost'}
        with patch.object(search,'owner_alive',return_value=False):
            with self.assertRaises(ValueError):search.begin_worker(self.campaign,0,False,attempt)
            search.begin_worker(self.campaign,0,True,attempt)
        restored=search.read(self.campaign/'state.json')
        self.assertIsNone(restored['failure']);self.assertEqual(restored['workers']['1']['status'],'awaiting_resume')
        self.assertEqual(restored['claims'],{})
        with patch.object(search,'owner_alive',return_value=True):
            with self.assertRaises(ValueError):search.begin_worker(self.campaign,0,False,{**attempt,'attempt_id':'duplicate'})

    def make_auditable_trial(self):
        hp=search.hp_value(.001,.01)
        key,_=search.add_task(self.campaign,self.plan,self.state,hp,search.RATIO,43)
        task=self.state['tasks'][key]
        run=self.root/task['run_dir'];(run/'checkpoints').mkdir(parents=True)
        config=search.resolved_config(search.read(self.root/task['config_path']),43)
        search.write(run/'config.resolved.yaml',config)
        data={'manifest_sha256':'manifest','stats_id':'stats','split_hashes':{'train':'trainhash','validation':'valhash'},'patient_counts':{'train':12,'validation':3}}
        identity={'config':config,'sources':{},'data':data}
        (run/'checkpoints/best.pt').write_bytes(b'checkpoint bytes for metadata testing only')
        scores=[.5]+[.4]*12
        with (run/'history.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['epoch','validation_macro_f1','train_loss']);writer.writeheader()
            for i,value in enumerate(scores,1):writer.writerow({'epoch':i,'validation_macro_f1':value,'train_loss':1.})
        selected={'seed':43,'run_fingerprint':search.digest(identity),'test_access':False,'selection_data':'PTB-XL fold 9 only',
                  'best_epoch':1,'best_validation_macro_f1':.5,'epochs_completed':13,'best_checkpoint_sha256':search.sha(run/'checkpoints/best.pt')}
        manifest={'status':'training_completed','exit_code':0,'source_sha256':{},'data':data,'run_fingerprint':selected['run_fingerprint'],
                  'config_sha256':search.sha(run/'config.resolved.yaml'),'checkpoint_sha256':selected['best_checkpoint_sha256']}
        search.write(run/'selection.json',selected);search.write(run/'manifest.json',manifest)
        return task,run

    def test_audit_history_checkpoint_and_config_hash_rejection(self):
        task,run=self.make_auditable_trial()
        self.assertEqual(search.audit_trial(task,self.plan)['best_epoch'],1)
        selected=search.read(run/'selection.json');selected['best_epoch']=2;search.write(run/'selection.json',selected)
        with self.assertRaises(ValueError):search.audit_trial(task,self.plan)
        selected['best_epoch']=1;search.write(run/'selection.json',selected)
        (run/'checkpoints/best.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):search.audit_trial(task,self.plan)

    def make_training_loss_trial(self, losses, scores):
        self.enable_training_loss()
        task, run = self.make_auditable_trial()
        best = max(range(len(scores)), key=scores.__getitem__)
        validation_losses = [2.0-index*.001 for index in range(len(scores))]
        with (run/'history.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['epoch','validation_macro_f1','train_loss','validation_loss'])
            writer.writeheader()
            for index,(loss,score,val_loss) in enumerate(zip(losses,scores,validation_losses),1):
                writer.writerow({'epoch':index,'validation_macro_f1':score,'train_loss':loss,'validation_loss':val_loss})
        selected=search.read(run/'selection.json')
        selected.update(best_epoch=best+1, best_validation_macro_f1=scores[best], epochs_completed=len(scores),
                        selected_validation_macro_f1=scores[best], selected_validation_loss=validation_losses[best],
                        selection_metric='validation_macro_f1', selection_mode='max', best_train_loss=min(losses),
                        early_stopping={'monitor':'train_loss','mode':'min'},
                        checkpoint_monitor={'monitor':'validation_macro_f1','mode':'max'})
        search.write(run/'selection.json',selected)
        return task,run

    def test_training_loss_audit_tiny_decrease_resets_no_delta_threshold(self):
        losses=[1.0]*9+[.999999999]+[1.0]*12
        task,run=self.make_training_loss_trial(losses,[.9]+[.5]*(len(losses)-1))
        result=search.audit_trial(task,self.plan)
        self.assertEqual(result['epochs_completed'],22)
        self.assertEqual(result['best_epoch'],1)
        self.assertEqual(result['best_train_loss'],.999999999)
        self.assertEqual(result['selection_metric'],'validation_macro_f1')
        self.assertEqual(result['early_stopping_monitor'],'train_loss')

    def test_training_loss_audit_f1_and_validation_loss_cannot_reset_patience(self):
        scores=[.3+index*.01 for index in range(13)]
        task,run=self.make_training_loss_trial([1.0]*13,scores)
        result=search.audit_trial(task,self.plan)
        self.assertEqual(result['best_epoch'],13)
        self.assertEqual(result['epochs_completed'],13)
        # An extra epoch is invalid even if validation F1/loss keeps improving.
        with (run/'history.csv').open('a') as stream:
            stream.write('14,0.99,1.0,1.0\n')
        selected=search.read(run/'selection.json')
        selected.update(epochs_completed=14,best_epoch=14,best_validation_macro_f1=.99,
                        selected_validation_macro_f1=.99,selected_validation_loss=1.0)
        search.write(run/'selection.json',selected)
        with self.assertRaisesRegex(ValueError,'continued beyond early-stop'):
            search.audit_trial(task,self.plan)

    def test_training_loss_audit_checkpoint_tie_keeps_earlier_epoch(self):
        task,run=self.make_training_loss_trial([1.0]*13,[.5,.8,.8]+[.4]*10)
        self.assertEqual(search.audit_trial(task,self.plan)['best_epoch'],2)
        selected=search.read(run/'selection.json')
        selected.update(best_epoch=3,selected_validation_loss=1.998)
        search.write(run/'selection.json',selected)
        with self.assertRaisesRegex(ValueError,'earliest best'):
            search.audit_trial(task,self.plan)

    def test_training_loss_audit_maximum100_epochs_is_valid(self):
        task,run=self.make_training_loss_trial([2.0-i*.001 for i in range(100)], [.7]*100)
        result=search.audit_trial(task,self.plan)
        self.assertEqual(result['epochs_completed'],100)
        self.assertEqual(result['best_epoch'],1)

    def test_training_loss_audit_rejects_premature_stop(self):
        task,run=self.make_training_loss_trial([1.0]*12,[.7]*12)
        with self.assertRaisesRegex(ValueError,'stopped before'):
            search.audit_trial(task,self.plan)

    def test_training_loss_policy_rejects_delta_and_validation_loss_stopping(self):
        self.enable_training_loss()
        self.assertTrue(search.train_loss_stopping(self.base))
        for key in ('min_delta','delta_loss'):
            changed=copy.deepcopy(self.base);changed['training'][key]=0
            with self.assertRaisesRegex(ValueError,'without min_delta or delta_loss'):
                search.train_loss_stopping(changed)
        for field in ('early_stopping','checkpoint_monitor'):
            changed=copy.deepcopy(self.base);changed['training'][field]={'monitor':'validation_loss','mode':'min'}
            with self.assertRaises(ValueError):search.train_loss_stopping(changed)

    def test_frozen_original_reference_evidence_is_enforced(self):
        task,run=self.make_auditable_trial()
        initial=search.audit_trial(task,self.plan)
        fields=('selection_sha256','checkpoint_sha256','run_fingerprint','best_epoch','epochs_completed','validation_macro_f1')
        task['reference_evidence']={key:initial[key] for key in fields}
        search.audit_trial(task,self.plan)
        task['reference_evidence']['selection_sha256']='wrong frozen reference'
        with self.assertRaisesRegex(ValueError,'frozen evidence'):
            search.audit_trial(task,self.plan)

    def test_stale_heartbeat_fails_even_when_slurm_step_still_alive(self):
        stale=(search.dt.datetime.now(search.dt.timezone.utc)-search.dt.timedelta(seconds=181)).isoformat()
        self.state['workers']={'1':{'status':'running','heartbeat_at_utc':stale,'attempt_id':'peer'}}
        search.write(self.campaign/'state.json',self.state)
        with patch.object(search,'owner_alive',return_value=True):
            with self.assertRaisesRegex(ValueError,'180 seconds'):
                search.monitor_peers(self.campaign,0)
        self.state['workers']['1']['heartbeat_at_utc']=search.now()
        search.write(self.campaign/'state.json',self.state)
        search.monitor_peers(self.campaign,0)

    def test_peer_failure_stops_active_child_and_preserves_attempt(self):
        hp=search.hp_value(.001,.01)
        key,_=search.add_task(self.campaign,self.plan,self.state,hp,search.RATIO,43)
        task=self.state['tasks'][key]
        attempt={'attempt_id':'failure_test','job_id':'12','step_id':'3','worker_index':0}
        process=SimpleNamespace(poll=lambda:None,returncode=None,pid=123)
        plan={**self.plan,'data_dir':str(self.root/'data')}
        with patch.object(search.subprocess,'Popen',return_value=process) as launch, \
             patch.object(search,'monitor_peers',side_effect=ValueError('peer vanished')) as peer, \
             patch.object(search,'stop_process') as stop:
            with self.assertRaisesRegex(ValueError,'peer vanished'):
                search.train_task(self.campaign,plan,task,0,attempt,1)
            stop.assert_called_once_with(process)
            peer.assert_called_once()
            command=launch.call_args[0][0]
            self.assertIn('train',command)
            self.assertNotIn('--evaluate-after',command)
            self.assertNotIn('--label-dir',command)
        saved=search.read(self.campaign/'attempts'/key/'failure_test/attempt.json')
        self.assertEqual(saved['status'],'failed')
        self.assertIn('peer vanished',saved['error'])

    def test_prepare_then_load_real_json_roundtrip(self):
        # Real prepare/load paths with tiny source fixtures, without importing any training libraries.
        fixture_script=self.root/'hypersearch_bench/sequential_search.py';fixture_script.parent.mkdir(exist_ok=True)
        fixture_script.write_text('# fixture orchestrator\n');fixture_script.with_suffix('.slurm').write_text('#!/bin/bash\n')
        base_path=self.root/'model/configs/main_v2.yaml';search.write(base_path,self.base)
        r1_dir=self.root/'hypersearch_bench/campaigns/r1';r1_dir.mkdir()
        source=self.root/'model/train.py';source.write_text('# frozen trainer\n')
        sources={'model/train.py':search.sha(source)}
        candidates=[]
        for lr,wd in __import__('itertools').product(search.LRS,search.DECAYS):
            cfg=copy.deepcopy(self.base);cfg['training'].update(lr=lr,weight_decay=wd)
            path=r1_dir/'configs'/('%s_%s.yaml'%(lr,wd));search.write(path,cfg)
            candidates.append({'candidate_id':str(len(candidates)),'lr':lr,'weight_decay':wd,'seed':42,
                'config_path':search.rel(path),'config_sha256':search.sha(path),'run_dir':'model/runs/r1_'+str(len(candidates)),
                'origin':'reused_reference' if (lr,wd)==(.001,.01) else 'new_fit'})
        r1={'architecture':self.base['architecture'],'data':self.base['data'],
            'fixed_training':{k:v for k,v in self.base['training'].items() if k not in ('lr','weight_decay')},
            'data_dir':str(self.root/'data'),'candidates':candidates,'training_sources':sources}
        search.write(r1_dir/'plan.json',r1)
        target=self.root/'hypersearch_bench/campaigns/prepared';target.mkdir();(target/'README.md').write_text('existing notes\n')
        args=SimpleNamespace(r1_campaign=r1_dir,data_dir=self.root/'data')
        with patch.object(search,'__file__',str(fixture_script)),patch.object(search,'static_training_sources',return_value=sources):
            search.prepare(args,target)
            plan=search.load_plan(target)
        self.assertEqual(plan['protocol'],search.protocol())
        self.assertEqual(len(search.read(target/'state.json')['tasks']),9)
        self.assertEqual(search.read(target/'state.json')['next_training_index'],0)
        self.assertEqual((target/'README.md').read_text(),'existing notes\n')
        source.write_text('# mutated trainer\n')
        with self.assertRaises(ValueError):search.load_plan(target)

    def test_prepare_fresh_r1_uses_explicit_base_and_no_external_dependency(self):
        self.enable_training_loss(fresh=True)
        fixture_script=self.root/'hypersearch_bench/sequential_search.py'
        fixture_script.write_text('# fixture orchestrator\n')
        fixture_script.with_suffix('.slurm').write_text('#!/bin/bash\n')
        base_path=self.root/'model/configs/main_v2_train_loss_earlystop.yaml'
        search.write(base_path,self.base)
        source=self.root/'model/train.py';source.write_text('# frozen trainer\n')
        sources={'model/train.py':search.sha(source)}
        target=self.root/'hypersearch_bench/campaigns/fresh';target.mkdir()
        (target/'README.md').write_text('existing notes\n')
        args=SimpleNamespace(fresh_r1=True,base_config=base_path,r1_campaign=None,data_dir=self.root/'data')
        with patch.object(search,'__file__',str(fixture_script)),patch.object(search,'static_training_sources',return_value=sources):
            search.prepare(args,target)
            plan=search.load_plan(target)
        state=search.read(target/'state.json')
        self.assertEqual(plan['protocol'],search.protocol(fresh_r1=True,train_loss_stop=True))
        self.assertTrue(plan['fresh_r1'])
        self.assertNotIn('r1_plan',plan)
        self.assertEqual(plan['r1_candidates'],[])
        self.assertFalse((target/'r1_plan.snapshot.json').exists())
        self.assertEqual(plan['base_config_path'],search.rel(base_path))
        self.assertEqual(state['stage'],'r1_fresh')
        self.assertEqual(state['next_training_index'],9)
        self.assertEqual(len(state['tasks']),9)
        self.assertEqual(sorted(task['training_index'] for task in state['tasks'].values()),list(range(9)))
        self.assertEqual(sum(task['worker_index']==0 for task in state['tasks'].values()),5)
        self.assertEqual(sum(task['worker_index']==1 for task in state['tasks'].values()),4)
        for task in state['tasks'].values():
            config=search.read(self.root/task['config_path'])
            self.assertEqual(task['origin'],'fresh_R1_fit')
            self.assertTrue(search.train_loss_stopping(config))
            self.assertNotIn('min_delta',config['training'])
            self.assertIn('main_v2_trainloss_v1_',task['run_dir'])
        stage=search.read(target/'stages/r1_fresh_plan.json')
        self.assertEqual(len(stage['new_task_keys']),9)
        self.assertEqual((target/'README.md').read_text(),'existing notes\n')
        with patch.object(search,'read',side_effect=AssertionError('Fresh mode may not read external R1')):
            search.import_completed(target,plan)
        args.r1_campaign=self.root/'missing_old_campaign'
        with self.assertRaisesRegex(ValueError,'exactly one'):
            search.prepare(args,self.root/'hypersearch_bench/campaigns/invalid')
        source.write_text('# changed trainer after prepare\n')
        with self.assertRaisesRegex(ValueError,'Frozen source changed'):
            search.load_plan(target)

    def helper_attempt(self):
        return {'attempt_id':'helper2','worker_index':2,'job_id':'helperjob','step_id':'1',
                'hostname':'helpernode','runtime_extension_sha256':'pinned-extension'}

    def load_frozen_scheduler(self):
        if not FROZEN_SOURCE.is_file():
            self.skipTest('Campaign frozen scheduler is required for mixed-version compatibility check')
        spec=importlib.util.spec_from_file_location('frozen_scheduler_compatibility',FROZEN_SOURCE)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        old.ROOT=self.root
        return old

    def test_helper_and_frozen_workers_share_claims_without_changing_tasks(self):
        old=self.load_frozen_scheduler()
        self.initialize_r1(fresh=True)
        for path in (self.campaign/'trial_results').glob('*.json'):path.unlink()
        before=copy.deepcopy(self.state['tasks'])
        search.write(self.campaign/'state.json',self.state)
        a0={'worker_index':0,'attempt_id':'old0'};a1={'worker_index':1,'attempt_id':'old1'}
        _,t0=old.claim_next(self.campaign,self.plan,0,a0)
        _,t2=search.claim_next(self.campaign,self.plan,2,self.helper_attempt())
        _,t1=old.claim_next(self.campaign,self.plan,1,a1)
        _,t0b=old.claim_next(self.campaign,self.plan,0,a0)
        self.assertEqual(len({t['task_key'] for t in (t0,t2,t1,t0b)}),4)
        state=search.read(self.campaign/'state.json')
        self.assertEqual(state['tasks'],before)
        record=state['execution_assignments'][t2['task_key']][0]
        self.assertEqual(record['executor_worker_index'],2)
        self.assertEqual(record['frozen_worker_index'],t2['worker_index'])
        self.assertEqual(record['frozen_task_sha256'],search.digest(t2))

    def mixed_claim_processes(self, indices):
        self.load_frozen_scheduler()
        self.initialize_r1(fresh=True)
        for path in (self.campaign/'trial_results').glob('*.json'):path.unlink()
        original=copy.deepcopy(self.state['tasks'])
        search.write(self.campaign/'state.json',self.state)
        child=r'''
import importlib.util,json,pathlib,sys,time
source,root,campaign,index=sys.argv[1:];index=int(index)
spec=importlib.util.spec_from_file_location('mixed_version',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.ROOT=pathlib.Path(root);campaign=pathlib.Path(campaign)
plan=module.read(campaign/'plan.json')
attempt={'worker_index':index,'attempt_id':'concurrent'+str(index),'runtime_extension_sha256':'test-pinned'}
(campaign/('claim_ready_'+str(index))).write_text('ready')
deadline=time.monotonic()+10
while not (campaign/'claim_start').exists():
 if time.monotonic()>deadline:raise TimeoutError('claim barrier')
 time.sleep(.005)
claimed=[]
while True:
 action,task=module.claim_next(campaign,plan,index,attempt)
 if action!='train':break
 claimed.append(task['task_key']);time.sleep(.003)
print(json.dumps(claimed))
'''
        def source_for(index):
            return FROZEN_SOURCE if index < 2 else (HELPER2_SOURCE if index == 2 else SOURCE)
        processes=[subprocess.Popen([sys.executable,'-c',child,str(source_for(i)),
                    str(self.root),str(self.campaign),str(i)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in indices]
        try:
            deadline=time.monotonic()+10
            while not all((self.campaign/('claim_ready_'+str(i))).exists() for i in indices):
                self.assertLess(time.monotonic(),deadline)
                time.sleep(.005)
            (self.campaign/'claim_start').write_text('go')
            claimed=[]
            for process in processes:
                stdout,stderr=process.communicate(timeout=10)
                self.assertEqual(process.returncode,0,stderr)
                claimed.extend(json.loads(stdout))
            self.assertEqual(len(claimed),9)
            self.assertEqual(len(set(claimed)),9)
            self.assertEqual(search.read(self.campaign/'state.json')['tasks'],original)
        finally:
            for process in processes:
                if process.poll() is None:process.kill()
                process.communicate()

    def test_frozen_and_helper_processes_claim_concurrently_without_duplicates(self):
        self.mixed_claim_processes((0,1,2))

    def test_six_mixed_version_processes_claim_without_duplicate_or_task_change(self):
        self.mixed_claim_processes((0,1,2,3,4,5))

    def test_helper_skips_current_execution_even_without_claim(self):
        self.initialize_r1(fresh=True)
        for path in (self.campaign/'trial_results').glob('*.json'):path.unlink()
        first=self.state['stage_task_keys'][0]
        self.state['workers']['0']={'status':'running','current_task':first}
        search.write(self.campaign/'state.json',self.state)
        action,task=search.claim_next(self.campaign,self.plan,2,self.helper_attempt())
        self.assertEqual(action,'train')
        self.assertNotEqual(task['task_key'],first)

    def test_helper_result_is_identical_to_frozen_audit_and_commit(self):
        old=self.load_frozen_scheduler()
        task,run=self.make_training_loss_trial([1.0]*13,[.5,.8]+[.4]*11)
        self.state['stage_task_keys']=[task['task_key']]
        self.state['stage_plan_sha256']='test-stage'
        search.write(self.campaign/'state.json',self.state)
        _,claimed=search.claim_next(self.campaign,self.plan,2,self.helper_attempt())
        result=search.audit_trial(claimed,self.plan)
        self.assertEqual(result,old.audit_trial(task,self.plan))
        search.commit_result(self.campaign,claimed,result)
        self.assertEqual(search.read(self.campaign/'trial_results'/(task['task_key']+'.json')),old.audit_trial(task,self.plan))
        self.assertEqual(search.read(self.campaign/'state.json')['tasks'][task['task_key']],task)
        self.assertNotEqual(task['worker_index'],2)

    def test_frozen_and_helper_stage_transitions_are_identical(self):
        old=self.load_frozen_scheduler()
        self.initialize_r1(fresh=True)
        original=copy.deepcopy(self.state)
        old_state=copy.deepcopy(original);old.advance(self.campaign,self.plan,old_state)
        new_state=copy.deepcopy(original);search.advance(self.campaign,self.plan,new_state)
        old_state.pop('updated_at_utc',None);new_state.pop('updated_at_utc',None)
        self.assertEqual(old_state,new_state)

    def test_frozen_finalizer_accepts_helper_compatible_fresh_results(self):
        self.check_fresh_finalization(False,44,finalizer=self.load_frozen_scheduler())

    def test_runtime_extension_pins_manifest_snapshots_canonical_and_owners(self):
        self.enable_training_loss(fresh=True)
        self.plan['r1_candidates']=[]
        sources={}
        for name in search.RUNTIME_FILES:
            p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# unchanged canonical '+name+'\n')
            sources[name]=search.sha(p)
        self.plan['frozen_sources']=sources
        search.write(self.campaign/'plan.json',self.plan)
        self.state['plan_sha256']=search.sha(self.campaign/'plan.json')
        self.state['workers']={'0':{'attempt_id':'old0'},'1':{'attempt_id':'old1'}}
        search.write(self.campaign/'state.json',self.state)
        directory=self.campaign/'runtime_extensions/worker2_v1';directory.mkdir(parents=True)
        program=directory/'sequential_search.py';program.write_text('# pinned helper source\n')
        wrapper=program.with_suffix('.slurm');wrapper.write_text('# pinned helper wrapper\n')
        manifest=directory/'runtime_extension.json'
        value={'schema_version':1,'plan_sha256':self.state['plan_sha256'],'allowed_worker_indices':[2],
               'execution_policy':search.EXTENSION_POLICY,'canonical_sources':sources,
               'scheduler_source':search.rel(program),'scheduler_wrapper':search.rel(wrapper),
               'extension_sources':{search.rel(p):search.sha(p) for p in (program,wrapper)},
               'original_worker_attempt_ids':{'0':'old0','1':'old1'}}
        search.write(manifest,value)
        environment={'ECG_RUNTIME_EXTENSION':str(manifest),'ECG_RUNTIME_EXTENSION_SHA256':search.sha(manifest)}
        with patch.dict(os.environ,environment),patch.object(search,'__file__',str(program)):
            self.assertEqual(search.load_plan(self.campaign),self.plan)
            for path,reason in ((manifest,'manifest changed'),(program,'source changed'),(wrapper,'source changed'),
                                (self.root/search.RUNTIME_FILES[0],'Frozen source changed')):
                original=path.read_bytes();path.write_bytes(original+b'\n# changed\n')
                with self.assertRaisesRegex(ValueError,reason):search.load_plan(self.campaign)
                path.write_bytes(original)
            changed=copy.deepcopy(self.state);changed['workers']['0']['attempt_id']='replacement0'
            search.write(self.campaign/'state.json',changed)
            with self.assertRaisesRegex(ValueError,'Original worker ownership changed'):search.load_plan(self.campaign)

    def shared_placement_fixture(self):
        state=copy.deepcopy(self.state)
        state['workers']={str(i):{'worker_index':i,'attempt_id':'old'+str(i),'status':'running',
                                 'job_id':str(100+i),'step_id':str(10+i),'hostname':'node'+str(i),
                                 'pid':os.getpid(),'child_pid':os.getpid()} for i in (0,1,2)}
        extension={'schema_version':2,'allowed_worker_indices':[3,4,5],'max_workers_per_allocation':2,
                   'placements':{str(i+3):{'job_id':str(100+i),'hostname':'node'+str(i),
                          'co_worker_index':i,'co_worker_step_id':str(10+i),'cpu_threads_per_worker':8,
                          'cpu_policy':'shared_os_scheduling_8_threads_each'} for i in (0,1,2)}}
        return extension,state

    def test_shared_placement_allows_only_designated_existing_and_current_steps(self):
        extension,state=self.shared_placement_fixture()
        active='100.10|ecg_v2_full_search|node0'
        search.check_shared_placement(extension,state,3,'100','node0',active)
        search.check_shared_placement(extension,state,3,'100','node0',active+'\n100.20|ecg_v2_full_search|node0',current_step='20')
        cases=[('101','node0',active),('100','node1',active),
               ('100','node0',active+'\n100.30|unrelated_task|node0'),
               ('100','node0','100.10|other_name|node0'),('100','node0','')]
        for job,node,steps in cases:
            with self.subTest(job=job,node=node,steps=steps):
                with self.assertRaises(ValueError):search.check_shared_placement(extension,state,3,job,node,steps)

    def test_shared_placement_rejects_duplicate_helper_and_third_worker(self):
        extension,state=self.shared_placement_fixture()
        for index,job,node in ((3,'100','node0'),(5,'100','node0'),(5,'999','node0')):
            changed=copy.deepcopy(state)
            changed['workers'][str(index)]={'status':'running','job_id':job,'hostname':node}
            with self.subTest(index=index,job=job,node=node):
                with self.assertRaises(ValueError):search.check_shared_placement(extension,changed,3,'100','node0')

    def test_shared_affinity_observation_keeps_site_full32_core_mask(self):
        extension,state=self.shared_placement_fixture()
        with patch.object(search.os,'sched_getaffinity',return_value=set(range(32)),create=True):
            # The site leaves both eight-thread jobs eligible for all32cores.
            # Overlapping affinity is deliberate and must not be rebound/rejected.
            search.check_shared_placement(extension,state,3,'100','node0',check_affinity=True)

    def test_shared_registration_rechecks_slot_under_metadata_lock(self):
        extension,state=self.shared_placement_fixture()
        state['workers']['5']={'status':'running','attempt_id':'unexpected','worker_index':5,
                              'job_id':'100','hostname':'node0','pid':os.getpid()}
        search.write(self.campaign/'state.json',state)
        attempt={'worker_index':3,'attempt_id':'new3','job_id':'100','hostname':'node0','pid':os.getpid()}
        with patch.object(search,'owner_alive',return_value=True),patch.object(search,'check_runtime_extension',return_value=extension):
            with self.assertRaisesRegex(ValueError,'second or unrelated'):
                search.begin_worker(self.campaign,3,False,attempt)
        self.assertNotIn('3',search.read(self.campaign/'state.json')['workers'])

    def make_shared_runtime_fixture(self):
        self.enable_training_loss(fresh=True)
        extension,state=self.shared_placement_fixture()
        self.plan['r1_candidates']=[]
        sources={}
        for name in (*search.RUNTIME_FILES,'model/train.py','model/train.slurm','model/common/protocol.py',
                     'model/architectures/main_model_v2.py','model/architectures/main_model_v2_search.py'):
            p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# frozen '+name+'\n')
            sources[name]=search.sha(p)
        self.plan['frozen_sources']=sources
        search.write(self.campaign/'plan.json',self.plan)
        state['plan_sha256']=search.sha(self.campaign/'plan.json')
        previous=self.campaign/'runtime_extensions/worker2_v1'
        previous.mkdir(parents=True)
        prior_source=previous/'sequential_search.py';prior_source.write_text('# old helper2 unchanged\n')
        prior_manifest=previous/'runtime_extension.json'
        search.write(prior_manifest,{'extension_sources':{search.rel(prior_source):search.sha(prior_source)}})
        state['workers']['2']['runtime_extension_sha256']=search.sha(prior_manifest)
        search.write(self.campaign/'state.json',state)
        directory=self.campaign/'runtime_extensions/workers345_v1';directory.mkdir()
        program=directory/'sequential_search.py';program.write_bytes(SOURCE.read_bytes())
        wrapper=program.with_suffix('.slurm');wrapper.write_bytes(SOURCE.with_suffix('.slurm').read_bytes())
        extension.update(plan_sha256=state['plan_sha256'],execution_policy=search.EXTENSION_POLICY,
                         canonical_sources={name:sources[name] for name in search.RUNTIME_FILES},
                         scheduler_source=search.rel(program),scheduler_wrapper=search.rel(wrapper),
                         extension_sources={search.rel(p):search.sha(p) for p in (program,wrapper)},
                         original_worker_attempt_ids={key:owner['attempt_id'] for key,owner in state['workers'].items()},
                         prior_runtime_extensions={search.rel(prior_manifest):search.sha(prior_manifest)})
        manifest=directory/'runtime_extension.json';search.write(manifest,extension)
        env={'ECG_PROJECT_ROOT':str(self.root),'ECG_PYTHON':sys.executable,'ECG_SCHEDULER_SOURCE':str(program),
             'ECG_RUNTIME_EXTENSION':str(manifest),'ECG_RUNTIME_EXTENSION_SHA256':search.sha(manifest),
             'ECG_SHARED_ALLOCATION':'1'}
        return program,wrapper,manifest,extension,state,env

    def test_shared_extension_pins_prior_helper_and_unique_placements(self):
        program,wrapper,manifest,extension,state,env=self.make_shared_runtime_fixture()
        with patch.dict(os.environ,env),patch.object(search,'__file__',str(program)):
            self.assertEqual(search.load_plan(self.campaign),self.plan)
            prior=self.root/next(iter(extension['prior_runtime_extensions']))
            original=prior.read_bytes();prior.write_bytes(original+b'\n')
            with self.assertRaisesRegex(ValueError,'worker2 runtime extension changed'):search.load_plan(self.campaign)
            prior.write_bytes(original)
            bad=copy.deepcopy(extension);bad['placements']['4']['job_id']='100'
            search.write(manifest,bad)
            with patch.dict(os.environ,{'ECG_RUNTIME_EXTENSION_SHA256':search.sha(manifest)}):
                with self.assertRaisesRegex(ValueError,'one new helper'):search.load_plan(self.campaign)

    def test_shared_wrapper_overlap_slot_lock_and_unrelated_step_rejection(self):
        program,wrapper,manifest,extension,state,env=self.make_shared_runtime_fixture()
        binary=self.root/'mockbin';binary.mkdir()
        mocks={
            'squeue': '#!/bin/bash\ncase "$*" in *--steps*) printf "%s\\n" "${TEST_ACTIVE_STEPS:-100.10|ecg_v2_full_search|node0}";; *%T*) echo RUNNING;; *%N*) echo node0;; esac\n',
            'flock':'#!/bin/bash\nexit 0\n',
            'sha256sum':'#!/bin/bash\nexit 0\n',
            'srun':'#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_SRUN_ARGUMENTS"\nexit 0\n'}
        for name,body in mocks.items():
            p=binary/name;p.write_text(body);p.chmod(0o755)
        capture=self.root/'srun_arguments.txt'
        environment={**os.environ,**env,'PATH':str(binary)+os.pathsep+os.environ['PATH'],
                     'TEST_SRUN_ARGUMENTS':str(capture),'PYTHONDONTWRITEBYTECODE':'1'}
        command=['bash',str(wrapper),'--launch-on-allocation','100','worker','--campaign',str(self.campaign),'--worker-index','3']
        result=subprocess.run(command,env=environment,capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        arguments=capture.read_text().splitlines()
        self.assertIn('--overlap',arguments);self.assertIn('--cpus-per-task=8',arguments)
        self.assertIn(str(wrapper),arguments)
        self.assertTrue((self.root/'model/logs/allocation_100_worker_3.lock').is_file())
        self.assertFalse((self.root/'model/logs/allocation_100.lock').exists())
        capture.unlink()
        environment['TEST_ACTIVE_STEPS']='100.10|ecg_v2_full_search|node0\n100.99|other_job|node0'
        rejected=subprocess.run(command,env=environment,capture_output=True,text=True,timeout=15)
        self.assertNotEqual(rejected.returncode,0)
        self.assertFalse(capture.exists())
        self.assertIn('Unrelated or duplicate step',rejected.stdout+rejected.stderr)


class NativeSixSearchTests(unittest.TestCase):
    setUp = SequentialSearchTests.setUp
    tearDown = SequentialSearchTests.tearDown
    fill_results = SequentialSearchTests.fill_results
    advance = SequentialSearchTests.advance
    make_auditable_trial = SequentialSearchTests.make_auditable_trial

    def enable_native(self):
        self.base['training'].pop('min_delta', None)
        self.base['training'].update(threads=8, early_stopping={'monitor':'validation_macro_f1','mode':'max'},
                                    checkpoint_monitor={'monitor':'validation_macro_f1','mode':'max'})
        self.base['epoch_loss_diagnostics'] = {'enabled':True,'train_eval':True,'test_split':'test','purpose':'observation_only'}
        placements = {str(i):{'job_id':str(100 + i % 3), 'hostname':'node' + str(i % 3)} for i in range(6)}
        self.plan.update(fresh_r1=True, native_six_workers=True, training_protocol_id='main_v2_strict_valf1_search_v1',
                         worker_placements=search.normalize_placements(placements), r1_candidates=[],
                         protocol=search.protocol(True, False, True))
        self.plan['worker_placements_sha256'] = search.digest(self.plan['worker_placements'])
        self.state['stage'] = 'r1_fresh'
        search.write(self.campaign/'plan.json',self.plan)
        self.state['plan_sha256'] = search.sha(self.campaign/'plan.json')
        search.write(self.campaign/'state.json',self.state)

    def initialize_native(self):
        self.enable_native()
        specs = [(search.hp_value(lr,wd),search.RATIO,42) for lr in search.LRS for wd in search.DECAYS]
        search.create_stage(self.campaign,self.plan,self.state,'r1_fresh',specs,expected_new=9)
        self.fill_results()
        search.write(self.campaign/'state.json',self.state)

    def register(self, index):
        place = self.plan['worker_placements'][str(index)]
        token = ('token_' + str(index) + '_') * 4
        receipt = search.native_launch_check(self.campaign,self.plan,index,place['job_id'],place['hostname'],'',token=token,reserve=True)
        search.native_launch_check(self.campaign,self.plan,index,place['job_id'],place['hostname'],'',token=token,dispatch=True)
        attempt = {'worker_index':index,'attempt_id':'native'+str(index),'job_id':place['job_id'],
                   'hostname':place['hostname'],'step_id':str(index+10),'launch_token':token,'pid':123,
                   'status':'running','heartbeat_at_utc':search.now()}
        with patch.object(search,'owner_alive',return_value=False):
            search.begin_worker(self.campaign,index,False,attempt)
        self.state = search.read(self.campaign/'state.json')
        return attempt, receipt

    def auditable_f1(self, scores=None):
        self.enable_native()
        task,run=self.make_auditable_trial()
        scores = scores or ([.1,.5,.3,.4,.6] + [.5]*12)
        best=-1.;chosen=0;bad=0;rows=[]
        for i,f1 in enumerate(scores,1):
            if f1>best:best=f1;chosen=i;bad=0
            else:bad+=1
            rows.append({'epoch':i,'validation_macro_f1':f1,'train_loss':3-i/100,
                         'train_eval_loss':2-i/100,'validation_loss':4-i/100,'test_loss':5-i/100,
                         'best_f1':best,'best_validation_macro_f1':best,'best_epoch':chosen,'bad_epochs':bad})
        with (run/'history.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        manifest=search.read(run/'manifest.json');selected=search.read(run/'selection.json')
        diagnostics={**self.base['epoch_loss_diagnostics'],'test_used_for_selection':False,'test_used_for_early_stopping':False}
        manifest['epoch_loss_diagnostics']=diagnostics
        manifest['data']['test_access_before_selection']='PTB test observed each epoch only'
        identity={'config':search.read(run/'config.resolved.yaml'),'sources':{},'data':manifest['data']}
        manifest['run_fingerprint']=search.digest(identity)
        selected.update(run_fingerprint=manifest['run_fingerprint'], test_access=True,test_used_for_selection=False,
                        test_used_for_early_stopping=False,epoch_loss_diagnostics=diagnostics,
                        best_epoch=chosen,best_validation_macro_f1=best,selected_validation_macro_f1=best,
                        selected_validation_loss=rows[chosen-1]['validation_loss'],epochs_completed=len(rows),
                        best_train_loss=min(row['train_loss'] for row in rows),stopping_reason='patience' if bad==12 else 'epoch_limit',
                        early_stopping=self.base['training']['early_stopping'],checkpoint_monitor=self.base['training']['checkpoint_monitor'],
                        selection_metric='validation_macro_f1',selection_mode='max',final_model_restored_from_best=True,
                        restore_final_best_epoch=chosen,restore_final_best_checkpoint_sha256=selected['best_checkpoint_sha256'])
        search.write(run/'manifest.json',manifest);search.write(run/'selection.json',selected)
        return task,run,rows

    def test_strict_f1_audit_replays_global_best_and_three_observational_losses(self):
        task,run,rows=self.auditable_f1()
        result=search.audit_trial(task,self.plan)
        self.assertEqual((result['best_epoch'],result['epochs_completed'],result['final_bad_epochs']),(5,17,12))
        self.assertTrue(result['test_loss_observed_each_epoch'])
        self.assertEqual(result['early_stopping_monitor'],'validation_macro_f1')
        # All three losses decrease throughout; they cannot reset the F1 counter.
        self.assertLess(rows[-1]['test_loss'], rows[0]['test_loss'])
        selected=search.read(run/'selection.json');selected['restore_final_best_epoch']=17
        search.write(run/'selection.json',selected)
        with self.assertRaisesRegex(ValueError,'restored'):search.audit_trial(task,self.plan)

    def test_strict_f1_audit_requires_loss_columns_and_declared_observations(self):
        task,run,rows=self.auditable_f1()
        with (run/'history.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=[k for k in rows[0] if k!='test_loss'],extrasaction='ignore')
            writer.writeheader();writer.writerows(rows)
        with self.assertRaisesRegex(ValueError,'per-epoch loss'):search.audit_trial(task,self.plan)
        selected=search.read(run/'selection.json');selected['test_used_for_selection']=True
        search.write(run/'selection.json',selected)
        with self.assertRaisesRegex(ValueError,'never select'):search.audit_trial(task,self.plan)

    def test_strict_f1_audit_rejects_premature_stop_accepts_tiny_increase_and_max100(self):
        import math
        scores=[.5]*12+[math.nextafter(.5,1.)]+[.5]*12
        task,run,_=self.auditable_f1(scores)
        self.assertEqual(search.audit_trial(task,self.plan)['best_epoch'],13)
        # In a separate fixture epoch100 may end before twelve bad epochs.
        self.tearDown();self.setUp()
        task,run,_=self.auditable_f1([min(i,99)/100 for i in range(1,101)])
        result=search.audit_trial(task,self.plan)
        self.assertEqual((result['best_epoch'],result['final_bad_epochs']),(99,1))
        self.tearDown();self.setUp()
        task,run,_=self.auditable_f1([.5]+[.4]*11)
        with self.assertRaisesRegex(ValueError,'before its fixed'):search.audit_trial(task,self.plan)

    def test_native_prepare_fresh_source_bound_roundtrip_and_six_slots(self):
        self.enable_native()
        program=self.root/'hypersearch_bench/sequential_search.py';program.write_text('# fixture scheduler\n')
        program.with_suffix('.slurm').write_text('#!/bin/bash\n')
        base=self.root/'model/configs/native.yaml';search.write(base,self.base)
        trainer=self.root/'model/train.py';trainer.write_text('# frozen trainer\n')
        placements=self.root/'placements.json';search.write(placements,self.plan['worker_placements'])
        target=self.root/'hypersearch_bench/campaigns/native_fresh';target.mkdir()
        args=SimpleNamespace(fresh_r1=True,base_config=base,r1_campaign=None,data_dir=self.root/'data',worker_placements=placements)
        with patch.object(search,'__file__',str(program)),patch.object(search,'static_training_sources',return_value={'model/train.py':search.sha(trainer)}):
            search.prepare(args,target);plan=search.load_plan(target)
        state=search.read(target/'state.json')
        self.assertTrue(plan['native_six_workers']);self.assertEqual(plan['protocol'],search.protocol(True,False,True))
        self.assertEqual(len(state['tasks']),9);self.assertEqual({task['worker_index'] for task in state['tasks'].values()},set(range(6)))
        self.assertEqual(plan['worker_placements'],self.plan['worker_placements'])
        for task in state['tasks'].values():
            config=search.read(self.root/task['config_path'])
            self.assertTrue(search.strict_f1_stopping(config));self.assertIn('main_v2_valf1_v1_',task['run_dir'])
            self.assertEqual(config['epoch_loss_diagnostics'],self.base['epoch_loss_diagnostics'])
        self.assertNotIn('r1_plan',plan)

    def test_native_ranking_ties_use_task_key_and_ignores_test_diagnostics(self):
        rows=[{'task_key':'b','validation_macro_f1':.5,'test_loss':0.01},
              {'task_key':'a','validation_macro_f1':.5,'test_loss':100.},
              {'task_key':'c','validation_macro_f1':.6,'test_loss':999.}]
        self.assertEqual([r['task_key'] for r in search.rank_runs(rows)],['c','a','b'])

    def test_native_hp_seed_expansion_selects_single_run_not_group_average(self):
        self.initialize_native()
        for _ in range(3):self.advance()
        self.assertEqual(self.state['stage'],'hp_confirmation')
        hp0,hp1=self.state['hp_finalists']
        for key in self.state['stage_task_keys']:
            row=search.read(self.campaign/'trial_results'/(key+'.json'))
            row['validation_macro_f1']=(.9 if row['seed']==42 else .1) if row['hyperparameters']==hp0 else .7
            search.write(self.campaign/'trial_results'/(key+'.json'),row)
        self.advance()
        self.assertEqual(self.state['selected_hp'],hp0)
        chosen=search.read(self.campaign/'stages/hp_confirmation_selection.json')
        self.assertEqual(chosen['selected_seed'],42)
        self.assertNotIn('mean_validation_macro_f1',search.canonical(chosen))

    def native_finalization(self, ratio_inside):
        self.initialize_native()
        for _ in range(4):self.advance()
        keys=self.state['stage_task_keys'];ratio=search.task_key(self.state['selected_hp'],search.RATIO,42)
        other=[key for key in keys if key!=ratio]
        for key in keys:
            row=search.read(self.campaign/'trial_results'/(key+'.json'))
            row['validation_macro_f1']=.2
            if key==ratio:row['validation_macro_f1']=.9 if ratio_inside else .5
            if key==other[0]:row['validation_macro_f1']=.95
            if key==other[1]:row['validation_macro_f1']=.8
            search.write(self.campaign/'trial_results'/(key+'.json'),row)
        self.advance()
        expected=42 if ratio_inside else 44
        self.assertEqual(len(self.state['tasks']),expected)
        for task in self.state['tasks'].values():
            path=self.campaign/'trial_results'/(task['task_key']+'.json');row=search.read(path)
            row.update(best_epoch=1,epochs_completed=13,selection_sha256='selection',checkpoint_path='best.pt',
                       checkpoint_sha256='checkpoint',run_fingerprint='run',history_sha256='history',
                       selected_validation_loss=.9,early_stopping_monitor='validation_macro_f1')
            search.write(path,row)
        self.advance()
        # Final ranking contains every fresh run, not merely the final weight pool.
        self.assertEqual(len(self.state['final_ranking']),expected)
        search.write(self.campaign/'state.json',self.state)
        attempts=[self.register(i)[0] for i in range(6)]
        self.state['finalizer']=attempts[0];search.write(self.campaign/'state.json',self.state)
        with patch.object(search,'heartbeat'),patch.object(search,'audit_trial',side_effect=lambda task,plan:search.read(self.campaign/'trial_results'/(task['task_key']+'.json'))):
            search.finalize(self.campaign,self.plan,attempts[0])
        selected=search.read(self.campaign/'selection.json');state=search.read(self.campaign/'state.json')
        expected_winner=search.rank_runs([search.read(path) for path in (self.campaign/'trial_results').glob('*.json')])[0]
        self.assertEqual(selected['selected_task_key'],expected_winner['task_key'])
        self.assertEqual(selected['selected_seed'],expected_winner['seed'])
        self.assertEqual(selected['new_training_fits'],expected)
        self.assertEqual((self.campaign/'best_config.yaml').read_bytes(),(self.root/expected_winner['config_path']).read_bytes())
        self.assertNotIn('mean_validation_macro_f1',search.canonical(selected))
        self.assertFalse((self.campaign/'finalist_seed_summary.csv').exists())
        for name,value in state['artifacts_sha256'].items():self.assertEqual(search.sha(self.campaign/name),value)
        self.assertFalse(search.completion_gate(self.campaign,self.plan,state)['complete'])
        return state,attempts

    def test_native_full_search42_and_all_run_winner(self):self.native_finalization(True)
    def test_native_full_search44_and_all_run_winner(self):self.native_finalization(False)

    def test_native_completion_waits_for_all_attempts_and_matches_full_identity(self):
        state,attempts=self.native_finalization(True)
        for attempt in attempts:
            record={**attempt,'status':'completed','exit_code':0}
            state['workers'][str(attempt['worker_index'])]=record
            search.write(self.campaign/'worker_attempts'/attempt['attempt_id']/'attempt.json',record)
        self.assertTrue(search.completion_gate(self.campaign,self.plan,state)['complete'])
        path=self.campaign/'worker_attempts'/attempts[-1]['attempt_id']/'attempt.json'
        altered=search.read(path);altered['step_id']='999';search.write(path,altered)
        self.assertEqual(search.completion_gate(self.campaign,self.plan,state)['pending_workers'],[5])
        path.unlink()
        self.assertFalse(search.completion_gate(self.campaign,self.plan,state)['complete'])

    def test_native_reserve_dispatch_exact_slots_and_duplicate_rejection(self):
        self.enable_native();token='a'*32
        r=search.native_launch_check(self.campaign,self.plan,0,'100','node0','',token=token,reserve=True)
        with self.assertRaisesRegex(ValueError,'already reserved'):search.native_launch_check(self.campaign,self.plan,0,'100','node0','',token=token,reserve=True)
        search.native_launch_check(self.campaign,self.plan,0,'100','node0','',token=token,dispatch=True)
        with self.assertRaisesRegex(ValueError,'already dispatched'):search.native_launch_check(self.campaign,self.plan,0,'100','node0','',token=token,dispatch=True)
        active='100.10|'+r['step_name']+'|node0'
        r3=search.native_launch_check(self.campaign,self.plan,3,'100','node0',active,token='b'*32,reserve=True)
        search.native_launch_check(self.campaign,self.plan,3,'100','node0',active,token='b'*32,dispatch=True)
        active+='\n100.13|'+r3['step_name']+'|node0'
        search.native_launch_check(self.campaign,self.plan,3,'100','node0',active,current_step='13',token='b'*32)
        with self.assertRaisesRegex(ValueError,'Unrelated'):search.native_launch_check(self.campaign,self.plan,3,'100','node0',active+'\n100.99|other|node0',token='b'*32)
        with self.assertRaisesRegex(ValueError,'More than one'):search.native_launch_check(self.campaign,self.plan,3,'100','node0',active+'\n100.99|'+r3['step_name']+'|node0',token='b'*32)
        with self.assertRaisesRegex(ValueError,'placement'):search.native_launch_check(self.campaign,self.plan,3,'101','node1','',token='b'*32)

    def test_native_placement_limits_two_workers_per_unique_node(self):
        self.enable_native();bad=copy.deepcopy(self.plan['worker_placements']);bad['3']['job_id']='999'
        with self.assertRaisesRegex(ValueError,'pairs'):search.normalize_placements(bad)
        bad=copy.deepcopy(self.plan['worker_placements']);bad['1']=bad['4']=bad['0']
        with self.assertRaisesRegex(ValueError,'distinct'):search.normalize_placements(bad)

    def test_native_six_processes_claim_any_task_without_duplicates(self):
        self.initialize_native()
        for path in (self.campaign/'trial_results').glob('*.json'):path.unlink()
        attempts=[self.register(i)[0] for i in range(6)]
        child="""
import importlib.util,json,pathlib,sys
source,root,folder,index=sys.argv[1:];index=int(index)
spec=importlib.util.spec_from_file_location('native_claim',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=pathlib.Path(root);folder=pathlib.Path(folder);plan=m.read(folder/'plan.json');state=m.read(folder/'state.json')
action,task=m.claim_next(folder,plan,index,state['workers'][str(index)])
assert action=='train'
(folder/('claimed_'+str(index))).write_text(task['task_key'])
"""
        ps=[subprocess.Popen([sys.executable,'-c',child,str(SOURCE),str(self.root),str(self.campaign),str(i)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in range(6)]
        try:
            for proc in ps:
                stdout,stderr=proc.communicate(timeout=15);self.assertEqual(proc.returncode,0,stdout+stderr)
        finally:
            for proc in ps:
                if proc.poll() is None:proc.kill()
                proc.communicate()
        keys=[(self.campaign/('claimed_'+str(i))).read_text() for i in range(6)]
        self.assertEqual(len(set(keys)),6)
        state=search.read(self.campaign/'state.json');self.assertEqual(len(state['claims']),6)
        self.assertEqual(len(state['execution_assignments']),6)


if __name__ == '__main__':
    unittest.main()
