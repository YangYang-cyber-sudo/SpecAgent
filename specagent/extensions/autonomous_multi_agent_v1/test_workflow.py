"""Synthetic and mocked tests only; no real Headless calls or real data training."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from . import critic,workflow

def predict(value=1.2,**changes):
    d={'target':'oil','input_dataset_id':'ds_test','validation_scope':'INDEPENDENT_OUTER',
       'applicability':{'status':'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS'},'model_sha256':'TEST',
       'metrics':'NOT_AVAILABLE_FOR_UNLABELLED_SAMPLE','predictions':[{'sample_id':'S1','y_pred':value}]}
    d.update(changes);return d

class CriticTests(unittest.TestCase):
    def test_development_attestation_required(self):
        with self.assertRaisesRegex(ValueError,'DEVELOPMENT_ONLY_ATTESTATION_REQUIRED'):
            workflow.run_new('unused','synthetic','FULL_SPECAGENT',{})
    def test_normal_corn_spectrum(self):
        v=critic.diagnose([1100.,1102.,1104.],[[.1,.2,.3]],'nm',None)
        self.assertEqual(v['axis_binding'],'UNVERIFIED');self.assertEqual(v['chemical_identity'],'UNKNOWN')
    def test_bad_axis_and_missing(self):
        for axis,spectra in [([1100,1104,1102],[[1,2,3]]),([1100,1102,1104],[[1,float('nan'),3]]),([1,2,3],[[1,2]]),([1,2,3],[[1,1,1]])]:
            with self.assertRaises(ValueError):critic.diagnose(axis,spectra,'nm',None)
    def test_out_of_domain_and_unverified_model(self):
        with self.assertRaisesRegex(ValueError,'APPLICABILITY'):
            critic.check_inference(predict(applicability={'status':'STATISTICAL_OUT_OF_DOMAIN'}),'oil','ds_test')
        with self.assertRaisesRegex(ValueError,'VALIDATION'):
            critic.check_inference(predict(validation_scope='INNER'),'oil','ds_test')
    def test_bad_prediction_and_no_sample_fake_metrics(self):
        for v in (-.1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):critic.check_inference(predict(v),'oil','ds_test')
        with self.assertRaises(ValueError):critic.check_inference(predict(metrics={'RMSE':0.1}),'oil','ds_test')
        self.assertEqual(critic.check_inference(predict(),'oil','ds_test'),'VALIDATED_ADAPTER_OUTPUT_NOT_NEW_SAMPLE_ACCURACY')
    def test_chemical_unknown_and_no_relabeling(self):
        e=workflow.history_evidence();self.assertEqual(e['status'],'HISTORICAL_REFERENCE_ONLY')
        self.assertEqual(len(e['bands']),15);self.assertTrue(all(b['concentration_prediction']=='NOT_PROVIDED' for b in e['bands']))
    def test_retry_when_fold_directions_conflict(self):
        checks=[{'status':'VALIDATED_INNER_ONLY','issues':[]}]
        pairs=[{'effect':{'paired_masking_losses':[.1,-.1,.2]}}]
        self.assertEqual(critic.recommendation(checks,pairs,2)['action'],'RETRY_OPTION')
        self.assertEqual(critic.recommendation(checks,pairs,0)['action'],'ABSTAIN')
    def test_unreliable_and_incorrect_truth_rejected(self):
        self.assertEqual(critic.recommendation([],[],2)['action'],'ABSTAIN')
        rows=[dict(sample_id='a',physical_id='a',inner_fold=0,y_true=1,y_pred=1),dict(sample_id='b',physical_id='b',inner_fold=1,y_true=2,y_pred=2)]
        rec=dict(status='VALID',receipt_id='r',target='oil',candidate_id='c',inner_metrics=critic.metrics(rows))
        with self.assertRaisesRegex(ValueError,'TRUTH_MISMATCH'):
            critic.validate_receipt(rec,rows,['a','b'],{'a':0,'b':1},{'a':9,'b':2},{'a':'a','b':'b'})
    def test_same_target_models_fold_conflict(self):
        base=dict(status='VALID',target='oil',split_sha256='same',ablation=None)
        a=dict(base,fold_metrics=[{'RMSE':1},{'RMSE':2}]);b=dict(base,fold_metrics=[{'RMSE':2},{'RMSE':1}])
        self.assertIn('MODEL_COMPARISON_FOLD_DIRECTION_CONFLICT',critic.model_conflicts([a,b]))
    def test_four_mode_interfaces_and_feedback(self):
        self.assertEqual(set(workflow.MODES),{'CLASSICAL','PROMPT_ONLY','TOOL_ASSISTED','FULL_SPECAGENT'})
        q={'allowed_actions':['TEST','STOP','HYPOTHESIS_ONLY'],'model_options':[1],'model_parameters':{'x':2},'policy':'base'}
        digest=lambda x:str(len(json.dumps(x,sort_keys=True)))
        full=workflow.request_with_feedback(q,'FULL_SPECAGENT',{'action':'RETRY_OPTION'},True,digest)
        self.assertEqual(full['independent_critic_feedback']['action'],'RETRY_OPTION');self.assertIn('TEST',full['allowed_actions'])
        for m in ('PROMPT_ONLY','CLASSICAL','TOOL_ASSISTED','FULL_SPECAGENT'):
            x=workflow.request_with_feedback(q,m,{},False,digest);self.assertNotIn('TEST',x['allowed_actions'])
        self.assertNotIn('independent_critic_feedback',workflow.request_with_feedback(q,'TOOL_ASSISTED',{},True,digest))
    def test_literature_lookup_does_not_leak_old_metrics(self):
        q={'allowed_actions':['STOP'],'model_options':[],'model_parameters':{},'policy':'base',
           'literature':{'sources':[]},'band_options':[{'kind':'WAVELENGTH_INTERVAL','executable':True,'intervals_nm':[[2300,2350]]}]}
        diagnosis={'axis_binding':'VERIFIED','distribution_screen':{'status':'UNKNOWN'},'n_samples':1,'channels':700,
                   'constant_channels':None,'constant_channels_status':'UNDEFINED_FOR_SINGLE_SAMPLE','constant_spectrum_samples':0,'targets_available':[]}
        x=workflow.request_with_feedback(q,'FULL_SPECAGENT',{},False,lambda v:'digest',diagnosis,workflow.history_evidence())
        self.assertTrue(x['chemical_literature_lookup']['claims'])
        self.assertIn('MORAES_2026',{s['source_id'] for s in x['literature']['sources']})
        self.assertNotIn('permutation_delta_rmse',json.dumps(x));self.assertNotIn('ablation_delta_rmse',json.dumps(x))
        diagnosis['axis_binding']='UNVERIFIED'
        self.assertNotIn('chemical_literature_lookup',workflow.request_with_feedback(q,'FULL_SPECAGENT',{},False,lambda v:'digest',diagnosis,workflow.history_evidence()))

class IntegrationTest(unittest.TestCase):
    def test_native_bridge_mocked_transport_records_raw_and_binding(self):
        try:
            from webapp import corn_data,native
            from webapp.common import boot_engine,write,sha
            boot_engine()
            from study_runtime import context_isolation,headless_transport
        except ImportError as exc:self.skipTest('SpecAgent release unavailable: '+str(exc))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            meta=corn_data.save_corn(b'sample_id,nm_1100,nm_1102,nm_1104\nS1,0.1,0.3,0.2\n',{'owner':'SYNTHETIC TEST','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            def fake_transport(prompt,config,folder,binding):
                folder.mkdir(parents=True);q=json.loads((folder.parent/'REQUEST.json').read_text(encoding='utf-8'))
                decision=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,
                    hypothesis='Synthetic',rationale=json.dumps({'explanation':'Mocked transport only','claims':[{'field':'n_samples','value':q['critic_evidence']['n_samples']}],'stop_reason':None}),expected_effect='Unknown',falsification='Not tested',citations=[],
                    review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='Synthetic only'))
                raw=json.dumps(decision,ensure_ascii=False);(folder/'RAW.json').write_text(raw,encoding='utf-8');(folder/'PROMPT.txt').write_text(prompt,encoding='utf-8')
                write(folder/'STARTED.json',{'synthetic':True})
                write(folder/'EXECUTION.json',{'stdout_sha256':sha(folder/'RAW.json'),'exit_code':0,'wall_seconds':0.0,'request_sha256':q['request_sha256'],'transport_binding':{},'model_profile':q['model']})
                return raw
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(context_isolation,'load_transport',return_value={}),mock.patch.object(headless_transport,'execute_once',side_effect=fake_transport):
                result=workflow.run_new(meta['dataset_id'],'SYNTHETIC ONLY','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True)
            run=root/'runs'/result['run_id'];folder=run/'science/requests/turn_00'
            self.assertEqual(result['counts']['llm_transport_attempts'],1)
            self.assertEqual(json.loads((folder/'DECISION_BINDING.json').read_text(encoding='utf-8'))['raw_sha256'],sha(folder/'HEADLESS/RAW.json'))
            self.assertEqual(result['scientific_outcome'],'ABSTAIN')
    def test_unknown_headless_failure_is_not_retried(self):
        try:
            from webapp import corn_data,corn_science,native
        except ImportError as exc:self.skipTest('SpecAgent release unavailable: '+str(exc))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            meta=corn_data.save_corn(b'sample_id,nm_1100,nm_1102,nm_1104\nS1,0.1,0.3,0.2\n',{'owner':'SYNTHETIC TEST','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            calls=[]
            def failed(run,q,cfg):
                calls.append(1);folder=run/'science/requests'/'turn_00'/'HEADLESS';folder.mkdir(parents=True)
                (folder/'STARTED.json').write_text('{}',encoding='utf-8')
                raise OSError('SYNTHETIC_TRANSPORT_FAILURE')
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=failed):
                with self.assertRaisesRegex(OSError,'SYNTHETIC_TRANSPORT_FAILURE'):
                    workflow.run_new(meta['dataset_id'],'SYNTHETIC ONLY','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True)
            run=next((root/'runs').glob('run_*'));self.assertEqual(len(calls),1)
            self.assertEqual(json.loads((run/'STATUS.json').read_text(encoding='utf-8'))['state'],'BLOCKED')
            self.assertTrue((run/'science/requests/turn_00/HEADLESS/STARTED.json').exists())
            self.assertFalse((run/'science/requests/turn_00/RESULT.json').exists())
    def test_all_four_modes_unlabelled_using_mock_transport(self):
        try:
            from webapp import corn_data,corn_science,native
            from webapp.common import write
        except ImportError as exc:self.skipTest('SpecAgent release unavailable: '+str(exc))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            raw=b'sample_id,nm_1100,nm_1102,nm_1104\nS1,0.1,0.3,0.2\n'
            meta=corn_data.save_corn(raw,{'owner':'SYNTHETIC TEST','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            def fake_headless(run,q,cfg):
                self.assertNotIn('TEST',q['allowed_actions'])
                folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=False);write(folder/'REQUEST.json',q)
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,
                       hypothesis='SYNTHETIC hypothesis',rationale=json.dumps({'explanation':'SYNTHETIC mock','claims':[{'field':'n_samples','value':q['critic_evidence']['n_samples']}],'stop_reason':None}),expected_effect='Unknown',falsification='No experiment',citations=[],
                       review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='No labels'))
                corn_science.validate_decision(v,q);write(folder/'DECISION.json',v);return v,folder
            for mode in workflow.MODES:
                with self.subTest(mode=mode),mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_headless):
                    result=workflow.run_new(meta['dataset_id'],'SYNTHETIC ONLY',mode,{},False,42,root,development_only_confirmed=True)
                self.assertEqual(result['scientific_outcome'],'ABSTAIN')
                self.assertEqual(result['counts']['estimator_invocations'],0)
                self.assertTrue(all(t['status']=='ABSTAIN' for t in result['reviewed_predictions']['targets']))
    def test_failure_records_blocked_without_retry(self):
        try:
            from webapp import corn_data,native
        except ImportError as exc:self.skipTest('SpecAgent release unavailable: '+str(exc))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            meta=corn_data.save_corn(b'sample_id,nm_1100,nm_1102,nm_1104\nS1,0.1,0.3,0.2\n',{'owner':'SYNTHETIC TEST','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(workflow,'history_evidence',side_effect=ValueError('SYNTHETIC_FAILURE')):
                with self.assertRaisesRegex(ValueError,'SYNTHETIC_FAILURE'):workflow.run_new(meta['dataset_id'],'SYNTHETIC ONLY','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True)
            run=next((root/'runs').glob('run_*'));state=json.loads((run/'STATUS.json').read_text(encoding='utf-8'))
            self.assertEqual(state['state'],'BLOCKED');self.assertTrue(state['no_auto_retry'])
            self.assertTrue((run/'MULTI_AGENT_TRACE.jsonl').is_file())
    def test_end_to_end_synthetic_existing_engine_mock_llm(self):
        try:
            import numpy as np
            from webapp import corn_data,corn_science,native
            from webapp.common import write
        except ImportError as exc:self.skipTest('SpecAgent release or numpy unavailable: '+str(exc))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            rng=np.random.default_rng(33);X=rng.normal(1,.1,(24,24));y=4+X[:,4]*2+rng.normal(0,.01,24)
            header=['sample_id']+['nm_'+str(1100+2*i) for i in range(24)]+['oil']
            lines=[','.join(header)]
            for i,(x,v) in enumerate(zip(X,y)):lines.append(','.join(['S%02d'%i]+[str(z) for z in x]+[str(v)]))
            meta=corn_data.save_corn(('\n'.join(lines)+'\n').encode(),{'owner':'SYNTHETIC TEST','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            seen=[]
            def fake_headless(run,q,cfg):
                seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=False);write(folder/'REQUEST.json',q)
                is_first=len(seen)==1
                candidate=next((x for x in q['model_options'] if x['model']=='PLSR' and x['preprocessing']=='SNV'),None) if is_first else None
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='TEST' if is_first else 'HYPOTHESIS_ONLY',target='oil',candidate_id=candidate['candidate_id'] if candidate else None,band_id=None,
                       hypothesis='SYNTHETIC only',rationale=json.dumps({'explanation':'SYNTHETIC mock response','claims':[{'field':'n_samples','value':q['critic_evidence']['n_samples']}],'stop_reason':None}),expected_effect='Unknown',falsification='Compare inner error',citations=['EVRI_CORN'],
                       review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='SYNTHETIC mock'))
                corn_science.validate_decision(v,q);write(folder/'DECISION.json',v);return v,folder
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_headless):
                report=workflow.run_new(meta['dataset_id'],'SYNTHETIC TEST ONLY','FULL_SPECAGENT',{},True,42,root,development_only_confirmed=True)
            self.assertEqual(report['counts']['estimator_invocations'],3)
            self.assertEqual(report['critic']['model_validation'],'INNER_ONLY')
            self.assertEqual(report['stop_reason'],'HYPOTHESIS_ONLY')
            self.assertGreaterEqual(len(seen),2);self.assertEqual(seen[1]['independent_critic_feedback']['model_validation'],'INNER_ONLY')
            self.assertTrue((root/'runs'/report['run_id']/'MULTI_AGENT_TRACE.jsonl').is_file())

if __name__=='__main__':unittest.main(verbosity=2)
