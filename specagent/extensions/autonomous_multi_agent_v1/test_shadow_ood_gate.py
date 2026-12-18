import os
"""Real approved development spectra for screening; model calls are mocks, no fits/LLM."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from . import critic,shadow_models,workflow

TARGETS=Path(os.environ.get('SPECAGENT_CORN_TARGETS_ARCHIVE','SPECAGENT_CORN_FOUR_TARGET_V2_ACCEPTANCE.zip'))
PROTEIN=Path(os.environ.get('SPECAGENT_PROTEIN_ARCHIVE','SPECAGENT_MODEL_ASSET_HANDOFF.zip'))
AXIS=np.arange(1100.,2500.,2.)

class OODTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from webapp.corn_applicability import training_spectra
        from webapp.common import boot_engine
        boot_engine();cls.ref,cls.ids=training_spectra()
    def test_synthetic_ramp_blocked_for_all_targets_before_model_call(self):
        import joblib
        ramp=np.linspace(.1,.9,700).reshape(1,-1)
        with mock.patch.object(joblib,'load',side_effect=AssertionError('MUST_NOT_LOAD')):
            for t in shadow_models.MODELS:
                r=shadow_models.predict_shadow(t,ramp,AXIS,TARGETS,PROTEIN,allow_shadow=True,sample_id='SYNTHETIC_RAMP')
                self.assertEqual((r['status'],r['reason']),('ABSTAIN','STATISTICAL_OUT_OF_DOMAIN'))
                self.assertFalse(r['modeler_allowed']);self.assertFalse(r['model_predict_called']);self.assertNotIn('raw_prediction',r)
                self.assertEqual({x['space'] for x in r['ood']['checks']},{'raw','snv'});critic.check_shadow(r)
    def test_training_p01_confirmed_all_targets_with_mock_model(self):
        if not TARGETS.exists() or not PROTEIN.exists():self.skipTest('Pinned model archives unavailable')
        from study_runtime import baselines
        import joblib
        class FakeModel:
            def __init__(self,a,t):
                self.candidate=a['candidate'];self.training_ids=a['training_ids'];self.channel_ids=a['channel_ids'];self.axis=AXIS
                self.prep=self.x_scaler=self.y_scaler=self.model=object();self.meta=a['metadata'];self.value=1.0
            def metadata(self):return self.meta
            def predict(self,X):return np.array([self.value])
        for t in shadow_models.MODELS:
            a=shadow_models.inspect_asset(t,TARGETS,PROTEIN);i=a['training_ids'].index('CORN_P01')
            with mock.patch('webapp.reviewed_handoff.require_approved_runtime'),mock.patch.object(baselines,'RegisteredBaselineRegressor',FakeModel),mock.patch.object(joblib,'load',return_value=FakeModel(a,t)):
                r=shadow_models.predict_shadow(t,self.ref[i:i+1],AXIS,TARGETS,PROTEIN,allow_shadow=True,sample_id='CORN_P01')
                self.assertEqual(r['status'],'TRAINING_REPLAY_ONLY');self.assertEqual(r['sample_identity']['status'],'TRAINING_SAMPLE_CONFIRMED')
                self.assertEqual(r['ood']['status'],'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS');self.assertTrue(critic.check_shadow(r)['training_replay_only'])
                duplicate=shadow_models.predict_shadow(t,self.ref[i:i+1],AXIS,TARGETS,PROTEIN,allow_shadow=True,sample_id='OTHER_ID')
                self.assertEqual(duplicate['sample_identity']['status'],'EXACT_SPECTRAL_DUPLICATE_CONFIRMED')
    def test_no_match_never_proves_nonmembership(self):
        if not TARGETS.exists() or not PROTEIN.exists():self.skipTest('Pinned model archives unavailable')
        a=shadow_models.inspect_asset('oil',TARGETS,PROTEIN);row=self.ref[0:1].copy();row[0,0]=np.nextafter(row[0,0],np.inf)
        status=shadow_models._identity(row,'UNKNOWN_SAMPLE',a,self.ref)
        self.assertEqual(status['status'],'NO_EXACT_MATCH_DETECTED');self.assertEqual(status['physical_overlap'],'UNKNOWN')
        status=shadow_models._identity(row,'CORN_P01',a,self.ref)
        self.assertEqual(status['status'],'OVERLAP_UNKNOWN');self.assertTrue(status['claimed_training_id_without_exact_match'])
    def test_output_screen_rejects_without_exposing_raw_value(self):
        if not TARGETS.exists() or not PROTEIN.exists():self.skipTest('Pinned model archives unavailable')
        from study_runtime import baselines
        import joblib
        asset=shadow_models.inspect_asset('oil',TARGETS,PROTEIN);i=asset['training_ids'].index('CORN_P01')
        class BadModel:
            def __init__(self):
                self.candidate=asset['candidate'];self.training_ids=asset['training_ids'];self.channel_ids=asset['channel_ids'];self.axis=AXIS
                self.prep=self.x_scaler=self.y_scaler=self.model=object()
            def metadata(self):return asset['metadata']
            def predict(self,X):return np.array([-1.0])
        with mock.patch('webapp.reviewed_handoff.require_approved_runtime'),mock.patch.object(baselines,'RegisteredBaselineRegressor',BadModel),mock.patch.object(joblib,'load',return_value=BadModel()):
            result=shadow_models.predict_shadow('oil',self.ref[i:i+1],AXIS,TARGETS,PROTEIN,allow_shadow=True,sample_id='CORN_P01')
        self.assertEqual((result['status'],result['reason']),('ABSTAIN','OUTPUT_SCREEN_REJECTED'))
        self.assertTrue(result['model_predict_called']);self.assertNotIn('raw_prediction',result);critic.check_shadow(result)
    def test_invalid_axis_nonfinite_and_screen_failure(self):
        with self.assertRaises(ValueError):shadow_models.predict_shadow('oil',self.ref[:1],AXIS+1,TARGETS,PROTEIN,allow_shadow=True)
        bad=self.ref[:1].copy();bad[0,3]=np.nan
        with self.assertRaises(ValueError):shadow_models.predict_shadow('oil',bad,AXIS,TARGETS,PROTEIN,allow_shadow=True)
        with mock.patch('webapp.corn_applicability.screen',side_effect=RuntimeError('synthetic failure')):
            r=shadow_models.predict_shadow('oil',self.ref[:1],AXIS,TARGETS,PROTEIN,allow_shadow=True)
        self.assertEqual((r['status'],r['reason']),('ABSTAIN','OOD_CHECK_ERROR'));self.assertNotIn('raw_prediction',r);critic.check_shadow(r)
    def test_inconsistent_ood_receipt_blocks_before_prediction(self):
        fake={'status':'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS','checks':[{'space':'raw','threshold':.1,'nearest':[.2],'in_range':True},{'space':'snv','threshold':.1,'nearest':[.01],'in_range':True}]}
        import joblib
        with mock.patch('webapp.corn_applicability.screen',return_value=fake),mock.patch.object(joblib,'load',side_effect=AssertionError('MUST_NOT_LOAD')):
            r=shadow_models.predict_shadow('oil',self.ref[:1],AXIS,TARGETS,PROTEIN,allow_shadow=True)
        self.assertEqual((r['status'],r['reason']),('ABSTAIN','OOD_CHECK_ERROR'));self.assertFalse(r['model_predict_called'])
    def test_critic_blocks_false_confidence_and_false_independence(self):
        evidence={'n_samples':1,'shadow_training_replay':True,'target_available':False,'successful_reviewed_predictions':0}
        decision={'action':'HYPOTHESIS_ONLY','hypothesis':'OOD PASS guarantees high confidence and independent validation',
            'rationale':json.dumps({'explanation':'Synthetic','claims':[{'field':'n_samples','value':1}],'stop_reason':None}),
            'expected_effect':'Unknown','falsification':'Not tested','review':{'reason':'Synthetic'}}
        result=critic.review_decision(decision,evidence);self.assertIn('UNSUPPORTED_CONFIDENCE_CLAIM',result['issues']);self.assertIn('TRAINING_REPLAY_NOT_INDEPENDENT',result['issues'])
        decision['hypothesis']='OOD通过并不代表高置信度；训练回放未经独立验证'
        self.assertTrue(critic.review_decision(decision,evidence)['accepted'])
    def test_critic_checks_tampered_receipts_and_reviewed_path(self):
        from webapp import reviewed_corn
        with mock.patch.object(reviewed_corn,'predict',return_value={'original':'approved path'}):
            self.assertEqual(shadow_models.predict_reviewed('oil','ds1',Path('.')),{'original':'approved path'})
        x={'target':'oil','status':'DEVELOPMENT_ONLY_SHADOW','modeler_allowed':True,'model_predict_called':True,'sample_identity':{'status':'NO_EXACT_MATCH_DETECTED'},'raw_prediction':1.0,'output_screen':{'status':'PASS_HEURISTIC_NOT_CONFIDENCE'},'ood':{'status':'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS','checks':[{'space':'raw','threshold':.1,'nearest':[.2],'in_range':True},{'space':'snv','threshold':.1,'nearest':[.01],'in_range':True}]}}
        with self.assertRaisesRegex(ValueError,'ARITHMETIC_CONFLICT'):critic.check_shadow(x)
        x['ood']['checks'][0]['nearest']=[.02];x['modeler_allowed']=False;x['model_predict_called']=False
        with self.assertRaisesRegex(ValueError,'OUTPUT_WITHOUT_CALL'):critic.check_shadow(x)

class WorkflowTest(unittest.TestCase):
    def test_ood_receipts_reach_llm_critic_and_report_without_prediction(self):
        from webapp import corn_data,corn_science,native
        from webapp.common import write
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir();headers=','.join('nm_'+str(1100+2*i) for i in range(700));values=','.join(str(x) for x in np.linspace(.1,.9,700))
            meta=corn_data.save_corn(('sample_id,'+headers+'\nSYN_RAMP,'+values+'\n').encode(),{'owner':'SYNTHETIC','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            seen=[]
            def fake(run,q,cfg):
                seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=False);write(folder/'REQUEST.json',q)
                reason=json.dumps({'explanation':'Synthetic OOD','claims':[{'field':'n_samples','value':1}],'stop_reason':None})
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='Synthetic',rationale=reason,expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='Synthetic'))
                corn_science.validate_decision(v,q);write(folder/'DECISION.json',v);return v,folder
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake):
                result=workflow.run_new(meta['dataset_id'],'SYNTHETIC','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,shadow_archives={'targets':str(TARGETS),'protein':str(PROTEIN)})
            for t in result['development_shadow']['targets']:
                self.assertEqual(t['status'],'ABSTAIN');self.assertNotIn('raw_prediction',t);self.assertEqual(t['critic_check']['ood_status'],'STATISTICAL_OUT_OF_DOMAIN');self.assertEqual(t['critic_check']['cross_check'],'MATCHED_INDEPENDENT_INPUT_SCREEN')
            for t in seen[0]['development_shadow_results']['targets']:
                self.assertIn('ood',t);self.assertIn('sample_identity',t);self.assertFalse(t['modeler_allowed']);self.assertFalse(t['model_predict_called'])
            trace=(root/'runs'/result['run_id']/'MULTI_AGENT_TRACE.jsonl').read_text(encoding='utf-8')
            self.assertIn('SHADOW_INPUT_CHECK',trace);self.assertNotIn('raw_prediction',json.dumps(result['development_shadow']))

if __name__=='__main__':unittest.main(verbosity=2)
