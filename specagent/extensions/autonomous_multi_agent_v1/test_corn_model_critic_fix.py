import os
"""Synthetic tests and hash-only archive checks. No real joblib deserialization."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from . import critic,shadow_models,validation_data,workflow

TARGETS=Path(os.environ.get('SPECAGENT_CORN_TARGETS_ARCHIVE','SPECAGENT_CORN_FOUR_TARGET_V2_ACCEPTANCE.zip'))
PROTEIN=Path(os.environ.get('SPECAGENT_PROTEIN_ARCHIVE','SPECAGENT_MODEL_ASSET_HANDOFF.zip'))
PILOT=Path(os.environ.get('SPECAGENT_PILOT_ARCHIVE','SPECAGENT_CORN_MODEL_INTEGRATION_V1_ACCEPTANCE.zip'))

def reason(claims=(),stop_reason=None,explanation='Synthetic test'):
    return json.dumps({'explanation':explanation,'claims':list(claims),'stop_reason':stop_reason},ensure_ascii=False)

def facts():
    return {'n_samples':1,'channels':700,'constant_channels':None,'constant_channels_status':'UNDEFINED_FOR_SINGLE_SAMPLE',
            'constant_spectrum_samples':0,'target_available':False,'successful_reviewed_predictions':0,
            'fits_authorized':False,'can_test':False,'budget_exhausted':False,'valid_receipt_count':0}

def dec(action='STOP',rationale=None,hypothesis='Synthetic test'):
    return {'action':action,'rationale':rationale or reason(),'hypothesis':hypothesis,'expected_effect':'Unknown',
            'falsification':'Not measured','review':{'reason':'Synthetic'}}

class FixTests(unittest.TestCase):
    def test_single_multi_and_constant_spectrum_diagnosis(self):
        from webapp.intake import parse
        m={'owner':'SYNTHETIC','axis_unit':'nm'}
        _,single=parse(b'1100,1102,1104\n0.1,0.2,0.3\n',m)
        self.assertIsNone(single['constant_channels']);self.assertEqual(single['constant_channels_status'],'UNDEFINED_FOR_SINGLE_SAMPLE')
        self.assertEqual(single['constant_spectrum_samples'],0)
        _,multi=parse(b'1100,1102,1104\n0.1,0.2,0.3\n0.1,0.4,0.5\n',m)
        self.assertEqual(multi['constant_channels'],1);self.assertEqual(multi['constant_channels_status'],'DEFINED_ACROSS_SAMPLES')
        _,constant=parse(b'1100,1102,1104\n0.5,0.5,0.5\n',m)
        self.assertEqual(constant['constant_spectrum_samples'],1)
        with self.assertRaisesRegex(ValueError,'CONSTANT_SPECTRUM'):critic.diagnose([1100,1102,1104],[[.5,.5,.5]],'nm',None)
    def test_stop_claims_and_700_700_false_positive(self):
        good=dec(rationale=reason([{'field':'target_available','value':False}],'NO_LABELS'))
        self.assertTrue(critic.review_decision(good,facts())['accepted'])
        bad=dec(rationale=reason([{'field':'constant_channels','value':700}],'NO_LABELS'),hypothesis='700/700 channels are constant')
        v=critic.review_decision(bad,facts());self.assertFalse(v['accepted'])
        self.assertIn('FALSE_SINGLE_SAMPLE_ALL_CHANNELS_CONSTANT',v['issues'])
        self.assertIn('CONTRADICTS_EVIDENCE:constant_channels',v['issues'])
        unknown=dec(rationale=reason([{'field':'not_a_field','value':7}],'NO_LABELS'))
        self.assertIn('UNKNOWN_DIAGNOSTIC_FIELD:not_a_field',critic.review_decision(unknown,facts())['issues'])
        ungrounded=dec(rationale=reason([],'NO_LABELS'))
        self.assertIn('STOP_REASON_NOT_GROUNDED:target_available',critic.review_decision(ungrounded,facts())['issues'])
        result=critic.review_decision(good,facts());self.assertEqual(result['data_limit'],'NO_LABELS');self.assertEqual(result['model_limit'],'NO_REVIEWED_PREDICTION')
    def test_wrong_axis_and_review_isolation(self):
        with self.assertRaisesRegex(ValueError,'AUTHORIZATION'):shadow_models.predict_shadow('oil',[[0.1]*700],np.arange(1100,2500,2),TARGETS,PROTEIN)
        with self.assertRaisesRegex(ValueError,'AXIS_MISMATCH'):shadow_models._input(np.linspace(0,1,700).reshape(1,-1),np.arange(700))
        with self.assertRaisesRegex(ValueError,'SHAPE_OR_NUMERIC'):shadow_models._input(np.ones((2,700)),np.arange(1100,2500,2))
        with self.assertRaisesRegex(ValueError,'CONSTANT_SPECTRUM'):shadow_models._input(np.ones((1,700)),np.arange(1100,2500,2))
        with mock.patch('webapp.reviewed_corn.predict',side_effect=ValueError('NO_REVIEWED_MODEL')):
            with self.assertRaisesRegex(ValueError,'NO_REVIEWED_MODEL'):shadow_models.predict_reviewed('oil','ds_test',Path('.'))
    def test_raw_unreviewed_shadow_value_never_sent_to_llm(self):
        q={'allowed_actions':['STOP'],'model_options':[],'model_parameters':{},'policy':'base'}
        shadow={'scope':'DEVELOPMENT_ONLY_NONBLIND','status':'UNREVIEWED_NOT_DEPLOYMENT','targets':[{'target':'oil','status':'DEVELOPMENT_ONLY_SHADOW','raw_prediction':-161.9}]}
        result=workflow.request_with_feedback(q,'FULL_SPECAGENT',{},False,lambda _: 'digest',shadow=shadow)
        self.assertNotIn('raw_prediction',json.dumps(result));self.assertNotIn('-161.9',json.dumps(result))
    def test_real_four_asset_hashes_without_loading(self):
        if not TARGETS.exists() or not PROTEIN.exists():self.skipTest('Pinned archive files are unavailable')
        for t,sha in shadow_models.MODELS.items():
            a=shadow_models.inspect_asset(t,TARGETS,PROTEIN);self.assertEqual(a['model_sha256'],sha)
            if t=='protein':self.assertEqual(a['binding'],'HISTORIC_F0')
    def test_four_mocked_model_loads_and_predictions(self):
        if not TARGETS.exists() or not PROTEIN.exists():self.skipTest('Pinned archive files are unavailable')
        from webapp.common import boot_engine
        from webapp.corn_applicability import training_spectra
        boot_engine()
        from study_runtime import baselines
        import joblib
        reference,ids=training_spectra()
        class FakeModel:
            def __init__(self,a,target):
                self.candidate=a['candidate'];self.training_ids=a['training_ids'];self.channel_ids=a['channel_ids'];self.axis=np.arange(1100.,2500.,2.)
                self.prep=self.x_scaler=self.y_scaler=self.model=object();self.meta=a['metadata'];self.value=1.0
            def metadata(self):return self.meta
            def predict(self,X):return np.array([self.value])
        for t in shadow_models.MODELS:
            asset=shadow_models.inspect_asset(t,TARGETS,PROTEIN)
            with mock.patch('webapp.reviewed_handoff.require_approved_runtime'),mock.patch.object(baselines,'RegisteredBaselineRegressor',FakeModel),mock.patch.object(joblib,'load',return_value=FakeModel(asset,t)):
                r=shadow_models.predict_shadow(t,reference[:1],np.arange(1100.,2500.,2.),TARGETS,PROTEIN,allow_shadow=True)
            self.assertEqual(r['raw_prediction'],1.0);self.assertEqual(r['target'],t);self.assertEqual(r['status'],'TRAINING_REPLAY_ONLY')
            self.assertEqual(r['sample_identity']['status'],'EXACT_SPECTRAL_DUPLICATE_CONFIRMED')
            self.assertEqual((r['representation'],r['unit'],r['dry_wet_basis']),('UNKNOWN','UNKNOWN','UNKNOWN'))
            self.assertTrue(r['validation_not_independent']);self.assertEqual(r['new_fits'],0)
    def test_inner_plot_data_and_missing_other_sources(self):
        if not PILOT.exists():self.skipTest('Pinned pilot archive unavailable')
        for t in ('moisture','starch'):
            x=validation_data.get(t,PILOT);self.assertEqual(x['scope'],'INNER_OOF');self.assertEqual(len(x['rows']),64)
        if PROTEIN.exists():
            with self.assertRaisesRegex(ValueError,'PAIRED_PREDICTIONS_REQUIRED'):validation_data.get('protein',PROTEIN)
    def test_oil_outer_is_different_from_snv_shadow(self):
        self.assertEqual(validation_data.oil_model_relation({'candidate_id':'4243D4BE1BEBEFFAC1D7F7B84EBDC359C3E0CA25DF411E26D9A5EEA21D0A731F'}),'DIFFERENT_MODEL_REFERENCE_ONLY')

class StopFlowTest(unittest.TestCase):
    def test_rejected_stop_feedback_enters_next_request(self):
        from webapp import corn_data,corn_science,native
        from webapp.common import write
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            n=700;headers=','.join('nm_'+str(1100+2*i) for i in range(n));values=','.join(str(.1+i*.0001) for i in range(n))
            meta=corn_data.save_corn(('sample_id,'+headers+'\nS1,'+values+'\n').encode(),{'owner':'SYNTHETIC','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            observed=[]
            def fake(run,q,cfg):
                observed.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=False);write(folder/'REQUEST.json',q)
                wrong=len(observed)==1
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='STOP',target=None,candidate_id=None,band_id=None,
                    hypothesis='700/700 channels are constant' if wrong else 'No reference labels',
                    rationale=reason([{'field':'constant_channels','value':700}],'NO_LABELS') if wrong else reason([{'field':'target_available','value':False}],'NO_LABELS'),
                    expected_effect='Unknown',falsification='No measurement',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='Synthetic'))
                corn_science.validate_decision(v,q);write(folder/'DECISION.json',v);return v,folder
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake):
                report=workflow.run_new(meta['dataset_id'],'SYNTHETIC ONLY','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True)
            run=root/'runs'/report['run_id'];self.assertEqual(len(observed),2)
            self.assertIn('CONTRADICTS_EVIDENCE:constant_channels',observed[1]['independent_critic_feedback']['issues'])
            self.assertEqual(json.loads((run/'science/requests/turn_00/RESULT.json').read_text(encoding='utf-8'))['status'],'NO_TOOL_EXECUTED')
            self.assertTrue(json.loads((run/'science/requests/turn_01/CRITIC_DECISION_REVIEW.json').read_text(encoding='utf-8'))['accepted'])
            self.assertEqual(report['scientific_outcome'],'ABSTAIN');self.assertEqual(report['counts']['estimator_invocations'],0)

if __name__=='__main__':unittest.main(verbosity=2)
