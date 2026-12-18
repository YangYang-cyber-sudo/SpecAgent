"""Label-free prediction boundaries; synthetic labels and mocked model only."""
import hashlib,io,os,unittest,zipfile,tempfile
from pathlib import Path
from unittest import mock
import numpy as np
from . import shadow_models,critic

REFERENCES=Path(os.environ.get('SPECAGENT_TEST_REFERENCES',Path(__file__).resolve().parents[2]/'task_input'/'references'))
TARGETS=REFERENCES/'SPECAGENT_CORN_FOUR_TARGET_V2_ACCEPTANCE.zip'
PROTEIN=REFERENCES/'SPECAGENT_MODEL_ASSET_HANDOFF.zip'
AXIS=np.arange(1100.,2500.,2.)

class LabelFreeTest(unittest.TestCase):
    def test_usecols_excludes_four_nonnumeric_label_columns(self):
        from webapp import corn_applicability as ca
        cols=['nm_'+str(float(x)) for x in AXIS]
        header=['sample_id']+cols+['Moisture','Oil','Protein','Starch']
        text=','.join(header)+'\n'+''.join(','.join(['S%02d'%i]+[str(.1+i*.001+j*.0001) for j in range(700)]+['LABEL_SECRET_NOT_NUMERIC']*4)+'\n' for i in range(64))
        raw=text.encode();calls=[];real=np.genfromtxt
        def capture(*a,**k):calls.append(k.get('usecols'));return real(*a,**k)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip';archive.parent.mkdir(parents=True)
            with zipfile.ZipFile(archive,'w') as z:z.writestr('data/corn_m5_approved_train.csv',raw)
            with mock.patch.object(ca,'ROOT',root),mock.patch.object(ca,'ARCHIVE_SHA',hashlib.sha256(archive.read_bytes()).hexdigest().upper()),mock.patch.object(ca,'CSV_SHA',hashlib.sha256(raw).hexdigest().upper()),mock.patch.object(np,'genfromtxt',side_effect=capture),mock.patch.object(ca,'training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')):
                X,ids=ca.training_spectra()
                self.assertEqual(X.shape,(64,700));self.assertEqual(ids[0],'S00');self.assertEqual(len(calls),1)
                self.assertEqual(calls[0],['sample_id']+cols)
                self.assertTrue(set(calls[0]).isdisjoint({'Moisture','Oil','Protein','Starch'}))
    def test_output_range_not_fabricated_and_formal_fails_closed(self):
        from webapp.corn_applicability import output_screen
        for target in ('moisture','oil','protein','starch'):
            r=output_screen([1.],target);self.assertEqual(r['status'],'OUTPUT_RANGE_UNVERIFIED');self.assertEqual(r['range_check'],'NOT_PERFORMED')
            with self.assertRaisesRegex(ValueError,'OUTPUT_RANGE_UNVERIFIED'):output_screen([1.],target,require_verified=True)
        with self.assertRaisesRegex(ValueError,'NONFINITE'):output_screen([float('nan')],'oil')
        with self.assertRaisesRegex(ValueError,'PHYSICALLY_IMPLAUSIBLE'):output_screen([-1.],'oil')
    def test_screen_default_never_calls_label_reader(self):
        from webapp import corn_applicability as ca
        rng=np.random.default_rng(42);r=rng.normal(size=(8,700));x=r[:1]
        with mock.patch.object(ca,'training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')),mock.patch.object(ca,'training_spectra',return_value=(r,['S']*8)):
            self.assertEqual(ca.screen(x)['status'],'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS')
    def test_reviewed_path_fails_before_legacy_label_access(self):
        from webapp import reviewed_corn,reviewed_handoff
        with mock.patch.object(reviewed_corn,'approved',side_effect=AssertionError('SHOULD_NOT_READ_LABELS')),mock.patch.object(reviewed_handoff,'approved_review',side_effect=AssertionError('SHOULD_NOT_LOAD')):
            with self.assertRaisesRegex(ValueError,'OUTPUT_RANGE_UNVERIFIED'):reviewed_corn.predict('oil','dataset')
            with self.assertRaisesRegex(ValueError,'OUTPUT_RANGE_UNVERIFIED'):reviewed_handoff.predict_reviewed('dataset')
    def test_four_mock_predictions_use_no_training_labels(self):
        if not TARGETS.is_file() or not PROTEIN.is_file():self.skipTest('DEPENDENCY_MISSING: set SPECAGENT_TEST_REFERENCES to directory containing the two model archives')
        from webapp import corn_applicability as ca
        from webapp.common import boot_engine
        import joblib
        boot_engine();from study_runtime import baselines
        X,ids=ca.training_spectra()
        for t in ('moisture','oil','protein','starch'):
            a=shadow_models.inspect_asset(t,TARGETS,PROTEIN);i=ids.index('CORN_P01')
            class Fake:
                def __init__(self):
                    self.candidate=a['candidate'];self.training_ids=a['training_ids'];self.channel_ids=a['channel_ids'];self.axis=AXIS;self.prep=self.x_scaler=self.y_scaler=self.model=object()
                def metadata(self):return a['metadata']
                def predict(self,x):return np.array([1.])
            with mock.patch.object(ca,'training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')),mock.patch('webapp.reviewed_handoff.require_approved_runtime'),mock.patch.object(baselines,'RegisteredBaselineRegressor',Fake),mock.patch.object(joblib,'load',return_value=Fake()):
                result=shadow_models.predict_shadow(t,X[i:i+1],AXIS,TARGETS,PROTEIN,allow_shadow=True,sample_id='CORN_P01')
            self.assertEqual(result['status'],'TRAINING_REPLAY_ONLY');self.assertEqual(result['output_screen']['status'],'OUTPUT_RANGE_UNVERIFIED')
            self.assertEqual(result['clinical_or_deployment_use'],'PROHIBITED');self.assertTrue(critic.check_shadow(result)['training_replay_only'])
    def test_critic_rejects_false_range_pass(self):
        from webapp.corn_applicability import screen,training_spectra
        X,ids=training_spectra();v={'target':'oil','status':'TRAINING_REPLAY_ONLY','modeler_allowed':True,'model_predict_called':True,'sample_identity':{'status':'TRAINING_SAMPLE_CONFIRMED'},'raw_prediction':1.,'ood':screen(X[:1],reference=X),'output_screen':{'status':'PASS_HEURISTIC_NOT_CONFIDENCE'},'clinical_or_deployment_use':'PROHIBITED'}
        with self.assertRaisesRegex(ValueError,'SHADOW_OUTPUT_RANGE_STATUS_INVALID'):critic.check_shadow(v)
if __name__=='__main__':unittest.main()
