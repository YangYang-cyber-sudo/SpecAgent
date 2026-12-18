"""P01 sealed evidence plus synthetic LLM transport; no model prediction or real LLM."""
import json,os,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from . import workflow,replay_evidence
from webapp import corn_data,corn_science,native,corn_applicability
from webapp.common import write
ARCHIVE=Path(os.environ.get('SPECAGENT_P01_REPLAY_ARCHIVE',str(Path(__file__).resolve().parents[2]/'task_input/references/SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip')))

@unittest.skipUnless(ARCHIVE.is_file(),'Set SPECAGENT_P01_REPLAY_ARCHIVE to the original sealed archive')
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref,ids=corn_applicability.training_spectra();cls.X=ref[ids.index('CORN_P01'):ids.index('CORN_P01')+1]
    def test_sealed_reuse_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch('joblib.load',side_effect=AssertionError('MODEL_MUST_NOT_LOAD')),mock.patch('webapp.corn_applicability.training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')):
                r=replay_evidence.load_replay(ARCHIVE,self.X,np.arange(1100.,2500.,2.),['CORN_P01'],workflow.history_evidence(),corn_applicability.screen(self.X),d)
            self.assertEqual(r['new_predict_calls'],0);self.assertEqual(len(r['targets']),4)
            self.assertTrue(all(x['verdict']=='ABSTAIN_FORMAL_QUANTITATION' for x in r['critic_checks']))
            self.assertEqual(len(list((Path(d)/'sealed_replay_figures').glob('*.png'))),12)
        for ids,axis in [(['OTHER'],np.arange(1100.,2500.,2.)),(['CORN_P01'],np.arange(700.))]:
            with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(ValueError,'REPLAY_INPUT_'):
                replay_evidence.load_replay(ARCHIVE,self.X,axis,ids,workflow.history_evidence(),{},d)
    def test_altered_spectrum_and_archive_are_rejected(self):
        changed=self.X.copy();changed[0,0]+=0.001
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'REPLAY_INPUT_IDENTITY_MISMATCH'):
                replay_evidence.load_replay(ARCHIVE,changed,np.arange(1100.,2500.,2.),['CORN_P01'],{}, {},d)
            bad=Path(d)/'not_the_sealed_archive.zip';bad.write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError,'REPLAY_ARCHIVE_IDENTITY_MISMATCH'):
                replay_evidence.load_replay(bad,self.X,np.arange(1100.,2500.,2.),['CORN_P01'],{}, {},d)
    def test_preview_routes_four_models_without_formal_prediction(self):
        from . import research_preview
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            header=['sample_id']+['nm_'+str(float(x)) for x in np.arange(1100.,2500.,2.)]
            raw=(','.join(header)+'\n'+','.join(['CORN_P01']+[str(x) for x in self.X[0]])+'\n').encode()
            meta=corn_data.save_corn(raw,{'owner':'TEST','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'M5'},root)
            def fake(run,q,cfg):
                folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True);write(folder/'REQUEST.json',q)
                rationale=json.dumps({'explanation':'No approved quantitative output.', 'claims':[{'field':'n_samples','value':1}],'stop_reason':None})
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='UNKNOWN',rationale=rationale,expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='No labels'))
                write(folder/'DECISION.json',v);return v,folder
            deny={'status':'ABSTAIN','scope':'RESEARCH_PREVIEW_UNVALIDATED','reason':'TEST_ONLY','ood':{'status':'NOT_RUN'},'modeler_allowed':False,'model_predict_called':False}
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake),mock.patch.object(workflow,'reviewed_predictions',side_effect=AssertionError('FORMAL_PATH_USED')),mock.patch.object(research_preview,'predict',side_effect=lambda target,*a,**kw:dict(deny,target=target)) as call:
                report=workflow.run_new(meta['dataset_id'],'preview','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,shadow_archives={'targets':'A','protein':'B'},research_preview=True)
            self.assertEqual(call.call_count,4);self.assertEqual(report['development_shadow']['scope'],'RESEARCH_PREVIEW_UNVALIDATED');self.assertEqual(report['scientific_outcome'],'ABSTAIN')
            run=root/'runs'/report['run_id'];self.assertEqual(json.loads((run/'RUN.json').read_text())['budget_max_llm_requests'],2);self.assertEqual(json.loads((run/'MULTI_AGENT_CONFIG.json').read_text())['budget_llm_requests'],2)
            rejected={'accepted':False,'issues':['TEST_ONLY'],'data_limit':'NO_LABELS','model_limit':'UNKNOWN_NOT_TESTED'}
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake) as llm,mock.patch.object(workflow,'reviewed_predictions',side_effect=AssertionError('FORMAL_PATH_USED')),mock.patch.object(research_preview,'predict',side_effect=lambda target,*a,**kw:dict(deny,target=target)),mock.patch.object(workflow.critic,'review_decision',return_value=rejected):
                second=workflow.run_new(meta['dataset_id'],'preview2','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,shadow_archives={'targets':'A','protein':'B'},research_preview=True)
            self.assertEqual(llm.call_count,2);self.assertEqual(second['stop_reason'],'CRITIC_REJECTION_LIMIT_ABSTAIN')
    def test_real_receipts_with_mock_llm_feedback_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'datasets').mkdir()
            header=['sample_id']+['nm_'+str(float(x)) for x in np.arange(1100.,2500.,2.)]
            raw=(',' .join(header)+'\n'+','.join(['CORN_P01']+[str(x) for x in self.X[0]])+'\n').encode()
            meta=corn_data.save_corn(raw,{'owner':'TEST ONLY; EXISTING SEALED TRAINING ROW','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
            seen=[]
            def fake(run,q,cfg):
                seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=False);write(folder/'REQUEST.json',q)
                bad=len(seen)==1
                rationale=json.dumps({'explanation':'700/700 channels are constant' if bad else 'Training replay is not independent.', 'claims':[{'field':'n_samples','value':1}],'stop_reason':None})
                v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='UNKNOWN',rationale=rationale,expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='No labels'))
                corn_science.validate_decision(v,q);write(folder/'DECISION.json',v);return v,folder
            with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake),mock.patch('joblib.load',side_effect=AssertionError('NO_MODEL_LOAD')),mock.patch('webapp.corn_applicability.training',side_effect=AssertionError('NO_LABELS')),mock.patch.object(workflow,'reviewed_predictions',side_effect=AssertionError('NO_NEW_PREDICTION')):
                report=workflow.run_new(meta['dataset_id'],'P01 training replay only','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,replay_archive=ARCHIVE)
            self.assertEqual(len(seen),2);self.assertIn('FALSE_SINGLE_SAMPLE_ALL_CHANNELS_CONSTANT',seen[1]['independent_critic_feedback']['issues'])
            self.assertEqual(report['scientific_outcome'],'ABSTAIN');self.assertEqual(report['counts']['estimator_invocations'],0)
            self.assertEqual(report['sealed_training_replay']['new_predict_calls'],0)
            trace=(root/'runs'/report['run_id']/'MULTI_AGENT_TRACE.jsonl').read_text(encoding='utf-8')
            for role in ('ORCHESTRATOR','DIAGNOSTICIAN','PREPROCESSOR','MODELER','CRITIC','REPORTER'):self.assertIn('MULTI_AGENT_'+role,trace)
            self.assertIn('REJECT_FORMAL_OUTPUT',trace);self.assertIn('REJECT_DECISION',trace)
class WebEntryTests(unittest.TestCase):
    def test_create_authorized_dataset_bound_worker_and_no_retry(self):
        import io
        from types import SimpleNamespace
        from webapp.server import Handler
        from webapp.store import Store
        with tempfile.TemporaryDirectory() as d:
            store=Store(Path(d));raw=b'sample_id,nm_1100,nm_1102,nm_1104\nS1,0.1,0.3,0.2\n'
            data=corn_data.save_corn(raw,{'owner':'SYNTHETIC','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},Path(d))
            payload={'dataset_id':data['dataset_id'],'goal':'SYNTHETIC','seed':42,'authorize_real_llm':True,'development_only_confirmed':True,'sealed_p01_replay':False}
            class Fake:
                path='/api/corn/multi-agent/runs'
                app=SimpleNamespace(store=store,config='synthetic')
                def __init__(self,v):
                    b=json.dumps(v).encode();self.rfile=io.BytesIO(b);self.headers={'Content-Length':str(len(b))};self.response=None
                def checks(self,v):pass
                def send(self,value,status=200,**kwargs):self.response=(status,value)
            with mock.patch.object(native,'app_config',return_value={}):
                f=Fake(payload);Handler.do_POST(f)
                self.assertEqual(f.response[0],200);info=f.response[1];self.assertEqual(info['dataset_id'],data['dataset_id']);self.assertEqual(info['multi_agent']['allow_fits'],False)
                bad=Fake(dict(payload,authorize_real_llm=False));Handler.do_POST(bad);self.assertEqual(bad.response[0],400)
                preview=Fake(dict(payload,research_preview=True));Handler.do_POST(preview);self.assertEqual(preview.response[0],200);self.assertTrue(preview.response[1]['multi_agent']['research_preview']);self.assertEqual(preview.response[1]['budget_max_llm_requests'],2);self.assertEqual(info['budget_max_llm_requests'],3)
                conflict=Fake(dict(payload,research_preview=True,sealed_p01_replay=True));Handler.do_POST(conflict);self.assertEqual(conflict.response[0],400)
            proc=SimpleNamespace(pid=123,poll=lambda:None)
            with mock.patch('webapp.store.subprocess.Popen',return_value=proc) as launch:
                store.launch(info['run_id'],'config');self.assertIn('extensions.autonomous_multi_agent_v1.web_worker',launch.call_args.args[0])
            store.processes.clear();write(store.path(info['run_id'])/'STATUS.json',{'state':'BLOCKED'})
            with self.assertRaisesRegex(ValueError,'NO_AUTOMATIC_RETRY'):store.launch(info['run_id'],'config')

if __name__=='__main__':unittest.main()
