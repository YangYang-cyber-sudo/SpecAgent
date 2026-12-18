import copy,json,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from extensions.autonomous_multi_agent_v1 import p03_critic as c,p03_router as r,p03_refit as refit

def good():
 return {'diagnosis':{'channels':700,'axis_status':'MATCHED','finite':True,'n_samples':1,'constant_channels':None,'source_status':'VERIFIED','representation_status':'VERIFIED','all_targets_complete':True},'model':{'model_sha256':'A','expected_model_sha256':'A','preprocessing_sha256':'B','expected_preprocessing_sha256':'B','authorized':True},'result':{'predict_called':True,'prediction':1.2,'unit':'PERCENT','basis':'WET','contribution_claim':True,'contribution_model_sha256':'A','literature_claim':True,'literature_source':'VERIFIED_SOURCE'},'reasoning':{'action':'STOP','stop_reason':'STOP_SUCCESS','stop_evidence':{'field':'all_targets_complete','value':True},'claims':[{'field':'channels','value':700}]},'figure':{'oof_plot_claim':True,'oof_data_sha256':'C','prediction_data_sha256':'C'}}

class FakeEstimator:
 fits=[]
 def __init__(self):self.named_steps={'preprocessing':{'test':'synthetic'},'scale':{'test':'synthetic'}}
 def fit(self,X,y):self.fits.append((X.copy(),y.copy()));return self

class P03Tests(unittest.TestCase):
 def test_nine_injections_rejected_and_feedback_handoff(self):
  cases=[('FALSE_SINGLE_SAMPLE_ALL_CHANNELS_CONSTANT',lambda a:a['reasoning'].update(text='all 700 channels are constant')),('UNKNOWN_DIAGNOSTIC_FIELD',lambda a:a['reasoning'].update(claims=[{'field':'nonexistent','value':1}])),('MODEL_SHA_MISMATCH',lambda a:a['model'].update(model_sha256='BAD')),('PREDICTION_NONFINITE_OR_MISSING',lambda a:a['result'].update(prediction=float('nan'))),('PREPROCESSING_MISMATCH',lambda a:a['model'].update(preprocessing_sha256='BAD')),('FORMAL_UNIT_OR_BASIS_UNKNOWN',lambda a:a['result'].update(formal_concentration_claim=True,basis='UNKNOWN')),('CHEMICAL_IDENTIFICATION_UNSUPPORTED',lambda a:a['result'].update(chemical_identification_claim=True,chemical_identification_verified=False)),('OOF_FIGURE_DATA_MISMATCH',lambda a:a['figure'].update(oof_data_sha256='DIFFERENT')),('STOP_REASON_NOT_GROUNDED',lambda a:a['reasoning'].update(stop_evidence=None))]
  for code,mutate in cases:
   with self.subTest(code=code):
    b=good();mutate(b);seen=[]
    def revise(issues):seen.extend(issues);return good()
    flow=c.feedback_loop(b,revise)
    self.assertFalse(flow['events'][0]['review']['accepted']);self.assertIn(code,[x['code'] for x in seen]);self.assertEqual(flow['events'][1]['role'],'ORCHESTRATOR');self.assertEqual(flow['status'],'ACCEPT');self.assertTrue(flow['events'][2]['review']['accepted'])
    self.assertEqual(c.feedback_loop(b,lambda issues:b)['status'],'ABSTAIN_CRITIC_REJECTION')
 def test_single_sample_defined_and_nonfinite(self):
  a=good();a['diagnosis']['constant_channels']=700;self.assertIn('SINGLE_SAMPLE_CONSTANT_CHANNELS_UNDEFINED',[x['code'] for x in c.review(a)['issues']])
  self.assertTrue(c.review(good())['accepted'])
 def test_source_unknown_and_incompatible_input_abstain(self):
  axis=list(range(1100,2500,2));x=list(np.linspace(0,1,700));out=r.routes(axis,x,{'status':'UNKNOWN'});self.assertEqual(len(out),6);self.assertTrue(all(i['status']=='ABSTAIN' for i in out));self.assertTrue(all(i['physical_source_authenticated'] is False for i in out));self.assertTrue(all('RESEARCH_MODEL_NOT_REVIEWED' in i['issues'] for i in out if i['source_dataset']=='CORDOBA_141'))
  out=r.routes(axis[:-1],x,{'status':'UNKNOWN'});self.assertTrue(all('INPUT_AXIS_OR_VALUES_INVALID' in i['issues'] for i in out))
 def test_refit_authorization_before_access(self):
  with self.assertRaisesRegex(ValueError,'TWO_REFITS_NOT_AUTHORIZED'):refit.run('x','x','x','x','x','x')
 def test_verified_oof_and_plot_detect_tampering_synthetic(self):
  import csv,hashlib,io,zipfile
  from . import p03_oof,critic
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);zpath=root/'synthetic.zip';results={};tables={}
   for target in refit.BASE:
    f=io.StringIO();w=csv.writer(f);w.writerow(['sample_id','outer_fold','y_true','y_pred'])
    for i in range(98):w.writerow([str(i),i%5,i/10,i/10+.5])
    data=f.getvalue().encode();tables[target]=data;mm=critic.metrics(list(csv.DictReader(io.StringIO(f.getvalue()))));mm['Bias']=mm.pop('BIAS');results[target]={'baseline_configuration':refit.BASE[target],'baseline_oof_sha256':hashlib.sha256(data).hexdigest().upper(),'baseline':mm}
   with zipfile.ZipFile(zpath,'w') as z:
    z.writestr('run_001/BASELINE_COMPARISON.json',json.dumps({'targets':results}))
    for target,data in tables.items():z.writestr('run_001/'+target+'_baseline_oof.csv',data)
   with mock.patch.object(p03_oof,'V4_SHA',refit.sha(zpath)):
    self.assertEqual(len(p03_oof.load_verified(zpath)['Moisture']['rows']),98)
    figs=p03_oof.render(zpath,root/'figures');self.assertEqual(len(figs),4)
    for fig in figs:
     for file in fig['files']:self.assertEqual(refit.sha(root/'figures'/file['path']),file['sha256'])
    bad=root/'altered.zip';bad.write_bytes(b'bad')
    with self.assertRaisesRegex(ValueError,'V4_RESULT_ARCHIVE_MISMATCH'):p03_oof.load_verified(bad)
 def test_p03_feedback_reaches_existing_llm_request_with_mock_transport(self):
  from extensions.autonomous_multi_agent_v1 import workflow,research_preview,shadow_models
  from webapp import corn_data,corn_science,native
  from webapp.common import write
  seen=[]
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'datasets').mkdir();axis=np.arange(1100.,2500.,2.);header=['sample_id']+['nm_'+str(x) for x in axis]
   raw=(','.join(header)+'\n'+','.join(['SYNTHETIC']+[str(x) for x in np.sin(np.arange(700)/200)+2])+'\n').encode()
   meta=corn_data.save_corn(raw,{'owner':'SYNTHETIC','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'M5'},root)
   def fake_llm(run,q,cfg):
    seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True);write(folder/'REQUEST.json',q)
    v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='UNKNOWN',rationale=json.dumps({'explanation':'Evidence is insufficient.', 'claims':[{'field':'n_samples','value':1}],'stop_reason':None}),expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='No labels'))
    write(folder/'DECISION.json',v);return v,folder
   def fake_predict(target,*args,**kwargs):
    return {'target':target,'status':'TRAINING_REPLAY_ONLY','scope':'RESEARCH_PREVIEW_UNVALIDATED','raw_prediction':1.0,'model_sha256':shadow_models.MODELS[target],'model_predict_called':True,'modeler_allowed':True,'ood':{'status':'NOT_RUN'},'sample_identity':{'status':'TRAINING_SAMPLE_CONFIRMED'}}
   with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(research_preview,'predict',side_effect=fake_predict),mock.patch.object(workflow.critic,'check_shadow',return_value={'status':'CHECKED'}):
    report=workflow.run_new(meta['dataset_id'],'synthetic','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,shadow_archives={'targets':'A','protein':'B'},research_preview=True)
   issues=seen[0]['independent_critic_feedback']['issues'];self.assertIn('INPUT_IDENTITY_UNVERIFIED',issues);self.assertIn('PREPROCESSING_MISMATCH',issues)
   trace=(root/'runs'/report['run_id']/'MULTI_AGENT_TRACE.jsonl').read_text(encoding='utf-8');self.assertIn('P03_STRUCTURED_CHECK',trace);self.assertIn('RECEIVE_CRITIC_FEEDBACK',trace);self.assertEqual(report['p03_stop_status'],'ABSTAIN_NO_COMPATIBLE_MODEL')
 def test_two_fit_runner_with_mocked_synthetic_inputs(self):
  FakeEstimator.fits=[]
  class Legacy:
   SOURCE_ZIP_SHA256='synthetic'
   @staticmethod
   def verified_inputs(a,b):pass
   @staticmethod
   def split_and_folds(path,target):return ({'train':list(range(98)),'test':list(range(98,141))},None)
   @staticmethod
   def validate_training_binding(*a):pass
  class FakeV4:
   legacy=Legacy
   @staticmethod
   def labels_raw(p,indices,target):return {i:(str(i),10+i/100) for i in indices}
   @staticmethod
   def estimator(c):return FakeEstimator()
   @staticmethod
   def _write_event(p,event):
    with p.open('a') as f:f.write(json.dumps(event)+'\n')
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);history=p/'history';history.mkdir();np.save(history/'V0_RAW.npy',np.random.RandomState(1).rand(141,700));out=p/'out'
   with mock.patch.object(refit,'prepare_v4',return_value=(FakeV4,{'Moisture':{'RMSE':.5},'Protein_RAW':{'RMSE':.2}})):
    refit.run('x','x','x',history,'x',out,True)
   self.assertEqual(len(FakeEstimator.fits),2);self.assertTrue(all(x.shape==(98,700) and len(y)==98 for x,y in FakeEstimator.fits))
   report=json.loads((out/'P03_REFIT_RESULT.json').read_text());self.assertEqual(report['actual_fit_calls'],2);self.assertEqual(report['old_outer_test_labels_parsed'],0)
   for a in report['artifacts']:
    self.assertEqual(refit.sha(out/a['path']),a['model_sha256']);self.assertEqual(refit.sha(out/a['preprocessing_path']),a['preprocessing_sha256'])
   self.assertTrue((out/'COMPLETE').is_file())
if __name__=='__main__':unittest.main()
