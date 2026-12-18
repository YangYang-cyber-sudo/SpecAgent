"""Synthetic model integration only: these are not Córdoba trained models."""
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
import joblib,numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from . import p03_inference as inf,p03_register as reg,p03_refit

class InferenceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.assets=cls.root/'assets';cls.assets.mkdir()
  code=Path(__file__).resolve().parents[2]/'p03_v4_code';sys.path.insert(0,str(code));import maize_v4 as v4
  source=Path(__file__).resolve().parents[2]/'research_preview_models.json';(cls.root/'research_preview_models.json').write_bytes(source.read_bytes());base=json.loads(source.read_text())
  rng=np.random.RandomState(42);ref=1+0.03*rng.normal(size=(98,700))+np.sin(np.linspace(0,10,700))[None,:]*.1;cls.ref=ref;art=[]
  for target in p03_refit.BASE:
   record=next(x for x in base['records'] if x['target']==target and x['source_dataset']=='CORDOBA_141');y=12+rng.normal(size=98);pipe=v4.estimator(p03_refit.BASE[target]).fit(ref,y)
   prep=cls.assets/(target+'_preprocessing.joblib');joblib.dump({'preprocessing':pipe.named_steps['preprocessing'],'scale':pipe.named_steps['scale']},prep,compress=3)
   refpath=cls.assets/(target+'_training_spectra.npy');np.save(refpath,ref,allow_pickle=False)
   model=cls.assets/(target+'_baseline_final.joblib');obj={'schema':'P03_CORDOBA_BASELINE_FINAL_V1','status':'RESEARCH_PREVIEW_UNVALIDATED_NOT_DEPLOYMENT','target':target,'candidate':p03_refit.BASE[target],'pipeline':pipe,'preprocessing_sha256':p03_refit.sha(prep),'training_spectra_sha256':p03_refit.sha(refpath),'training_indices':list(range(98)),'training_sample_ids':[str(i) for i in range(98)],'source_v4_sha256':p03_refit.V4_SHA,'baseline_development_oof_metrics':record['oof_metrics']}
   joblib.dump(obj,model,compress=3);art.append({'target':target,'path':model.name,'model_sha256':p03_refit.sha(model),'preprocessing_path':prep.name,'preprocessing_sha256':p03_refit.sha(prep),'training_spectra_path':refpath.name,'training_spectra_sha256':p03_refit.sha(refpath),'training_sample_hash':'SYNTHETIC_ID_HASH','oof_metrics':record['oof_metrics']})
  receipt=cls.assets/'P03_REFIT_RESULT.json';receipt.write_text(json.dumps({'actual_fit_calls':2,'old_outer_test_labels_parsed':0,'artifacts':art}));(cls.assets/'COMPLETE').touch()
  ledger=[]
  for a in art:
   event={'target':a['target'],'phase':'P03_FINAL_REFIT','candidate':p03_refit.BASE[a['target']],'training_indices':list(range(98)),'n_train':98}
   ledger.extend([dict(event,status='STARTED'),dict(event,status='COMPLETE',model_sha256=a['model_sha256'])])
  (cls.assets/'fit_ledger.jsonl').write_text('\n'.join(json.dumps(x) for x in ledger))
  cls.registry_file=cls.root/'registry.json';reg.register(cls.root,cls.assets,cls.registry_file,p03_refit.sha(receipt),'SYNTHETIC_REVIEWER',True);cls.registry=json.loads(cls.registry_file.read_text());cls.axis=np.arange(1100.,2500.,2.);cls.x=ref[:1]+1e-7;cls.meta={'axis_unit':'nm','instrument':'USER_CORN','representation':'UNKNOWN'}
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def infer(self,target,**kwargs):
  params={'X':self.x,'axis':self.axis,'meta':self.meta,'registry':self.registry,'asset_root':self.root};params.update(kwargs)
  with mock.patch('webapp.reviewed_handoff.require_approved_runtime',return_value=None),mock.patch('webapp.corn_applicability.training',side_effect=AssertionError('LABEL_READER_FORBIDDEN')),mock.patch('webapp.corn_applicability.training_spectra',side_effect=AssertionError('OTHER_REFERENCE_FORBIDDEN')),mock.patch.object(SVR,'fit',side_effect=AssertionError('NO_FIT_DURING_PREDICTION')),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT_DURING_PREDICTION')):return inf.infer(target,**params)
 def test_two_synthetic_real_pipeline_predictions_and_contributions(self):
  for target in ('Moisture','Protein_RAW'):
   with self.subTest(target=target):
    out=self.infer(target);self.assertEqual(out['status'],'RESEARCH_PREVIEW_UNVALIDATED',out);self.assertTrue(out['model_predict_called']);self.assertFalse(out['physical_source_authenticated']);self.assertEqual(out['new_fits'],0)
    self.assertEqual(out['sample_sha256'],inf.sample_hash(self.x));self.assertEqual(out['ood']['status'],'DEVELOPMENT_DISTRIBUTION_SCREEN_PASS')
    r=next(x for x in self.registry['records'] if x.get('target')==target and x.get('source_dataset')=='CORDOBA_141');raw=joblib.load(self.root/r['model_path']);self.assertAlmostEqual(out['prediction'],float(raw['pipeline'].predict(self.x).reshape(-1)[0]),places=10)
    if target=='Protein_RAW':self.assertAlmostEqual(np.mean(np.square(out['contribution']['vip'])),1.0);self.assertAlmostEqual(out['contribution']['reconstructed_prediction'],out['prediction'])
    else:self.assertEqual(len(out['contribution']['windows']),28)
    figs=inf.render(out,self.axis,self.root/'figures');self.assertEqual(figs['model_sha256'],out['model_sha256']);self.assertEqual(figs['sample_sha256'],out['sample_sha256'])
 def test_sha_and_preprocess_mismatch_refused_before_load(self):
  for field in ('model_sha256','preprocessing_sha256'):
   registry=copy.deepcopy(self.registry);next(x for x in registry['records'] if x.get('target')=='Moisture' and x.get('source_dataset')=='CORDOBA_141')[field]='0'*64
   with mock.patch('joblib.load',side_effect=AssertionError('NO_MODEL_LOAD')):
    out=self.infer('Moisture',registry=registry)
   self.assertEqual(out['status'],'ABSTAIN');self.assertFalse(out['model_predict_called']);self.assertIn('MISMATCH',out['reason'])
 def test_inputs_and_ood_refused(self):
  for vals in ({'axis':self.axis[:-1]},{'X':np.full((1,700),np.nan)},{'X':self.x[:,:699]},{'X':self.x+100},{'meta':dict(self.meta,instrument='M5')},{'meta':dict(self.meta,representation='REFLECTANCE')}):
   with self.subTest(keys=vals.keys()):
    out=self.infer('Moisture',**vals);self.assertEqual(out['status'],'ABSTAIN');self.assertFalse(out['model_predict_called'])
  self.assertEqual(self.infer('Moisture',X=self.x+100)['reason'],'ABSTAIN_OOD')
 def test_formal_refused_preview_allowed_and_other_targets_unavailable(self):
  self.assertEqual(self.infer('Moisture',mode='FORMAL_DEPLOYMENT')['reason'],'FORMAL_DEPLOYMENT_NOT_AUTHORIZED');self.assertEqual(self.infer('Oil')['reason'],'TARGET_UNAVAILABLE');self.assertEqual(self.infer('Protein_RAW')['status'],'RESEARCH_PREVIEW_UNVALIDATED')
 def test_embedded_preprocessing_binding_and_receipt_required(self):
  regcopy=copy.deepcopy(self.registry);rec=next(x for x in regcopy['records'] if x.get('target')=='Protein_RAW' and x.get('source_dataset')=='CORDOBA_141');rec['refit_result_sha256']='0'*64
  self.assertEqual(self.infer('Protein_RAW',registry=regcopy)['reason'],'REFIT_RECEIPT_SHA_MISMATCH')
 def test_prediction_and_contribution_failures_abstain(self):
  for failure in (RuntimeError('SYNTHETIC_PREDICT_FAILURE'),np.array([np.nan])):
   with self.subTest(failure=str(failure)):
    args={'side_effect':failure} if isinstance(failure,Exception) else {'return_value':failure}
    with mock.patch('sklearn.pipeline.Pipeline.predict',**args):out=self.infer('Moisture')
    self.assertEqual(out['status'],'ABSTAIN');self.assertFalse(out['model_predict_called']);self.assertNotIn('prediction',out);self.assertEqual(out['reason'],'SYNTHETIC_PREDICT_FAILURE' if isinstance(failure,Exception) else 'MODEL_OUTPUT_INVALID')
  for target in ('Moisture','Protein_RAW'):
   with self.subTest(target=target),mock.patch.object(inf,'contribution',side_effect=RuntimeError('SYNTHETIC_CONTRIBUTION_FAILURE')):
    out=self.infer(target)
   self.assertEqual(out['status'],'ABSTAIN');self.assertTrue(out['model_predict_called']);self.assertNotIn('prediction',out);self.assertNotIn('contribution',out);self.assertEqual(out['reason'],'SYNTHETIC_CONTRIBUTION_FAILURE')
 def test_fresh_process_can_load_pinned_pipeline_code(self):
  import subprocess
  query=self.root/'query.npy';np.save(query,self.x,allow_pickle=False)
  script="import json,sys,numpy as np; import webapp.reviewed_handoff as h; h.require_approved_runtime=lambda:None; from extensions.autonomous_multi_agent_v1.p03_inference import infer; r=infer('Protein_RAW',np.load(sys.argv[2]),np.arange(1100.,2500.,2.),{'axis_unit':'nm','instrument':'USER_CORN','representation':'UNKNOWN'},json.load(open(sys.argv[1])),sys.argv[3]); print(json.dumps({'status':r['status'],'reason':r.get('reason')})); assert r['status']=='RESEARCH_PREVIEW_UNVALIDATED'"
  subprocess.run([sys.executable,'-B','-c',script,str(self.registry_file),str(query),str(self.root)],check=True,capture_output=True,text=True)
 def test_registration_requires_explicit_review(self):
  with self.assertRaisesRegex(ValueError,'RESEARCH_REVIEW_CONFIRMATION_REQUIRED'):reg.register(self.root,self.assets,self.root/'other.json','A'*64,'',False)
 def test_actual_upload_api_preserves_representation_and_dataset_binding(self):
  import base64,io
  from types import SimpleNamespace
  from webapp.server import Handler
  from webapp.store import Store
  from webapp.corn_data import load_corn
  with tempfile.TemporaryDirectory() as td:
   store=Store(Path(td));header=['sample_id']+['nm_'+str(x) for x in self.axis];raw=(','.join(header)+'\n'+','.join(['SYNTHETIC']+[str(x) for x in self.x[0]])+'\n').encode()
   payload={'content_base64':base64.b64encode(raw).decode(),'mapping':{'owner':'USER_DECLARED_SOURCE_UNSPECIFIED','instrument':'USER_CORN','representation':'REFLECTANCE','axis_unit':'UNKNOWN','axis_origin':'UNKNOWN'},'development_only_confirmed':True}
   class Fake:
    path='/api/corn/datasets';app=SimpleNamespace(store=store)
    def __init__(self):
     b=json.dumps(payload).encode();self.rfile=io.BytesIO(b);self.headers={'Content-Length':str(len(b))};self.response=None
    def checks(self,v):pass
    def send(self,value,status=200,**kwargs):self.response=(status,value)
   f=Fake();Handler.do_POST(f);self.assertEqual(f.response[0],200);data,ys,meta=load_corn(f.response[1]['dataset_id'],store.root);self.assertEqual(meta['corn']['representation_declared'],'REFLECTANCE');self.assertEqual(meta['diagnostic']['axis_unit'],'nm');self.assertEqual(meta['corn']['axis_unit_evidence'],'EXPLICIT_NM_COLUMN_PREFIX_NOT_INSTRUMENT_ATTESTATION');self.assertFalse(ys);self.assertEqual(data['X'].shape,(1,700))
   payload['content_base64']=base64.b64encode(raw.replace(b'nm_',b'')).decode();g=Fake();Handler.do_POST(g);self.assertEqual(g.response[0],200);_,_,numeric_meta=load_corn(g.response[1]['dataset_id'],store.root);self.assertEqual(numeric_meta['diagnostic']['axis_unit'],'UNKNOWN')
 def test_synthetic_upload_workflow_and_receipts_with_mock_llm(self):
  from . import workflow
  from webapp import corn_data,corn_science,native
  from webapp.common import ROOT,write
  registry_path=ROOT/'task_input/references/P03_CORDOBA_RESEARCH_REGISTRY.json';orig_is_file=Path.is_file;orig_read=Path.read_text;real_infer=inf.infer;seen=[]
  def is_file(p):return True if p==registry_path else orig_is_file(p)
  def read_text(p,*a,**kw):return self.registry_file.read_text() if p==registry_path else orig_read(p,*a,**kw)
  def infer(target,X,axis,meta,registry,asset_root,**kw):return real_infer(target,X,axis,meta,registry,self.root,**kw)
  def fake_llm(run,q,cfg):
   seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True);write(folder/'REQUEST.json',q)
   v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='UNKNOWN',rationale=json.dumps({'explanation':'Research preview only.','claims':[{'field':'n_samples','value':1}],'stop_reason':None}),expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='Unverified'))
   write(folder/'DECISION.json',v);return v,folder
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'datasets').mkdir();header=['sample_id']+['nm_'+str(x) for x in self.axis];raw=(','.join(header)+'\n'+','.join(['SYNTHETIC']+[str(x) for x in self.x[0]])+'\n').encode()
   meta=corn_data.save_corn(raw,{'owner':'SYNTHETIC','id':'sample_id','axis_unit':'nm','axis_origin':'UNKNOWN','instrument':'USER_CORN'},root)
   with mock.patch.object(Path,'is_file',is_file),mock.patch.object(Path,'read_text',read_text),mock.patch('webapp.reviewed_handoff.require_approved_runtime',return_value=None),mock.patch.object(inf,'infer',side_effect=infer),mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(SVR,'fit',side_effect=AssertionError('NO_FIT')),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):
    report=workflow.run_new(meta['dataset_id'],'synthetic preview','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,research_preview=True)
   self.assertEqual(report['p03_stop_status'],'STOP_SUCCESS_RESEARCH_PREVIEW',report['cordoba_preview']);self.assertEqual(report['scientific_outcome'],'RESEARCH_PREVIEW_UNVALIDATED');self.assertEqual(len(report['cordoba_preview']),2);self.assertEqual(seen[0]['critic_evidence']['cordoba_preview_accepted_count'],2)
   run=root/'runs'/report['run_id'];receipt=json.loads((run/'P03_INFERENCE_RECEIPT.json').read_text());self.assertEqual([x['prediction'] for x in receipt['targets']],[x['prediction'] for x in report['cordoba_preview']])
   import subprocess
   script="const fs=require('fs'),vm=require('vm'),assert=require('assert');const report=JSON.parse(fs.readFileSync(0,'utf8'));const s=fs.readFileSync('static/corn.js','utf8'),a=s.indexOf(' if(c.multi_agent_report?.cordoba_preview?.length)'),b=s.indexOf('\\n trace+=`<details',a);const v={c:{multi_agent_report:report},trace:'',esc:x=>String(x),jsonButton:()=>''};vm.createContext(v);vm.runInContext(s.slice(a,b),v);for(const t of report.cordoba_preview)assert(v.trace.includes(String(t.prediction)));console.log('SYNTHETIC_RECEIPT_MATCHES_RENDERED_TEXT');"
   checked=subprocess.run(['node','-e',script],input=json.dumps(report),text=True,capture_output=True,check=True);self.assertIn('SYNTHETIC_RECEIPT_MATCHES_RENDERED_TEXT',checked.stdout)
   trace=(run/'MULTI_AGENT_TRACE.jsonl').read_text(encoding='utf-8')
   for role in ('ORCHESTRATOR','DIAGNOSTICIAN','PREPROCESSOR','MODELER','CRITIC','REPORTER'):self.assertIn('MULTI_AGENT_'+role,trace)
   self.assertTrue(any(f.get('path','').startswith('p03_contributions/') for f in report['figures']))
   rejected={'accepted':False,'issues':['SYNTHETIC_UNSUPPORTED_CLAIM'],'data_limit':'NO_LABELS','model_limit':'UNKNOWN_NOT_TESTED'};seen.clear()
   with mock.patch.object(Path,'is_file',is_file),mock.patch.object(Path,'read_text',read_text),mock.patch('webapp.reviewed_handoff.require_approved_runtime',return_value=None),mock.patch.object(inf,'infer',side_effect=infer),mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(workflow.critic,'review_decision',return_value=rejected),mock.patch.object(SVR,'fit',side_effect=AssertionError('NO_FIT')),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):
    rejected_report=workflow.run_new(meta['dataset_id'],'synthetic rejection','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,research_preview=True)
   self.assertEqual(len(seen),2);self.assertIn('SYNTHETIC_UNSUPPORTED_CLAIM',seen[1]['independent_critic_feedback']['issues']);self.assertEqual(rejected_report['p03_stop_status'],'ABSTAIN_CRITIC_REJECTION');self.assertTrue(all('prediction' not in t for t in rejected_report['cordoba_preview']))
   seen.clear()
   with mock.patch.object(Path,'is_file',is_file),mock.patch.object(Path,'read_text',read_text),mock.patch('webapp.reviewed_handoff.require_approved_runtime',return_value=None),mock.patch.object(inf,'infer',side_effect=infer),mock.patch.object(inf,'contribution',side_effect=RuntimeError('SYNTHETIC_CONTRIBUTION_FAILURE')),mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(SVR,'fit',side_effect=AssertionError('NO_FIT')),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):
    failure_report=workflow.run_new(meta['dataset_id'],'synthetic contribution failure','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,research_preview=True)
   self.assertEqual(failure_report['scientific_outcome'],'ABSTAIN');self.assertNotEqual(failure_report['p03_stop_status'],'STOP_SUCCESS_RESEARCH_PREVIEW')
   for value in failure_report['cordoba_preview']:
    self.assertEqual(value['status'],'ABSTAIN');self.assertTrue(value['model_predict_called']);self.assertNotIn('prediction',value);self.assertNotIn('contribution',value);self.assertEqual(value['reason'],'SYNTHETIC_CONTRIBUTION_FAILURE')
   self.assertIn('PREVIEW_ABSTAIN',seen[0]['independent_critic_feedback']['issues'])
if __name__=='__main__':unittest.main()
