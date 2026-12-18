import base64,csv,io,json,math,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np
from . import m5_candidate as m5

ROOT=Path(__file__).resolve().parents[2]
P07=(ROOT/'examples/M5_P07_REAL_SPECTRUM.csv').read_bytes()
EXPECTED=9.731507434241255

def mutate(fn):
 rows=list(csv.reader(io.StringIO(P07.decode('utf-8-sig'))));fn(rows);s=io.StringIO(newline='');csv.writer(s,lineterminator='\n').writerows(rows);return s.getvalue().encode()

class CandidateTests(unittest.TestCase):
 def test_real_p07_uploaded_and_predicted_no_fit(self):
  from webapp.server import Handler
  from webapp.store import Store
  from webapp.corn_data import load_corn
  from sklearn.cross_decomposition import PLSRegression
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);store=Store(root);payload={'content_base64':base64.b64encode(P07).decode(),'mapping':{'owner':'USER_DECLARED_SOURCE_PUBLIC','axis_unit':'nm','axis_origin':'UNKNOWN','representation':'UNKNOWN'},'development_only_confirmed':True}
   class Fake:
    path='/api/corn/datasets';app=SimpleNamespace(store=store,config={})
    def __init__(self):
     b=json.dumps(payload).encode();self.rfile=io.BytesIO(b);self.headers={'Content-Length':str(len(b))};self.response=None
    def checks(self,v):pass
    def send(self,value,status=200,**kwargs):self.response=(status,value)
   handler=Fake();Handler.do_POST(handler);self.assertEqual(handler.response[0],200);meta=handler.response[1];data,ys,meta=load_corn(meta['dataset_id'],root);self.assertFalse(ys)
   self.assertEqual((root/'datasets'/meta['dataset_id']/'source.csv').read_bytes(),P07)
   from webapp import native
   req={'dataset_id':meta['dataset_id'],'goal':'Inspect P07','seed':42,'authorize_real_llm':True,'development_only_confirmed':True,'sealed_p01_replay':False,'research_preview':True,'m5_candidate':True}
   f=Fake();f.path='/api/corn/multi-agent/runs';body=json.dumps(req).encode();f.rfile=io.BytesIO(body);f.headers={'Content-Length':str(len(body))}
   with mock.patch.object(native,'app_config',return_value={}):Handler.do_POST(f)
   self.assertEqual(f.response[0],200,f.response);self.assertIs(f.response[1]['multi_agent']['m5_candidate'],True);self.assertIs(f.response[1]['multi_agent']['allow_fits'],False)
   with mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FITS')):result=m5.predict_moisture(P07,'nm','UNKNOWN',data['X'],data['axis'])
   self.assertEqual(result['status'],'RESEARCH_CANDIDATE_PREDICTION',result);self.assertAlmostEqual(result['prediction'],EXPECTED,places=10);self.assertTrue(m5.review(P07,'nm','UNKNOWN',result)['accepted'])
   self.assertEqual(result['unit'],'SOURCE_NATIVE_VALUE_UNIT_UNVERIFIED');self.assertIs(result['deployment_approved'],False);self.assertIs(result['independent_validation'],False)
 def test_axis_and_input_fail_closed(self):
  cases=[(mutate(lambda r:(r[0].pop(),r[1].pop())),'EXPECTED_700_SPECTRAL_CHANNELS'),(mutate(lambda r:r[0].__setitem__(3,r[0][2])),'WAVELENGTH_AXIS_OR_ORDER_MISMATCH'),(mutate(lambda r:(r[0].__setitem__(2,'1102'),r[0].__setitem__(3,'1100'))),'WAVELENGTH_AXIS_OR_ORDER_MISMATCH'),(mutate(lambda r:r[1].__setitem__(10,'NaN')),'SPECTRUM_NONFINITE'),(mutate(lambda r:r[1].__setitem__(1,'MP5')),'INSTRUMENT_MISMATCH_M5_REQUIRED')]
  for raw,reason in cases:
   with self.subTest(reason=reason):
    result=m5.predict_moisture(raw,'nm','UNKNOWN');self.assertEqual(result['status'],'ABSTAIN');self.assertEqual(result['reason'],reason);self.assertFalse(result['model_predict_invoked']);self.assertNotIn('prediction',result)
  self.assertEqual(m5.predict_moisture(P07,'UNKNOWN','UNKNOWN')['reason'],'AXIS_UNIT_NOT_CONFIRMED_NM')
  self.assertEqual(m5.predict_moisture(P07,'nm','REFLECTANCE')['reason'],'SIGNAL_REPRESENTATION_INCOMPATIBLE_OR_UNVERIFIED')
  self.assertEqual(m5.predict_moisture(P07,'nm','UNKNOWN',source_declaration='USER_DECLARED_SOURCE_SIMULATED')['reason'],'SIMULATED_SOURCE_NOT_REAL_M5')
 def test_unverified_spectrum_never_uses_model(self):
  raw=mutate(lambda r:r[1].__setitem__(10,str(float(r[1][10])+0.00001)))
  with mock.patch.object(m5,'load_candidate',side_effect=AssertionError('MODEL_MUST_NOT_LOAD')):
   result=m5.predict_moisture(raw,'nm','UNKNOWN')
  self.assertEqual(result['reason'],'M5_SOURCE_DECLARATION_REQUIRED');self.assertFalse(result['model_predict_invoked'])
 def test_unlisted_id_is_not_a_gate_synthetic_mechanics_only(self):
  raw=mutate(lambda r:r[1].__setitem__(0,'SYNTHETIC_NEW_ID'))
  info=m5.validate_input(raw,'nm','UNKNOWN',source_declaration='PUBLIC')
  self.assertEqual(info['source_evidence']['status'],'USER_DECLARED_NOT_INDEPENDENTLY_VERIFIED')
 def test_distinct_historical_p10_real_spectrum_no_fit(self):
  from sklearn.cross_decomposition import PLSRegression
  raw=(ROOT/'examples/M5_P10_REAL_SPECTRUM.csv').read_bytes()
  with mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):result=m5.predict_moisture(raw,'nm','UNKNOWN',source_declaration='PUBLIC')
  self.assertEqual(result['status'],'RESEARCH_CANDIDATE_PREDICTION',result);self.assertEqual(result['sample_id'],'CORN_P10');self.assertTrue(m5.review(raw,'nm','UNKNOWN',result,source_declaration='PUBLIC')['accepted'])
 def test_model_hash_mismatch_and_loading_failure(self):
  hashes=dict(m5.ASSET_HASHES);hashes['moisture_candidate.joblib']='0'*64
  with mock.patch.object(m5,'ASSET_HASHES',hashes):
   r=m5.predict_moisture(P07,'nm','UNKNOWN');self.assertEqual(r['status'],'ABSTAIN');self.assertIn('TRUSTED_ASSET_SHA_MISMATCH',r['reason']);self.assertNotIn('prediction',r)
  with mock.patch('joblib.load',side_effect=RuntimeError('SYNTHETIC_MODEL_LOAD_FAILURE')):
   r=m5.predict_moisture(P07,'nm','UNKNOWN');self.assertEqual(r['status'],'ABSTAIN');self.assertEqual(r['reason'],'SYNTHETIC_MODEL_LOAD_FAILURE');self.assertFalse(r['model_predict_invoked'])
 def test_prediction_failure_and_critic(self):
  fake=mock.Mock();fake.predict.side_effect=ValueError('SYNTHETIC_PREDICTION_ERROR')
  with mock.patch.object(m5,'load_candidate',return_value=fake):r=m5.predict_moisture(P07,'nm','UNKNOWN')
  self.assertEqual(r['status'],'ABSTAIN');self.assertTrue(r['model_predict_invoked']);self.assertFalse(r['model_predict_called']);self.assertNotIn('prediction',r)
  fake.predict.side_effect=None;fake.predict.return_value=np.array([float('nan')])
  with mock.patch.object(m5,'load_candidate',return_value=fake):r=m5.predict_moisture(P07,'nm','UNKNOWN')
  self.assertEqual(r['reason'],'PREDICTION_NONFINITE_OR_SHAPE');self.assertNotIn('prediction',r)
  r=m5.predict_moisture(P07,'nm','UNKNOWN');r['prediction']=float('nan');r['model_sha256']='BAD'
  checked=m5.review(P07,'nm','UNKNOWN',r);self.assertFalse(checked['accepted']);self.assertIn('MODEL_SHA_MISMATCH',checked['issues']);self.assertIn('PREDICTION_INVALID_OR_NOT_EXECUTED',checked['issues'])
  r=m5.predict_moisture(P07,'nm','UNKNOWN');r['preprocessing']['window']=7;self.assertIn('PREPROCESSING_CONTRACT_MISMATCH',m5.review(P07,'nm','UNKNOWN',r)['issues'])
 def test_workflow_real_p07_mock_llm_and_feedback(self):
  from . import workflow,role_transport
  from webapp import corn_data,corn_science,native
  from webapp.common import write
  from sklearn.cross_decomposition import PLSRegression
  seen=[]
  def fake_llm(run,q,cfg):
   seen.append(q);folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True);write(folder/'REQUEST.json',q)
   decision=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='HYPOTHESIS_ONLY',target=None,candidate_id=None,band_id=None,hypothesis='UNKNOWN',rationale=json.dumps({'explanation':'Research candidate only.','claims':[{'field':'n_samples','value':1}],'stop_reason':None}),expected_effect='Unknown',falsification='Not tested',citations=[],review=dict(receipt_ids=[],state='INSUFFICIENT_EVIDENCE',reason='Unverified'))
   write(folder/'DECISION.json',decision);return decision,folder
  real_trace=workflow.trace
  def mock_trace(run,role,action,reason,payload):
   if action=='SCIENTIFIC_DECISION':payload=dict(payload,source='MOCK_LLM_TEST_ONLY')
   return real_trace(run,role,action,reason,payload)
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'datasets').mkdir();meta=corn_data.save_corn(P07,{'owner':'USER_DECLARED_PUBLIC','axis_unit':'nm','axis_origin':'UNKNOWN','representation':'UNKNOWN'},root)
   mock_role={'mode':'LIVE','decision':{'action':'PLAN'},'test_context':'MOCK_ONLY'}
   with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(role_transport,'invoke',return_value=mock_role),mock.patch.object(workflow,'trace',side_effect=mock_trace),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):
    result=workflow.run_new(meta['dataset_id'],'Inspect P07','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,research_preview=True,m5_candidate=True)
   self.assertEqual(result['scientific_outcome'],'RESEARCH_CANDIDATE_PREDICTION',result);self.assertAlmostEqual(result['m5_candidate']['prediction'],EXPECTED,places=10);self.assertTrue(seen[0]['m5_moisture_candidate']['critic_review']['accepted'])
   run=root/'runs'/result['run_id'];self.assertTrue((run/'MULTI_AGENT_REPORT.json').exists());trace=(run/'MULTI_AGENT_TRACE.jsonl').read_text()
   import subprocess
   script="const fs=require('fs'),vm=require('vm'),assert=require('assert');const report=JSON.parse(fs.readFileSync(0,'utf8'));const s=fs.readFileSync('static/corn.js','utf8'),a=s.indexOf(' if(c.multi_agent_report?.m5_candidate)'),b=s.indexOf(' if(c.multi_agent_report?.cordoba_preview',a);const v={c:{multi_agent_report:report},trace:'',esc:x=>String(x),jsonButton:()=>'',refButton:()=>''};assert(a>=0&&b>a);vm.createContext(v);vm.runInContext(s.slice(a,b),v);assert(v.trace.includes(String(report.m5_candidate.prediction)));assert(v.trace.includes('ABSTAIN'));console.log('P07_RECEIPT_MATCHES_RENDERED_TEXT');"
   checked=subprocess.run(['node','-e',script],input=json.dumps(result),text=True,capture_output=True,check=True);self.assertIn('P07_RECEIPT_MATCHES_RENDERED_TEXT',checked.stdout)
   for role in ('ORCHESTRATOR','DIAGNOSTICIAN','CHEMISTRY','PREPROCESSOR','MODELER','CRITIC','REPORTER'):self.assertIn('MULTI_AGENT_'+role,trace)
   self.assertIn('MOCK_LLM_TEST_ONLY',trace)
   self.assertEqual([x['status'] for x in result['m5_candidate']['other_targets']],['ABSTAIN']*3)
   artifact=os.environ.get('SPECAGENT_M5_TEST_ARTIFACT')
   if artifact:
    import shutil
    output=Path(artifact);output.mkdir(parents=True,exist_ok=False)
    for name in ('MULTI_AGENT_REPORT.json','MULTI_AGENT_TRACE.jsonl','M5_CANDIDATE_RECEIPT.json'):shutil.copy2(run/name,output/name)
    (output/'TEST_CONTEXT.json').write_text(json.dumps({'scope':'LOCAL_SOFTWARE_TEST_P07_HISTORICAL_NOT_INDEPENDENT','model':'REAL_HASH_VERIFIED_M5_CANDIDATE','P07':'REAL_FROZEN_UNLABELLED_SPECTRUM','LLM':'MOCK_ONLY_NO_REAL_HEADLESS_CALL','actual_model_fits':0,'real_llm_calls':0,'actual_model_predictions':1,'scientific_validation':'NOT_PERFORMED'},indent=2)+'\n')
   seen.clear();rejected={'accepted':False,'issues':['INJECTED_CRITIC_FAILURE'],'status':'RESEARCH_REVIEW_ONLY'}
   with mock.patch.object(native,'transport',return_value={}),mock.patch.object(corn_science,'infer_decision',side_effect=fake_llm),mock.patch.object(role_transport,'invoke',return_value=mock_role),mock.patch.object(m5,'review',return_value=rejected),mock.patch.object(PLSRegression,'fit',side_effect=AssertionError('NO_FIT')):
    r=workflow.run_new(meta['dataset_id'],'Critic rejection','FULL_SPECAGENT',{},False,42,root,development_only_confirmed=True,research_preview=True,m5_candidate=True)
   self.assertEqual(r['m5_candidate']['status'],'ABSTAIN');self.assertNotIn('prediction',r['m5_candidate']);self.assertIn('INJECTED_CRITIC_FAILURE',seen[0]['independent_critic_feedback']['issues'])
if __name__=='__main__':unittest.main()
