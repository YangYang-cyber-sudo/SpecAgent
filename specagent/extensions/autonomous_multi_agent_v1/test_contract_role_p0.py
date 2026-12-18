import json,tempfile,unittest
from pathlib import Path
from unittest import mock
from . import instrument_contract as c,role_transport as r

class Tests(unittest.TestCase):
 def setUp(self):
  self.axis=list(range(1100,2500,2));self.fields={'instrument_model':'M5','verification_status':'VERIFIED_BY_AUTHORIZED_REVIEWER',**{k:'SYNTHETIC_'+k for k in c.REQUIRED}};self.review={'verification_status':'VERIFIED_BY_AUTHORIZED_REVIEWER','evidence_sha256':'SYNTHETIC','reviewer':'TEST_ONLY','training_profile_sha256':c.object_sha(self.fields),'input_profile_sha256':c.object_sha({k:self.fields[k] for k in ('instrument_model',)+c.REQUIRED})}
 def test_synthetic_contract_does_not_use_sample_identity(self):
  a=dict(self.fields,sample_id='NEW_ID_A',sha256='A');b=dict(self.fields,sample_id='NEW_ID_B',sha256='B')
  with mock.patch.object(c,'TRUSTED_TRAINING_PROFILE_SHA256',{c.object_sha(self.fields)}),mock.patch.object(c,'TRUSTED_REVIEW_SHA256',{c.object_sha(self.review)}):
   self.assertEqual(c.compatibility(self.fields,a,self.axis,trusted_review=self.review)['status'],'RESEARCH_CANDIDATE_ELIGIBLE')
   self.assertEqual(c.compatibility(self.fields,b,self.axis,trusted_review=self.review)['status'],'RESEARCH_CANDIDATE_ELIGIBLE')
  self.assertEqual(c.compatibility(self.fields,a,self.axis,trusted_review=self.review)['status'],'ABSTAIN')
 def test_unknown_training_contract_fails_closed(self):
  profile=json.loads((Path(__file__).parent/'instrument_profiles/CORN_M5_INSTRUMENT_PROFILE_V1.json').read_text())
  r=c.compatibility(profile,self.fields,self.axis,trusted_review=self.review);self.assertEqual(r['status'],'ABSTAIN');self.assertIn('TRAINING_SPECTRAL_REPRESENTATION_UNVERIFIED',r['issues'])
 def test_mismatch_and_user_declaration_fail(self):
  for change in ({'instrument_model':'MP5'},{'spectral_representation':'DIFFERENT'}):
   p=dict(self.fields,**change);self.assertEqual(c.compatibility(self.fields,p,self.axis,trusted_review=self.review)['status'],'ABSTAIN')
  self.assertEqual(c.compatibility(self.fields,self.fields,self.axis)['status'],'ABSTAIN')
  self.assertEqual(c.compatibility(self.fields,self.fields,list(reversed(self.axis)),trusted_review=self.review)['status'],'ABSTAIN')
 def test_mock_is_explicit_and_schema_validated(self):
  def fake(q):return json.dumps({'role':q['role'],'request_id':q['request_id'],'action':'PLAN','evidence_refs':['d'],'rationale':'Synthetic evidence.'})
  with tempfile.TemporaryDirectory() as td:
   record=r.invoke('ORCHESTRATOR',{'d':'TEST'},None,None,Path(td)/'call','MOCK',mock_backend=fake)
   self.assertEqual(record['mode'],'MOCK');self.assertEqual(record['agent_id'],'ORCHESTRATOR')
   with self.assertRaisesRegex(ValueError,'MOCK_BACKEND_FORBIDDEN_IN_LIVE'):r.invoke('ORCHESTRATOR',{},None,None,Path(td)/'second','LIVE',mock_backend=fake)
   def bad(q):return json.dumps({'role':q['role'],'request_id':q['request_id'],'action':'PLAN','evidence_refs':['NOT_ALLOWED'],'rationale':'x'})
   with self.assertRaisesRegex(ValueError,'ROLE_SCHEMA_INVALID'):r.invoke('ORCHESTRATOR',{'d':'TEST'},None,None,Path(td)/'third','MOCK',mock_backend=bad)
 def test_live_transport_failure_does_not_fallback(self):
  from webapp.common import boot_engine
  boot_engine()
  with tempfile.TemporaryDirectory() as td,mock.patch('study_runtime.context_isolation.load_transport',side_effect=ValueError('TEST_NO_SERVICE')):
   with self.assertRaisesRegex(RuntimeError,'LLM_CONNECTION_FAILED'):r.invoke('ORCHESTRATOR',{'d':'TEST'},None,None,Path(td)/'live','LIVE')
if __name__=='__main__':unittest.main()
