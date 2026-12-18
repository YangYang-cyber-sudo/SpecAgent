import os
import json,zipfile,unittest,os,copy
from pathlib import Path
from webapp import corn_science
from extensions.autonomous_multi_agent_v1 import critic
ARCHIVE=Path(os.environ.get('SPECAGENT_BLOCKED_ARCHIVE','SPECAGENT_RESEARCH_PREVIEW_RUN_BLOCKED.zip'))
@unittest.skipUnless(ARCHIVE.is_file(),'Original blocked-run archive required')
class RealRawRegression(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with zipfile.ZipFile(ARCHIVE) as z:
   cls.q0=json.loads(z.read('run/science/requests/turn_00/REQUEST.json'));cls.d0=json.loads(z.read('run/science/requests/turn_00/HEADLESS/RAW.json'))
   cls.q1=json.loads(z.read('run/science/requests/turn_01/REQUEST.json'));cls.d1=json.loads(z.read('run/science/requests/turn_01/HEADLESS/RAW.json'))
 def test_turn01_missing_reasoning(self):
  self.assertNotIn('reasoning',self.d1['model']);self.assertEqual(corn_science.validate_decision(self.d1,self.q1),self.d1)
 def test_semantic_identity_and_binding(self):
  for key in ('display_name','ui_id','source'):
   d=copy.deepcopy(self.d1);d['model'][key]='WRONG'
   with self.subTest(key=key),self.assertRaisesRegex(ValueError,'CORN_REQUEST_OR_MODEL_MISMATCH'):corn_science.validate_decision(d,self.q1)
  for key in ('request_id','request_sha256'):
   d=copy.deepcopy(self.d1);d[key]='WRONG'
   with self.subTest(key=key),self.assertRaisesRegex(ValueError,'CORN_REQUEST_OR_MODEL_MISMATCH'):corn_science.validate_decision(d,self.q1)
  d=copy.deepcopy(self.d1);d['model']['api_model_id']='some-id'
  with self.assertRaisesRegex(ValueError,'CORN_REQUEST_OR_MODEL_MISMATCH'):corn_science.validate_decision(d,self.q1)
 def test_real_stop_conditional_accepted(self):
  corn_science.validate_decision(self.d0,self.q0);x=critic.review_decision(self.d0,self.q0['critic_evidence']);self.assertTrue(x['accepted'],x)
 def test_qualification_and_factual_claims(self):
  allowed=['only if independent validation becomes available','independent validation is required','without independent validation','not independently validated']
  refused=['this result has independent validation','these results were independently validated','\u5df2\u7ecf\u901a\u8fc7\u72ec\u7acb\u5916\u90e8\u9a8c\u8bc1','no labels and this result has independent validation','no independent validation and this result was independently validated']
  for text in allowed+refused:
   d=copy.deepcopy(self.d0);d['falsification']=text
   r=critic.review_decision(d,self.q0['critic_evidence'])
   with self.subTest(text=text):self.assertEqual('TRAINING_REPLAY_NOT_INDEPENDENT' in r['issues'],text in refused)
 def test_claim_and_stop_checks_preserved(self):
  d=copy.deepcopy(self.d0);v=json.loads(d['rationale']);v['claims'][0]['value']=True;d['rationale']=json.dumps(v);self.assertFalse(critic.review_decision(d,self.q0['critic_evidence'])['accepted'])
  d=copy.deepcopy(self.d0);v=json.loads(d['rationale']);v['stop_reason']='BOGUS';d['rationale']=json.dumps(v);self.assertFalse(critic.review_decision(d,self.q0['critic_evidence'])['accepted'])
if __name__=='__main__':unittest.main()
