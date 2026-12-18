"""Read-only verification; refuses to manufacture a report or change run state."""
import hashlib,json,zipfile,sys
from webapp.common import digest
from webapp.corn_science import validate_decision
from extensions.autonomous_multi_agent_v1.critic import review_decision
H=lambda b:hashlib.sha256(b).hexdigest().upper()
def audit(path):
 with zipfile.ZipFile(path) as z:
  if len(z.namelist())!=len(set(z.namelist())):raise ValueError('ARCHIVE_DUPLICATE_MEMBER')
  manifest=json.loads(z.read('MANIFEST.json'));items=manifest['files']
  if len({x['arcname'] for x in items})!=len(items) or set(z.namelist())!={x['arcname'] for x in items}|{'MANIFEST.json'}:raise ValueError('ARCHIVE_MANIFEST_SCOPE')
  for it in items:
   raw=z.read(it['arcname'])
   if H(raw)!=it['sha256'].upper() or len(raw)!=it['bytes']:raise ValueError('ARCHIVE_MEMBER_MISMATCH:'+it['arcname'])
  q=json.loads(z.read('run/science/requests/turn_00/REQUEST.json'));base='run/science/requests/turn_00/';raw=z.read(base+'HEADLESS/RAW.json');decision=json.loads(raw)
  execution=json.loads(z.read(base+'HEADLESS/EXECUTION.json'));started=json.loads(z.read(base+'HEADLESS/STARTED.json'));binding=json.loads(z.read(base+'DECISION_BINDING.json'));transport=json.loads(z.read('run/science/TRANSPORT_BINDING.json'));prompt=z.read(base+'HEADLESS/PROMPT.txt');launch=z.read(base+'HEADLESS/LAUNCH_TASK.txt')
  checks={'request_sha':digest({k:v for k,v in q.items() if k!='request_sha256'})==q['request_sha256'],
   'request_id':digest({k:v for k,v in q.items() if k not in ('request_id','request_sha256')})==q['request_id'],
   'raw_sha':H(raw)==binding['raw_sha256']==execution['stdout_sha256'], 'raw_length':len(raw)==execution['stdout_bytes'],
   'execution_sha':H(z.read(base+'HEADLESS/EXECUTION.json'))==binding['execution_sha256'],
   'prompt_sha':H(prompt)==binding['prompt_sha256']==started['prompt_sha256'], 'launch_sha':H(launch)==started['launch_task_sha256'],
   'prompt_binds_request':json.dumps(q,ensure_ascii=False,separators=(',',':')).encode('utf-8') in prompt,
   'transport_binding':started['transport_binding']==execution['transport_binding']==transport,
   'request_link':all(v.get('request_id')==q['request_id'] and v.get('request_sha256')==q['request_sha256'] and v.get('run_id')==q['run_id'] for v in (started,execution)),
   'model_binding':execution['model_profile']==binding['model']==q['model'], 'exit_zero':execution['exit_code']==0,
   'decision_integrity':json.loads(z.read(base+'DECISION.json'))==decision and digest(decision)==binding['decision_sha256']}
  if not all(checks.values()):raise ValueError('EVIDENCE_BINDING_FAILED:'+str(checks))
  validate_decision(decision,q);review=review_decision(decision,q['critic_evidence'])
  if not review['accepted'] or decision['action']!='STOP':raise ValueError('CORRECTED_STOP_NOT_ACCEPTED')
  names=set(z.namelist());missing=[s for s in ('datasets/'+json.loads(z.read('run/RUN.json'))['dataset_id']+'/DATASET.json','datasets/'+json.loads(z.read('run/RUN.json'))['dataset_id']+'/train.npz') if s not in names]
  return {'verified_zip_members':len(items),'turn00_checks':checks,'turn00_decision':'STOP','corrected_critic':review,'turn01':'PRESERVED_NOT_ADOPTED_IN_ORIGINAL_ARCHIVE','transport_file_content':'NOT_PROVIDED_CANNOT_VERIFY_DECLARED_FILE_HASH','dataset_members_absent':missing,'source_identity':'ORIGINAL_RUN_BOUND_TO_PRE_FIX_SOURCE;NO_APPROVED_MIGRATION','report_recovery':'BLOCKED_DATASET_AND_SOURCE_IDENTITY_NOT_AVAILABLE','state_change':'NONE','llm_calls':0,'model_predictions':0,'fits':0}
if __name__=='__main__':print(json.dumps(audit(sys.argv[1]),ensure_ascii=False,indent=2))
