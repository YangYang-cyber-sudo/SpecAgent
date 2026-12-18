"""Isolated role-call primitive. LIVE uses native Headless; never falls back to MOCK."""
import hashlib,json,time,uuid
from pathlib import Path

ALLOWED={'ORCHESTRATOR':{'PLAN','ABSTAIN'},'DIAGNOSTICIAN':{'INSPECT','ABSTAIN'},'PREPROCESSOR':{'USE_EMBEDDED','ABSTAIN'},'CRITIC':{'ACCEPT','RETRY','ABSTAIN'},'REPORTER':{'REPORT','ABSTAIN'}}
def sha(b):return hashlib.sha256(b).hexdigest().upper()
def invoke(role,evidence,model,binding,folder,mode,*,mock_backend=None):
 if role not in ALLOWED or mode not in ('LIVE','MOCK') or not isinstance(evidence,dict):raise ValueError('ROLE_REQUEST_INVALID')
 if mode=='LIVE' and mock_backend is not None:raise ValueError('MOCK_BACKEND_FORBIDDEN_IN_LIVE')
 if mode=='MOCK' and not callable(mock_backend):raise ValueError('MOCK_BACKEND_REQUIRED')
 ids=sorted(evidence);request_id=uuid.uuid4().hex
 request={'schema':'SPECAGENT_ROLE_REQUEST_V1','role':role,'request_id':request_id,'evidence':evidence,'allowed_actions':sorted(ALLOWED[role]),'allowed_evidence_refs':ids}
 prompt=('Return only JSON with exactly role, request_id, action, evidence_refs, rationale. '
         'Use only supplied evidence and allowed actions; do not invent numerical results or chemical identities.\n'+json.dumps(request,ensure_ascii=False,sort_keys=True))
 root=Path(folder)
 if root.exists():raise ValueError('ROLE_CALL_ALREADY_EXISTS_NO_RETRY')
 started=time.time()
 if mode=='LIVE':
  from webapp.common import boot_engine
  boot_engine()
  from study_runtime.context_isolation import load_transport
  from study_runtime.headless_transport import execute_once
  try:
   cfg=load_transport(binding,model)
   raw=execute_once(prompt,cfg,root,{'request_id':request_id,'agent_id':role,'purpose':'MULTI_AGENT_ROLE_V1'})
  except Exception:raise RuntimeError('LLM_CONNECTION_FAILED') from None
  execution=json.loads((root/'EXECUTION.json').read_text(encoding='utf-8'))
  if execution.get('exit_code')!=0 or execution.get('stdout_sha256')!=sha(raw):raise ValueError('LLM_RESPONSE_BINDING_INVALID')
 else:
  root.mkdir(parents=True);raw=mock_backend(request)
  if isinstance(raw,str):raw=raw.encode('utf-8')
  execution={'provider_model_id':'UNKNOWN','provider_response_id':'UNKNOWN','usage':'UNKNOWN'}
 if not isinstance(raw,bytes) or len(raw)>65536:raise ValueError('ROLE_RESPONSE_INVALID')
 try:r=json.loads(raw)
 except (ValueError,UnicodeError):raise ValueError('ROLE_RESPONSE_JSON_INVALID') from None
 if type(r) is not dict or set(r)!={'role','request_id','action','evidence_refs','rationale'} or r['role']!=role or r['request_id']!=request_id or r['action'] not in ALLOWED[role] or type(r['evidence_refs']) is not list or len(r['evidence_refs'])>len(ids) or any(x not in ids for x in r['evidence_refs']) or not isinstance(r['rationale'],str) or not 0<len(r['rationale'])<=512:raise ValueError('ROLE_SCHEMA_INVALID')
 record={'schema':'SPECAGENT_ROLE_CALL_V1','mode':mode,'agent_id':role,'provider':'UNKNOWN','model_profile':model if mode=='LIVE' else 'MOCK','provider_model_id':execution.get('provider_model_id','UNKNOWN'),'request_id':request_id,'response_id':execution.get('provider_response_id','UNKNOWN'),'timestamp_unix':started,'prompt_sha256':sha(prompt.encode('utf-8')),'response_sha256':sha(raw),'token_usage':execution.get('usage','UNKNOWN'),'decision':r,'evidence_refs':r['evidence_refs'],'limitation':'Provider identity, response ID and usage are UNKNOWN unless the transport reports them.'}
 (root/'ROLE_RECORD.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return record
