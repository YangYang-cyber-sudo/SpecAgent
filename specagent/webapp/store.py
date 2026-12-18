"""Small durable run store, one owned worker, cooperative cancellation."""
import os,subprocess,sys,threading,uuid
from pathlib import Path
from .common import ROOT,STORE,read,write,events,event,key,within,stamp
def pilot_state(p,info,state):
 if info.get('kind')!='CORN_SCIENCE_V1' or info.get('science_mode')!='FIXED_TOOLS' or not info.get('goal','').startswith('Fixed four-family INNER pilot: ') or state.get('state')!='CREATED':return state
 from .corn_science import receipts,counts
 rs=receipts(p);ct=counts(p)
 if len(rs)==4 and all(r['status']=='VALID' for r in rs) and ct['estimator_invocations']==12 and ct['final_refit_attempts']==0:
  return dict(state='PILOT_INNER_COMPLETE',stored_state='CREATED',source='VERIFIED_RECEIPTS_AND_LEDGER',note='Read-only derived lifecycle; no final model or independent validation.')
 return state

class Store:
 def __init__(self,root=STORE):
  self.root=Path(root);self.runs=self.root/'runs';self.runs.mkdir(parents=True,exist_ok=True)
  self.lock=threading.Lock();self.processes={}
 def path(self,rid):return within(self.runs/key(rid),self.runs)
 def list(self):return [self.get(p.name) for p in sorted(self.runs.glob('run_*')) if (p/'RUN.json').exists()]
 def get(self,rid):
  p=self.path(rid);v=read(p/'RUN.json');state=read(p/'STATUS.json') if (p/'STATUS.json').exists() else dict(state='CREATED')
  state=pilot_state(p,v,state);v.update(state);v['events_count']=len(events(p));return v
 def worker_status(self):
  """Observe the existing single worker and persistent locks; never clear/retry."""
  with self.lock:
   active={k for k,p in self.processes.items() if p.poll() is None}
   locks=list((self.root/'conversations').glob('*/qa_*/QA_PROCESS.lock'))
   qa_active={k for k in active if k.startswith('qa_')}
   qa=[]
   for p in locks:
    state=read(p.parent/'STATUS.json').get('state','UNKNOWN') if (p.parent/'STATUS.json').exists() else 'UNKNOWN'
    qa.append(dict(run_id=p.parent.parent.name,qa_id=p.parent.name,state=state,owned_process_active=p.parent.name in qa_active))
   unknown=any(not r['owned_process_active'] for r in qa)
   qa_busy=bool(qa or qa_active);research_busy=bool(active-qa_active or any(self.runs.glob('*/WORKER.lock')) or (self.root/'MULTI_AGENT.lock').exists())
   return dict(qa_busy=qa_busy,research_busy=research_busy,can_start_read_only_qa=not (qa_busy or research_busy),
    qa_state='UNKNOWN_COMPLETION_NO_AUTO_RETRY' if unknown else 'RUNNING' if qa_busy else 'IDLE',qa_jobs=qa)
 def create(self,dataset_id,goal,cap,seed):
  if type(cap) is not int or not 4<=cap<=24 or seed not in (42,43,44):raise ValueError('MINIMUM_FOUR_FAMILY_EXPLORATION_REQUIRES_CAP_4_TO_24')
  if not isinstance(goal,str) or not 1<=len(goal)<=2000:raise ValueError('GOAL_LENGTH')
  rid='run_'+uuid.uuid4().hex;p=self.path(rid);p.mkdir()
  v=dict(run_id=rid,mode='LIVE',dataset_id=key(dataset_id),goal=goal,budget_max_candidates=cap,
   budget_max_inner_fits=cap*3,seed=seed,created_at=stamp(),scope='UPLOADED_DEVELOPMENT_INNER_ONLY',provider_tokens='UNKNOWN',provider_fee='UNKNOWN')
  write(p/'RUN.json',v);write(p/'STATUS.json',dict(state='CREATED'));event(p,'CREATED','New live task; no experiments executed yet.')
  return self.get(rid)
 def launch_qa(self,rid,text,config):
  with self.lock:
   if any(p.poll() is None for p in self.processes.values()) or any(self.runs.glob('*/WORKER.lock')) or (self.root/'MULTI_AGENT.lock').exists():raise ValueError('READ_ONLY_LLM_WAIT_FOR_ACTIVE_RESEARCH_WORKER')
   if any((self.root/'conversations').glob('*/qa_*/QA_PROCESS.lock')):raise ValueError('UNKNOWN_QA_PROCESS_NO_AUTO_RETRY')
   from .conversation import queue_llm
   qid,folder=queue_llm(rid,text)
   log=(folder/'worker.log').open('ab');lock=folder/'QA_PROCESS.lock';lock.touch(exist_ok=False)
   try:
    proc=subprocess.Popen([sys.executable,'-X','utf8','-B','-s','-m','webapp.qa_worker','--run-id',rid,'--qa-id',qid,'--config',str(config)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,shell=False)
   finally:log.close()
   self.processes[qid]=proc
   return dict(status='QUEUED_REAL_LLM',qa_id=qid,new_fits=0,usage='UNKNOWN')
 def launch(self,rid,config_path):
  with self.lock:
   if any(p.poll() is None for p in self.processes.values()):raise ValueError('ONE_LIVE_WORKER_LIMIT')
   if any(self.runs.glob('*/WORKER.lock')) or (self.root/'MULTI_AGENT.lock').exists():raise ValueError('ANOTHER_OR_UNKNOWN_WORKER_LOCK_NO_AUTOMATIC_CLEAR')
   if any((self.root/'conversations').glob('*/qa_*/QA_PROCESS.lock')):raise ValueError('ANOTHER_OR_UNKNOWN_QA_WORKER')
   p=self.path(rid);v=self.get(rid)
   if v.get('multi_agent') and v['state']!='CREATED':raise ValueError('MULTI_AGENT_NO_AUTOMATIC_RETRY')
   if v['state'] not in ('CREATED','PAUSED','BLOCKED','FAILED'):raise ValueError('RUN_NOT_RESUMABLE')
   if (p/'WORKER.lock').exists():raise ValueError('UNKNOWN_WORKER_COMPLETION_NO_AUTO_RETRY')
   (p/'CANCEL').unlink(missing_ok=True)
   log=(p/'worker.log').open('ab')
   try:
    worker='extensions.autonomous_multi_agent_v1.web_worker' if v.get('multi_agent') else 'webapp.corn_worker' if v.get('kind')=='CORN_SCIENCE_V1' else 'webapp.worker'
    proc=subprocess.Popen([sys.executable,'-X','utf8','-B','-s','-m',worker,'--run-id',rid,'--config',str(config_path)],
     cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=log,stderr=log,shell=False)
   finally:log.close()
   self.processes[rid]=proc
   return dict(run_id=rid,state='START_REQUESTED',pid=proc.pid)
 def cancel(self,rid):
  p=self.path(rid);(p/'CANCEL').touch(exist_ok=True);event(p,'CANCEL_REQUESTED','Cooperative pause after current native operation; no process tree kill.')
  return dict(state='STOPPING',note='Current model/Headless invocation may complete first; no unknown costs released.')
 def artifact(self,rid,rel):
  # Only produced human-readable evidence, never arbitrary filesystem/model reads.
  p=self.path(rid);dest=within(p/rel,p)
  if '_private_model_receipts' in (x.lower() for x in dest.parts):raise ValueError('PRIVATE_MODEL_RECEIPT_NOT_EXPOSED')
  if dest.suffix.lower() not in ('.json','.jsonl','.csv','.txt','.md','.html','.svg','.png','.pdf','.bin') or dest.name.startswith('.') or any(x.lower() in ('credentials','.env') for x in dest.parts):raise ValueError('ARTIFACT_NOT_EXPOSED')
  if dest.stat().st_size>32*1024*1024:raise ValueError('ARTIFACT_TOO_LARGE')
  return dest
