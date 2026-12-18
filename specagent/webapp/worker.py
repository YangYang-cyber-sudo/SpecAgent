import argparse,os,sys,time,uuid
from .common import STORE,read,write,key,event,verify_engine,stamp
from .native import app_config,install_loader,research
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--config',required=True);a=p.parse_args()
 run=STORE/'runs'/key(a.run_id);lock=run/'WORKER.lock'
 # Persistent unknown-completion barrier is intentional. No automatic lock clearing.
 with lock.open('x') as f:f.write(str(os.getpid()))
 started=time.monotonic();attempt=run/'worker_attempts'/('attempt_'+uuid.uuid4().hex+'.json');attempt.parent.mkdir(exist_ok=True)
 write(attempt,dict(status='STARTED',started_utc=stamp(),wall_seconds='UNKNOWN_UNTIL_RETURN'))
 try:
  cfg=app_config(a.config);verify_engine();install_loader()
  from threadpoolctl import threadpool_limits
  with threadpool_limits(limits=1):research(run,cfg)
 except BaseException as exc:
  # Do not leak child stderr, environment or credentials. Native raw remains original.
  message=str(exc)[:500]
  write(run/'STATUS.json',dict(state='BLOCKED',error=message,exception_class=type(exc).__name__,no_auto_retry=True))
  event(run,'ERROR',message,exception_class=type(exc).__name__)
  print('WORKER_BLOCKED',type(exc).__name__,message);return 2
 finally:
  write(attempt,dict(status='RETURNED',ended_utc=stamp(),wall_seconds=time.monotonic()-started,scope='OWNED_WORKER_PROCESS_BODY_INCLUDING_PREFLIGHT_AND_LLM_WAIT'))
  if (run/'REPORT.json').exists():
   report=read(run/'REPORT.json');costs=[read(p) for p in (run/'worker_attempts').glob('*.json')]
   report['wall_time']=dict(observed_completed_worker_seconds=sum(v['wall_seconds'] for v in costs if isinstance(v['wall_seconds'],(int,float))),
    unknown_attempts=sum(v['status']=='STARTED' for v in costs),scope='SUM_OF_OBSERVED_WORKER_PROCESS_BODIES;EXCLUDES_BROWSER_IDLE_AND_UNOBSERVED_CRASH_COSTS')
   write(run/'REPORT.json',report)
   from html import escape
   import json
   (run/'REPORT.md').write_text('# SpecAgent live research report\n\n'+json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
   (run/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><h1>LIVE · 科研证据报告</h1><p>INNER选择证据，非独立泛化。</p><pre>'+escape(json.dumps(report,ensure_ascii=False,indent=2))+'</pre>',encoding='utf-8')
  lock.unlink()
 return 0
if __name__=='__main__':sys.exit(main())
