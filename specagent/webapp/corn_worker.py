"""Owned worker; keep the existing Store's single-worker and persistent-lock rules."""
import argparse,os,sys,time,uuid
from .common import STORE,key,write,event,read
from .native import app_config
from .corn_science import research,counts,save_report,save_partial_report


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    run=STORE/'runs'/key(a.run_id);lock=run/'WORKER.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    started=time.monotonic();exit_code=0;attempt=uuid.uuid4().hex
    event(run,'WORKER_STARTED','Owned Corn worker started.',attempt_id=attempt)
    try:
        cfg=app_config(a.config)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):research(run,cfg)
    except BaseException as exc:
        paused=str(exc)=='CORN_PAUSED_AT_KNOWN_BOUNDARY'
        write(run/'STATUS.json',dict(state='PAUSED' if paused else 'BLOCKED',error_class=type(exc).__name__,reason=str(exc)[:200],no_auto_retry=not paused,counts=counts(run)))
        event(run,'PAUSED' if paused else 'ERROR','Known pause boundary.' if paused else 'Corn worker failed/unknown; do not automatically repeat a fit or LLM request.',error_class=type(exc).__name__)
        if not paused:
            try:save_partial_report(run)
            except Exception as report_exc:event(run,'PARTIAL_REPORT_ERROR','Partial report unavailable; BLOCKED remains unchanged.',error_class=type(report_exc).__name__)
        exit_code=0 if paused else 2
    finally:
        try:
            event(run,'WORKER_RETURNED','Observed worker process body duration; tokens and supplier cost remain UNKNOWN.',attempt_id=attempt,wall_seconds=time.monotonic()-started)
            if (run/'REPORT.json').exists():save_report(run,read(run/'REPORT.json')['stop_reason'])
        finally:lock.unlink()
    return exit_code


if __name__=='__main__':sys.exit(main())
