"""One fresh cell process; native checkpoint resume; no scoring feedback to search."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .common import ROOT,Blocked,read,write,sha,safe,digest,new_output,parse_bytes
from .runtime_contract import AGENT_METHODS
from .runner import verify_config,open_state,advance,pending_request,submit,status
from .controlled_bridge import save_feedback_result
from .evaluator import refit_development,predict_development
from .context_isolation import load_transport,infer


def completed_format_failure(folder):
    """Only known, completed exit-0 invalid JSON permits a format retry."""
    execution=folder/'EXECUTION.json';raw=folder/'RAW.json'
    if not execution.exists() or not raw.exists():return False
    e=read(execution)
    if e.get('exit_code')!=0 or e.get('stdout_sha256')!=sha(raw):return False
    try:parse_bytes(raw.read_bytes())
    except (ValueError,UnicodeError,Blocked):return True
    return False


def decide(s,q,transport_binding,base):
    entry=s.requests[q['request_id']];root=s.root/'requests'/q['request_id']
    if not entry['attempts']:
        folder=root/base
        try:infer(q,s.state_id,transport_binding,folder)
        except Exception:
            if not completed_format_failure(folder):raise
            folder=root/(base+'_FMT')
            infer(q,s.state_id,transport_binding,folder,correction_reason='FORMAT_ONLY')
        result=submit(s,q['request_id'],folder/'RAW.json',attempt=0,producer_environment='SERVER_DSH_SELF')
    else:
        result=s.applied.get(q['request_id'],{}).get(str(len(entry['attempts'])-1))
        if result is None:raise Blocked('UNKNOWN_NATIVE_SUBMISSION_NO_RETRY')
    if result['status']=='REJECTED' and len(entry['attempts'])==1:
        if sum(len(r['attempts'])>1 for r in s.requests.values())>=s.contract['max_corrections']:
            raise Blocked('NATIVE_CORRECTION_CAP_BEFORE_LLM')
        folder=root/(base+'_1')
        # infer reuses a completed identity-bound RESPONSE, never an unknown call.
        infer(q,s.state_id,transport_binding,folder,correction_reason=result.get('reason'))
        result=submit(s,q['request_id'],folder/'RAW.json',attempt=1,producer_environment='SERVER_DSH_SELF')
    if result['status']!='APPLIED_NO_AUTOMATIC_FIT':raise Blocked('REAL_LLM_SCHEMA_REJECTED_NO_RETRY')
    return result


def run(config_path,transport_binding=None,query_binding=None,inner_only=False):
    import time
    startup=time.monotonic()
    if inner_only and query_binding:raise Blocked('INNER_ONLY_FORBIDS_OUTER_QUERY')
    config=verify_config(read(safe(config_path)));agent=config['contract']['method'] in AGENT_METHODS
    transport=load_transport(transport_binding,config['contract']['model']) if agent else None  # Before data/fits/Session.
    isolation=('HEADLESS_PROFILE_ISOLATION_OPERATOR_VERIFIED_NOT_STATELESS_API'
        if transport and transport['schema']=='HEADLESS_CLI_ONESHOT_V1'
        else 'CLIENT_REQUEST_ISOLATED_SERVER_STATELESS_CAPABILITY_BOUND')
    root=safe(config['output']);old_timings=set((root/'timings').glob('*.json'))
    s=open_state(config,create=not root.exists())
    if 'adaptive_options' in s.contract:
        from .research_v28 import timing
        checkpoint_wall=sum(read(p)['seconds'] for p in set((root/'timings').glob('*.json'))-old_timings if read(p)['kind']=='CHECKPOINT')
        timing(root,'RUNNER_START_RESTORE',max(0.,time.monotonic()-startup-checkpoint_wall))
    if agent:
        scope=root/'LLM_CONTEXT_SCOPE.json'
        expected=dict(schema='CELL_LLM_ISOLATION_V1',state_id=s.state_id,train_binding_sha=config['contract']['train_binding_sha'],
            transport_binding=transport_binding,context_input='ONLY_CURRENT_CELL_NATIVE_REQUEST',
            other_fold_history=False,isolation_status=isolation)
        if scope.exists():
            if read(scope)!=expected:raise Blocked('LLM_CONTEXT_BINDING_DRIFT')
        elif s.engine.records or s.requests:raise Blocked('PREEXISTING_CONTEXT_NOT_PROVABLY_ISOLATED')
        else:s.transact('bind_isolated_transport',lambda:write(scope,expected))
    while s.status=='ACTIVE':
        advance(s,24)
        q=pending_request(s)
        if not q:
            if s.status=='ACTIVE':raise Blocked('NO_PROGRESS_OR_PENDING_DECISION')
            break
        if not agent:raise Blocked('NON_AGENT_PENDING_REQUEST')
        base='HEADLESS_TRANSPORT' if transport['schema']=='HEADLESS_CLI_ONESHOT_V1' else 'STATELESS_TRANSPORT'
        decide(s,q,transport_binding,base)
        if s.status=='ACTIVE':advance(s,24)
        save_feedback_result(s,q['request_id'])
    if s.status in ('STOPPED','DEPLOYED'):
        if inner_only:return dict(status(s),final_refit='NOT_RUN_INNER_ONLY',outer_prediction='NOT_RUN')
        if s.status=='STOPPED' and not any(r['status']=='VALID' for r in s.engine.records):
            return dict(status(s),deployment='NOT_RUN_STOPPED_WITHOUT_VALID_CANDIDATE')
        model=refit_development(s)
        if query_binding:
            query=read(safe(query_binding))
            output=s.root/'development_predictions'
            if output.exists():
                seal=read(output/'prediction_seal.json')
                if not (output/'AUTO_QUERY_BINDING.json').exists() or read(output/'AUTO_QUERY_BINDING.json')!=query or \
                        sha(safe(query['path']))!=query['sha256'] or seal['config_sha']!=config['config_sha'] or \
                        sha(output/'predictions.json')!=seal['prediction_sha'] or seal['deployment_binding']!=model:
                    raise Blocked('PREDICTION_RESUME_DRIFT')
            else:
                predict_development(s,query,model,output)
                write(output/'AUTO_QUERY_BINDING.json',query)
    return status(s)


def batch(manifest_path,out,cpu_workers,inner_only=False):
    """CPU estimators stay CPU. No GPU acceleration or unverified fresh chat claim."""
    if type(cpu_workers) is not int or not 1<=cpu_workers<=24:raise Blocked('CPU_WORKER_LIMIT')
    manifest=read(safe(manifest_path))
    if set(manifest)!={'schema','cells','transport_binding'} or manifest['schema']!='V22_AUTO_CELL_BATCH_V1':raise Blocked('BATCH_SCHEMA')
    jobs=manifest['cells'];outputs=[];scientific_cells=[]
    for job in jobs:
        if set(job)!={'config','query_binding'}:raise Blocked('BATCH_NO_TRUTH_OR_HISTORY_INPUT')
        if inner_only and job['query_binding']:raise Blocked('INNER_ONLY_FORBIDS_OUTER_QUERY')
        cfg=verify_config(read(safe(job['config'])))
        outputs.append(str(safe(cfg['output'])))
        scientific_cells.append((cfg['contract']['dataset_id'],cfg['contract']['seed'],cfg['train_binding']['cell']['fold'],cfg['contract']['method']))
        if cfg['contract']['method'] in AGENT_METHODS:load_transport(manifest['transport_binding'],cfg['contract']['model'])
    if len(set(outputs))!=len(outputs) or len(set(scientific_cells))!=len(scientific_cells):raise Blocked('DUPLICATE_BATCH_SESSION')
    target=new_output(out)
    def call(pair):
        index,job=pair
        cmd=[sys.executable,'-B','-s','-m','study_runtime.auto_run','cell','--config',str(safe(job['config']))]
        if manifest['transport_binding']:
            cmd+=['--transport',manifest['transport_binding']['path'],'--transport-sha',manifest['transport_binding']['sha256']]
        if job['query_binding']:cmd+=['--query-binding',str(safe(job['query_binding']))]
        if inner_only:cmd+=['--inner-only']
        # No shell, changed interpreter, label file, prior fold transcript or GPU command.
        proc=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (target/('%03d_STDOUT.txt'%index)).write_text(proc.stdout,encoding='utf-8')
        (target/('%03d_STDERR.txt'%index)).write_text(proc.stderr,encoding='utf-8')
        return dict(config=job['config'],exit_code=proc.returncode,status='CELL_PROCESS_RETURNED' if proc.returncode==0 else 'BLOCKED_NO_RETRY')
    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:rows=list(pool.map(call,enumerate(jobs)))
    result=dict(cells=rows,cpu_workers=cpu_workers,LLM_isolation='PER_CELL_NATIVE_REQUEST_AND_VERIFIED_TRANSPORT;SEE_EACH_CONTEXT_SCOPE',
        GPU_policy='CURRENT_FROZEN_ML_AND_CNN_ARE_CPU;NO_CUDA_ALGORITHM_CHANGE',outer_scoring='SEPARATE_PROCESS_NOT_IN_THIS_BATCH')
    write(target/'BATCH_RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('cell');q.add_argument('--config',required=True);q.add_argument('--transport');q.add_argument('--transport-sha');q.add_argument('--query-binding')
    q.add_argument('--inner-only',action='store_true')
    q=sub.add_parser('batch');q.add_argument('--manifest',required=True);q.add_argument('--out',required=True);q.add_argument('--cpu-workers',type=int,default=1)
    q.add_argument('--inner-only',action='store_true')
    a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        value=batch(a.manifest,a.out,a.cpu_workers,a.inner_only) if a.command=='batch' else run(a.config,dict(path=a.transport,sha256=a.transport_sha) if a.transport else None,a.query_binding,a.inner_only)
    print(json.dumps(value,ensure_ascii=True,allow_nan=False,indent=2))


if __name__=='__main__':main()
