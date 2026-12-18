"""Development runner: file relay, one Session; no network or simulated LLM."""
import argparse
from pathlib import Path
from .common import ROOT,Blocked,read,write,digest,sha,safe
from .runtime_contract import development_contract,validate_contract,LIVE_METHODS,AGENT_METHODS,DECISION_ENVIRONMENTS,validate_route,effective_route
from .train_view import prepare_live_binding,load_live_binding
from .session import ProductionState
from .controlled_bo import ControlledBO
from .controlled_bridge import make_request,submit_raw,save_feedback_result
from .checkpoint import source_identity
from .evaluator import refit_development,predict_development,score_development
from .baselines import METHOD_FAMILY


def environment_identity(method,models=()):
    import sys,numpy,scipy,sklearn,joblib,threadpoolctl
    packages={m.__name__:dict(version=m.__version__,origin=str(Path(m.__file__).resolve()))
              for m in (numpy,scipy,sklearn,joblib,threadpoolctl)}
    if method=='CNN1D_K24':
        import torch
        packages['torch']=dict(version=torch.__version__,origin=str(Path(torch.__file__).resolve()))
    if models:
        from .v24_registry import dependency_identity
        packages.update(dependency_identity(models))
    return dict(executable=str(safe(sys.executable)),executable_sha256=sha(sys.executable),
                python=list(sys.version_info[:3]),packages=packages)


def verify_config(c):
    required={'schema','contract','train_binding','source_identity','reuse_manifest_sha','environment','shared_prefix','output','config_sha'}
    if not required.issubset(c) or set(c)-required-{'decision_route','provenance_upgrade'} or c['schema']!='CONTROLLED_RUN_CONFIG_V2':
        raise Blocked('RUN_CONFIG_KEYS_NO_OUTER_TRUTH')
    if digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha']:raise Blocked('RUN_CONFIG_SHA')
    validate_contract(c['contract'])
    if c['source_identity']!=source_identity() or c['reuse_manifest_sha']!=sha(ROOT/'REUSE_MANIFEST.json'):
        raise Blocked('RUN_SOURCE_DRIFT')
    if digest(c['train_binding'])!=c['contract']['train_binding_sha']:raise Blocked('RUN_TRAIN_BINDING_SHA')
    if c['environment']!=environment_identity(c['contract']['method'],c['contract']['models']):raise Blocked('BOUND_EXECUTION_ENVIRONMENT_DRIFT')
    if c['shared_prefix'] is not None:raise Blocked('V2_HAS_NO_MANDATORY_OR_IMPORTED_SHARED_PREFIX')
    if 'decision_route' in c:validate_route(c['decision_route'],c['contract']['model'])
    if 'provenance_upgrade' in c:
        from .provenance_upgrade import verify_continuation
        verify_continuation(c)
    elif 'decision_route' in c:raise Blocked('ROUTE_OVERRIDE_REQUIRES_EXPLICIT_UPGRADE_RECEIPT')
    return c


def prepare(task_path,method,seed,output,model=None,prefix_binding=None,initialization_mode='AUTONOMOUS',decision_environment='LOCAL_DSH_HARNESS',model_catalogue=None,v24_options=None,adaptive_options=None):
    binding,data,cell=prepare_live_binding(read(safe(task_path)),seed,return_data=True)
    from .baselines import check_feasible
    check_feasible(method,data,cell)
    contract=development_contract(method,binding['dataset_id'],seed,digest(binding),model,initialization_mode,decision_environment,model_catalogue,v24_options,adaptive_options)
    from .v24_policy import assert_recipe_inner
    from .v24_models import auxiliary
    assert_recipe_inner(data,cell,binding['dataset_id']);auxiliary(contract['v24_options']['auxiliary'],data)
    if contract['v24_options']['device']!='cpu' and any(m.startswith('CNN') for m in contract['models']):
        import torch
        if not torch.cuda.is_available() or int(contract['v24_options']['device'][5:])>=torch.cuda.device_count():raise Blocked('REQUESTED_CUDA_NOT_AVAILABLE_NO_FALLBACK')
    c=dict(schema='CONTROLLED_RUN_CONFIG_V2',contract=contract,
        train_binding=binding,source_identity=source_identity(),reuse_manifest_sha=sha(ROOT/'REUSE_MANIFEST.json'),
        environment=environment_identity(method,contract['models']),shared_prefix=prefix_binding,output=str(safe(output)))
    c['config_sha']=digest(c);verify_config(c)
    return c


def open_state(c,*,create=False):
    verify_config(c);data,cell=load_live_binding(c['train_binding'],c['contract']);root=safe(c['output'])
    if create:
        s=ProductionState(data,cell,root,c['contract'],seed=c['contract']['seed'],train_binding=c['train_binding'])
        write(root/'RUN_CONFIG.json',c)
        from datetime import datetime,timezone
        write(root/'SESSION_INFO.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),
            scope='DEVELOPMENT_ONLY',contract_sha=digest(c['contract']),config_sha=c['config_sha']))
        s.transact('bind_run_config',lambda:None)
        return s
    if read(root/'RUN_CONFIG.json')!=c:
        if 'provenance_upgrade' not in c:raise Blocked('RUN_CONFIG_IDENTITY')
        from .provenance_upgrade import verify_continuation
        verify_continuation(c)
    s=ProductionState.restore(root,data,cell,c['contract'])
    route=c.get('decision_route',effective_route(c['contract']))
    if effective_route(c['contract'],s.cursor)!=route:raise Blocked('CHECKPOINT_DECISION_ROUTE_MISMATCH')
    return s


def pending_request(s):
    rows=[r['request'] for r in s.requests.values() if not r['applied'] and not r.get('superseded_by')]
    if len(rows)>1:raise Blocked('MULTIPLE_PENDING_REQUESTS')
    return rows[0] if rows else None


def advance(s,limit=24):
    """Only Python work; return to the operator at every genuine Harness decision."""
    if type(limit) is not int or not 1<=limit<=24:raise Blocked('ADVANCE_LIMIT')
    if s.status!='ACTIVE':return status(s)
    if pending_request(s):return status(s)
    if s.contract['method'] in METHOD_FAMILY:
        from .baselines import run_fixed_catalogue
        run_fixed_catalogue(s,limit)
        return status(s)
    from .scientific_diagnostics import ensure_diagnostics
    ensure_diagnostics(s)
    ControlledBO(s).run(limit)
    if len(s.engine.records)==24:s.stop()
    elif s.contract['method'] in AGENT_METHODS and len(s.engine.records)>=s.cursor['approved_until'] and \
            (s.contract['initialization_mode']!='COMMON_INITIAL4' or len(s.engine.records)>=4):make_request(s)
    return status(s)


def status(s):
    from .adaptive import selected_id
    pending=pending_request(s)
    route=effective_route(s.contract,s.cursor)
    return dict(status=s.status,state_id=s.state_id,revision=s.revision,counts=s.counts(),
        pending_request_id=pending['request_id'] if pending else None,
        request_file=str(s.root/'requests'/pending['request_id']/'REQUEST.json') if pending else None,
        measurement_scope='DEVELOPMENT_SELECTION_INNER_CV_NOT_INDEPENDENT_GENERALIZATION',
        selected_candidate_id=selected_id(s),
        decision_environment=route['decision_environment'],decision_model=route['model'],
        request_slots_used=sum(not e.get('superseded_by') for e in s.requests.values()),
        real_llm_attestation=route['provenance_status'])


def submit(s,request_id,raw_path,attempt=0,producer_environment='LOCAL_DSH_HARNESS'):
    path=safe(raw_path)
    if any('holdout' in part.lower() or part.lower().startswith('final_') for part in path.parts):
        raise Blocked('RESERVED_RAW_INPUT_FORBIDDEN')
    result=submit_raw(s,request_id,path.read_bytes(),attempt=attempt,producer_environment=producer_environment)
    return result  # No automatic fit; explicit advance follows.


def cancel_pending(s):
    """Operator revocation only: never impersonates a Harness decision or trains."""
    s.assert_active();ControlledBO(s).initialize()
    def action():
        s.cancelled_plans.append(dict(plan=s.cursor['plan'],boundary=len(s.engine.records),reason='OPERATOR_REVOKED_UNEXECUTED_PLAN'))
        s.cursor.update(approved_until=len(s.engine.records),guidance_enabled=False)
        for entry in s.requests.values():
            if not entry['applied']:
                entry.update(applied=True,operator_cancelled=True)
        s.engine.emit('OPERATOR_CANCEL_NO_LLM_ATTRIBUTION',fit_added=0,position=len(s.engine.records))
    s.transact('cancel_pending',action)
    return status(s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--task',required=True);q.add_argument('--method',choices=LIVE_METHODS,required=True)
    q.add_argument('--seed',type=int,choices=(42,43,44),required=True);q.add_argument('--output',required=True);q.add_argument('--config',required=True);q.add_argument('--model-profile')
    q.add_argument('--initial-mode',choices=('AUTONOMOUS','COMMON_INITIAL4'),default='AUTONOMOUS')
    q.add_argument('--decision-environment',choices=DECISION_ENVIRONMENTS,default='LOCAL_DSH_HARNESS')
    q.add_argument('--model-catalogue',help='Canonical names, e.g. PLSR,KRR_RBF; must exactly match task-approved catalogue')
    for name in ('start','advance','status','submit','refit','predict','feedback','cancel','stop'):
        q=sub.add_parser(name);q.add_argument('--config',required=True)
        if name in ('start','advance'):q.add_argument('--max-new',type=int,default=24)
        if name in ('submit','feedback'):q.add_argument('--request-id',required=True)
        if name=='submit':
            q.add_argument('--raw',required=True);q.add_argument('--attempt',type=int,choices=(0,1),default=0)
            q.add_argument('--producer-environment',choices=DECISION_ENVIRONMENTS,default='LOCAL_DSH_HARNESS')
        if name=='predict':q.add_argument('--query-binding',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('score');q.add_argument('--predictions',required=True);q.add_argument('--truth-binding',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('analyze');q.add_argument('--configs',nargs='+',required=True);q.add_argument('--out',required=True);q.add_argument('--score-index')
    q=sub.add_parser('report');q.add_argument('--config',required=True);q.add_argument('--out',required=True)
    a=p.parse_args()
    from threadpoolctl import threadpool_limits
    import json
    with threadpool_limits(limits=1):
        if a.command=='prepare':
            c=prepare(a.task,a.method,a.seed,a.output,read(safe(a.model_profile)) if a.model_profile else None,initialization_mode=a.initial_mode,decision_environment=a.decision_environment,model_catalogue=a.model_catalogue.split(',') if a.model_catalogue else None)
            write(safe(a.config),c);result=dict(config_sha=c['config_sha'],file_sha=sha(a.config),ready=True,no_training=True)
        elif a.command=='score':result=score_development(safe(a.predictions),read(safe(a.truth_binding)),safe(a.out))
        elif a.command=='analyze':
            from .report import analyze
            result=analyze([read(safe(x)) for x in a.configs],safe(a.out),read(safe(a.score_index)) if a.score_index else [])
        elif a.command=='report':
            from .scientific_report import export_report
            c=verify_config(read(safe(a.config)));result=export_report(c,safe(a.out))
        else:
            c=verify_config(read(safe(a.config)));s=open_state(c,create=a.command=='start')
            if a.command in ('start','advance'):result=advance(s,a.max_new)
            elif a.command=='status':result=status(s)
            elif a.command=='submit':result=submit(s,a.request_id,a.raw,a.attempt,a.producer_environment)
            elif a.command=='feedback':result=save_feedback_result(s,a.request_id)
            elif a.command=='cancel':result=cancel_pending(s)
            elif a.command=='stop':s.stop();result=status(s)
            elif a.command=='refit':result=refit_development(s)
            elif a.command=='predict':result=dict(prediction_root=str(predict_development(s,read(safe(a.query_binding)),read(s.root/'MODEL_BINDING.json'),safe(a.out))))
        print(json.dumps(result,ensure_ascii=True,allow_nan=False,indent=2))


if __name__=='__main__':main()
