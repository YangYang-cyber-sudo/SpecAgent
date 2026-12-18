"""V2.7 configuration/replay/report only. This tool never calls fit or an LLM."""
import argparse,csv,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,read,write,sha,digest,safe,within,clone,new_output,metrics
from study_runtime.adaptive import config as adaptive_config,rank_rows,BAND,POOLED,llm_cost
from study_runtime.continuation_cost import signed_percent


def prepare(old_path,old_sha,out,config_path,method=None,tolerance=.10,replicate=0):
    from study_runtime.runtime_contract import development_contract
    from study_runtime.runner import environment_identity,verify_config
    from study_runtime.checkpoint import source_identity
    old_path=safe(old_path);out=safe(out);path=safe(config_path)
    if sha(old_path)!=old_sha:raise Blocked('OLD_CONFIG_SHA')
    old=read(old_path)
    if digest({k:v for k,v in old.items() if k!='config_sha'})!=old['config_sha'] or digest(old['train_binding'])!=old['contract']['train_binding_sha']:raise Blocked('OLD_CONFIG_IDENTITY')
    if out.exists() or not within(out,ROOT/'runs') or not out.parent.is_dir() or path.exists() or not within(path,ROOT/'configs'):raise Blocked('NEW_RELEASE_OUTPUTS_REQUIRED')
    original=old['contract'];dataset=original['dataset_id'];opts=adaptive_config(dataset)
    opts['search_replicate']=replicate
    if dataset=='MELAMINE_TURBIDITY':opts['selection']['tolerance']=tolerance
    elif tolerance!=.10:raise Blocked('TOLERANCE_ONLY_FOR_MELAMINE')
    adaptive_config(dataset,opts)
    method=method or original['method']
    if method not in ('AGENT_BO_V2','AGENT_NO_FEEDBACK_V2','BO_ONLY_V2','RULE_BO_V2'):raise Blocked('V27_METHOD_SCOPE')
    contract=development_contract(method,dataset,original['seed'],original['train_binding_sha'],
        initialization_mode=original['initialization_mode'],decision_environment='SERVER_DSH_SELF',
        model_catalogue=original['models'],v24_options=original['v24_options'],adaptive_options=opts)
    value=dict(schema='CONTROLLED_RUN_CONFIG_V2',contract=contract,train_binding=clone(old['train_binding']),
        source_identity=source_identity(),reuse_manifest_sha=sha(ROOT/'REUSE_MANIFEST.json'),
        environment=environment_identity(method,contract['models']),shared_prefix=None,output=str(out))
    # Retain the approved interpreter and numerical libraries. A new release is
    # not permission to change environment, data or a model catalogue.
    if value['environment']!=old['environment']:raise Blocked('APPROVED_ENVIRONMENT_MISMATCH')
    value['config_sha']=digest(value);verify_config(value);write(path,value)
    return dict(config=str(path),config_sha=value['config_sha'],training_loaded=False,fits=0,LLM=0,old_results_untouched=True)


def anytime(rows,reference):
    valid=[];trajectory=[];fit_count=0
    for r in rows:
        fit_count+=r.get('fit_episodes',0)
        if r['status']=='VALID':valid.append(r)
        best=min(valid,key=lambda x:x['pooled_rmse']) if valid else None
        trajectory.append(dict(K=r['index']+1,best_RMSE=best['pooled_rmse'] if best else None,
            best_candidate_id=best['candidate_id'] if best else None,fits=fit_count,
            elapsed_seconds=r.get('elapsed_seconds','UNKNOWN')))
    hits={}
    for fraction in (0.,.01,.05):
        hits[str(fraction)]=next((v for v in trajectory if v['best_RMSE'] is not None and v['best_RMSE']<=reference*(1+fraction)),None)
    return dict(trajectory=trajectory,checkpoints={str(k):next((v for v in trajectory if v['K']==k),None) for k in (4,8,12,16,24)},
        first_near_reference=hits,reference_RMSE=reference,reference_scope='FINITE_OBSERVED_TRAIN_INNER_POOL;RETROSPECTIVE_ONLY;NOT_GLOBAL_OPTIMUM')


def replay(folder,out):
    folder=safe(folder);out=new_output(out)
    with (folder/'MELAMINE_ALL_CANDIDATES.csv').open(encoding='utf-8-sig',newline='') as f:mel=list(csv.DictReader(f))
    with (folder/'TECATOR_ALL_CANDIDATES.csv').open(encoding='utf-8-sig',newline='') as f:tec=list(csv.DictReader(f))
    results=[]
    for view in sorted({r['view'] for r in mel}):
        source=sorted([r for r in mel if r['view']==view],key=lambda r:int(r['idx']))
        if [int(r['idx']) for r in source]!=list(range(len(source))):raise Blocked('EXPORT_ORDER_MISSING')
        rows=[dict(index=int(r['idx']),status='VALID',candidate_id=r['candidate_id'],pooled_rmse=float(r['pooled_rmse']),worst_recipe_rmse=float(r['worst_recipe_rmse']),model=r['model']) for r in source]
        base=min(rows,key=lambda r:r['pooled_rmse']);policies=[]
        for tol in (.05,.10,.15):
            chosen=rank_rows(rows,dict(policy=BAND,tolerance=tol))[0]
            trace=[rank_rows(rows[:i],dict(policy=BAND,tolerance=tol))[0]['candidate_id'] for i in range(1,len(rows)+1)]
            policies.append(dict(tolerance=tol,selected=chosen,pooled_selection_regret=chosen['pooled_rmse']-base['pooled_rmse'],
                worst_recipe_gain=base['worst_recipe_rmse']-chosen['worst_recipe_rmse'],prefix_selected_ids=trace))
        curve=anytime(rows,base['pooled_rmse'])
        for point in curve['trajectory']:point['fits']='UNKNOWN_EXPORT_HAS_NO_FIT_LEDGER'
        results.append(dict(view=view,pooled_champion=base,band_policies=policies,anytime=curve,
            inference='DESCRIPTIVE_SELECTION_REPLAY_ROUNDED_EXPORT;NO_NEW_SEARCH_OR_OUTER_VALIDATION'))
    static=[]
    for view in sorted({r['view'] for r in tec}):
        rows=[r for r in tec if r['view']==view];best=min(rows,key=lambda r:float(r['pooled']))
        fs=[]
        for model in sorted({r['model'] for r in rows}):
            part=[r for r in rows if r['model']==model];winner=min(part,key=lambda r:float(r['pooled']))
            fs.append(dict(model=model,attempts=len(part),best_RMSE=float(winner['pooled']),best_candidate_id=winner['candidate_id']))
        static.append(dict(view=view,families=fs,finite_pool_best_RMSE=float(best['pooled']),
            chronological_anytime='UNVERIFIED_EXPORT_HAS_NO_INDEX',counterfactual_new_search='UNKNOWN',time_to_target='UNKNOWN'))
    result=dict(schema='V27_ZERO_FIT_REPLAY',inputs={name:sha(folder/name) for name in ('MELAMINE_ALL_CANDIDATES.csv','TECATOR_ALL_CANDIDATES.csv')},
        Melamine=results,Tecator=static,real_fits=0,LLM=0,outer_or_holdout_reads=0,
        limitation='Four-decimal exported metrics; no future measurement used to alter prefix selections. Replay cannot show new adaptive-search gains.')
    write(out/'REPLAY.json',result);return result


def analyze(config_path,expected_sha,out):
    """Committed train receipts only. Also accepts pinned historical configs.
    Does not import their source, load train packets, open outer reports or score.
    """
    p=safe(config_path)
    if sha(p)!=expected_sha:raise Blocked('ANALYSIS_CONFIG_SHA')
    c=read(p)
    if digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha']:raise Blocked('ANALYSIS_CONFIG_IDENTITY')
    root=safe(c['output'])
    # Do not use generic inspect: it hashes every evidence file, including any
    # sealed outer artifacts. Verify only checkpoint and named inner evidence.
    paths=sorted((root/'checkpoints').glob('commit_*.json'))
    if not paths:raise Blocked('NO_COMMITTED_RECORDS')
    s=read(paths[-1])
    if digest({k:v for k,v in s.items() if k!='checkpoint_sha256'})!=s['checkpoint_sha256'] or s['source_identity']!=c['source_identity'] or s['binding']['contract']!=c['contract'] or s['binding']['training']!=c['train_binding']['identity']:raise Blocked('ANALYSIS_CHECKPOINT_BINDING')
    if any(f['status']=='STARTED' for f in s['fits']):raise Blocked('UNKNOWN_FIT_COST')
    committed={read(path)['operation_id'] for path in paths}
    if any(read(path)['operation_id'] not in committed for path in (root/'operations').glob('*_STARTED.json')):raise Blocked('UNKNOWN_UNCOMMITTED_OPERATION')
    def inner_read(path):
        rel=path.relative_to(root).as_posix()
        if s['evidence_files'].get(rel)!=sha(path):raise Blocked('INNER_EVIDENCE_SHA:'+rel)
        return read(path)
    rows=[];inner=c['train_binding']['cell']['inner'];ids=c['train_binding']['cell']['train_ids']
    for i,r in enumerate(s['records']):
        folder=root/('candidate_%03d'%i)
        if inner_read(folder/'receipt.json')!=r:raise Blocked('RECEIPT_MISMATCH')
        row=dict(index=i,candidate_id=r['candidate_id'],status=r['status'],candidate=r['candidate'],fit_episodes=r['fit_episodes'],
            wall_seconds=r.get('wall_seconds'),pooled_rmse=None)
        if r['status']=='VALID':
            preds=inner_read(folder/'inner_predictions.json');folds=inner_read(folder/'inner_fold_results.json')
            if len(preds)!=len(ids) or len({x['sample_id'] for x in preds})!=len(ids) or {x['sample_id'] for x in preds}!=set(ids):raise Blocked('INNER_PREDICTION_MEMBERSHIP')
            if len(folds)!=3 or any(f['train_ids']!=g['train_ids'] or f['validation_ids']!=g['validation_ids'] for f,g in zip(folds,inner)):raise Blocked('INNER_FOLD_DRIFT')
            value=metrics([x['y_true'] for x in preds],[x['y_pred'] for x in preds])
            if value!=r['inner_metrics']:raise Blocked('INNER_METRIC_RECOMPUTATION')
            e=inner_read(folder/'selection_evidence.json')
            row.update(pooled_rmse=value['RMSE'],metrics=value,worst_recipe_rmse=e['worst_recipe_RMSE'],soft_score=e['score'],validation_fold_metrics=[f['metrics'] for f in folds])
        if (folder/'cost.json').exists():row['elapsed_seconds']=inner_read(folder/'cost.json')['elapsed_since_session_start_seconds']
        rows.append(row)
        if r['status']=='VALID':row['recipe_evidence']=e.get('groups',[])
    reference=min((r['pooled_rmse'] for r in rows if r['status']=='VALID'),default=None)
    selection=s.get('active_selection') or dict(policy=c['contract']['v24_options']['selection'],tolerance=None)
    ranked=rank_rows(rows,selection);selected=ranked[0] if ranked else None
    cost=llm_cost(root)
    if s['requests']:cost.update(actual_model_calls='UNKNOWN',total_tokens='UNKNOWN',fee='UNKNOWN')
    allocation=[]
    for model in c['contract']['models']:
        part=[r for r in rows if r['candidate']['model']==model];good=[r for r in part if r['status']=='VALID']
        best=min(good,key=lambda r:r['pooled_rmse']) if good else None
        allocation.append(dict(model_family=model,attempts=len(part),valid=len(good),failed=len(part)-len(good),
            inner_fits=sum(r['fit_episodes'] for r in part),best_inner_RMSE=best['pooled_rmse'] if best else None,
            best_candidate_id=best['candidate_id'] if best else None,
            observed_first_to_best_gain=good[0]['pooled_rmse']-best['pooled_rmse'] if best else None,
            wall_seconds=sum(r['wall_seconds'] for r in part) if all(r['wall_seconds'] is not None for r in part) else 'UNKNOWN',
            interpretation='OBSERVED_ALLOCATION_AND_RETURN;NO_UNMEASURED_COUNTERFACTUAL_OR_CAUSAL_LLM_CLAIM'))
    final=inner_read(root/'FINAL_RESULT.json') if 'FINAL_RESULT.json' in s['evidence_files'] else None
    from study_runtime.research_v28 import time_components
    origin=inner_read(root/'SESSION_INFO.json') if 'SESSION_INFO.json' in s['evidence_files'] else None
    total='UNKNOWN'
    if origin and final and final.get('completed_utc'):
        from datetime import datetime
        total=(datetime.fromisoformat(final['completed_utc'])-datetime.fromisoformat(origin['started_utc'])).total_seconds()
    result=dict(schema='V27_TRAIN_COST_REPORT',config_sha=c['config_sha'],dataset=c['contract']['dataset_id'],method=c['contract']['method'],status=s['status'],
        protocol_identity=dict(train=c['train_binding']['identity'],inner_sha=digest(inner),models=c['contract']['models'],K=24,inner_fits_cap=72),
        selection=selection,selected=selected,family_allocation=allocation,stop_reason=final.get('stop_reason','LEGACY_REASON_UNKNOWN') if final else 'NOT_COMPLETED',
        pooled_selection_regret=selected['pooled_rmse']-reference if selected else None,
        anytime=anytime(rows,reference) if reference is not None else None,candidates=rows,
        costs=dict(time_decomposition=time_components(s,root,total),inner_fit_attempts=sum(f['phase']=='INNER' for f in s['fits']),final_refit_attempts=sum(f['phase']=='FINAL_REFIT' for f in s['fits']),
            process_cpu_seconds=sum(f['process_cpu_seconds'] for f in s['fits']) if all('process_cpu_seconds' in f for f in s['fits']) else 'UNKNOWN',
            gpu_compute_seconds=sum(f['gpu_compute_seconds'] for f in s['fits']) if all(type(f.get('gpu_compute_seconds')) in (float,int) for f in s['fits']) else 'UNKNOWN',
            active_process_wall_seconds=s['active_seconds'],llm=cost),
        scope='DEVELOPMENT_INNER_SELECTION;NOT_INDEPENDENT_GENERALIZATION',fits_executed=0,LLM_calls_executed=0,outer_holdout_reads=0)
    target=new_output(out);write(target/'COST_REPORT.json',result);return result


def compare(manifest,out):
    spec=read(safe(manifest))
    if set(spec)!={'reports'}:raise Blocked('COMPARISON_INPUT_SCHEMA')
    groups={}
    for b in spec['reports']:
        p=safe(b['path'])
        if sha(p)!=b['sha256']:raise Blocked('COMPARISON_REPORT_HASH')
        r=read(p)
        if r['schema']!='V27_TRAIN_COST_REPORT':raise Blocked('COMPARISON_REPORT_TYPE')
        key=digest(dict(dataset=r['dataset'],protocol=r['protocol_identity']))
        groups.setdefault(key,[]).append(r)
    results=[]
    for key,reports in groups.items():
        finite=[c['pooled_rmse'] for r in reports for c in r['candidates'] if c['status']=='VALID']
        ref=min(finite) if finite else None;arms=[]
        for r in reports:
            pool_best=min((c['pooled_rmse'] for c in r['candidates'] if c['status']=='VALID'),default=None)
            selected=r['selected']['pooled_rmse'] if r['selected'] else None
            arms.append(dict(method=r['method'],config_sha=r['config_sha'],status=r['status'],
                search_gap_percent=signed_percent(pool_best,ref) if ref else None,
                selection_loss_percent=signed_percent(selected,pool_best) if pool_best and selected is not None else None,
                final_gap_percent=signed_percent(selected,ref) if ref and selected is not None else None,
                selected_metrics=r['selected']['metrics'] if r['selected'] else None,
                selected_worst_recipe=r['selected'].get('worst_recipe_rmse') if r['selected'] else None,
                selection=r['selection'],final_gap_to_common_reference=r['selected']['pooled_rmse']-ref if ref is not None and r['selected'] else None,
                selection_regret_within_observed_pool=r['pooled_selection_regret'],
                search_gap_to_common_reference=min((x['pooled_rmse'] for x in r['candidates'] if x['status']=='VALID'),default=ref)-ref if ref is not None else None,
                anytime=anytime(r['candidates'],ref) if ref is not None else None,costs=r['costs']))
        results.append(dict(protocol_sha=key,dataset=reports[0]['dataset'],arms=arms,
            reference=dict(RMSE=ref,scope='FINITE_MEASURED_MATCHED_TRAIN_POOL_FROM_LISTED_ARMS',config_shas=[r['config_sha'] for r in reports]),
            note='Retrospective cost-to-reference; not an online oracle or equal-spent-cost claim. No unmeasured counterfactuals.'))
    target=new_output(out);value=dict(groups=results,incompatible_protocols_are_separate=True,real_fits=0,LLM=0,holdout_reads=0)
    write(target/'COMPARISON.json',value);return value


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('prepare');q.add_argument('--old-config',required=True);q.add_argument('--old-sha',required=True);q.add_argument('--output',required=True);q.add_argument('--config',required=True);q.add_argument('--method');q.add_argument('--tolerance',type=float,default=.10);q.add_argument('--replicate',type=int,choices=(0,1,2),default=0)
    q=sub.add_parser('replay');q.add_argument('--evidence',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('analyze');q.add_argument('--config',required=True);q.add_argument('--sha',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('compare');q.add_argument('--manifest',required=True);q.add_argument('--out',required=True)
    v=p.parse_args()
    result=prepare(v.old_config,v.old_sha,v.output,v.config,v.method,v.tolerance,v.replicate) if v.cmd=='prepare' else replay(v.evidence,v.out) if v.cmd=='replay' else compare(v.manifest,v.out) if v.cmd=='compare' else analyze(v.config,v.sha,v.out)
    print(json.dumps(dict(command=v.cmd,status='COMPLETED',fits=0,LLM=0),indent=2))
if __name__=='__main__':main()
