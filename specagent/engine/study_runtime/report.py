"""Read-only recomputation; incomplete cells and inner-selection bias stay explicit."""
from pathlib import Path
from .common import read,sha,digest,metrics,new_output,write,Blocked
from .checkpoint import inspect
from .analyzer import aggregate_usage
from .runner import verify_config


def analyze(configs,out,score_index=None):
    rows=[];identities={}
    scores={}
    for item in score_index or []:
        key=item['config_sha']
        if key in scores:raise Blocked('DUPLICATE_SCORE_CONFIG')
        scores[key]=Path(item['score_root'])
    outer_ids={}
    for c in configs:
        if 'adaptive_options' in c['contract']:raise Blocked('USE_V27_COST_ANALYZER_FOR_POOL_RELATIVE_SELECTION')
        verify_config(c);root=Path(c['output']);key=(c['contract']['dataset_id'],c['contract']['seed'],c['train_binding']['cell']['fold'])
        fingerprint=digest(dict(training=c['train_binding']['identity'],cell=c['train_binding']['cell']))
        if key in identities and identities[key]!=fingerprint:raise Blocked('UNMATCHED_COMPARISON_SPLIT')
        identities[key]=fingerprint
        if not root.exists():
            rows.append(dict(dataset=key[0],seed=key[1],method=c['contract']['method'],status='NOT_RUN',metrics=None));continue
        try:s=inspect(root)
        except Exception as exc:
            rows.append(dict(dataset=key[0],seed=key[1],method=c['contract']['method'],status='BLOCKED_UNKNOWN',reason=str(exc),metrics=None));continue
        valid=[r for r in s['records'] if r['status']=='VALID']
        if 'v24_options' in c['contract']:
            from .train_view import load_live_binding
            from .v24_policy import objective
            train,_=load_live_binding(c['train_binding'],c['contract'])
            def selected_score(record):
                index=s['records'].index(record);folder=root/('candidate_%03d'%index)
                value=read(folder/'selection_evidence.json')
                if value!=objective(read(folder/'inner_predictions.json'),train,c['contract']['v24_options']['selection']):raise Blocked('REPORT_SELECTION_OBJECTIVE_DRIFT')
                return value['score']
        else:selected_score=lambda r:r['inner_metrics']['RMSE']
        best=min(valid,key=selected_score) if valid else None
        trajectory=[];incumbent=None
        for index,record in enumerate(s['records']):
            if record['status']=='VALID':
                folder=root/('candidate_%03d'%index);oof=read(folder/'inner_predictions.json')
                if sha(folder/'inner_predictions.json')!=record['evidence']['inner_predictions_sha256']:
                    raise Blocked('TRAJECTORY_OOF_DRIFT')
                measured=metrics([p['y_true'] for p in oof],[p['y_pred'] for p in oof])
                if measured!=record['inner_metrics']:raise Blocked('TRAJECTORY_METRIC_DRIFT')
                if incumbent is None or selected_score(record)<selected_score(incumbent):incumbent=record
            trajectory.append(dict(position=index+1,candidate_id=record['candidate_id'],status=record['status'],
                selection_score=selected_score(record) if record['status']=='VALID' else None,
                candidate_metrics=record.get('inner_metrics'),best_metrics=incumbent['inner_metrics'] if incumbent else None,
                best_candidate_id=incumbent['candidate_id'] if incumbent else None))
        recomputed=None
        if best:
            index=s['records'].index(best);folder=root/('candidate_%03d'%index)
            if sha(folder/'inner_predictions.json')!=best['evidence']['inner_predictions_sha256']:raise Blocked('INNER_OOF_DRIFT')
            predictions=read(folder/'inner_predictions.json')
            if sorted(r['sample_id'] for r in predictions)!=sorted(c['train_binding']['cell']['train_ids']):raise Blocked('OOF_IDS')
            recomputed=metrics([r['y_true'] for r in predictions],[r['y_pred'] for r in predictions])
            if recomputed!=best['inner_metrics']:raise Blocked('INNER_METRIC_DRIFT')
        from .baselines import METHOD_FAMILY
        baseline=c['contract']['method'] in METHOD_FAMILY
        rows.append(dict(dataset=key[0],seed=key[1],method=c['contract']['method'],status=s['status'],
            K24_complete=len(s['records'])==24,metrics=recomputed,metric_scope='SELECTION_INNER_CV;OPTIMISTIC_NOT_OUTER',
            selected_candidate=best['candidate_id'] if best else None,candidate_attempts=len(s['records']),
            valid_candidates=len(valid),failed_candidates=len(s['records'])-len(valid),
            inner_fit_attempts=sum(r['phase']=='INNER' for r in s['fits']),final_refit_attempts=sum(r['phase']=='FINAL_REFIT' for r in s['fits']),
            estimator_invocations=s['model_invocations'],python_active_seconds=s['active_seconds'],
            llm_observed_submissions=len(s['usage']),llm_usage=aggregate_usage(s['usage'],bool(s['requests'])),
            search_opportunity='SINGLE_FAMILY_K24_NOT_SAME_CATALOGUE_AS_JOINT_BO' if baseline else 'JOINT_TASK_APPROVED_CATALOGUE_K24',
            fold=key[2],model_catalogue=c['contract']['models'],
            llm_context_isolation=read(root/'LLM_CONTEXT_SCOPE.json') if (root/'LLM_CONTEXT_SCOPE.json').exists() else 'UNVERIFIED_NOT_STRICT_FOLD_ISOLATED',
            selected_configuration=best['candidate'] if best else None,best_so_far=trajectory,
            initialization_policy=c['contract']['initialization_mode'],
            selection_policy=c['contract'].get('v24_options',{}).get('selection','POOLED_RMSE_V1'),
            selected_objective_score=selected_score(best) if best else None,
            deployed_candidate=read(root/'MODEL_BINDING.json')['candidate_id'] if (root/'MODEL_BINDING.json').exists() else None,
            independent_outer_metrics=None))
        if c['config_sha'] in scores:
            score_root=scores[c['config_sha']];receipt=read(score_root/'SCORE_RECEIPT.json')
            paired=read(score_root/'paired_predictions.json');ids=[p['sample_id'] for p in paired]
            if receipt['config_sha']!=c['config_sha'] or receipt['evidence_kind']!='REAL_DEVELOPMENT' or \
                    sha(score_root/'paired_predictions.json')!=receipt['paired_sha'] or digest(ids)!=receipt['sample_ids_sha'] or \
                    receipt['unit']!=c['train_binding']['identity']['unit']:
                raise Blocked('OUTER_REPORT_IDENTITY')
            result=metrics([p['y_true'] for p in paired],[p['y_pred'] for p in paired])
            if result!=receipt['metrics']:raise Blocked('OUTER_REPORT_METRIC_DRIFT')
            if key in outer_ids and ids!=outer_ids[key]:raise Blocked('UNPAIRED_OUTER_SAMPLES')
            outer_ids[key]=ids;rows[-1]['independent_outer_metrics']=result
        from datetime import datetime,timezone
        info=root/'SESSION_INFO.json'
        rows[-1]['calendar_seconds_including_human_wait']=(datetime.now(timezone.utc)-datetime.fromisoformat(read(info)['started_utc'])).total_seconds() if info.exists() else None
    target=new_output(out)
    value=dict(schema='LIVE_COMPARISON_REPORT_V1',cells=rows,holdout_scoring='NOT_RUN',
        p_values='NOT_COMPUTED;INNER_SELECTION_SCORES_ARE_NOT_INDEPENDENT_TESTS',generalization_claim=False,agent_improvement_claim=False)
    write(target/'COMPARISON.json',value)
    from .scientific_report import export_report
    for index,c in enumerate(configs):
        if Path(c['output']).exists() and rows[index]['status']!='BLOCKED_UNKNOWN':
            export_report(c,target/('scientific_%03d'%index))
    import csv
    with (target/'COMPARISON.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['dataset','seed','fold','method','status','K24_complete','RMSE','MAE','R2','BIAS','inner_fit_attempts','final_refit_attempts','estimator_invocations','llm_observed_submissions','search_opportunity']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow({k:(r.get('metrics') or {}).get(k,r.get(k)) for k in fields})
    return value
