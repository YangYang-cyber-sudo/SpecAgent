"""Objective-explicit refit: never counterfeit robust score as pooled RMSE."""
from .common import Blocked,write,digest,event
from specagent_v4.numerical import SVRNotConverged


def final_refit(state,seal):
    engine=state.engine
    valid=[r for r in engine.records if r['status']=='VALID']
    ranked=sorted(valid,key=lambda r:(engine.selection(r)['score'],engine.records.index(r)))
    if hasattr(engine,'active_selection'):
        from .adaptive import ranked_records
        ranked=ranked_records(engine)
    if not ranked or ranked[0]['candidate_id']!=seal['candidate']['candidate_id'] or seal['selection_policy']!=getattr(engine,'active_selection',engine.selection_policy):
        raise Blocked('V24_REFIT_SELECTION_DRIFT')
    attempts=[]
    for r in ranked:
        c=r['candidate']
        projection=None
        if c['model']=='INV_PLSR':
            from .v24_models import validated_projection
            projection=validated_projection(state,c)
        for limit in ((500000,1000000) if c['model']=='SVR_RBF' else (500000,)):
            if len(attempts)>=4:raise Blocked('FINAL_REFIT_ATTEMPT_CAP_EXHAUSTED')
            identity='FINAL_REFIT_%02d'%(len(attempts)+1)
            attempt=dict(identity=identity,candidate_id=c['candidate_id'],status='STARTED',inner_RMSE=r['inner_metrics']['RMSE'],selection_score=engine.selection(r)['score'])
            attempts.append(attempt);event(state.root/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
            try:model=engine.budget.fit(c,engine.training,list(engine.training.ids),identity,phase='FINAL_REFIT',svr_max_iter=limit)
            except Exception as exc:
                attempt.update(status='FAILED',reason=str(exc));event(state.root/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
                if not isinstance(exc,SVRNotConverged):raise
                continue
            attempt['status']='COMPLETED';event(state.root/'final_refit_attempts.jsonl','FINAL_REFIT_ATTEMPT',**attempt)
            if projection is not None:
                actual=model.metadata()['projection_rank_control']
                if actual is None or actual['effective_rank']!=projection['rank_cap'] or actual['policy_sha256']!=digest(projection):
                    raise Blocked('INV_RANK_DEPLOYMENT_MISMATCH')
            deployment=dict(policy='V24_OBJECTIVE_RANKED_SAME_SVR_RECOVERY_MAX4',selection_sha256=seal['selection_sha256'],
                inner_champion=seal['candidate'],inner_champion_metrics=ranked[0]['inner_metrics'],
                selection_policy=seal['selection_policy'],ranked_valid_candidate_ids=[r['candidate_id'] for r in ranked],
                attempts=attempts,deployed_candidate=c,deployed_inner_metrics=r['inner_metrics'],
                training_ids=list(engine.training.ids),fitted_state=model.metadata(),fallback_used=c['candidate_id']!=ranked[0]['candidate_id'],
                outer_feedback_used=False,additional_search_candidates=0,additional_llm_calls=0)
            if projection is not None:
                deployment['projection_rank_consistency']=dict(policy=projection,
                    validated_rank=projection['rank_cap'],deployed_rank=actual['effective_rank'],
                    available_refit_rank=actual['available_numerical_rank'],scope='RANK_DIMENSION_NOT_IDENTICAL_DIRECTIONS_ACROSS_FOLDS')
            deployment['deployment_sha256']=digest(deployment);write(state.root/'deployment_seal.json',deployment);return model,deployment
    raise Blocked('NO_CONVERGED_FINAL_MODEL')
