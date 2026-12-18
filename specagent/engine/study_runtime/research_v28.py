"""Measured research summaries, advisory stopping and event-driven replanning."""
import math,time
import numpy as np
from .common import clone,digest,read,write,event,Blocked

def enrich(rows,summaries,domain):
    from .scientific_plan import default_plan
    space=default_plan(domain)
    for f in summaries:
        part=[r for r in rows if r['candidate']['model']==f['model_family']];valid=[r for r in part if r['status']=='VALID']
        f['recent_RMSE']=[r['pooled_rmse'] for r in valid[-4:]]
        f['coverage']=dict(pipelines=sorted({r['candidate']['preprocessing'] for r in part}),
            pipeline_count=len({r['candidate']['preprocessing'] for r in part}),legal_pipeline_count=len(space['pipeline_ids']),
            distinct_joint_configurations=len({digest(r['candidate']['params']) for r in part}),
            features=sorted({r['candidate']['feature']['kind'] for r in part}),
            SG_choices=[list(v) for v in sorted({(r['candidate']['sg']['window'],r['candidate']['sg']['polyorder']) for r in part if r['candidate']['sg']})])
        f['remaining_space']=dict(unsampled_pipelines=sorted(set(space['pipeline_ids'])-set(f['coverage']['pipelines'])),
            joint_parameter_bounds=space['parameter_bounds'][f['model_family']],continuous_space_exhaustion='NOT_ESTABLISHED')
        gains=[];best=None
        for r in valid:
            if best is not None:gains.append(max(0.,best-r['pooled_rmse']))
            best=min(best,r['pooled_rmse']) if best is not None else r['pooled_rmse']
        f['continuation_evidence']=dict(observed_mean_positive_gain=float(np.mean(gains[-4:])) if gains else None,
            zero_gain_observations=sum(g==0 for g in gains[-4:]),observations=len(gains),
            next_candidate_gain='UNKNOWN',calibrated_probability_of_improvement='UNKNOWN',
            uncertainty='Sparse and adaptively sampled evidence; a poor initial point does not bound family potential.')
        f['suggested_batch_range']=[1,2] if f['potential_for_further_search']=='LOW_RECENT_YIELD_REDUCE_BATCH_NOT_BAN' else [2,8]
        winner=min(valid,key=lambda r:r['pooled_rmse']) if valid else None
        best_index=next((i for i,r in enumerate(valid) if winner and r['candidate_id']==winner['candidate_id']),None)
        stale=len(valid)-1-best_index if best_index is not None else 0
        global_best=min((r['pooled_rmse'] for r in rows if r['status']=='VALID'),default=None)
        marginal=f['recent_improvement']['last_three_relative']
        weak=winner and global_best is not None and len(part)>=4 and (
            winner['pooled_rmse']>global_best*1.10 and stale>=3 or
            winner['pooled_rmse']>global_best*1.25 and marginal is not None and marginal<=.05)
        stalled_champion=winner and global_best is not None and winner['pooled_rmse']<=global_best*1.10 and stale>=3
        f['resource_recommendation']='STALLED_FRONTIER_REQUIRE_NEW_TEST_OR_STOP' if stalled_champion else 'DEPRIORITIZE_SHORT_TEST_ONLY' if weak else 'LOCAL_OPTIMIZATION_ELIGIBLE' if winner and winner['pooled_rmse']<=global_best*1.10 else 'UNCERTAIN_RETAIN_EXPLORATION'
        f['attempts_since_family_best']=stale
        if weak:f['suggested_batch_range']=[1,2]
    return summaries

def stop_rows(rows,catalogue):
    """No future rows, no target from another method. Only minimum validity blocks STOP."""
    n=len(rows);valid=[r for r in rows if r['status']=='VALID'];block=[];risk=[]
    counts={m:sum(r['candidate']['model']==m for r in rows) for m in catalogue}
    if n<max(6,2*len(catalogue)):block.append('MINIMUM_REPRESENTATIVE_EXPLORATION')
    if any(c<2 for c in counts.values()):block.append('FAMILY_ATTEMPTS_INCOMPLETE')
    if len(valid)<len(catalogue) or any(not any(r['candidate']['model']==m for r in valid) for m in catalogue):block.append('UNRESOLVED_VALIDATION')
    best=min((r['pooled_rmse'] for r in valid),default=None);gains={}
    for w in (4,6,8):
        before=[r['pooled_rmse'] for r in rows[:max(0,n-w)] if r['status']=='VALID']
        gains[str(w)]=(max(0.,(min(before)-best)/max(min(before),1e-12)) if before and best is not None else None)
    lastbest=next((r['index']+1 for r in valid if r['pooled_rmse']==best),None)
    if any(c<4 for c in counts.values()):risk.append('SPARSE_FAMILY_SEARCH;LATE_STRONG_PARAMETERS_MAY_REMAIN')
    if gains['6'] is None or gains['6']>.005:risk.append('RECENT_PROGRESS_OR_SHORT_PLATEAU')
    recent=[r['wall_seconds'] for r in rows[-6:] if r.get('wall_seconds') is not None]
    expected=float(np.median(recent)) if recent else None
    constant_gain=gains['6'] is not None and gains['6']<=.005
    return dict(eligible=not block,blockers=block,candidates=n,remaining_candidates=max(0,24-n),
        recent_best_relative_gains=gains,best_inner_RMSE=best,best_first_observed_at=lastbest,
        candidates_since_best=n-lastbest if lastbest is not None else None,
        estimated_next_candidate_seconds=expected,estimated_next_batch_seconds=expected*min(8,24-n) if expected is not None else None,
        estimated_full_remaining_fit_seconds=expected*(24-n) if expected is not None else None,
        expected_future_improvement='UNKNOWN;OBSERVED_PLATEAU_IS_NOT_ZERO_FUTURE_GAIN',
        missed_opportunity_risks=risk,
        recommendation='CONSIDER_STOP_OR_SHORT_DISCRIMINATING_BATCH' if not block and constant_gain else 'CONTINUE_OR_JUSTIFY_STOP_WITH_TRAIN_EVIDENCE',
        decision='LLM_MAY_STOP_OR_CONTINUE' if not block else 'CONTINUE_OR_OPERATOR_ABORT',
        reference='CURRENT_SESSION_ONLY;NO_EXTERNAL_OR_FUTURE_REFERENCE',reference_estimator_fits=0)

def stop_summary(s,rows):
    result=stop_rows(rows,s.engine.domain.catalogue)
    chosen=min((r for r in rows if r['status']=='VALID'),key=lambda r:r['pooled_rmse'],default=None)
    result['current_best_validation_stability']=chosen.get('validation_stability') if chosen else None
    result['remaining_inner_fit_budget']=72-s.counts()['inner_fit_attempts']
    result['recently_improving_families']=[]
    for m in s.engine.domain.catalogue:
        part=[r for r in rows if r['status']=='VALID' and r['candidate']['model']==m]
        if len(part)>1:
            earlier=min(r['pooled_rmse'] for r in part[:-1]);gain=max(0.,(earlier-part[-1]['pooled_rmse'])/max(earlier,1e-12))
            if gain>.02 and len(rows)-1-part[-1]['index']<6:result['recently_improving_families'].append(m)
    from .continuation_cost import current_cost,progress,plateau
    result['continuation_cost']=current_cost(s,rows)
    result['search_progress']=progress(rows)
    result['continuation_test_required']=plateau(result) and s.contract['method']!='AGENT_NO_FEEDBACK_V2'
    # Retire ambiguous names that previously labelled CV evaluation time as wall cost.
    result.pop('estimated_next_batch_seconds',None);result.pop('estimated_next_candidate_seconds',None)
    result.pop('estimated_full_remaining_fit_seconds',None)
    return result

def decision_event(s):
    """Request feedback only after a substantial batch; never auto-STOP."""
    n=len(s.engine.records);cur=s.cursor
    from .combination_design import active
    if active(cur):return None # Finish the explicitly approved representative design before replanning.
    if n>=24 or n-cur['stage_start']<8 or n<max(6,2*len(s.engine.domain.catalogue)):return None
    valid=[r for r in s.engine.records if r['status']=='VALID'];old=[r for r in s.engine.records[:cur['stage_start']] if r['status']=='VALID']
    if not old:return 'INITIAL_REPRESENTATIVE_EXPLORATION_COMPLETE'
    a=min(old,key=lambda r:r['inner_metrics']['RMSE']);b=min(valid,key=lambda r:r['inner_metrics']['RMSE'])
    gain=(a['inner_metrics']['RMSE']-b['inner_metrics']['RMSE'])/max(a['inner_metrics']['RMSE'],1e-12)
    if a['candidate']['model']!=b['candidate']['model'] and gain>=.05:return 'FAMILY_COMPETITION_CHANGED'
    recent=s.engine.records[-6:];earlier=[r for r in s.engine.records[:-6] if r['status']=='VALID']
    # Ordinary plateau is reviewed at the approved batch boundary; it does not
    # force another transport halfway through an already approved experiment.
    return None

def timing(root,kind,seconds,**detail):
    from uuid import uuid4
    folder=root/'timings';folder.mkdir(exist_ok=True)
    write(folder/(uuid4().hex+'.json'),dict(kind=kind,seconds=seconds,**detail))

def time_components(snapshot,root,total):
    rows=[read(p) for p in (root/'timings').glob('*.json')]
    from .adaptive import llm_cost
    llm=llm_cost(root)['transport_wall_seconds'];fits=snapshot['fits']
    fit=sum(f['wall_seconds'] for f in fits) if all('wall_seconds' in f for f in fits) else 'UNKNOWN'
    def amount(k):return sum(r['seconds'] for r in rows if r['kind']==k)
    proposal=amount('CANDIDATE_GENERATION_GP_EI');restore=amount('RUNNER_START_RESTORE');ckpt=amount('CHECKPOINT')
    known=all(isinstance(x,(int,float)) for x in (total,llm,fit)) and bool(rows)
    residual=total-llm-fit-proposal-restore-ckpt if known else 'UNKNOWN'
    if isinstance(residual,(float,int)) and residual<-.1:raise Blocked('OVERLAPPING_WALL_ACCOUNTING')
    return dict(total_end_to_end_wall_seconds=total,LLM_transport_wait_seconds=llm,model_fit_seconds=fit,
        candidate_generation_optimization_seconds=proposal if rows else 'UNKNOWN',runner_start_restore_seconds=restore if rows else 'UNKNOWN',
        checkpoint_seconds=ckpt if rows else 'UNKNOWN',other_observed_or_offline_gap_seconds=max(0.,residual) if known else 'UNKNOWN',
        CPU_is_not_wall=True,old_missing_instrumentation='UNKNOWN_NOT_ZERO')
