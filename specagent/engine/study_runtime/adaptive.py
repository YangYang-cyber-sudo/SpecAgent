"""Training-receipt feedback and bounded decisions; never predicts unmeasured scores."""
import math
import time
from datetime import datetime,timezone
import numpy as np
from .common import Blocked,clone,read,write,sha,digest,metrics

BAND='POOLED_BAND_THEN_WORST'
POOLED='POOLED_RMSE_V1'
SOFT='RECIPE_BALANCED_SOFT_V1'

def policy_choices(dataset):
    result=[dict(policy=POOLED,tolerance=None)]
    if dataset=='MELAMINE_TURBIDITY':
        from .targeted_selection import POLICY
        result += [dict(policy=POLICY,tolerance=t) for t in (.05,.10,.15)]
        # Legacy band/soft remain readable for old reports, but new decisions
        # cannot bypass conditional insurance by selecting the unconditional rule.
    return result

def validate_selection(value,dataset):
    if type(value) is not dict or value not in policy_choices(dataset):raise Blocked('UNREGISTERED_TASK_SELECTION_POLICY')
    return clone(value)

def config(dataset,value=None):
    default=dict(schema='ADAPTIVE_RESEARCH_V283',selection=dict(policy='CONDITIONAL_RECIPE_RISK_V281',tolerance=.10) if dataset=='MELAMINE_TURBIDITY' else dict(policy=POOLED,tolerance=None),
        minimum_family_attempts=2,max_batch=12,default_batch=8,revisit_after=8,search_replicate=0,
        minimum_stop_candidates=8,plateau_window=6,minimum_relative_improvement=.005,
        family_improvement=.02,competitive_band=.10,low_yield_band=.25,
        maximum_constant_reference_ratio=.85,maximum_fold_cv=.75)
    if value is None:return default
    if type(value) is not dict or set(value)!=set(default):raise Blocked('ADAPTIVE_OPTIONS_SCHEMA')
    out=clone(value);validate_selection(out['selection'],dataset)
    # Constants are versioned before research, not editable model instructions.
    if type(out['search_replicate']) is not int or out['search_replicate'] not in (0,1,2):raise Blocked('SEARCH_REPLICATE')
    if {k:v for k,v in out.items() if k not in ('selection','search_replicate')}!={k:v for k,v in default.items() if k not in ('selection','search_replicate')}:
        raise Blocked('UNREGISTERED_ADAPTIVE_CONFIGURATION')
    return out

def enabled(s):return 'adaptive_options' in s.contract

def rank_rows(rows,selection):
    """Pool-relative ranking. Never encode a moving band as an immutable scalar."""
    rows=[r for r in rows if r['status']=='VALID']
    if not rows:return []
    if any(not math.isfinite(r['pooled_rmse']) or r['pooled_rmse']<0 for r in rows):raise Blocked('INVALID_SELECTION_MEASUREMENT')
    policy=selection['policy'];tol=selection['tolerance']
    if policy=='CONDITIONAL_RECIPE_RISK_V281':
        from .targeted_selection import conditional_rank
        return conditional_rank(rows,tol)[0]
    if policy==BAND:
        if tol not in (.05,.10,.15) or any(r.get('worst_recipe_rmse') is None or not math.isfinite(r['worst_recipe_rmse']) or r['worst_recipe_rmse']<0 for r in rows):raise Blocked('BAND_REQUIRES_REAL_RECIPE_EVIDENCE')
        ceiling=(1+tol)*min(r['pooled_rmse'] for r in rows)
        return sorted(rows,key=lambda r:(r['pooled_rmse']>ceiling,
            r['worst_recipe_rmse'] if r['pooled_rmse']<=ceiling else r['pooled_rmse'],r['pooled_rmse'],r['index']))
    if policy not in (POOLED,SOFT) or tol is not None:raise Blocked('UNREGISTERED_SELECTION_POLICY')
    key='soft_score' if policy==SOFT else 'pooled_rmse'
    if any(r.get(key) is None for r in rows):raise Blocked('MISSING_SELECTION_EVIDENCE')
    return sorted(rows,key=lambda r:(r[key],r['index']))

def engine_rows(engine):
    rows=[]
    for i,r in enumerate(engine.records):
        if r['status']!='VALID':continue
        e=engine.selection(r)
        rows.append(dict(index=i,candidate_id=r['candidate_id'],status='VALID',pooled_rmse=r['inner_metrics']['RMSE'],
            worst_recipe_rmse=e['worst_recipe_RMSE'],soft_score=e['score'],bias_range=e['bias_range'],
            max_abs_recipe_bias=max((abs(g['BIAS']) for g in e['groups']),default=None),groups=e['groups']))
    return rows

def ranked_records(engine):
    ordered=rank_rows(engine_rows(engine),engine.active_selection)
    return [engine.records[r['index']] for r in ordered]

def selection_snapshot(s):
    rows=engine_rows(s.engine);ranked=rank_rows(rows,s.engine.active_selection)
    best=min((r['pooled_rmse'] for r in rows),default=None)
    chosen=ranked[0] if ranked else None
    from .targeted_selection import conditional_rank
    conditional=conditional_rank(rows,s.engine.active_selection['tolerance'])[1] if rows and s.engine.active_selection['policy']=='CONDITIONAL_RECIPE_RISK_V281' else None
    return dict(rule=clone(s.engine.active_selection),candidate_id=chosen['candidate_id'] if chosen else None,
        pooled_best=best,selected_pooled=chosen['pooled_rmse'] if chosen else None,
        selected_worst_recipe=chosen['worst_recipe_rmse'] if chosen else None,
        conditional_risk=conditional,
        pooled_ceiling=(1+s.engine.active_selection['tolerance'])*best if best is not None and s.engine.active_selection['policy']==BAND else None,
        numerical_guard_candidate=s.engine.guard.selected_candidate_id(),
        candidate_pool_sha256=digest(rows),outer_feedback_used=False)

def measured_rows(s):
    """Only committed receipts in this Session; folds and values cross-checked."""
    result=[]
    for index,r in enumerate(s.engine.records):
        item=dict(index=index,candidate_id=r['candidate_id'],candidate=clone(r['candidate']),status=r['status'],
            fit_episodes=r['fit_episodes'],wall_seconds=r.get('wall_seconds'),pooled_rmse=None,
            worst_recipe_rmse=None,soft_score=None,fold_metrics=None,validation_stability=None)
        if r['status']=='VALID':
            folder=s.root/('candidate_%03d'%index)
            if read(folder/'receipt.json')!=r:raise Blocked('SUMMARY_RECEIPT_DRIFT')
            for f,k in [('inner_predictions.json','inner_predictions_sha256'),('inner_fold_results.json','inner_fold_results_sha256')]:
                if sha(folder/f)!=r['evidence'][k]:raise Blocked('SUMMARY_EVIDENCE_DRIFT')
            e=s.engine.selection(r);folds=read(folder/'inner_fold_results.json')
            if len(folds)!=3:raise Blocked('SUMMARY_INNER_FOLD_COUNT')
            for f,actual in zip(s.engine.inner,folds):
                if actual['train_ids']!=f['train_ids'] or actual['validation_ids']!=f['validation_ids']:raise Blocked('SUMMARY_FOLD_IDENTITIES')
            rmses=[f['metrics']['RMSE'] for f in folds]
            item.update(pooled_rmse=r['inner_metrics']['RMSE'],metrics=r['inner_metrics'],soft_score=e['score'],
                worst_recipe_rmse=e['worst_recipe_RMSE'],groups=e['groups'],bias_range=e['bias_range'],
                max_abs_recipe_bias=max((abs(g['BIAS']) for g in e['groups']),default=None),
                fold_metrics=[f['metrics'] for f in folds],
                validation_stability=dict(fold_RMSE_sd=float(np.std(rmses,ddof=1)),fold_RMSE_mean=float(np.mean(rmses)),
                    worst_fold_RMSE=max(rmses),interpretation='DESCRIPTIVE;THREE_FOLDS_NOT_INDEPENDENT_REPLICATES'),
                evidence=dict(receipt_sha256=sha(folder/'receipt.json'),**r['evidence']))
        result.append(item)
    return result

def families(rows,catalogue,opts):
    global_best=min((r['pooled_rmse'] for r in rows if r['status']=='VALID'),default=None);result=[]
    for model in catalogue:
        attempted=[r for r in rows if r['candidate']['model']==model];valid=[r for r in attempted if r['status']=='VALID']
        best=min(valid,key=lambda r:(r['pooled_rmse'],r['index'])) if valid else None
        previous=min((r['pooled_rmse'] for r in valid[:-1]),default=None)
        latest=(max(0.,previous-valid[-1]['pooled_rmse'])/max(previous,1e-12)) if previous is not None else None
        old=min((r['pooled_rmse'] for r in valid[:-3]),default=None)
        recent=(max(0.,old-best['pooled_rmse'])/max(old,1e-12)) if old is not None else None
        if len(attempted)<opts['minimum_family_attempts']:potential='INSUFFICIENT_EXPLORATION'
        elif latest is not None and latest>=opts['family_improvement']:potential='RECENT_WITHIN_FAMILY_IMPROVEMENT'
        elif best and best['pooled_rmse']<=global_best*(1+opts['competitive_band']):potential='COMPETITIVE_OBSERVED_CANDIDATE'
        elif len(attempted)<4:potential='PARAMETER_UNCERTAINTY_NOT_EXCLUDED'
        elif best and best['pooled_rmse']>global_best*(1+opts['low_yield_band']) and recent is not None and recent<opts['minimum_relative_improvement']:potential='LOW_RECENT_YIELD_REDUCE_BATCH_NOT_BAN'
        else:potential='UNRESOLVED'
        result.append(dict(model_family=model,attempts=len(attempted),valid_attempts=len(valid),
            best_inner_RMSE=best['pooled_rmse'] if best else None,best_candidate_id=best['candidate_id'] if best else None,
            recent_improvement=dict(last_relative=latest,last_three_relative=recent),
            last_attempt_index=attempted[-1]['index'] if attempted else None,
            validation_stability=best['validation_stability'] if best else None,
            accumulated_fit_cost=dict(inner_fits=sum(r['fit_episodes'] for r in attempted),
                candidate_wall_seconds=sum(r['wall_seconds'] for r in attempted) if all(r['wall_seconds'] is not None for r in attempted) else 'UNKNOWN'),
            potential_for_further_search=potential,potential_is_unverified_hypothesis=True,
            last_candidate_id=attempted[-1]['candidate_id'] if attempted else None))
    return result

def feedback(s):
    rows=measured_rows(s);valid=[r for r in rows if r['status']=='VALID'];opts=s.contract['adaptive_options']
    summary=families(rows,s.engine.domain.catalogue,opts)
    from .research_v28 import enrich
    enrich(rows,summary,s.engine.domain)
    from .combination_design import summary as combination_summary
    combinations=combination_summary(rows,s.engine.domain,summary)
    selected=selection_snapshot(s)
    # All family champions plus top two and the two latest: bounded, deduplicated.
    ids={f['best_candidate_id'] for f in summary if f['best_candidate_id']}
    ids.update(r['candidate_id'] for r in sorted(valid,key=lambda r:r['pooled_rmse'])[:2])
    ids.update(r['candidate_id'] for r in valid[-2:]);ids.add(selected['candidate_id'])
    candidates=[r for r in valid if r['candidate_id'] in ids]
    return dict(schema='TRAIN_RECEIPT_SUMMARY_V27',family_summary=summary,combination_summary=combinations,competitive_candidates=candidates,
        selection=selected,selection_options=policy_choices(s.contract['dataset_id']),
        unmeasured_candidate_RMSE='UNKNOWN',scope='CURRENT_TRAIN_INNER_ONLY',
        strong_external_reference='NOT_BOUND;NO_NEAR_GLOBAL_OPTIMUM_CLAIM',
        omitted_candidate_details=max(0,len(rows)-len(candidates)),all_receipts_sha256=digest(s.engine.records),
        stop_assessment=stop_assessment(s,rows,summary),outer_feedback_used=False,
        research_phase='REPRESENTATIVE_EXPLORATION' if any(f['attempts']<2 for f in summary) else 'FOCUSED_OPTIMIZATION' if len(rows)<16 else 'MARGINAL_COST_REVIEW')

def stop_assessment(s,rows=None,summary=None):
    if s.contract['adaptive_options']['schema'] in ('ADAPTIVE_RESEARCH_V28','ADAPTIVE_RESEARCH_V281','ADAPTIVE_RESEARCH_V282','ADAPTIVE_RESEARCH_V283'):
        from .research_v28 import stop_summary
        return stop_summary(s,measured_rows(s) if rows is None else rows)
    opts=s.contract['adaptive_options'];rows=measured_rows(s) if rows is None else rows
    summary=families(rows,s.engine.domain.catalogue,opts) if summary is None else summary
    valid=[r for r in rows if r['status']=='VALID'];n=len(rows);reasons=[]
    if n<opts['minimum_stop_candidates']:reasons.append('INSUFFICIENT_TOTAL_EXPLORATION')
    if any(f['attempts']<opts['minimum_family_attempts'] for f in summary):reasons.append('INSUFFICIENT_FAMILY_EXPLORATION')
    if any(f['valid_attempts']==0 for f in summary):reasons.append('UNRESOLVED_FAILED_FAMILY')
    if len(valid)<max(6,len(summary)):reasons.append('INSUFFICIENT_VALID_CANDIDATES')
    w=opts['plateau_window'];earlier=[r['pooled_rmse'] for r in rows[:max(0,n-w)] if r['status']=='VALID']
    best=min((r['pooled_rmse'] for r in valid),default=None)
    gain=max(0.,(min(earlier)-best)/max(min(earlier),1e-12)) if earlier and best is not None else None
    if gain is None or gain>opts['minimum_relative_improvement']:reasons.append('RECENT_MEANINGFUL_IMPROVEMENT_OR_SHORT_WINDOW')
    if any(f['potential_for_further_search']=='RECENT_WITHIN_FAMILY_IMPROVEMENT' and n-1-f['last_attempt_index']<w for f in summary):reasons.append('ACTIVE_IMPROVING_FAMILY')
    data=s.engine.training;pos={v:i for i,v in enumerate(data.ids)};truth=[];pred=[]
    for f in s.engine.inner:
        mean=float(np.mean([data.y[pos[v]] for v in f['train_ids']]))
        truth.extend(float(data.y[pos[v]]) for v in f['validation_ids']);pred.extend([mean]*len(f['validation_ids']))
    constant=metrics(truth,pred)['RMSE']
    chosen=next((r for r in valid if r['candidate_id']==selected_id(s)),None)
    ratio=chosen['pooled_rmse']/max(constant,1e-12) if chosen else None
    if ratio is None or ratio>opts['maximum_constant_reference_ratio']:reasons.append('ABSOLUTE_QUALITY_INSUFFICIENT_VS_TRAIN_MEAN')
    stability=chosen['validation_stability'] if chosen else None
    if stability and stability['fold_RMSE_sd']/max(stability['fold_RMSE_mean'],1e-12)>opts['maximum_fold_cv']:reasons.append('UNSTABLE_INNER_VALIDATION')
    last=rows[-w:];seconds=sum(r['wall_seconds'] for r in last) if last and all(r['wall_seconds'] is not None for r in last) else None
    return dict(eligible=not reasons,blockers=reasons,candidates=n,remaining_candidates=24-n,
        recent_relative_gain=gain,window=w,constant_train_reference_RMSE=constant,selected_over_constant=ratio,
        recent_candidate_seconds=seconds,relative_gain_per_second=gain/max(seconds,1e-12) if gain is not None and seconds is not None else None,
        estimated_next_batch_seconds=(sum(r['wall_seconds'] for r in rows)/n*min(opts['default_batch'],24-n)) if n and all(r['wall_seconds'] is not None for r in rows) else None,
        decision='LLM_MAY_STOP_OR_CONTINUE' if not reasons else 'CONTINUE_OR_OPERATOR_ABORT',
        claim='HEURISTIC_EVIDENCE_GATE;NOT_PROOF_OF_OPTIMALITY',reference_estimator_fits=0)

def selected_id(s):
    if not enabled(s):return s.engine.guard.selected_candidate_id()
    ranked=ranked_records(s.engine);return ranked[0]['candidate_id'] if ranked else None

def validate_action(s,card,plan,selection=None):
    if not enabled(s):
        if selection is not None:raise Blocked('SELECTION_CONTROL_REQUIRES_V27')
        return
    if selection is not None:
        validate_selection(selection,s.contract['dataset_id'])
        if card!='SET_PLAN':raise Blocked('SELECTION_ONLY_WITH_SET_PLAN')
    if card=='STOP' and not stop_assessment(s)['eligible']:raise Blocked('EARLY_STOP_INSUFFICIENT_TRAIN_EVIDENCE')
    if card=='SET_PLAN' and s.contract['adaptive_options']['schema'] not in ('ADAPTIVE_RESEARCH_V28','ADAPTIVE_RESEARCH_V281','ADAPTIVE_RESEARCH_V282','ADAPTIVE_RESEARCH_V283'):
        fs=families(measured_rows(s),s.engine.domain.catalogue,s.contract['adaptive_options'])
        low={f['model_family'] for f in fs if f['potential_for_further_search']=='LOW_RECENT_YIELD_REDUCE_BATCH_NOT_BAN'}
        if set(plan['models'])<=low and plan['budget']['candidate_count']>2:raise Blocked('LOW_YIELD_DIRECTION_BATCH_AT_MOST_TWO;FAMILY_NOT_EXCLUDED')

def reserved_family(s,plan):
    """Shared bounded coverage. LLM retains pipeline/parameter choices when feasible."""
    n=len(s.engine.records);catalogue=s.engine.domain.catalogue;opts=s.contract['adaptive_options']
    counts={m:sum(r['candidate']['model']==m for r in s.engine.records) for m in catalogue}
    least=min(counts.values())
    if least<opts['minimum_family_attempts']:
        missing=[m for m in catalogue if counts[m]==least]
        preferred=[m for m in plan['models'] if m in missing]
        return dict(model=(preferred or missing)[0],reason='BASIC_FAMILY_EXPLORATION')
    if opts['schema'] in ('ADAPTIVE_RESEARCH_V282','ADAPTIVE_RESEARCH_V283'):return None # Later exploration is an explicit LLM scientific choice.
    # One later revisit per still-underexplored family. Never a permanent ban.
    if n>=24:return None
    last={m:max((i for i,r in enumerate(s.engine.records) if r['candidate']['model']==m),default=-1) for m in catalogue}
    valid=[r for r in s.engine.records if r['status']=='VALID']
    if valid and plan['search']['mode']=='LOCAL':
        champion=min(valid,key=lambda r:r['inner_metrics']['RMSE'])
        if plan['search']['anchor_candidate_id']==champion['candidate_id']:return None
    if (s.cursor or {}).get('uncertainty_probes',0)>=2:return None
    stale=[m for m in catalogue if counts[m]<4 and n-1-last[m]>=opts['revisit_after'] and n<=20]
    return dict(model=min(stale,key=lambda m:last[m]),reason='UNDEREXPLORED_FAMILY_REVISIT') if stale else None

def utc():return datetime.now(timezone.utc).isoformat()

def llm_cost(root):
    calls=[]
    for p in sorted(root.glob('requests/*/*TRANSPORT*/STARTED.json')):
        folder=p.parent;execution=folder/'EXECUTION.json';response=folder/'RESPONSE.json';blocked=folder/'BLOCKED.json'
        value=read(execution) if execution.exists() else read(response) if response.exists() else read(blocked) if blocked.exists() else {}
        calls.append(dict(path=str(folder.relative_to(root)),completed=execution.exists() or response.exists(),
            wall_seconds=value.get('wall_seconds'),process_invocations=value.get('process_invocations','UNKNOWN'),
            exit_code=value.get('exit_code','UNKNOWN'),tokens=value.get('usage','UNKNOWN')))
    return dict(transport_attempts=len(calls),observed_process_invocations=sum(v['process_invocations'] for v in calls if type(v['process_invocations']) is int),
        unknown_process_attempts=sum(type(v['process_invocations']) is not int for v in calls),
        transport_wall_seconds=sum(v['wall_seconds'] for v in calls) if all(v['wall_seconds'] is not None for v in calls) else 'UNKNOWN',
        actual_model_calls='UNKNOWN' if calls else 0,total_tokens='UNKNOWN' if calls else 0,fee='UNKNOWN' if calls else 0,calls=calls)

def record_cost(s,index,start_wall,start_cpu,start_utc):
    end=utc();info=s.root/'SESSION_INFO.json'
    origin=read(info)['started_utc'] if info.exists() else start_utc
    value=dict(schema='CANDIDATE_COST_V27',candidate_index=index,candidate_id=s.engine.records[index]['candidate_id'],
        started_utc=start_utc,completed_utc=end,wall_seconds=time.monotonic()-start_wall,process_cpu_seconds=time.process_time()-start_cpu,
        cumulative_inner_fits=sum(r['phase']=='INNER' for r in s.engine.budget.fits),
        elapsed_since_session_start_seconds=(datetime.fromisoformat(end)-datetime.fromisoformat(origin)).total_seconds(),
        llm=llm_cost(s.root))
    if s.requests:
        value['llm'].update(actual_model_calls='UNKNOWN',total_tokens='UNKNOWN',fee='UNKNOWN')
    write(s.root/('candidate_%03d'%index)/'cost.json',value)
