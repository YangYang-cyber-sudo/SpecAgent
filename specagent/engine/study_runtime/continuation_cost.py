"""Current-prefix continuation evidence and cost scenarios, never a new optimizer."""
import math
from datetime import datetime,timezone
import numpy as np
from .common import Blocked,read,clone,digest

def plateau(assessment):
    return bool(assessment['eligible'] and (assessment.get('candidates_since_best') or 0)>=4 and
        assessment['recent_best_relative_gains'].get('4') is not None and assessment['recent_best_relative_gains']['4']<=.005)

def progress(rows):
    valid=[r for r in rows if r['status']=='VALID'];n=len(rows)
    if not valid:return dict(champion=None,stalled=False,options=['REPRESENTATIVE_EXPLORATION'])
    winner=min(valid,key=lambda r:r['pooled_rmse']);part=[r for r in valid if r['candidate']['model']==winner['candidate']['model']]
    later=[r for r in part if r['index']>winner['index']]
    return dict(champion=winner['candidate_id'],model=winner['candidate']['model'],
        champion_first_position=winner['index']+1,candidates_since_champion=n-1-winner['index'],
        champion_family_evaluations_after_best=len(later),
        champion_family_gain_after_best=0. if later else None,
        stalled=len(later)>=3 and n-1-winner['index']>=4,
        competing_families=[dict(model=m,attempts=sum(r['candidate']['model']==m for r in rows),
            observed_best=min((r['pooled_rmse'] for r in valid if r['candidate']['model']==m),default=None),
            untested_potential='UNKNOWN_NOT_DISPROVEN_BY_POOR_INITIAL_POINTS') for m in sorted({r['candidate']['model'] for r in rows}) if m!=winner['candidate']['model']],
        options=['STOP_IF_LEGAL','SMALL_COMPETING_FAMILY_TEST','CHANGED_LOCAL_REGION_WITH_MEASURED_ANCHOR','CHANGED_PIPELINE_TEST'],
        automatic_model_switch=False,unmeasured_performance='UNKNOWN')

def forecast(rows,transport_seconds,components=None,elapsed=None,fit_seconds=None,batch=None):
    n=len(rows);batch=min(24-n,8) if batch is None else min(24-n,batch)
    calls=[v for v in transport_seconds if type(v) in (int,float) and math.isfinite(v) and v>=0]
    cv=[r['wall_seconds'] for r in rows[-6:] if type(r.get('wall_seconds')) in (int,float)]
    eval_proxy=float(np.median(cv))*batch if cv else None
    actual_fit=(fit_seconds/n*batch) if fit_seconds is not None and n else None
    observed=components or {};gp=observed.get('CANDIDATE_GENERATION_GP_EI');cp=observed.get('CHECKPOINT');startup=observed.get('RUNNER_START_RESTORE')
    gp_proxy=gp/n*batch if gp is not None and n else None;cp_proxy=cp/n*batch if cp is not None and n else None
    other=None
    if elapsed is not None and fit_seconds is not None and all(v is not None for v in (gp,cp,startup)):
        residual=elapsed-sum(calls)-fit_seconds-gp-cp-startup
        if residual>=0 and n:other=residual/n*batch
    # Each scenario starts before this REQUEST's as-yet-unobserved transport.
    # The current call becomes sunk cost at reply time; label both perspectives.
    known_processing=[actual_fit,gp_proxy,cp_proxy,other]
    processing=sum(v for v in known_processing if v is not None)
    low=min(calls) if calls else None;high=max(calls) if calls else None;median=float(np.median(calls)) if calls else None
    return dict(scope='FROM_REQUEST_CREATION;CURRENT_REQUEST_RESPONSE_NOT_YET_OBSERVED',batch_candidates=batch,
        next_batch_model_fit_seconds=actual_fit if actual_fit is not None else 'UNKNOWN_NO_PREFIX_FIT_LEDGER',
        next_batch_candidate_evaluation_seconds_proxy=eval_proxy,
        next_batch_candidate_generation_seconds_proxy=gp_proxy,next_batch_checkpoint_seconds_proxy=cp_proxy,
        other_runtime_seconds_sample_mean_proxy=other if other is not None else 'UNKNOWN',
        previous_transport_observations=len(calls),previous_transport_median_seconds=median,
        estimated_incremental_wall_scenarios=dict(
            no_retry_observed_range=[processing+low,processing+high] if calls else 'UNKNOWN',
            one_correction_observed_range=[processing+2*low,processing+2*high] if calls else 'UNKNOWN',
            no_retry_central_proxy=processing+median if median is not None else 'UNKNOWN',
            after_current_response_processing_proxy=processing if any(v is not None for v in known_processing) else 'UNKNOWN'),
        scenario_scope='KNOWN_COMPONENT_SUBTOTAL_ONLY' if any(v is None for v in known_processing) else 'ALL_OBSERVED_COMPONENT_PROXIES_INCLUDED;UNOBSERVED_DELAY_STILL_UNKNOWN',
        missing_components=[k for k,v in [('fit',actual_fit),('generation',gp_proxy),('checkpoint',cp_proxy),('other',other)] if v is None],
        reliability='OBSERVED_SAMPLE_SCENARIOS_NOT_CI_OR_UPPER_BOUND;INCOMPLETE_IF_MISSING_COMPONENTS',
        uncertainty='New transport latency/retries, pipeline-specific fit scaling, filesystem growth and unobserved delays remain unknown.',
        provider_tokens='UNKNOWN',provider_fee='UNKNOWN',future_RMSE_gain='UNKNOWN')

def current_cost(s,rows):
    from .adaptive import llm_cost
    calls=llm_cost(s.root)['calls'];times=[c['wall_seconds'] for c in calls if c['wall_seconds'] is not None]
    timings=[read(p) for p in (s.root/'timings').glob('*.json')];components={k:sum(r['seconds'] for r in timings if r['kind']==k) for k in ('CHECKPOINT','CANDIDATE_GENERATION_GP_EI','RUNNER_START_RESTORE')} if timings else None
    fits=[f for f in s.engine.budget.fits if f['phase']=='INNER']
    actual=sum(f['wall_seconds'] for f in fits) if fits and all('wall_seconds' in f for f in fits) else None
    origin=s.root/'SESSION_INFO.json';elapsed=None
    if origin.exists():elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(read(origin)['started_utc'])).total_seconds()
    return forecast(rows,times,components,elapsed,actual)

def validate_continuation(s,d,assessment):
    if s.contract['method']=='AGENT_NO_FEEDBACK_V2':return
    test=d.get('continuation_test');required=plateau(assessment) and d['card']!='STOP'
    if not required and test is None:return
    if d['card']!='SET_PLAN':raise Blocked('PLATEAU_CONTINUE_NEEDS_SET_PLAN_AND_CONTINUATION_TEST;STOP_REMAINS_AVAILABLE')
    if type(test) is not dict or set(test)!={'kind','evidence_candidate_ids','hypothesis','falsification','value_for_end_to_end_cost'}:raise Blocked('CONTINUATION_TEST_SCHEMA')
    if test['kind'] not in ('COMPETING_FAMILY_TEST','PARAMETER_REGION_CHANGE','PREPROCESSING_CHANGE'):raise Blocked('CONTINUATION_KIND')
    ids=test['evidence_candidate_ids'];valid={r['candidate_id']:r for r in s.engine.records if r['status']=='VALID'}
    if type(ids) is not list or not 1<=len(ids)<=4 or len(set(ids))!=len(ids) or any(i not in valid for i in ids):raise Blocked('CONTINUATION_REQUIRES_CURRENT_VALID_RECEIPTS')
    for k in ('hypothesis','falsification','value_for_end_to_end_cost'):
        if type(test[k]) is not str or not 20<=len(test[k])<=1000:raise Blocked('CONTINUATION_NEEDS_TESTABLE_HYPOTHESIS_AND_REAL_COST_VALUE')
    p=d['plan'];champion=min(valid.values(),key=lambda r:r['inner_metrics']['RMSE'])['candidate']
    if required and p['budget']['candidate_count']>3:raise Blocked('STALLED_CONTINUATION_AT_MOST_THREE;STOP_OR_SHORT_TEST')
    if test['kind']=='COMPETING_FAMILY_TEST' and set(p['models'])<={champion['model']}:raise Blocked('NOT_A_COMPETING_FAMILY_TEST')
    if test['kind']=='PREPROCESSING_CHANGE' and p['pipeline_ids']==[champion['preprocessing']] and (not champion['sg'] or p['sg']==dict(window_choices=[champion['sg']['window']],polyorder_choices=[champion['sg']['polyorder']])):raise Blocked('NO_PREPROCESSING_CHANGE')
    previous=(s.cursor or {}).get('plan')
    signature=lambda plan:{k:plan[k] for k in ('optimizer','pipeline_ids','models','sg','features','parameter_bounds','search')}
    if test['kind']=='PARAMETER_REGION_CHANGE' and previous and signature(p)==signature(previous):raise Blocked('UNCHANGED_STALLED_PARAMETER_REGION')

def signed_percent(current,reference):
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (current,reference)) or reference<=0:raise Blocked('PERCENT_REFERENCE_MUST_BE_POSITIVE')
    return 100.*(current-reference)/reference
