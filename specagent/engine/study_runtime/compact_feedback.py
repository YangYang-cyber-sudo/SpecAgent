"""Single-copy scientific context. Full immutable evidence remains in the Session."""
from .common import clone,digest

def compact(payload):
    p=clone(payload);f=p.get('measured_feedback')
    if not isinstance(f,dict):return p
    representatives=[]
    for r in f['competitive_candidates']:
        representatives.append({k:r[k] for k in ('index','candidate_id','candidate','status','metrics','worst_recipe_rmse','groups','bias_range','validation_stability','wall_seconds') if k in r})
    p['representative_candidates']=representatives
    p['inner_results']='SEE representative_candidates;all receipts remain archived'
    p['family_summary']=f['family_summary'];p['stop_assessment']=f['stop_assessment']
    if 'combination_summary' in f:p['combination_summary']=f['combination_summary']
    p['selection_evidence']=f['selection'];p['selection_options']=f['selection_options']
    p['measured_feedback']=dict(scope=f['scope'],all_receipts_sha256=f['all_receipts_sha256'],
        family_summary_ref='family_summary',candidate_ref='representative_candidates',stop_ref='stop_assessment',
        unmeasured_candidate_RMSE='UNKNOWN')
    p['prior_decisions']=[{k:d[k] for k in ('card','reason','hypothesis','falsification') if k in d} for d in p.get('prior_decisions',[])][-1:]
    reviews=p.get('hypothesis_reviews',[])
    if isinstance(reviews,list):
        p['hypothesis_reviews']=[{k:r[k] for k in ('request_id','hypothesis','plan_sha','observed_best_before','observed_best_after','measured_best_so_far_gain') if k in r} | dict(evaluation={k:r.get('evaluation',{}).get(k) for k in ('status','reason')}) for r in reviews[-1:]]
    d=p.get('train_diagnostics')
    if isinstance(d,dict) and isinstance(d.get('overview'),dict):
        overview=d['overview'];n=len(overview.get('axis',[]))
        indices=sorted({round(i*(n-1)/16) for i in range(17)}) if n else []
        for k,v in list(overview.items()):
            if isinstance(v,list) and len(v)==n:overview[k]=[v[i] for i in indices]
        overview['representation']='AT_MOST_17_ORDERED_TRAIN_SPECTRAL_SUMMARIES;COMPLETE_DIAGNOSTIC_ARCHIVED'
    p['default_plan']='Use current_plan if supplied, or construct a legal plan using plan_json_schema and space. USE_DEFAULT_BO requires plan=null.'
    p['context_compression']=dict(single_copy=True,complete_candidate_receipts_archived=True,
        discarded_fields='duplicate records, duplicate summary, full executed_records in hypothesis reviews',
        full_input_sha256=digest(payload))
    return p
