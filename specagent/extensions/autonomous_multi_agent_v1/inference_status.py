"""Summarize the recorded result after critic review; never infer approval from execution."""
import math

def summarize_inference(report):
    by_target={'classification':[],'moisture':[],'oil':[],'protein':[],'starch':[]}
    candidates=[]
    m=report.get('m5_candidate')
    if isinstance(m,dict):candidates.append(('M5',m))
    for x in report.get('cordoba_preview') or []:candidates.append(('CORDOBA',x))
    for x in (report.get('development_shadow') or {}).get('targets',[]):candidates.append(('M5_SHADOW',x))
    for source,x in candidates:
        t=str(x.get('target','')).lower().replace('_raw','')
        if t not in by_target:continue
        status=str(x.get('status','UNKNOWN'));review=x.get('critic_review') or {};check=x.get('critic_check') or {};p03=x.get('p03_critic_review') or {}
        denied=any(isinstance(c,dict) and (c.get('accepted') is False or str(c.get('status','')).upper() in ('REJECTED','ABSTAIN','BLOCKED','FAILED','FAIL','ERROR')) for c in (review,check,p03))
        accepted=(review.get('accepted') is True or str(review.get('status','')).upper() in ('PASS','PASSED','ACCEPTED','APPROVED')) if isinstance(review,dict) else False
        if any(isinstance(c,dict) and str(c.get('status','')).upper() in ('NOT_RUN','UNKNOWN','PENDING') for c in (review,check,p03)):accepted=False
        accepted=accepted and x.get('viewer_prediction_allowed') is True
        value=x.get('prediction',x.get('raw_prediction'));numeric=isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
        replay='REPLAY' in status or x.get('training_replay_only') is True
        if replay:state='REPLAY_NOT_CURRENT_PREDICTION'
        elif not denied and accepted and x.get('model_predict_called') is True and numeric and status in ('RESEARCH_CANDIDATE_PREDICTION','RESEARCH_PREVIEW_UNVALIDATED','REVIEWED_PREDICTION'):state='COMPLETE_RESEARCH_CANDIDATE' if status=='RESEARCH_CANDIDATE_PREDICTION' else 'COMPLETE_RESEARCH_PREVIEW'
        else:state='ABSTAIN'
        by_target[t].append({'source':source,'status':state,'original_status':status,'reason':x.get('reason') or x.get('abstain_reason')})
    cls=report.get('classification_result') or {};creview=cls.get('critic_review') or {};cstatus=str(cls.get('status','UNKNOWN'))
    cdenied=creview.get('accepted') is False or str(creview.get('status','')).upper() in ('REJECTED','ABSTAIN','BLOCKED','FAILED','FAIL','ERROR')
    capproved=creview.get('accepted') is True or str(creview.get('status','')).upper() in ('PASS','PASSED','ACCEPTED','APPROVED')
    if str(creview.get('status','')).upper() in ('NOT_RUN','UNKNOWN','PENDING'):capproved=False
    capproved=capproved and cls.get('viewer_prediction_allowed') is True
    cstate='REPLAY_NOT_CURRENT_PREDICTION' if 'REPLAY' in cstatus else 'COMPLETE_RESEARCH_PREVIEW' if not cdenied and capproved and cls.get('model_predict_called') is True and cls.get('prediction') is not None and cstatus in ('RESEARCH_PREVIEW_UNVALIDATED','REVIEWED_PREDICTION') else 'ABSTAIN'
    by_target['classification'].append({'status':cstate,'reason':cls.get('abstain_reason') or cls.get('reason') or ('NO_COMPATIBLE_VALIDATED_MODEL' if cstate=='ABSTAIN' else None)})
    valid={t for t,rows in by_target.items() if t!='classification' and any(r['status'].startswith('COMPLETE_') for r in rows)}
    any_candidate=any(r['status']=='COMPLETE_RESEARCH_CANDIDATE' for rows in by_target.values() for r in rows)
    reason=report.get('stop_reason') or 'UNKNOWN';diagnosis=report.get('diagnosis') or {}
    return {'inference_status':'COMPLETE_RESEARCH_CANDIDATE' if any_candidate else 'COMPLETE_RESEARCH_PREVIEW' if valid else 'ABSTAIN', 'study_status':'STOP_NO_LABELS' if reason=='STOP' and diagnosis.get('targets_available')==[] else reason,'inference_counts':{'completed':len(valid),'total':4},'task_statuses':by_target}
