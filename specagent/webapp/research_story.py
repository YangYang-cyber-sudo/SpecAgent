"""Read-only, evidence-linked projection of existing decisions and receipts."""
from .common import read,sha

def build(run,info,state,records,report,requests,pairs,source):
    lookup={r['receipt_id']:r for r in records};steps=[];decisions=[];seen=set()
    for qf in sorted((run/'science/requests').glob('*/REQUEST.json')):
        q=read(qf);df=qf.parent/'DECISION.json';rf=qf.parent/'RESULT.json'
        if not df.exists():
            steps.append(dict(kind='PENDING_OR_REJECTED',request_id=q['request_id'],goal='待处理研究请求',execution='NOT_EXECUTED',evidence=[source(run,qf)]));continue
        d=read(df);result=read(rf) if rf.exists() else None
        ids=result.get('new_measurements',[]) if result else []
        measured=[dict(lookup[i],story_reused=i in seen) for i in ids if i in lookup];seen.update(ids)
        # Later reviews are real statements, never generated conclusions.
        decisions.append((q,d))
        steps.append(dict(kind='DECISION',request_id=q['request_id'],goal=d['hypothesis'],reason=d['rationale'],action=d['action'],target=d['target'],
            review=d['review'],execution='EXECUTED' if measured else 'NOT_EXECUTED',measurements=measured,
            result_status=result.get('status') if result else 'RESULT_NOT_AVAILABLE',
            evidence=[source(run,p) for p in (qf,df,rf,qf.parent/'HEADLESS/RAW.json') if p.exists()]))
    for i,step in enumerate(steps):
        step['next_action']=steps[i+1].get('action','UNKNOWN') if i+1<len(steps) else 'NO_FURTHER_RECORDED_STEP'
    best={}
    for r in records:
        if r.get('status')!='VALID' or not r.get('inner_metrics') or r.get('ablation') is not None:continue
        t=r['target']
        if t not in best or r['inner_metrics']['RMSE']<best[t]['inner_metrics']['RMSE']:best[t]=r
    return dict(schema='CORN_RESEARCH_STORY_V1',steps=steps,best_by_target=best,
        stop_reason=(report or {}).get('stop_reason','UNKNOWN'),state=state.get('state','UNKNOWN'),
        final_model='NOT_AVAILABLE_NO_FINAL_REFIT' if info.get('final_refit_allowed') is False else 'UNKNOWN_VERIFY_SEALED_MODEL',
        independent_evaluation='NOT_PERFORMED_IN_THIS_RUN',scope='EXPLORATORY_INNER_NOT_GENERALIZATION',
        next_step='UNKNOWN_NO_RECORDED_DECISION',events_preserved=True)
