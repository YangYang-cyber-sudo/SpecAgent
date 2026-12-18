"""Receipt-backed views/Q&A. No model fitting, global archive lookup in LIVE or invented LLM prose."""
import json,re
from pathlib import Path
from .common import ROOT,read,sha,within,events,write,digest,key

ACCEPTANCE=ROOT/'evidence/server_acceptance'
def jsonlines(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()] if p.exists() else []
def archived_catalog():
    rows=[]
    for kind in ('LIVE_RUN','BLOCKED_ATTEMPT'):
        for p in sorted((ACCEPTANCE/kind).glob('run_*')):
            info=read(p/'RUN.json');status=read(p/'STATUS.json')
            rows.append(dict(info,state=status['state'],mode='REPLAY',original_mode='LIVE',
                archive_id='server_'+p.name,dataset='Tecator · server acceptance',fold='train view f1',
                archive_kind=kind,raw_status='ORIGINAL_RAW_AVAILABLE',read_only=True))
    return rows
def archived_path(archive_id):
    r=next((r for r in archived_catalog() if r['archive_id']==archive_id),None)
    if not r:raise ValueError('ACCEPTANCE_RUN_NOT_FOUND')
    return ACCEPTANCE/r['archive_kind']/r['run_id']
def source(run,p,archive=False):
    rel=p.relative_to(run).as_posix()
    return dict(path=rel,sha256=sha(p),archive='server' if archive else None,
                member=p.relative_to(ACCEPTANCE).as_posix() if archive else None)
def view(run,archive=False):
    if not archive and read(Path(run)/'RUN.json').get('kind')=='NIR_CHAT_ONLY_V1':
        from .nir_inspect import view_chat
        return view_chat(Path(run))
    if not archive and read(Path(run)/'RUN.json').get('kind')=='NIR_INSPECTION_V1':
        from .nir_inspect import view as inspect_view
        return inspect_view(Path(run))
    if not archive and read(Path(run)/'RUN.json').get('kind')=='CORN_SCIENCE_V1':
        from .corn_science import view as corn_view
        result=corn_view(Path(run))
        if (Path(run)/'MULTI_AGENT_REPORT.json').exists():result['multi_agent_report']=read(Path(run)/'MULTI_AGENT_REPORT.json')
        return result
    run=Path(run);info=read(run/'RUN.json');state=read(run/'STATUS.json')
    report=read(run/'REPORT.json') if (run/'REPORT.json').exists() else None
    records=read(run/'native/candidate_ledger.json') if (run/'native/candidate_ledger.json').exists() else []
    if isinstance(records,dict):records=records.get('records',[])
    search=jsonlines(run/'native/search_events.jsonl')
    ev=jsonlines(run/'events.jsonl') if archive else events(run)
    plans=[]
    for d in sorted((run/'native/requests').glob('*/DECISION_[01].json')):
        q=read(d.parent/'REQUEST.json');decision=read(d);rid=q['request_id']
        executed=[r for r in search if r.get('event')=='V2_EXECUTION_RESULT' and r.get('request_id')==rid]
        # An applied plan is NOT evidence of a trained candidate.
        plans.append(dict(request_id=rid,decision=decision,at_completed=q['payload']['budget']['evaluated'],
            execution_status='EXECUTED' if executed else 'PROPOSED_NOT_EXECUTED' if decision.get('card')=='SET_PLAN' else 'DECISION_ONLY_NO_FIT',
            executed_candidates=[r['record']['candidate_id'] for r in executed],
            evidence=[source(run,d.parent/'REQUEST.json',archive),source(run,d,archive)],
            raw=[source(run,p,archive) for p in sorted(d.parent.glob('RAW_*.bin'))],
            feedback=[source(run,p,archive) for p in sorted(d.parent.glob('*FEEDBACK*.json'))]))
    plans.sort(key=lambda p:(p['at_completed'],p['request_id']))
    requests=[]
    for qfile in sorted((run/'native/requests').glob('*/REQUEST.json')):
        req=read(qfile)
        artifacts=[qfile]+sorted(qfile.parent.glob('RAW_*.bin'))+sorted(qfile.parent.glob('RESULT_*.json'))+sorted(qfile.parent.glob('*/EXECUTION.json'))
        requests.append(dict(request_id=req['request_id'],artifacts=[source(run,p,archive) for p in artifacts],
            submissions=[read(p) for p in sorted(qfile.parent.glob('RESULT_*.json'))]))
    counts=(report or {}).get('counts',state.get('native',{}).get('counts',{}))
    return dict(run_id=info['run_id'],mode='REPLAY' if archive else 'LIVE',original_mode=info['mode'],
       info=info,status=state,records=records,plans=plans,events=ev,report=report,counts=counts,
       requests=requests,
       record_sources=[source(run,run/'native/candidate_ledger.json',archive)] if (run/'native/candidate_ledger.json').exists() else [],
       budget=dict(configured_candidates=info['budget_max_candidates'],effective_candidates=info['budget_max_candidates'],
         authorized_inner_fits=info['budget_max_inner_fits'],native_safety_ceiling=24,
         remaining_candidates=max(0,info['budget_max_candidates']-len(records))),
       scope='DEVELOPMENT_INNER_SELECTION_NOT_OUTER',new_fits=0,new_llm_calls=0)

def evidence_answer(snapshot,question):
    if snapshot.get('inspection'):
        from .nir_inspect import answer as inspect_answer
        return dict(inspect_answer(snapshot['inspection'],question),run_id=snapshot['run_id'])
    if snapshot.get('science'):
        from .corn_science import evidence_answer as corn_answer
        return corn_answer(snapshot,question)
    if not isinstance(question,str) or not 1<=len(question.strip())<=2000:raise ValueError('QUESTION_LENGTH')
    records=snapshot['records'];plans=snapshot['plans'];q=question.lower();rid=snapshot['run_id']
    valid=[r for r in records if r.get('status')=='VALID' and r.get('inner_metrics')]
    answer=[];refs=[];cids=[]
    families=[m for m in ('SVR','PLSR','KRR','GPR') if m.lower() in q]
    want_scores=any(w in q for w in ('rmse','多少','对比','比','好','结果','候选','score','best'))
    selected=[r for r in valid if not families or any(m in r['candidate']['model'] for m in families)]
    if want_scores or not plans:
        for r in selected:
            c=r['candidate'];m=r['inner_metrics'];cids.append(r['candidate_id'])
            answer.append('%s · %s · %s：已测INNER RMSE=%.8g，MAE=%.8g，R²=%.8g。candidate_id=%s。'%(c['model'],c['preprocessing'],json.dumps(c['feature'],ensure_ascii=False),m['RMSE'],m['MAE'],m['R2'],r['candidate_id']))
            if r.get('evidence',{}).get('archive'):refs.append(r['evidence'])
        refs.extend(snapshot.get('record_sources',[]))
        if not selected:answer.append('当前没有符合问题的已完成VALID候选收据；性能未知。')
    if any(w in q for w in ('为什么','why','snv','计划','假设','修改','选择','证据')):
        for p in plans:
            d=p['decision'];text='\n'.join(str(d.get(k,'')) for k in ('reason','hypothesis','expected_effect','falsification'))
            if families and not any(m in json.dumps(d.get('plan',{})) for m in families):continue
            answer.append('真实决策摘要引用（%s，K%s后）：%s\n待验证假设：%s'%(p['execution_status'],p['at_completed'],d.get('reason','UNKNOWN'),d.get('hypothesis','UNKNOWN')))
            refs.extend(p['evidence'])
        answer.append('上述理由是已保存的模型陈述，不等于已证实的因果关系；没有严格匹配实验时不能认定SNV或模型家族本身更优。')
    if any(w in q for w in ('outer','外层','历史','泛化','测试')):
        answer.append('本run的INNER值用于训练侧选模，不是OUTER或独立盲评。其他折/历史外层分数未提供给当前LIVE搜索，也不能直接与此INNER值比较。')
    if any(w in q for w in ('预算','执行','第二','局部','继续')):
        for p in plans:answer.append('请求%s：%s，实际执行%s候选。'%(p['request_id'],p['execution_status'],len(p['executed_candidates'])))
        answer.append('设定/生效上限均为%s候选；剩余%s。未执行方案无RMSE，不能作为已完成实验。'%(snapshot['budget']['effective_candidates'],snapshot['budget']['remaining_candidates']))
    if not answer:answer=['未找到足以回答该科学问题的已核验记录。请指定候选或查看原始证据；未知信息不会由系统补造。']
    answer.append('仅能比较已测完整配置；模型、参数和预处理可能同时不同，不能据此单独归因于某个方法。')
    return dict(schema='EVIDENCE_ANSWER_V11',run_id=rid,question=question,answer='\n\n'.join(answer),
       answer_source='RECEIPT_LOOKUP_NOT_LLM',candidate_ids=cids,evidence=refs,
       evidence_snapshot_sha256=digest(snapshot),new_fits=0,new_llm_calls=0,
       unknowns=['Provider token usage and fees UNKNOWN.','Unmeasured counterfactual RMSE UNKNOWN.'])

def validate_llm_answer(value,request):
    # The LLM may explain evidence, never write result metrics or tool commands.
    if type(value) is not dict or set(value)!={'request_id','run_id','answer','citations','uncertainties'}:raise ValueError('QA_OUTPUT_SCHEMA')
    if value['request_id']!=request['request_id'] or value['run_id']!=request['run_id']:raise ValueError('QA_REQUEST_BINDING')
    if not isinstance(value['answer'],str) or not 1<=len(value['answer'])<=6000:raise ValueError('QA_ANSWER_LENGTH')
    if not isinstance(value['citations'],list) or not value['citations'] or any(c not in request['allowed_citations'] for c in value['citations']):raise ValueError('QA_CITATIONS')
    if not isinstance(value['uncertainties'],list) or any(not isinstance(x,str) for x in value['uncertainties']):raise ValueError('QA_UNCERTAINTIES')
    inspection=request.get('evidence',{}).get('inspection')
    if inspection:
        if 'dataset:'+inspection['dataset_id'] not in value['citations'] or not value['uncertainties']:raise ValueError('INSPECTION_DATASET_AND_UNCERTAINTY_REQUIRED')
        # Read-only explanation has no prediction or supervised validation. Refuse quantitative claims.
        if re.search(r'(?i)(?:\d+(?:\.\d+)?\s*%|(?:rmse|r²|r2|mae)\s*[:=：]\s*[+-]?\d|(?:含量|浓度|concentration|content)\s*(?:is|为|约|是|[:=：])?\s*[+-]?\d)',value['answer']):raise ValueError('INSPECTION_UNSUPPORTED_QUANTITATIVE_CLAIM')
        if inspection['material_declared']=='UNKNOWN' and re.search(r'(?:材料|样品|光谱).{0,8}(?:是|为|属于).{0,8}(?:玉米|土壤|肉类)',value['answer']):raise ValueError('INSPECTION_UNVERIFIED_MATERIAL_CLAIM')
    return value
