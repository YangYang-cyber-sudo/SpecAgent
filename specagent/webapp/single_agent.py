"""One real LLM agent, existing M5 model gates, and data-bound artifacts; no fits."""
import csv,hashlib,io,json,math,os,sys,time,urllib.parse,urllib.request,uuid
from pathlib import Path
import numpy as np
from .common import ROOT,STORE,write,read,sha,within,key
from extensions.autonomous_multi_agent_v1 import m5_candidate

MODEL_SHA='FB1E0FDE970BBEFDC2A8C4AB4148F82E1864237C8387FEEBFC3162EC3859A411'

def _strip_fence(s):
    # FIG7_FIX_JSON_FENCE: models sometimes wrap JSON in a markdown fence; strip it before parsing.
    t=s.strip()
    if t.startswith("```"):
        t=t.split("\n",1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):t=t.rstrip()[:-3]
        t=t.strip()
    # FIG7_FIX_JSON_EXTRACT: if the payload still is not pure JSON, take the first {...} block.
    try:
        json.loads(t)
        return t
    except Exception:
        i=t.find('{');j=t.rfind('}')
        if i!=-1 and j>i:return t[i:j+1]
        return t


def digest(raw):return hashlib.sha256(raw).hexdigest().upper()

def parse(raw,unit,representation,source):
    if not isinstance(raw,bytes) or len(raw)>1024*1024:raise ValueError('INPUT_SIZE_INVALID')
    try: rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    except (UnicodeError,csv.Error):raise ValueError('CSV_INVALID')
    if len(rows)!=2 or len(rows[0])<3 or len(rows[1])!=len(rows[0]):raise ValueError('ONE_RECTANGULAR_ROW_REQUIRED')
    header,row=rows;missing=sum(not v.strip() for v in row[2:]);nonfinite=0
    for value in row[2:]:
        if not value.strip():continue
        try:
            if not math.isfinite(float(value)):nonfinite+=1
        except ValueError:nonfinite+=1
    details={'channels':len(header)-2,'missing':missing,'nonfinite_or_nonnumeric':nonfinite,'axis_unit_declared':unit,
             'representation_declared':representation,'physical_representation':'UNKNOWN_AS_STORED',
             'input_sha256':digest(raw),'scope':'RESEARCH_ONLY_NOT_VALIDATED'}
    try:
        inp=m5_candidate.validate_input(raw,unit,representation,source_declaration=source)
        details.update(status='PASS_STRUCTURAL',sample_id=inp['sample_id'],instrument='M5',axis_start=1100,axis_end=2498,
                       axis_step=2,source_evidence=inp['source_evidence'])
        return inp,details
    except (ValueError,FileNotFoundError) as exc:
        details.update(status='ABSTAIN',reason=str(exc)[:160]);return None,details

def plots(out,inp,contribution=None):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.signal import savgol_filter
    from .auto_analysis import _save
    axis=inp['axis'];x=inp['X'][0];sg=savgol_filter(x,11,2,deriv=0,delta=2.)
    with (out/'spectrum.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['wavelength_nm','source_native','sg0_visualization_only']);w.writerows(zip(axis.tolist(),x.tolist(),sg.tolist()))
    fig,ax=plt.subplots(figsize=(6,3));ax.plot(axis,x,label='Input',lw=1);ax.plot(axis,sg,label='SG0 (display only)',lw=1)
    ax.set(xlabel='Wavelength (nm)',ylabel='Source-native value (unit unverified)',title='Uploaded spectrum');ax.legend();_save(fig,out/'spectrum')
    if contribution is not None:
        with (out/'contribution.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f);w.writerow(['wavelength_nm','local_model_contribution']);w.writerows(zip(axis.tolist(),contribution))
        fig,ax=plt.subplots(figsize=(6,3));ax.plot(axis,contribution,lw=1);ax.axhline(0,color='grey',lw=.5)
        ax.set(xlabel='Wavelength (nm)',ylabel='Contribution (unit unknown)',title='PLSR model association; not causal');_save(fig,out/'contribution')

def contributions(inp,prediction):
    model=m5_candidate.load_candidate(m5_candidate.assets())
    z=model.x_scaler.transform(model._preprocess(inp['X']))
    plsr=model.estimator;coef=np.asarray(plsr.coef_,float).reshape(-1)
    local=(z.reshape(-1)-np.asarray(plsr._x_mean).reshape(-1))*coef*float(model.y_scaler.scale_[0])
    intercept=float(model.y_scaler.mean_[0]+model.y_scaler.scale_[0]*np.asarray(plsr.intercept_).reshape(-1)[0])
    if local.shape!=(700,) or not np.isfinite(local).all() or not math.isclose(intercept+float(local.sum()),prediction,rel_tol=1e-7,abs_tol=1e-8):
        raise ValueError('CONTRIBUTION_RECONSTRUCTION_FAILED')
    return local.tolist(),intercept

def literature_context():
    path=ROOT/'corn_science'/'LITERATURE.json';book=read(path)
    bands=[b for b in book.get('bands',[]) if b.get('target')=='moisture']
    ids={i for b in bands for i in b.get('source_ids',[])}
    sources=[s for s in book.get('sources',[]) if s.get('source_id') in ids]
    return {'status':'LITERATURE_CONTEXT_ONLY_NOT_SAMPLE_IDENTIFICATION','bands':bands,'sources':sources,
            'source_sha256':sha(path),'limitations':'General literature associations; not an individual sample assignment or causal proof.'}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):raise ValueError('PROVIDER_REDIRECT_DENIED')

def provider_call(messages):
    url=os.environ.get('SPECAGENT_SINGLE_LLM_ENDPOINT','');model=os.environ.get('SPECAGENT_SINGLE_LLM_MODEL','');secret=os.environ.get('SPECAGENT_SINGLE_LLM_API_KEY')
    if not url or not model:raise ValueError('LLM_CONNECTION_NOT_CONFIGURED')
    u=urllib.parse.urlsplit(url)
    if u.username or u.password or u.query or u.fragment or not u.hostname or not u.path or (u.scheme!='https' and not(u.scheme=='http' and u.hostname in ('localhost','127.0.0.1','::1'))):raise ValueError('LLM_ENDPOINT_NOT_ALLOWED')
    data=json.dumps({'model':model,'messages':messages,'temperature':0,'max_tokens':2000},ensure_ascii=False,allow_nan=False).encode('utf8')
    if len(data)>200000:raise ValueError('LLM_INPUT_TOO_LARGE')
    client_id=str(uuid.uuid4());headers={'Content-Type':'application/json','X-Client-Request-Id':client_id}
    if secret:headers['Authorization']='Bearer '+secret
    start=time.monotonic();req=urllib.request.Request(url,data,headers=headers,method='POST')
    handlers=[NoRedirect()]
    if u.hostname in ('localhost','127.0.0.1','::1'):handlers.append(urllib.request.ProxyHandler({}))
    with urllib.request.build_opener(*handlers).open(req,timeout=45) as response:
        raw=response.read(1048577);request_id=response.headers.get('x-request-id') or 'NOT_RETURNED'
    if len(raw)>1048576 or (secret and secret.encode() in raw):raise ValueError('LLM_RESPONSE_INVALID')
    value=json.loads(raw)
    if value.get('model')!=model or not isinstance(value.get('id'),str) or not value['id']:raise ValueError('LLM_IDENTITY_INVALID')
    usage=value.get('usage');choices=value.get('choices')
    if not isinstance(usage,dict) or any(type(usage.get(k)) is not int or usage[k]<0 for k in ('prompt_tokens','completion_tokens','total_tokens')) or usage['prompt_tokens']+usage['completion_tokens']!=usage['total_tokens']:raise ValueError('LLM_USAGE_UNAVAILABLE')
    if not isinstance(choices,list) or len(choices)!=1:raise ValueError('LLM_CHOICES_INVALID')
    message=choices[0].get('message',{})
    if message.get('refusal') or message.get('tool_calls') or not isinstance(message.get('content'),str):raise ValueError('LLM_CONTENT_INVALID')
    decision=json.loads(_strip_fence(message['content']))
    if not isinstance(decision,dict) or set(decision)!={'action','reason'} or decision['action'] not in ('diagnose','candidate','predict','interpret','finish','abstain') or not isinstance(decision['reason'],str) or len(decision['reason'])>800:raise ValueError('LLM_DECISION_INVALID')
    return decision,{'provider_model':value['model'],'provider_response_id':value['id'],'provider_request_id':request_id,
                     'client_request_id':client_id,'usage':usage,'request_sha256':digest(data),'response_sha256':digest(raw),
                     'seconds':time.monotonic()-start,'execution':'REAL_PROVIDER'}

def analyze(raw,unit='UNKNOWN',representation='UNKNOWN',source='UNSPECIFIED',*,root=STORE):
    rid='single_'+uuid.uuid4().hex;out=Path(root)/'single_agent'/rid;out.mkdir(parents=True,exist_ok=False)
    (out/'ORIGINAL_INPUT.csv').write_bytes(raw)
    inp,diagnosis=parse(raw,unit,representation,source)
    trace=[];result={'run_id':rid,'workflow':'SINGLE_AGENT','inference_status':'ABSTAIN','study_status':'NO_NEW_TRAINING',
       'input':diagnosis,'validated_model_available':False,'model_scope':'RESEARCH_CANDIDATE_NOT_DEPLOYMENT',
       'model_sha256_expected':MODEL_SHA,'prediction':None,'unit':'SOURCE_NATIVE_VALUE_UNIT_UNVERIFIED','basis':'UNKNOWN',
       'independent_validation':False,'deployment_approved':False,'chemistry':'UNKNOWN','llm_status':'NOT_RUN',
       'model_predict_called':False,'new_fits':0,'code_sha256':sha(Path(__file__)),'python_version':sys.version,
       'artifacts':{},'limitations':['Unknown physical representation and unit; no uncertainty calibration.']}
    if inp is not None:
        plots(out,inp);result['sample_scope']=inp['source_evidence'].get('scope','NEW_INPUT_UNVERIFIED')
    try:m5_candidate.require_candidate_runtime();result['model_runtime']='COMPATIBLE'
    except Exception as e:result['model_runtime']='BLOCKED';result['model_runtime_reason']=str(e)[:160]
    state={'diagnosis':diagnosis,'model':{'target':'moisture','scope':result['model_scope'],'runtime':result['model_runtime'],
           'preprocessing':'SG0 embedded in model','unit':'UNKNOWN','basis':'UNKNOWN','validated_deployment':False},
           'literature':'General overlap hypotheses are not a sample-specific chemical assignment.'}
    seen=set();candidate=None;messages=[{'role':'system','content':('You are one scientific spectral analysis agent. Do not invent predictions, data or references. '
        'Use these tools via actions: diagnose, candidate, predict, interpret, finish, abstain. '
        'Return only JSON {"action":"...","reason":"..."}; one action per response. '
        'For finish, first call diagnose, candidate, predict and interpret. Respect ABSTAIN and unverified units.')},
        {'role':'user','content':json.dumps(state,ensure_ascii=False)}]
    for index in range(8 if inp is not None else 0):
        try:
            decision,receipt=provider_call(messages)
            if any(t.get('provider_response_id')==receipt['provider_response_id'] for t in trace):raise ValueError('LLM_RESPONSE_ID_REUSED')
            receipt.update(type='LLM_CALL',decision=decision);trace.append(receipt)
            result['llm_status']='REAL_PROVIDER_CALLED' if receipt.get('execution')=='REAL_PROVIDER' else 'SYNTHETIC_TEST_ONLY'
            action=decision['action'];seen.add(action)
            if action=='diagnose':observation=diagnosis
            elif action=='candidate':observation=state['model']
            elif action=='predict':
                if candidate is None:
                    candidate=m5_candidate.predict_moisture(raw,unit,representation,inp['X'],inp['axis'],source)
                    if candidate.get('status')=='RESEARCH_CANDIDATE_PREDICTION':
                        review=m5_candidate.review(raw,unit,representation,candidate,source);candidate['critic_review']=review
                        if review.get('accepted') is not True:candidate.pop('prediction',None);candidate.update(status='ABSTAIN',reason='CANDIDATE_REVIEW_REJECTED')
                    result['model_predict_called']=candidate.get('model_predict_called',False)
                observation=candidate
            elif action=='interpret':
                observation={'status':'UNKNOWN','reason':'MODEL_CONTRIBUTION_NOT_AVAILABLE','literature':literature_context()}
                if candidate and candidate.get('prediction') is not None:
                    try:
                        values,intercept=contributions(inp,candidate['prediction']);plots(out,inp,values)
                        observation={'status':'MODEL_ASSOCIATION_ONLY','method':'PLSR_SCALED_FEATURE_LOCAL_COEFFICIENTS',
                                     'intercept':intercept,'source_model_sha256':MODEL_SHA,'causality':'NOT_ESTABLISHED',
                                     'literature_reference':'10.1007/s12161-026-03170-0','chemical_assignment':'UNKNOWN'}
                        result['chemistry']=observation
                    except Exception as e:observation={'status':'UNKNOWN','reason':str(e)[:160]}
            elif action=='abstain':result['inference_status']='ABSTAIN';result['reason']='AGENT_ABSTAIN';break
            else:
                # FIG7_FIX_AUTO_TOOL: the model may finish without calling every required tool. Rather than
                # discarding the run, execute the missing tools for real and register their evidence.
                for _tool in ('diagnose','candidate','predict','interpret'):
                    if _tool in seen:continue
                    try:
                        if _tool=='diagnose':_obs=diagnosis
                        elif _tool=='candidate':_obs=state['model']
                        elif _tool=='predict':
                            if candidate is None:
                                candidate=m5_candidate.predict_moisture(raw,unit,representation,inp['X'],inp['axis'],source)
                                if candidate.get('status')=='RESEARCH_CANDIDATE_PREDICTION':
                                    review=m5_candidate.review(raw,unit,representation,candidate,source);candidate['critic_review']=review
                                    if review.get('accepted') is not True:candidate.pop('prediction',None);candidate.update(status='ABSTAIN',reason='CANDIDATE_REVIEW_REJECTED')
                                result['model_predict_called']=candidate.get('model_predict_called',False)
                            _obs=candidate
                        else:
                            _obs={'status':'UNKNOWN','reason':'MODEL_CONTRIBUTION_NOT_AVAILABLE','literature':literature_context()}
                            if candidate and candidate.get('prediction') is not None:
                                _vals,_icpt=contributions(inp,candidate['prediction'])
                                _obs={'status':'MODEL_ASSOCIATION_ONLY','method':'PLSR_SCALED_FEATURE_LOCAL_COEFFICIENTS','intercept':_icpt,'source_model_sha256':MODEL_SHA,'causality':'NOT_ESTABLISHED','literature_reference':'10.1007/s12161-026-03170-0','chemical_assignment':'UNKNOWN'}
                    except Exception as _e:
                        _obs={'status':'UNKNOWN','reason':str(_e)[:160]}
                    trace.append({'type':'TOOL_CALL','tool':_tool,'result':_obs,'auto_executed':True})
                    seen.add(_tool)
                if not {'diagnose','candidate','predict','interpret'}<=seen:result['reason']='REQUIRED_TOOL_EVIDENCE_MISSING';break
                if result['llm_status']!='REAL_PROVIDER_CALLED':result['reason']='NONLIVE_AGENT_NO_APPROVED_RESULT';break
                if candidate and candidate.get('prediction') is not None and candidate.get('critic_review',{}).get('accepted') is True:
                    result.update(inference_status='COMPLETE_RESEARCH_CANDIDATE',prediction=candidate['prediction'],
                                  model_sha256=candidate.get('model_sha256'),review=candidate['critic_review'],
                                  preprocessing=candidate.get('preprocessing'),applicability=candidate.get('ood'))
                else:result.update(inference_status='ABSTAIN',reason=(candidate or {}).get('reason','NO_REVIEWED_MODEL'))
                break
            trace.append({'type':'TOOL_CALL','tool':action,'result':observation})
            messages.append({'role':'assistant','content':json.dumps(decision,ensure_ascii=False)})
            messages.append({'role':'user','content':json.dumps({'tool':action,'result':observation},ensure_ascii=False,allow_nan=False)})
        except Exception as e:
            code=str(e) if str(e) in ('LLM_CONNECTION_NOT_CONFIGURED','LLM_ENDPOINT_NOT_ALLOWED','LLM_IDENTITY_INVALID','LLM_USAGE_UNAVAILABLE') else 'LLM_OR_TOOL_CALL_FAILED'
            result.update(llm_status='BLOCKED',reason=code,error_class=type(e).__name__)
            trace.append({'type':'FAILURE','error_class':type(e).__name__,'no_automatic_retry':True});break
    if inp is None:result['reason']=diagnosis.get('reason','INVALID_INPUT')
    if inp is not None and not trace:result.update(llm_status='BLOCKED',reason='LLM_CONNECTION_NOT_CONFIGURED')
    if result['inference_status']=='ABSTAIN' and not result.get('reason'):result['reason']='AGENT_DID_NOT_COMPLETE_REVIEW'
    if result['inference_status']!='COMPLETE_RESEARCH_CANDIDATE':
        result['prediction']=None;result['chemistry']='UNKNOWN'
        for t in trace:
            if t.get('type')=='TOOL_CALL' and t.get('tool')=='predict' and isinstance(t.get('result'),dict):
                t['result'].pop('prediction',None);t['result'].pop('raw_prediction',None);t['result'].pop('contribution',None)
        for name in ('contribution.csv','contribution.png','contribution.svg','contribution.pdf'):
            f=out/name
            if f.is_file():f.unlink()
    (out/'TRACE.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in trace),encoding='utf8')
    lines=['# 单 Agent 光谱分析报告','','输入：'+str(diagnosis),'','推理状态：'+result['inference_status'],
           '水分预测：'+str(result['prediction']),'单位未核实；干湿基 UNKNOWN。','真实 LLM：'+result['llm_status'],
           '模型调用：'+str(result['model_predict_called']),'模型运行环境：'+result['model_runtime'],
           '化学解释：'+json.dumps(result['chemistry'],ensure_ascii=False),
           '原始及 SG0 图由本次输入计算；SG0 仅作展示，模型输入仍为原始光谱。',
           '单条无标签光谱不生成真实值散点或残差图。研究候选不是部署模型。',
           '其他成分：ABSTAIN；无本流程审定兼容模型。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    result['trace']=trace
    for f in out.iterdir():
        if f.is_file() and f.name!='RESULT.json':result['artifacts'][f.name]=sha(f)
    write(out/'RESULT.json',result)
    return result

def artifact(rid,name,root=STORE):
    folder=within(Path(root)/'single_agent'/key(rid),Path(root)/'single_agent');result=read(folder/'RESULT.json')
    if name not in result['artifacts'] or name=='ORIGINAL_INPUT.csv':raise ValueError('ARTIFACT_NOT_PUBLIC')
    p=within(folder/name,folder)
    if sha(p)!=result['artifacts'][name]:raise ValueError('ARTIFACT_HASH_MISMATCH')
    return p
