"""Bounded hypothesis/measurement loop around the unchanged frozen fit tools."""
import json,math,time,uuid
from html import escape
from pathlib import Path
import numpy as np
from .common import ROOT,STORE,read,write,sha,digest,events,event,boot_engine,verify_engine,key
from .corn_data import TARGETS,load_corn,target_view,audit_summary

MODES=('ACTIVE_AGENT','FIXED_TOOLS','DIRECT_INTERPRETATION')
DECISION_KEYS={'request_id','request_sha256','model','action','target','candidate_id','band_id','hypothesis','rationale','expected_effect','falsification','citations','review'}


def literature():return read(ROOT/'corn_science/LITERATURE.json')


def run_identity():
    return dict(engine_manifest=sha(ROOT/'engine/SOURCE_MANIFEST.json'),
        adapter={p.name:sha(p) for p in sorted((ROOT/'webapp').glob('*.py'))},
        literature=sha(ROOT/'corn_science/LITERATURE.json'),schema=sha(ROOT/'corn_science/DECISION_SCHEMA.json'))


def create(store,uid,goal,mode,seed=42, research_preview=False):
    if mode not in MODES or seed not in (42,43,44) or not isinstance(goal,str) or not 1<=len(goal.encode('utf-16-le'))//2<=500:raise ValueError('CORN_RUN_FIELDS_GOAL_MAX_500_UTF16')
    a,ys,meta=load_corn(uid,store.root)
    rid='run_'+uuid.uuid4().hex;p=store.path(rid);p.mkdir()
    info=dict(run_id=rid,mode='LIVE',kind='CORN_SCIENCE_V1',dataset_id=uid,goal=goal,science_mode=mode,seed=seed,
        budget_max_candidates=4,budget_max_inner_fits=12,budget_max_llm_requests=(2 if research_preview else 3) if mode!='FIXED_TOOLS' else 0,
        source_identity=run_identity(),dataset_meta_sha256=digest(meta),created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        split_sha256=digest(bound_folds(uid,a,ys,meta,seed,store.root)),
        final_refit_allowed=False,scope='EXPLORATORY_TRAIN_ONLY_INNER3;NO_HOLDOUT;NO_CAUSAL_CHEMICAL_CLAIM')
    if research_preview:info['research_preview_budget']=True
    write(p/'RUN.json',info);write(p/'STATUS.json',dict(state='CREATED'))
    event(p,'CREATED','Corn hypothesis task created; no LLM or fit invoked.')
    return store.get(rid)


def ledger(run):
    path=run/'science/fit_ledger.jsonl'
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()] if path.exists() else []


def receipts(run):
    values=[]
    for f in sorted((run/'science/evaluations').glob('*/receipt.json')):
        r=read(f)
        if digest({k:v for k,v in r.items() if k!='receipt_sha256'})!=r['receipt_sha256']:raise ValueError('CORN_RECEIPT_DRIFT')
        for rel,e in r.get('evidence',{}).items():
            if sha(f.parent/rel)!=e:raise ValueError('CORN_RECEIPT_EVIDENCE_DRIFT')
        values.append(r)
    return sorted(values,key=lambda r:r['ordinal'])


def pairs(run):
    values=[]
    for p in sorted((run/'science/pairs').glob('*.json')):
        v=read(p)
        if digest({k:x for k,x in v.items() if k!='pair_sha256'})!=v.get('pair_sha256'):raise ValueError('CORN_PAIR_RESULT_DRIFT')
        values.append(v)
    return values


def counts(run):
    ls=ledger(run);rs=receipts(run)
    return dict(attempted_candidates=len(list((run/'science/evaluations').glob('*/STARTED.json'))),
        completed_candidates=sum(r['status']=='VALID' for r in rs),inner_fit_attempts=len({r['identity'] for r in ls if r.get('event')=='FIT'}),
        estimator_invocations=sum(r.get('event')=='ESTIMATOR_INVOKED' for r in ls),final_refit_attempts=0,
        llm_transport_attempts=len(list((run/'science/requests').glob('*/HEADLESS/STARTED.json'))),tokens='UNKNOWN',fee='UNKNOWN')


def verify_run(run,root=STORE):
    info=read(run/'RUN.json')
    if info.get('kind')!='CORN_SCIENCE_V1' or info['source_identity']!=run_identity():raise ValueError('CORN_RUN_SOURCE_MISMATCH')
    if info['science_mode'] not in MODES or info['budget_max_candidates']!=4 or info['budget_max_inner_fits']!=12 or info['budget_max_llm_requests']!=({'ACTIVE_AGENT':2,'FIXED_TOOLS':0,'DIRECT_INTERPRETATION':2} if info.get('research_preview_budget') is True else {'ACTIVE_AGENT':3,'FIXED_TOOLS':0,'DIRECT_INTERPRETATION':3})[info['science_mode']] or info['final_refit_allowed'] is not False:raise ValueError('CORN_RUN_BUDGET_OR_MODE_DRIFT')
    a,ys,meta=load_corn(info['dataset_id'],root)
    if digest(meta)!=info['dataset_meta_sha256']:raise ValueError('CORN_RUN_DATA_CHANGED')
    if digest(bound_folds(info['dataset_id'],a,ys,meta,info['seed'],root))!=info['split_sha256']:raise ValueError('CORN_RUN_SPLIT_CHANGED')
    return info,a,ys,meta


def bound_folds(uid,a,ys,meta,seed,root):
    if meta['diagnostic']['ready_for_research'] and any(float(y.std())>0 for y in ys.values()):
        target=next(t for t,y in ys.items() if float(y.std())>0)
        return target_view(uid,target,seed,root)[1]['inner']
    if len(set(a['group_ids'].tolist()))<3:return []
    boot_engine()
    from specagent_v4.data import group_folds
    return group_folds(a['sample_ids'].tolist(),a['group_ids'].tolist(),seed+1000)


def catalogue(a,meta,seed,folds=None):
    boot_engine()
    from study_runtime.controlled_domain import ControlledDomain,CORE_MODELS,PIPELINES
    # Bounds use minimum physical-group inner-training population, not validation scores.
    from specagent_v4.data import group_folds
    groups=a['group_ids'].tolist();ids=a['sample_ids'].tolist()
    if folds is None:folds=group_folds(ids,groups,seed+1000)
    domain=ControlledDomain(len(a['axis']),min(len(f['train_ids']) for f in folds),CORE_MODELS)
    from scipy.stats import qmc
    points=qmc.Sobol(d=12,scramble=True,seed=seed).random_base2(2)
    options=[]
    for mi,model in enumerate(CORE_MODELS):
        z=points[mi].copy();z[2]=.5;z[3]=0.
        for family in PIPELINES:
            c=domain.decode(z,model,family,'NONE');options.append(c)
    return domain,folds,options


def make_request(run,root=STORE):
    info,a,ys,meta=verify_run(run,root);rs=receipts(run);c=counts(run);lib=literature()
    folds=bound_folds(info['dataset_id'],a,ys,meta,info['seed'],root)
    if folds and min(len(f['train_ids']) for f in folds)>=4:_,folds,options=catalogue(a,meta,info['seed'],folds)
    else:options=[]
    model_parameters={}
    for option in options:
        param=dict(params=option['params'],feature=option['feature'])
        if option['model'] in model_parameters and model_parameters[option['model']]!=param:raise ValueError('CORN_MENU_SHARED_PARAMETERS_DRIFT')
        model_parameters[option['model']]=param
    compact_options=[{k:option[k] for k in ('candidate_id','model','preprocessing','sg')} for option in options]
    turn=len(list((run/'science/requests').glob('*/DECISION.json')))
    bands=[]
    for b in lib['bands']:
        n=sum(any(lo<=v<=hi for lo,hi in b['intervals_nm']) for v in a['axis'])
        bands.append(dict(b,channels=n,executable=bool(meta['corn'].get('verified_axis_binding')) and 0<n<len(a['axis'])-5,kind='WAVELENGTH_INTERVAL',axis_limit='VERIFIED_BOUND_CSV_ONLY' if meta['corn'].get('verified_axis_binding') else 'UNVERIFIED_DISPLAY_ONLY'))
    # Three predeclared positional intervals; no chemical or nm attribution.
    n_channels=len(a['axis'])
    if n_channels>=18:
        for i in range(3):
            start=i*n_channels//3;end=(i+1)*n_channels//3
            bands.append(dict(band_id='CHANNEL_INDEX_%d'%i,target=None,kind='CHANNEL_INDEX',start_index=start,end_index_exclusive=end,channels=end-start,source_ids=[],executable=bool(meta['diagnostic']['ready_for_research'] and ys),interpretation='Zero-based channel-index statistical ablation only; no wavelength or chemical assignment.'))
    ready=meta['diagnostic']['ready_for_research'] and info['science_mode']!='DIRECT_INTERPRETATION'
    # A terminal feedback-only call cannot run TEST; omit unused executable menu, never truncate RAW or feedback.
    if info['science_mode']!='FIXED_TOOLS' and turn>=info['budget_max_llm_requests']-1:
        compact_options=[];model_parameters={}
    X=a['X'];row_sd=np.std(X,axis=1)
    data_summary=audit_summary(info['dataset_id'],root)
    diagnostics=dict(data_summary['diagnostic']);corn=data_summary['corn']
    # Previously saved single-spectrum metadata is not rewritten; correct its view only.
    if len(a['X'])<2:
        diagnostics.update(constant_channels=None,constant_channels_status='UNDEFINED_FOR_SINGLE_SAMPLE',constant_spectrum_samples=int((np.ptp(a['X'],axis=1)<1e-12).sum()))
    data_summary['diagnostic']={k:diagnostics.get(k) for k in ('n_samples','channels','target_available','axis_unit','negative_spectral_values','constant_channels','constant_channels_status','constant_spectrum_samples','missing_values','high_similarity_total','group_semantics','ready_for_research','reason','warnings')}
    data_summary['corn']={k:corn.get(k) for k in ('instruments','physical_mapping','entity_evidence','axis_origin','axis_evidence','band_ablation_eligible','source_scope','native_label_units_verified')}
    summary=dict(data=data_summary,targets={t:dict(n=len(y),mean=float(y.mean()),sd=float(y.std()),unit='SOURCE_NATIVE_REFERENCE_VALUE') for t,y in ys.items()},
        spectral_axis=dict(minimum=float(a['axis'][0]),maximum=float(a['axis'][-1]),channels=len(a['axis']),unit=meta['diagnostic']['axis_unit'],origin=meta['corn']['axis_origin']),
        spectral_proxies=dict(row_mean_sd=float(np.std(X.mean(axis=1))),row_sd_median=float(np.median(row_sd)),
            roughness=float(np.median(abs(np.diff(X,n=2,axis=1)))/max(float(np.median(row_sd)),1e-12)),
            interpretation='Descriptive scatter/roughness proxies; not identified chemical peaks or instrument noise.'),
        physical_group_count=len(set(a['group_ids'].tolist())),source_scope='CURRENT_UPLOAD_DEVELOPMENT_ONLY',other_runs_available=False)
    # Spectral preview and individual duplicate pairs stay in the UI, not the LLM prompt.
    prior=[]
    for p in sorted((run/'science/requests').glob('*/DECISION.json')):
        d=read(p)
        prior.append({k:d[k] for k in ('request_id','action','target','candidate_id','band_id','hypothesis','rationale','expected_effect','falsification','citations','review')})
    q=dict(schema='CORN_SCIENCE_REQUEST_V1',run_id=info['run_id'],turn=turn,model=None,
        goal_untrusted=info['goal'],diagnostics=summary,split_sha256=digest(folds),
        user_notes_untrusted=[e['summary'] for e in events(run) if e['type']=='USER_MESSAGE'][-1:],
        tools=['inspect_dataset','retrieve_reviewed_literature','evaluate_candidate','train_mean_band_ablation','read_experiment_result','revise_hypothesis','STOP'],
        literature={k:v for k,v in lib.items() if k!='bands'},band_options=bands,model_options=compact_options,model_parameters=model_parameters,
        previous_decisions=prior,
        feedback=[dict(receipt_id=r['receipt_id'],target=r['target'],candidate_id=r['candidate_id'],band_id=r['ablation']['band_id'] if r['ablation'] else None,status=r['status'],error_class=r.get('error_class'),inner_metrics=r.get('inner_metrics'),fold_metrics=[{k:f[k] for k in ('n','RMSE','BIAS')} for f in r.get('fold_metrics',[])]) for r in rs],
        paired_results=[compact_pair(p) for p in pairs(run)],
        budget=dict(max_candidates=4,max_inner_fits=12,max_llm_requests=info['budget_max_llm_requests'],used=c,remaining_candidates=max(0,4-c['attempted_candidates']),remaining_inner_fits=max(0,12-c['inner_fit_attempts'])),
        allowed_actions=['STOP','HYPOTHESIS_ONLY']+(['TEST'] if ready and c['attempted_candidates']<4 and c['inner_fit_attempts']<=9 and (info['science_mode']=='FIXED_TOOLS' or turn<info['budget_max_llm_requests']-1) else []),
        decision_schema=read(ROOT/'corn_science/DECISION_SCHEMA.json'),
        policy='Read only this request. Select one target and an existing candidate ID; no arbitrary code/config. model_parameters supplies the exact parameters and feature for all options of each model. band_id may be null, an executable channel-index partition, or a wavelength interval only when independently bound; neither test proves chemical identity. A band TEST includes full/masked paired INNER fits and costs up to 6 fits. Missing labels: hypothesis only. Never infer concentration, chemical identity or causal proof. Review actual receipts before retain/reject/revise. Free text is an unverified hypothesis, not a measured fact. Cite source IDs and receipt IDs. For STOP or HYPOTHESIS_ONLY, candidate_id and band_id must both be null; speculative configuration may be described only as text, never executed. STOP and abstention are legal. No outside data, history or browsing tools. The last request is feedback/STOP only.')
    from study_runtime.runtime_contract import model_for_environment
    q['model']=model_for_environment(environment='SERVER_DSH_SELF')
    q['request_id']=digest(q);q['request_sha256']=digest(q)
    return q


def compact_pair(pair):
    effect=pair['effect'];test=effect['exploratory_statistical_test']
    return dict(request_id=pair['request_id'],target=pair['target'],control=pair['control'],treatment=pair['treatment'],
        status=effect['status'],paired_masking_losses=effect['paired_masking_losses'],pooled_masking_loss=effect['pooled_masking_loss'],
        conservative_loss=effect['conservative_loss'],meaningful_floor=effect['meaningful_floor'],positive_folds=effect['positive_folds'],
        exploratory_one_sided_p=test['one_sided_masking_loss_p'],exploratory_two_sided_p=test['two_sided_p'],
        scope='DEPENDENT_CV_FOLDS;EXPLORATORY_ONLY;NO_CHEMICAL_CAUSAL_PROOF')


def request_candidate(q,cid):
    from specagent_v4.space import identified
    choices=[c for c in q['model_options'] if c['candidate_id']==cid]
    if len(choices)!=1:raise ValueError('CORN_CANDIDATE_NOT_IN_REQUEST')
    c=choices[0];shared=q['model_parameters'][c['model']]
    candidate=dict(c,params=shared['params'],feature=shared['feature'])
    if candidate!=identified(candidate):raise ValueError('CORN_COMPACT_MENU_IDENTITY_DRIFT')
    return candidate


def validate_decision(v,q):
    if type(v) is not dict or set(v)!=DECISION_KEYS:raise ValueError('CORN_DECISION_SCHEMA_NO_METRICS_OR_CODE')
    if any(v[k]!=q[k] for k in ('request_id','request_sha256')):raise ValueError('CORN_REQUEST_OR_MODEL_MISMATCH')
    actual,expected=v['model'],q['model']
    if type(actual) is not dict or type(expected) is not dict or any(k not in actual or k not in expected or actual[k]!=expected[k] for k in ('display_name','ui_id','source')):raise ValueError('CORN_REQUEST_OR_MODEL_MISMATCH')
    a,e=actual.get('api_model_id','UNKNOWN'),expected.get('api_model_id','UNKNOWN')
    if (a not in ('UNKNOWN',None,'') or e not in ('UNKNOWN',None,'')) and a!=e:raise ValueError('CORN_REQUEST_OR_MODEL_MISMATCH')
    if v['action'] not in q['allowed_actions']:raise ValueError('CORN_ACTION_NOT_AUTHORIZED')
    for k in ('hypothesis','rationale','expected_effect','falsification'):
        if type(v[k]) is not str or len(v[k].encode('utf-16-le'))//2>512 or not v[k].strip():raise ValueError('CORN_SCIENTIFIC_TEXT_LIMIT')
    sources={s['source_id'] for s in q['literature']['sources']};known={r['receipt_id'] for r in q['feedback']}
    if type(v['citations']) is not list or len(v['citations'])>8 or any(type(s) is not str for s in v['citations']) or len(set(v['citations']))!=len(v['citations']) or set(v['citations'])-sources-known:raise ValueError('CORN_UNREGISTERED_CITATION')
    review=v['review']
    if type(review) is not dict or set(review)!={'receipt_ids','state','reason'} or type(review['receipt_ids']) is not list or len(review['receipt_ids'])>4 or any(type(s) is not str for s in review['receipt_ids']) or set(review['receipt_ids'])-known or len(set(review['receipt_ids']))!=len(review['receipt_ids']) or review['state'] not in ('NOT_YET_TESTED','RETAIN','REJECT','REVISE','INSUFFICIENT_EVIDENCE') or type(review['reason']) is not str or len(review['reason'].encode('utf-16-le'))//2>512 or not review['reason'].strip():raise ValueError('CORN_REVIEW_NEEDS_REAL_RECEIPTS')
    if review['state'] in ('RETAIN','REJECT','REVISE') and not review['receipt_ids']:raise ValueError('CORN_REVIEW_WITHOUT_EXPERIMENT')
    valid_receipts={r['receipt_id'] for r in q['feedback'] if r['status']=='VALID'}
    if review['state'] in ('RETAIN','REJECT') and not (set(review['receipt_ids'])&valid_receipts):raise ValueError('CORN_CONCLUSION_REQUIRES_VALID_MEASUREMENT')
    if v['target'] not in TARGETS+(None,):raise ValueError('CORN_TARGET_NAMESPACE')
    if v['action']!='TEST':
        if v['candidate_id'] is not None or v['band_id'] is not None:raise ValueError('CORN_NON_EXECUTING_ACTION_HAS_CONFIG')
        return v
    if v['target'] not in q['diagnostics']['targets'] or q['diagnostics']['targets'][v['target']]['sd']<=0:raise ValueError('CORN_NO_LABELS_NO_QUANTITATIVE_TEST')
    if not v['hypothesis'].strip() or not v['rationale'].strip() or not v['expected_effect'].strip() or not v['falsification'].strip() or not v['citations']:raise ValueError('CORN_TEST_REQUIRES_HYPOTHESIS_AND_EVIDENCE')
    if v['candidate_id'] not in {c['candidate_id'] for c in q['model_options']}:raise ValueError('CORN_CANDIDATE_NOT_IN_REQUEST')
    if v['band_id'] is not None:
        bs=[b for b in q['band_options'] if b['band_id']==v['band_id'] and (b['target']==v['target'] or b.get('kind')=='CHANNEL_INDEX') and b['executable']]
        if len(bs)!=1 or not set(bs[0]['source_ids'])<=set(v['citations']):raise ValueError('CORN_BAND_AXIS_OR_TARGET_OR_CITATION')
        need=2
    else:need=1
    if q['budget']['remaining_candidates']<need or q['budget']['remaining_inner_fits']<3*need:raise ValueError('CORN_DECLARED_BUDGET_INSUFFICIENT')
    return v


def recover_budget(run):
    boot_engine()
    from specagent_v4.engine import Budget
    root=run/'science';root.mkdir(exist_ok=True)
    budget=Budget(root,4);last={}
    for row in ledger(run):
        if row.get('event')=='FIT':last[row['identity']]={k:v for k,v in row.items() if k not in ('event','timestamp')}
    budget.fits=list(last.values());budget.model_invocations=sum(r.get('event')=='ESTIMATOR_INVOKED' for r in ledger(run))
    return budget


def evaluate(run,target,candidate,band=None,root=STORE):
    """The mask is fitted independently inside each inner training fold, before frozen preprocessing."""
    info,_,_,_=verify_run(run,root);data,cell,_=target_view(info['dataset_id'],target,info['seed'],root)
    boot_engine()
    from study_runtime.controlled_domain import ControlledDomain
    from study_runtime.baselines import fit_registered
    from specagent_v4.data import Data
    from specagent_v4.common import metrics
    domain=ControlledDomain(len(data.axis),min(len(f['train_ids']) for f in cell['inner']));domain.validate(candidate)
    mask=np.zeros(len(data.axis),bool)
    if band:
        # Only the registered partition is executable; caller-supplied wavelength labels are never authority.
        if band.get('kind')=='CHANNEL_INDEX':
            bid=band.get('band_id');allowed=['CHANNEL_INDEX_0','CHANNEL_INDEX_1','CHANNEL_INDEX_2']
            if bid not in allowed:raise ValueError('CORN_CHANNEL_PARTITION_INVALID')
            i=allowed.index(bid);start=i*len(mask)//3;end=(i+1)*len(mask)//3
            if len(mask)<18 or band.get('start_index')!=start or band.get('end_index_exclusive')!=end:raise ValueError('CORN_CHANNEL_PARTITION_INVALID')
            mask[start:end]=True
        elif band.get('kind')=='WAVELENGTH_INTERVAL':
            _,_,meta=load_corn(info['dataset_id'],root)
            if not meta['corn'].get('verified_axis_binding'):raise ValueError('CORN_WAVELENGTH_MAPPING_UNVERIFIED')
            original=next((b for b in literature()['bands'] if b['band_id']==band.get('band_id')),None)
            if not original or band.get('intervals_nm')!=original['intervals_nm']:raise ValueError('CORN_WAVELENGTH_INTERVAL_DRIFT')
            mask=np.array([any(lo<=x<=hi for lo,hi in original['intervals_nm']) for x in data.axis])
            if not mask.any() or mask.sum()>=len(mask)-5:raise ValueError('CORN_WAVELENGTH_INTERVAL_INVALID')
        else:raise ValueError('CORN_WAVELENGTH_MAPPING_UNVERIFIED')
    context=digest(dict(dataset=info['dataset_meta_sha256'],target=target,inner=cell['inner'],candidate=candidate,masked_indices=np.flatnonzero(mask).tolist()))
    folder=run/'science/evaluations'/context
    if (folder/'receipt.json').exists():
        r=next(r for r in receipts(run) if r['receipt_id']==context)
        if r['status'] not in ('VALID','FAILED_NUMERICAL_NO_SCORE'):raise ValueError('FAILED_CORN_EVALUATION_NO_AUTO_RETRY')
        return r
    if folder.exists():raise ValueError('UNKNOWN_CORN_EVALUATION_NO_AUTO_RETRAIN')
    c=counts(run)
    if c['attempted_candidates']>=4 or c['inner_fit_attempts']>9:raise ValueError('CORN_CANDIDATE_OR_FIT_CAP')
    folder.mkdir(parents=True);write(folder/'STARTED.json',dict(context=context,candidate=candidate,target=target,split_sha256=digest(cell['inner']),ablation=band))
    budget=recover_budget(run);rows=[];folds=[];pos={s:i for i,s in enumerate(data.ids)};start=time.monotonic();cpu=time.process_time()
    record=dict(receipt_id=context,candidate_id=candidate['candidate_id'],candidate=candidate,target=target,ablation=band,ordinal=c['attempted_candidates'],status='STARTED',split_sha256=digest(cell['inner']))
    try:
        for fi,f in enumerate(cell['inner']):
            if len(budget.fits)>=12:raise ValueError('CORN_INNER_FIT_CAP')
            tr=[pos[s] for s in f['train_ids']];va=[pos[s] for s in f['validation_ids']]
            X=data.X.copy();means=X[tr].mean(axis=0)
            if mask.any():X[:,mask]=means[mask]
            local=Data(X,data.y,data.ids,data.groups,data.axis,data.channels,data.target,data.unit,data.synthetic,data.axis_segments)
            identity=context+':inner'+str(fi)
            event(run,'MODEL_FIT','Frozen INNER fit; no FINAL_REFIT.',receipt_id=context,candidate_id=candidate['candidate_id'],inner_fold=fi)
            if candidate['model']=='PLSR':model=fit_registered(budget,candidate,local,f['train_ids'],identity,'INNER',200000)
            else:model=budget.fit(candidate,local,f['train_ids'],identity,phase='INNER',svr_max_iter=200000)
            pred=np.asarray(model.predict(X[va]),float)
            if pred.shape!=(len(va),) or not np.isfinite(pred).all():raise ValueError('NONFINITE_OR_WRONG_SHAPE_PREDICTIONS')
            part=[dict(sample_id=data.ids[i],physical_id=data.groups[i],inner_fold=fi,y_true=float(data.y[i]),y_pred=float(p)) for i,p in zip(va,pred)]
            rows+=part;folds.append(dict(inner_fold=fi,train_ids=f['train_ids'],validation_ids=f['validation_ids'],metrics=metrics([r['y_true'] for r in part],pred),
                mask_fit_ids=f['train_ids'] if mask.any() else [],mask_mean=means[mask].tolist(),fitted_state=model.metadata()))
        if len(rows)!=len(data.ids) or len({r['sample_id'] for r in rows})!=len(data.ids):raise ValueError('CORN_OOF_IDENTITY')
        record.update(status='VALID',inner_metrics=metrics([r['y_true'] for r in rows],[r['y_pred'] for r in rows]),fold_metrics=[f['metrics'] for f in folds])
        write(folder/'inner_predictions.json',rows);write(folder/'inner_fold_results.json',folds)
        record['evidence']={n:sha(folder/n) for n in ('inner_predictions.json','inner_fold_results.json')}
    except BaseException as exc:
        from specagent_v4.numerical import SVRNotConverged
        known=isinstance(exc,(SVRNotConverged,np.linalg.LinAlgError))
        record.update(status='FAILED_NUMERICAL_NO_SCORE' if known else 'FAILED_OR_UNKNOWN_NO_AUTO_RETRY',error_class=type(exc).__name__)
        write(folder/'PARTIAL.json',dict(predictions=rows,folds=folds))
        if not known:raise
    finally:
        record.update(wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,unit='SOURCE_NATIVE_REFERENCE_VALUE')
        record['receipt_sha256']=digest(record);write(folder/'receipt.json',record)
        event(run,'TOOL_RESULT','Measured INNER receipt; failed partial results are never complete scores.',record=record)
    return record


def paired_effect(control,treatment,target_sd):
    if control['status']!='VALID' or treatment['status']!='VALID' or control['target']!=treatment['target'] or control['candidate']!=treatment['candidate'] or control['split_sha256']!=treatment['split_sha256'] or control['ablation'] is not None or treatment['ablation'] is None:raise ValueError('CORN_PAIR_IDENTITY')
    gains=[m['RMSE']-c['RMSE'] for c,m in zip(control['fold_metrics'],treatment['fold_metrics'])]
    pooled=treatment['inner_metrics']['RMSE']-control['inner_metrics']['RMSE'];sd=float(np.std(gains,ddof=1));lower=min(float(np.mean(gains)),pooled)-2*sd/math.sqrt(3)
    floor=max(1e-10,1e-8*abs(control['inner_metrics']['RMSE']),.01*target_sd)
    from itertools import product
    observed=float(np.mean(gains));null=[sum(sign*gain for sign,gain in zip(signs,gains))/3 for signs in product((-1,1),repeat=3)]
    # Exact enumeration of three fold signs; the dependent folds prevent confirmatory inference.
    permutation=dict(test='EXACT_THREE_FOLD_SIGN_FLIP',null='SYMMETRIC_PAIRED_FOLD_LOSSES_ABOUT_ZERO',permutations=8,
        one_sided_masking_loss_p=sum(v>=observed-1e-12 for v in null)/8,
        two_sided_p=sum(abs(v)>=abs(observed)-1e-12 for v in null)/8,
        scope='EXPLORATORY_ONLY;OVERLAPPING_CV_FOLDS_ARE_DEPENDENT;ADAPTIVE_HYPOTHESES_NOT_MULTIPLICITY_ADJUSTED')
    return dict(paired_masking_losses=gains,pooled_masking_loss=pooled,conservative_loss=lower,meaningful_floor=floor,
        status='LOCAL_PREDICTIVE_SUPPORT' if lower>floor else 'NO_STABLE_LOCAL_SUPPORT',positive_folds=sum(g>floor for g in gains),
        exploratory_statistical_test=permutation,
        interpretation='Conditional predictive dependence under train-mean masking, not molecule identification or causality. Three reused inner folds are not independent confirmatory replicates.',
        generalization='NOT_EVALUATED',uncertainty='DESCRIPTIVE_FOLD_VARIATION_NOT_A_CONFIDENCE_INTERVAL')


def save_report(run,reason,root=STORE):
    info=read(run/'RUN.json');rs=receipts(run);cs=counts(run)
    pair_records=pairs(run)
    ds=load_corn(info['dataset_id'],root)[2]
    executions=[read(p) for p in (run/'science/requests').glob('*/HEADLESS/EXECUTION.json')]
    ev=events(run);finished=[e for e in ev if e['type']=='WORKER_RETURNED'];last_fit={}
    for row in ledger(run):
        if row.get('event')=='FIT':last_fit[row['identity']]=row
    cost=dict(observed_worker_wall_seconds=sum(e['wall_seconds'] for e in finished),
        unknown_or_in_progress_workers=max(0,sum(e['type']=='WORKER_STARTED' for e in ev)-len(finished)),
        observed_llm_wait_seconds=sum(e['wall_seconds'] for e in executions),
        unfinished_llm_attempts=max(0,cs['llm_transport_attempts']-len(executions)),
        observed_fit_wall_seconds=sum(r.get('wall_seconds',0) for r in last_fit.values() if r['status'] in ('COMPLETED','FAILED')),
        evaluation_process_cpu_seconds=sum(r['cpu_seconds'] for r in rs),gpu_compute_seconds=0,
        scope='Observed owned worker body includes LLM wait; excludes browser idle. Incomplete costs remain UNKNOWN, never inferred from CPU time.')
    report=dict(schema='CORN_SCIENTIFIC_REPORT_V1',run_id=run.name,science_mode=info['science_mode'],evaluation_scope=info['scope'],stop_reason=reason,
        records=rs,paired_effects=pair_records,counts=cs,configured_candidate_cap=4,effective_candidate_cap=4,authorized_inner_fit_cap=12,
        model_selected=None,final_refit='NOT_AUTHORIZED_OR_PERFORMED',cost=cost,llm_transport_attempts=cs['llm_transport_attempts'],actual_supplier_calls='UNKNOWN',tokens='UNKNOWN',fee='UNKNOWN',
        diagnostic=ds['diagnostic'],corn=ds['corn'],hypothesis_decisions=[read(p) for p in sorted((run/'science/requests').glob('*/DECISION.json'))],
        citation_membership_validation='CHECKED_BY_SCHEMA_NOT_PROOF_OF_SCIENTIFIC_CORRECTNESS',evidence_correctness='UNKNOWN_REQUIRES_BLINDED_HUMAN_REVIEW',unsupported_claim_rate='UNKNOWN_REQUIRES_CLAIM_ANNOTATION',
        limitations=['No final holdout or independent outer performance.','Target values remain source-native; dry/wet basis unverified.','Different components cannot be ranked by raw RMSE.','Local masking cannot establish chemical identity.','Hypothesis selection and testing on the same INNER CV are exploratory.'])
    write(run/'REPORT.json',report)
    text=json.dumps(report,ensure_ascii=False,indent=2)
    (run/'REPORT.md').write_text('# Corn exploratory scientific report\n\n'+text,encoding='utf-8')
    (run/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><h1>Corn · LIVE scientific evidence</h1><p>Exploratory INNER only; no chemical identity or independent generalization claim.</p><pre>'+escape(text)+'</pre>',encoding='utf-8')
    return report


def partial_report(run):
    """Read-only summary: no dataset load, model call, status mutation or raw revalidation."""
    info=read(run/'RUN.json');state=read(run/'STATUS.json')
    if state.get('state')!='BLOCKED':raise ValueError('PARTIAL_REPORT_ONLY_FOR_BLOCKED')
    rs=receipts(run);cs=counts(run);pending=[];decisions=[];diagnostics=None
    for f in sorted((run/'science/requests').glob('*/REQUEST.json')):
        q=read(f);diagnostics=q.get('diagnostics',diagnostics);d=f.parent/'DECISION.json';result=f.parent/'RESULT.json';raw=f.parent/'HEADLESS/RAW.json'
        if d.exists():
            value=read(d);decisions.append(dict(request_id=q['request_id'],action=value.get('action'),target=value.get('target'),hypothesis=value.get('hypothesis'),execution='HAS_RESULT' if result.exists() else 'NOT_EXECUTED'))
        elif raw.exists():
            # Preserve raw as evidence, never accept or interpret it as an executed decision.
            item=dict(request_id=q['request_id'],status='RAW_REJECTED_OR_UNACCEPTED_NOT_EXECUTED',raw_sha256=sha(raw),raw_path=raw.relative_to(run).as_posix())
            try:
                proposed=read(raw);item['unvalidated_proposal']={k:proposed.get(k) for k in ('action','target','candidate_id','band_id','hypothesis')}
            except (ValueError,TypeError,UnicodeError):item['unvalidated_proposal']='RAW_UNPARSEABLE'
            pending.append(item)
    return dict(schema='CORN_BLOCKED_PARTIAL_REPORT_V1',run_id=info['run_id'],run_state='BLOCKED',failure=dict(error_class=state.get('error_class'),reason=state.get('reason')),data_diagnostics=diagnostics,records=rs,decisions=decisions,unaccepted_raw=pending,counts=cs,
        budget=dict(candidate_cap=info['budget_max_candidates'],inner_fit_cap=info['budget_max_inner_fits'],llm_cap=info['budget_max_llm_requests'],remaining_candidates=max(0,info['budget_max_candidates']-cs['attempted_candidates']),remaining_inner_fits=max(0,info['budget_max_inner_fits']-cs['inner_fit_attempts']),remaining_llm_requests=max(0,info['budget_max_llm_requests']-cs['llm_transport_attempts'])),
        band_validation='NOT_RUN_UNLESS_PAIRED_RECEIPTS_PRESENT',paired_effects=pairs(run),model_selected=None,final_refit='NOT_PERFORMED',
        limitations=['BLOCKED; no final model or completed report.','Measured metrics are exploratory INNER only.','Unaccepted RAW is not an executed plan.','Documented or declared axis is not independently verified native wavelength mapping.','Channel index contributions do not prove chemical identity.','No outer or holdout evaluation.'])


def save_partial_report(run, out=None):
    """Output must be a new directory for archived evidence; no source history mutation."""
    report=partial_report(run);destination=Path(out) if out is not None else run
    destination.mkdir(parents=True,exist_ok=True)
    files=[destination/('PARTIAL_REPORT.'+ext) for ext in ('json','md','html')]
    if any(p.exists() for p in files):raise ValueError('PARTIAL_REPORT_EXISTS_NO_OVERWRITE')
    text=json.dumps(report,ensure_ascii=False,indent=2)
    files[0].write_text(text,encoding='utf-8');files[1].write_text('# BLOCKED · partial scientific report\n\n'+text,encoding='utf-8');files[2].write_text('<!doctype html><meta charset="utf-8"><h1>BLOCKED · partial INNER report</h1><pre>'+escape(text)+'</pre>',encoding='utf-8')
    return report


def execute_decision(run,q,v,root=STORE):
    validate_decision(v,q)
    if v['action']!='TEST':return dict(action=v['action'],new_measurements=[],status='HYPOTHESIS_UNTESTED' if v['action']=='HYPOTHESIS_ONLY' else 'STOP')
    c=request_candidate(q,v['candidate_id'])
    band=next((b for b in q['band_options'] if b['band_id']==v['band_id']),None)
    admission=run/'science/requests'/('turn_%02d'%q['turn'])/'TOOL_ADMISSION.json'
    plan=dict(request_id=q['request_id'],candidate_id=c['candidate_id'],target=v['target'],band_id=v['band_id'])
    if admission.exists() and read(admission)!=plan:raise ValueError('CORN_TOOL_ADMISSION_CHANGED')
    if not admission.exists():write(admission,plan)
    if (run/'CANCEL').exists():raise ValueError('CORN_PAUSED_AT_KNOWN_BOUNDARY')
    control=evaluate(run,v['target'],c,root=root);result=dict(action='TEST',new_measurements=[control['receipt_id']],status='MEASURED_INNER_ONLY')
    if control['status']!='VALID':return dict(result,status='KNOWN_NUMERICAL_FAILURE_NO_COMPLETE_SCORE')
    if band:
        if (run/'CANCEL').exists():raise ValueError('CORN_PAUSED_AT_KNOWN_BOUNDARY')
        treatment=evaluate(run,v['target'],c,band,root)
        if treatment['status']!='VALID':return dict(result,new_measurements=[control['receipt_id'],treatment['receipt_id']],status='KNOWN_NUMERICAL_FAILURE_NO_PAIRED_CONCLUSION')
        effect=paired_effect(control,treatment,q['diagnostics']['targets'][v['target']]['sd'])
        result.update(new_measurements=[control['receipt_id'],treatment['receipt_id']],effect=effect)
        p=run/'science/pairs';p.mkdir(exist_ok=True)
        pair=dict(request_id=q['request_id'],target=v['target'],control=control['receipt_id'],treatment=treatment['receipt_id'],effect=effect)
        pair['pair_sha256']=digest(pair);write(p/(q['request_id']+'.json'),pair)
    return result


def infer_decision(run,q,cfg):
    from .native import transport
    boot_engine()
    from study_runtime.context_isolation import load_transport
    from study_runtime.headless_transport import execute_once
    transport_binding=transport(cfg);tc=load_transport(transport_binding,q['model'])
    saved=run/'science/TRANSPORT_BINDING.json'
    if saved.exists():
        if read(saved)!=transport_binding:raise ValueError('CORN_TRANSPORT_BINDING_CHANGED')
    else:
        if list((run/'science/requests').glob('*/HEADLESS/STARTED.json')):raise ValueError('CORN_TRANSPORT_BINDING_MISSING_NO_RETRY')
        write(saved,transport_binding)
    folder=run/'science/requests'/('turn_%02d'%q['turn']);folder.mkdir(parents=True,exist_ok=True)
    req=folder/'REQUEST.json'
    if req.exists() and read(req)!=q:raise ValueError('CORN_PENDING_REQUEST_CHANGED')
    if not req.exists():write(req,q)
    if (folder/'DECISION.json').exists():
        return accepted_decision(folder,q,'REAL_HEADLESS_LLM'),folder
    prompt=('You are a spectral scientific researcher. Use only this supplied development evidence. Return one raw JSON object matching decision_schema. '
        'No code, commands or external tools. No hidden chain-of-thought, just concise evidence-linked scientific rationale. '
        'Choose a component yourself; a label is not proof that the spectral model is valid. Read the real feedback before revising. '
        'Scientific fields and review reason must be nonempty and at most 512 UTF-16 code units. Full/masked experiments consume the shared candidate/fit budget. STOP or HYPOTHESIS_ONLY is valid. '
        'Do not claim concentration or a chemically specific identification without validation.\n'+json.dumps(q,ensure_ascii=False,separators=(',',':')))
    event(run,'LLM_REQUEST','Real isolated Headless Corn scientific decision.',request_id=q['request_id'])
    raw=execute_once(prompt,tc,folder/'HEADLESS',dict(run_id=run.name,request_id=q['request_id'],request_sha256=q['request_sha256'],transport_binding=transport_binding,purpose='CORN_SCIENCE_CURRENT_RUN_ONLY'))
    v=validate_decision(json.loads(raw),q)
    write(folder/'DECISION.json',v);write(folder/'DECISION_BINDING.json',dict(raw_sha256=sha(folder/'HEADLESS/RAW.json'),decision_sha256=digest(v),execution_sha256=sha(folder/'HEADLESS/EXECUTION.json'),prompt_sha256=sha(folder/'HEADLESS/PROMPT.txt'),model=q['model'],provider_model_id='UNKNOWN'))
    event(run,'VALIDATED_DECISION','Real LLM hypothesis/configuration admitted; not an executed measurement.',request_id=q['request_id'],decision=v)
    return v,folder


def accepted_decision(folder,q,source):
    v=validate_decision(read(folder/'DECISION.json'),q)
    if source=='REAL_HEADLESS_LLM':
        binding=read(folder/'DECISION_BINDING.json');execution=read(folder/'HEADLESS/EXECUTION.json')
        if sha(folder/'HEADLESS/RAW.json')!=binding['raw_sha256'] or execution.get('stdout_sha256')!=binding['raw_sha256'] or sha(folder/'HEADLESS/EXECUTION.json')!=binding['execution_sha256'] or sha(folder/'HEADLESS/PROMPT.txt')!=binding['prompt_sha256'] or digest(v)!=binding['decision_sha256'] or binding['model']!=q['model'] or execution.get('model_profile')!=q['model'] or json.loads((folder/'HEADLESS/RAW.json').read_bytes())!=v or execution.get('exit_code')!=0 or execution.get('request_sha256')!=q['request_sha256'] or execution.get('transport_binding')!=read(folder.parent.parent/'TRANSPORT_BINDING.json'):
            raise ValueError('CORN_RAW_OR_DECISION_CHANGED')
    return v


def fixed_decision(q):
    # Predeclared score-independent rule, not an LLM or a retrospectively selected winner.
    available=[t for t in TARGETS if t in q['diagnostics']['targets'] and q['diagnostics']['targets'][t]['sd']>0]
    target=available[min(q['turn'],len(available)-1)] if available else None
    candidate=next((c for c in q['model_options'] if c['model']=='PLSR' and c['preprocessing']=='SNV'),None)
    band=next((b for b in q['band_options'] if (b['target']==target or b.get('kind')=='CHANNEL_INDEX') and b['executable']),None)
    v=dict(request_id=q['request_id'],request_sha256=q['request_sha256'],model=q['model'],action='TEST' if 'TEST' in q['allowed_actions'] else 'HYPOTHESIS_ONLY',
        target=target,candidate_id=candidate['candidate_id'] if 'TEST' in q['allowed_actions'] else None,band_id=band['band_id'] if band and 'TEST' in q['allowed_actions'] and q['budget']['remaining_candidates']>=2 else None,
        hypothesis='Predeclared fixed PLSR/SNV exploratory calibration and optional broad-band masking.',rationale='Fixed rule, without LLM or feedback-adaptive choice.',
        expected_effect='The selected broad region could contribute predictive information; the direction is uncertain.',falsification='Compare paired real inner-fold outcomes; no stable loss on masking leaves the predictive hypothesis unsupported.',citations=['EVRI_CORN','CORN_BANDS_2026'],
        review=dict(receipt_ids=[],state='NOT_YET_TESTED',reason='Fixed workflow does not reinterpret measurements.'))
    return validate_decision(v,q)


def research(run,cfg,root=STORE):
    from .store import pilot_state
    if pilot_state(run,read(run/'RUN.json'),read(run/'STATUS.json'))['state']=='PILOT_INNER_COMPLETE':raise ValueError('PILOT_ALREADY_COMPLETED_NO_RERUN')
    info,_,_,_=verify_run(run,root);verify_engine();boot_engine()
    if read(run/'STATUS.json')['state']=='COMPLETE':return
    previous=[]
    for result_file in sorted((run/'science/requests').glob('*/RESULT.json')):
        result=read(result_file);request=read(result_file.parent/'REQUEST.json')
        decision=accepted_decision(result_file.parent,request,'FIXED_RULE_NO_LLM' if info['science_mode']=='FIXED_TOOLS' else 'REAL_HEADLESS_LLM')
        if digest({k:v for k,v in result.items() if k!='result_sha256'})!=result['result_sha256'] or result['request_id']!=request['request_id']:raise ValueError('CORN_RESULT_DRIFT')
        previous.append(result)
    if previous and previous[-1]['action'] in ('STOP','HYPOTHESIS_ONLY'):
        save_report(run,previous[-1]['action'],root);write(run/'STATUS.json',dict(state='COMPLETE',counts=counts(run)));return
    from .native import transport
    if info['science_mode']!='FIXED_TOOLS':transport(cfg) # Fail before any data fit.
    run.joinpath('science').mkdir(exist_ok=True)
    reason='MAXIMUM_BUDGET_OR_DECISION_CAP'
    while True:
        if (run/'CANCEL').exists():write(run/'STATUS.json',dict(state='PAUSED'));return
        pending=[p for p in sorted((run/'science/requests').glob('*/REQUEST.json')) if not (p.parent/'RESULT.json').exists()]
        if len(pending)>1:raise ValueError('CORN_MULTIPLE_PENDING_REQUESTS')
        q=read(pending[0]) if pending else make_request(run,root)
        if q['run_id']!=run.name or digest({k:v for k,v in q.items() if k!='request_sha256'})!=q['request_sha256']:raise ValueError('CORN_REQUEST_DRIFT')
        completed=len(list((run/'science/requests').glob('*/RESULT.json')))
        maximum=2 if info['science_mode']=='FIXED_TOOLS' else info['budget_max_llm_requests']
        if completed>=maximum:break
        write(run/'STATUS.json',dict(state='RUNNING',counts=counts(run)))
        if info['science_mode']=='FIXED_TOOLS':
            folder=run/'science/requests'/('turn_%02d'%completed);folder.mkdir(parents=True,exist_ok=True)
            if not pending:write(folder/'REQUEST.json',q)
            v=read(folder/'DECISION.json') if (folder/'DECISION.json').exists() else fixed_decision(q)
            validate_decision(v,q)
            if not (folder/'DECISION.json').exists():
                write(folder/'DECISION.json',v);event(run,'FIXED_DECISION','Predeclared fixed rule; no LLM call.',request_id=q['request_id'],decision=v)
        else:v,folder=infer_decision(run,q,cfg)
        result=execute_decision(run,q,v,root)
        result.update(request_id=q['request_id'],counts=counts(run),decision_source='FIXED_RULE_NO_LLM' if info['science_mode']=='FIXED_TOOLS' else 'REAL_HEADLESS_LLM')
        result['result_sha256']=digest(result);write(folder/'RESULT.json',result)
        event(run,'HYPOTHESIS_FEEDBACK','Measured evidence available for next decision; LLM reviews are retained separately from Python effects.',result=result,review=v['review'])
        if v['action'] in ('STOP','HYPOTHESIS_ONLY'):reason=v['action'];break
    save_report(run,reason,root);write(run/'STATUS.json',dict(state='COMPLETE',counts=counts(run)))
    event(run,'COMPLETE','Exploratory Corn scientific loop ended; no final refit or holdout scoring.')


def view(run,archived=False):
    info=read(run/'RUN.json');state=read(run/'STATUS.json');rs=receipts(run);cs=counts(run)
    from .store import pilot_state
    state=pilot_state(run,info,state)
    report=read(run/'REPORT.json') if (run/'REPORT.json').exists() else read(run/'PARTIAL_REPORT.json') if (run/'PARTIAL_REPORT.json').exists() else None
    from .evidence import source as native_source
    def source(run,p):
        if archived:return dict(path=p.relative_to(run).as_posix(),archive='corn_v11',member='run_v11/'+p.relative_to(run).as_posix(),sha256=sha(p))
        return native_source(run,p)
    requests=[];plans=[]
    for f in sorted((run/'science/requests').glob('*/REQUEST.json')):
        files=[f]+[p for p in (f.parent/'DECISION.json',f.parent/'DECISION_BINDING.json',f.parent/'TOOL_ADMISSION.json',f.parent/'RESULT.json',f.parent/'HEADLESS/STARTED.json',f.parent/'HEADLESS/RAW.json',f.parent/'HEADLESS/PROMPT.txt',f.parent/'HEADLESS/EXECUTION.json') if p.exists()]
        requests.append(dict(request_id=read(f)['request_id'],artifacts=[source(run,p) for p in files],submissions=[]))
        if (f.parent/'DECISION.json').exists():
            d=read(f.parent/'DECISION.json');result=read(f.parent/'RESULT.json') if (f.parent/'RESULT.json').exists() else {}
            plans.append(dict(request_id=d['request_id'],at_completed=read(f)['budget']['used']['attempted_candidates'],
                decision=dict(reason=d['rationale'],hypothesis=d['hypothesis'],action=d['action'],target=d['target'],review=d['review']),
                execution_status='EXECUTED' if result.get('new_measurements') else 'EXECUTION_STARTED_RESULT_PENDING' if (f.parent/'TOOL_ADMISSION.json').exists() else 'PROPOSED_NOT_EXECUTED' if d['action']=='TEST' else 'DECISION_ONLY_NO_FIT',
                executed_candidates=result.get('new_measurements',[]),evidence=[source(run,f),source(run,f.parent/'DECISION.json')],
                raw=[source(run,f.parent/'HEADLESS/RAW.json')] if (f.parent/'HEADLESS/RAW.json').exists() else []))
    from .research_story import build
    story=build(run,info,state,rs,report,requests,pairs(run),source)
    snapshot=dict(diagnostic=report.get('diagnostic'),corn=report.get('corn')) if report and report.get('diagnostic') else None
    if archived and snapshot:
        # This is a view-only binding: do not rewrite old dataset, report or axis_origin.
        import zipfile,csv,io
        from .corn_axis import verified
        with zipfile.ZipFile(ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip') as z: raw=z.read('data/corn_m5_approved_train.csv')
        header=next(csv.reader(io.StringIO(raw.decode('utf-8-sig'))));channels=header[7:]
        binding=verified(raw,snapshot['diagnostic']['preview']['axis'],channels,['M5'],snapshot['diagnostic']['axis_unit'])
        snapshot=dict(snapshot,corn=dict(snapshot['corn'],verified_axis_binding=binding))
    return dict(run_id=info['run_id'],mode='REPLAY' if archived else 'LIVE',info=info,status=state,records=rs,plans=plans,events=events(run),report=report,counts=cs,requests=requests,research_story=story,dataset_snapshot=snapshot,
        budget=dict(configured_candidates=4,effective_candidates=4,authorized_inner_fits=12,remaining_candidates=max(0,4-cs['attempted_candidates'])),scope=info['scope'],
        science=dict(mode=info['science_mode'],decisions=[read(p) for p in sorted((run/'science/requests').glob('*/DECISION.json'))],
            pairs=pairs(run),literature=literature(),no_final_refit=True))


def evidence_answer(snapshot,question):
    if type(question) is not str or not 1<=len(question.strip())<=2000:raise ValueError('QUESTION_LENGTH')
    from .corn_data import ALIASES
    q=question.casefold();wanted=[t for t,aliases in ALIASES.items() if any(a in q for a in aliases)]
    lines=['以下仅为当前run的探索性INNER收据；不跨成分比较或平均原始RMSE，不是OUTER/独立泛化成绩。'];refs=[];cids=[];rids=[]
    for t in wanted or TARGETS:
        rows=[r for r in snapshot['records'] if r['target']==t and r['status']=='VALID']
        if not rows:lines.append(t+'：没有完成的定量验证，不能推断含量或模型精度。');continue
        for r in rows:
            lines.append('%s / %s / %s %s：INNER RMSE %.6g；MAE %.6g；R² %s；原生单位，基准未核实。'%(t,'遮蔽谱' if r['ablation'] else '完整谱',r['candidate']['model'],r['candidate']['preprocessing'],r['inner_metrics']['RMSE'],r['inner_metrics']['MAE'],str(r['inner_metrics']['R2'])))
            refs.append(dict(path='science/evaluations/'+r['receipt_id']+'/receipt.json'));cids.append(r['candidate_id']);rids.append(r['receipt_id'])
    if any(s in q for s in ('为什么','依据','why','reason')):
        for p in snapshot['plans']:
            lines.append('真实决策摘要（解释，不是独立证明）：'+p['decision']['reason']);refs+=p['evidence']
    return dict(answer='\n'.join(lines),answer_source='CORN_TRAIN_RECEIPTS_NOT_LLM',run_id=snapshot['run_id'],candidate_ids=sorted(set(cids)),receipt_ids=rids,evidence=refs,new_fits=0,new_llm_calls=0)
