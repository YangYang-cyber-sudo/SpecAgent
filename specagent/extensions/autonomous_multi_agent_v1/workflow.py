"""Use the existing Corn Headless/fit stack, with an independent deterministic critic.

Run only on a new LIVE Corn run; unknown in-flight costs require human review.
"""
import hashlib
import json
import math
import time
from pathlib import Path

from . import critic
from .chemical import interpret as chemistry

MODES={'CLASSICAL':'FIXED_TOOLS','PROMPT_ONLY':'DIRECT_INTERPRETATION',
       'TOOL_ASSISTED':'ACTIVE_AGENT','FULL_SPECAGENT':'ACTIVE_AGENT'}
EVIDENCE_SHA='09D8C4444E770C3B71EBE0E35A0A9DEAA81DFE660CF913AEA57F79EF13A4A7EC'
CHEM=Path(__file__).resolve().parent/'chemical'

def history_evidence():
    p=CHEM/'oil_v3_agent_evidence.json';raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=EVIDENCE_SHA:raise ValueError('HISTORICAL_OIL_EVIDENCE_DRIFT')
    inp=json.loads(raw);lib=json.loads((CHEM/'evidence_library.json').read_text(encoding='utf-8'))
    result=chemistry.interpret(inp,lib)
    def same(a,b):
        if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
            return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)
        if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    if not same(result,inp) or inp['scope']!='DEVELOPMENT_ONLY_NONBLIND':raise ValueError('HISTORICAL_OIL_ROUNDTRIP_DRIFT')
    return {'status':'HISTORICAL_REFERENCE_ONLY','sha256':EVIDENCE_SHA,
            'warning':'Different research observations, not evidence of this upload; excluded from the Agent request.',
            'scope':inp['scope'],'bands':inp['bands']}

def request_with_feedback(q, mode, previous, allow_fits, digest, diagnosis=None, history=None, predictions=None, shadow=None, cordoba=None, m5=None):
    # The immutable native request is rebuilt before it is issued and signed.
    q=dict(q);q.pop('request_id',None);q.pop('request_sha256',None)
    if mode=='PROMPT_ONLY' or not allow_fits:
        q['allowed_actions']=[a for a in q['allowed_actions'] if a!='TEST']
        q['model_options']=[];q['model_parameters']={}
    if diagnosis is not None:
        q['independent_input_screen']={'axis_binding':diagnosis['axis_binding'],
                                      'distribution_screen':diagnosis['distribution_screen']}
        targets=(predictions or {}).get('targets',[])
        used=q.get('budget',{})
        q['critic_evidence']={'n_samples':diagnosis['n_samples'],'channels':diagnosis['channels'],
            'constant_channels':diagnosis['constant_channels'],'constant_channels_status':diagnosis['constant_channels_status'],
            'constant_spectrum_samples':diagnosis['constant_spectrum_samples'],
            'target_available':bool(diagnosis['targets_available']),
            'successful_reviewed_predictions':sum(t.get('status')=='REVIEWED_PREDICTION' for t in targets) if (predictions or {}).get('status')=='REVIEWED_TARGETS_ONLY' else None,
            'fits_authorized':bool(allow_fits),'can_test':'TEST' in q['allowed_actions'],
            'budget_exhausted':used.get('remaining_candidates',0)<1 or used.get('remaining_inner_fits',0)<3,
            'valid_receipt_count':sum(r.get('status')=='VALID' for r in q.get('feedback',[])),
            'shadow_training_replay':any(x.get('sample_identity',{}).get('status') in ('TRAINING_SAMPLE_CONFIRMED','EXACT_SPECTRAL_DUPLICATE_CONFIRMED') for x in (shadow or {}).get('targets',[])),
            'shadow_ood_all_pass':all(x.get('ood',{}).get('status')=='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS' for x in shadow['targets']) if shadow and shadow.get('targets') and all(x.get('critic_check',{}).get('status')!='REJECTED' for x in shadow['targets']) else None}
        q['rationale_contract']={'fields':'JSON string with exactly explanation, claims, stop_reason',
            'claims':'List of one to six objects {"field": a critic_evidence key, "value": its exact value}; no invented fields or values.',
            'stop_reason':'For STOP use NO_LABELS, NO_REVIEWED_PREDICTION, NO_FIT_AUTHORIZATION, NO_TOOL_AVAILABLE, BUDGET_EXHAUSTED, or VALID_INNER_MEASUREMENT; cite the matching fact in claims. For other actions use null.',
            'single_sample':'constant_channels is null and undefined across samples; use constant_spectrum_samples for within-spectrum constancy.'}
        q['policy']+=' The rationale string MUST encode the object in rationale_contract, within the native 512 UTF-16 unit limit. Exact evidence claims only. STOP is independently checked before acceptance.'
    if mode in ('TOOL_ASSISTED','FULL_SPECAGENT') and history and diagnosis and diagnosis['axis_binding']=='VERIFIED':
        eligible={tuple(interval) for b in q.get('band_options',[]) if b.get('kind')=='WAVELENGTH_INTERVAL' and b.get('executable') for interval in b.get('intervals_nm',[])}
        literature=[]
        for band in history['bands']:
            if (band['lo_nm'],band['hi_nm']) not in eligible:continue
            for claim in band['literature']:
                literature.append({k:claim[k] for k in ('id','source','lo_nm','hi_nm','kind','family','vibration','bond','constituent','level','caveat','reference')})
        q['chemical_literature_lookup']={'status':'PUBLISHED_CANDIDATES_NOT_CURRENT_MEASUREMENTS',
              'claims':literature,'limitation':'Overlaps and transferred-matrix hypotheses are not molecule identification or causal proof.'}
        q['literature']=dict(q['literature']);q['literature']['sources']=list(q['literature']['sources'])
        known={s['source_id'] for s in q['literature']['sources']}
        for claim in literature:
            if claim['source'] not in known:
                q['literature']['sources'].append(dict(source_id=claim['source'],**claim['reference']));known.add(claim['source'])
    if shadow is not None and mode in ('TOOL_ASSISTED','FULL_SPECAGENT'):
        q['development_shadow_results']={'scope':shadow['scope'],'status':shadow['status'],
            'targets':[{k:v for k,v in x.items() if k in ('target','status','model_sha256','output_screen','ood','sample_identity','modeler_allowed','model_predict_called','critic_check','reason')} for x in shadow['targets']]}
        q['policy']+=' Shadow status is unreviewed and has no reliable composition or validation; raw numeric shadow values are intentionally not provided here. OOD pass is heuristic, never high confidence or a guarantee. Training replay is not independent validation.'
    if cordoba is not None:
        q['cordoba_research_preview']={'scope':'RESEARCH_PREVIEW_UNVALIDATED','targets':[{k:v for k,v in x.items() if k in ('target','status','prediction','reason','model_sha256','preprocessing_sha256','sample_sha256','source_profile','representation','unit','basis','ood','critic_review')} for x in cordoba], 'warning':'Profile similarity is not authenticated source identity; OOD pass is not a confidence guarantee. No unique chemical assignment or formal deployment.'}
        q['critic_evidence']['cordoba_preview_accepted_count']=sum(x.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' and x.get('critic_review',{}).get('accepted') is True for x in cordoba)
        q['rationale_contract']['stop_reason']+=' For two accepted Córdoba previews use RESEARCH_PREVIEW_COMPLETED with the matching accepted count; still no formal validation.'
    if m5 is not None:
        q['m5_moisture_candidate']={k:v for k,v in m5.items() if k in ('status','prediction','reason','model_sha256','input_sha256','spectrum_sha256','sample_id','ood','critic_review','representation','unit','basis','independent_validation','deployment_approved')}
        q['policy']+=' The M5 result is a research candidate only, with unverified units and basis, no calibrated confidence and no independent validation. Historical sample fingerprints do not prove new-sample or physical provenance. Other constituents are unavailable. Do not assert chemical identity.'
    if mode=='FULL_SPECAGENT':
        q['independent_critic_feedback']=previous
        q['policy'] += (' Logical roles: orchestrator plans; diagnostician identifies supported tasks; '
          'preprocessor and modeler choose only listed tools; independent Python critic checks receipts; '
          'reporter distinguishes hypotheses from measurements. Use critic feedback and revise or stop. '
          'Do not infer this sample\'s chemical identity or concentration from a historical band reference.')
    q['request_id']=digest(q);q['request_sha256']=digest(q)
    return q

def audit_receipts(science, run, root, digest):
    info,data,ys,meta=science.verify_run(run,root)
    ids=data['sample_ids'].tolist();groups=data['group_ids'].tolist()
    folds=science.bound_folds(info['dataset_id'],data,ys,meta,info['seed'],root)
    byid=dict(zip(ids,groups));fold_map={}
    for i,fold in enumerate(folds):
        tr=set(fold['train_ids']);va=set(fold['validation_ids'])
        if tr&va or set(byid[x] for x in tr)&set(byid[x] for x in va):raise ValueError('CRITIC_FOLD_GROUP_LEAKAGE')
        for sid in va:
            if sid in fold_map:raise ValueError('CRITIC_DUPLICATE_VALIDATION_ID')
            fold_map[sid]=i
    out=[]
    for r in science.receipts(run):
        if r.get('status')!='VALID':
            out.append({'receipt_id':r['receipt_id'],'status':'FAILED_NO_SCORE','issues':['FAILED_CANDIDATE']});continue
        if r['target'] not in ys or r['split_sha256']!=digest(folds):raise ValueError('CRITIC_TARGET_OR_SPLIT_DRIFT')
        rows=json.loads((run/'science/evaluations'/r['receipt_id']/'inner_predictions.json').read_text(encoding='utf-8'))
        out.append(critic.validate_receipt(r,rows,ids,fold_map,dict(zip(ids,ys[r['target']].tolist())),byid))
    return out

def reviewed_predictions(dataset_id, root, supervised):
    if supervised:return {'status':'NOT_APPLICABLE_LABELED_TRAINING_SESSION','targets':[]}
    from .shadow_models import predict_reviewed
    out=[]
    for target in ('moisture','oil','protein','starch'):
        try:
            value=predict_reviewed(target,dataset_id,root)
            check=critic.check_inference(value,target,dataset_id)
            out.append({'target':target,'status':'REVIEWED_PREDICTION','model_status':'REVIEWED_APPROVED','evidence':value,'independent_check':check})
        except (ValueError,KeyError,OSError,ImportError) as exc:
            out.append({'target':target,'status':'ABSTAIN','reason':str(exc)[:240] or type(exc).__name__})
    return {'status':'REVIEWED_TARGETS_ONLY','targets':out,'unlabelled_sample_metrics':'NOT_AVAILABLE'}

def trace(run, role, action, reason, payload):
    from webapp.common import event
    return event(run,'MULTI_AGENT_'+role,reason,role=role,action=action,detail=payload)

def export_trace(run):
    from webapp.common import events
    (run/'MULTI_AGENT_TRACE.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events(run) if e['type'].startswith('MULTI_AGENT_')),encoding='utf-8')

def figures(run, data, meta, receipts):
    """Plot only the actual upload and, when present, actual INNER receipts."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from webapp.auto_analysis import _save,_predplots
    folder=run/'multi_agent_figures';folder.mkdir(exist_ok=False)
    fig,ax=plt.subplots(figsize=(6,4))
    for row in data['X'][:100]:ax.plot(data['axis'],row,alpha=.6,linewidth=.8)
    ax.set(xlabel='Wavelength (nm)' if meta['diagnostic']['axis_unit']=='nm' else 'Coordinate (unit unverified)',
           ylabel='Source-native signal',title='Uploaded spectra (no chemical identification)')
    _save(fig,folder/'uploaded_spectra')
    import csv
    with (folder/'uploaded_spectra.csv').open('w',encoding='utf-8',newline='') as fh:
        writer=csv.writer(fh);writer.writerow(['spectrum_index','coordinate','source_native_signal'])
        for i,row in enumerate(data['X'][:100]):
            for coordinate,value in zip(data['axis'],row):writer.writerow([i,float(coordinate),float(value)])
    out=[{'kind':'UPLOADED_SPECTRA','source':'dataset train.npz','stem':'multi_agent_figures/uploaded_spectra','files':['multi_agent_figures/uploaded_spectra.png','multi_agent_figures/uploaded_spectra.svg','multi_agent_figures/uploaded_spectra.csv']}]
    for r in receipts:
        if r.get('status')!='VALID':continue
        rows=json.loads((run/'science/evaluations'/r['receipt_id']/'inner_predictions.json').read_text(encoding='utf-8'))
        try:out.append(_predplots(folder,r,rows,scope='EXPLORATORY INNER'))
        except ValueError as exc:out.append({'kind':'INNER_PREDICTION_FIGURE','receipt_id':r['receipt_id'],'status':'NOT_GENERATED','reason':str(exc)})
    out.append({'kind':'HISTORICAL_OIL_BAND_CHEMISTRY','status':'REFERENCE_ONLY_NOT_THIS_UPLOAD',
                'source':'extensions/autonomous_multi_agent_v1/chemical/historical_band_chemical_relationship.svg'})
    return out

def run_new(dataset_id, goal, mode, cfg, allow_fits=False, seed=42, store_root=None, development_only_confirmed=False, shadow_archives=None, replay_archive=None, existing_run=None, research_preview=False, m5_candidate=False):
    if mode not in MODES:raise ValueError('UNKNOWN_MODE')
    if development_only_confirmed is not True:raise ValueError('DEVELOPMENT_ONLY_ATTESTATION_REQUIRED')
    if type(m5_candidate) is not bool or (m5_candidate and (not research_preview or replay_archive is not None or allow_fits or mode!='FULL_SPECAGENT')):raise ValueError('M5_CANDIDATE_MODE_INVALID')
    if replay_archive is not None and (allow_fits or shadow_archives is not None or mode!='FULL_SPECAGENT'):raise ValueError('REPLAY_REQUIRES_UNLABELLED_NO_FIT_FULL_MODE')
    from webapp import corn_science as science
    from webapp.common import ROOT,STORE,digest,write,verify_engine,boot_engine
    from webapp.store import Store
    from webapp.native import transport
    root=Path(store_root) if store_root is not None else STORE
    # Global marker fails closed on unknown interruption; normal Web checks WORKER.lock.
    root.mkdir(parents=True,exist_ok=True);global_lock=root/'MULTI_AGENT.lock'
    lock=global_lock.open('x',encoding='utf-8');run=None;started=time.monotonic()
    try:
        if any((root/'runs').glob('*/WORKER.lock')) or any((root/'conversations').glob('*/qa_*/QA_PROCESS.lock')):
            raise ValueError('OTHER_OR_UNKNOWN_WORKER_ACTIVE')
        binding=json.loads((Path(__file__).resolve().parent/'RELEASE_BINDING.json').read_text(encoding='utf-8'))
        for name,expected in binding['files'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest().upper()!=expected:raise ValueError('SPECAGENT_INTERFACE_DRIFT:'+name)
        verify_engine();boot_engine()
        if mode!='CLASSICAL':
            try:transport(cfg) # fail before fits if native Headless is unavailable
            except Exception:
                if m5_candidate:raise RuntimeError('LLM_CONNECTION_FAILED') from None
                raise
        store=Store(root)
        if existing_run is None:info=science.create(store,dataset_id,goal,MODES[mode],seed,research_preview=research_preview)
        else:
            info=store.get(existing_run)
            if info.get('state')!='CREATED' or info.get('dataset_id')!=dataset_id or info.get('goal')!=goal or info.get('science_mode')!=MODES[mode] or info.get('seed')!=seed:raise ValueError('MULTI_AGENT_RESUME_NOT_PERMITTED')
            science.verify_run(store.path(existing_run),root)
        run=store.path(info['run_id']);(run/'WORKER.lock').write_text('owned multi-agent process',encoding='utf-8')
        write(run/'STATUS.json',{'state':'RUNNING'})
        write(run/'MULTI_AGENT_CONFIG.json',{'schema':'CORN_MULTI_AGENT_V1','mode':mode,'dataset_id':dataset_id,
             'allow_supervised_fits':bool(allow_fits),'budget_candidates':4,'budget_inner_fits':12,
             'budget_llm_requests':(2 if research_preview or mode=='FULL_SPECAGENT' else 3) if mode!='CLASSICAL' else 0,'max_feedback_revisions':1 if mode=='FULL_SPECAGENT' else 2,
             'development_only_attested':True,'frozen_engine_unchanged':True,'m5_candidate':m5_candidate})
        trace(run,'ORCHESTRATOR','INITIAL_PLAN','Diagnose input, use only gated models and source-bound evidence, then independently check outputs.',{'mode':mode,'fits_authorized':bool(allow_fits),'shadow_requested':shadow_archives is not None})
        data,ys,meta=__import__('webapp.corn_data',fromlist=['load_corn']).load_corn(dataset_id,root)
        diagnosis=critic.diagnose(data['axis'].tolist(),data['X'].tolist(),meta['diagnostic']['axis_unit'],meta['corn'].get('verified_axis_binding'))
        diagnosis.update(targets_available=sorted(ys),ready_for_research=bool(meta['diagnostic']['ready_for_research']),
                         source_declaration='USER_DECLARED_NOT_MATERIAL_IDENTIFICATION')
        from .p03_router import routes as p03_routes
        instruments=meta['corn'].get('instruments',[]);instrument=instruments[0] if len(instruments)==1 else 'UNKNOWN'
        input_identity={'status':'USER_DECLARED' if instrument not in ('UNKNOWN','USER_CORN') else 'UNKNOWN','instrument':instrument,'axis_unit':meta['diagnostic'].get('axis_unit','UNKNOWN'),'representation':meta['corn'].get('representation_declared','UNKNOWN')}
        m5_requested=m5_candidate;m5=None
        registry_path=ROOT/'task_input/references/P03_CORDOBA_RESEARCH_REGISTRY.json'
        registry=json.loads((registry_path if registry_path.is_file() else ROOT/'research_preview_models.json').read_text(encoding='utf-8'))
        from .update_cordoba_registry import derive as add_cordoba_metadata
        try:registry=add_cordoba_metadata(registry,'c52c5d85e5130d48b38ee0be79a5adb40e229b68cdee6f0d87f3b31bf63a1533')
        except ValueError as exc:trace(run,'DIAGNOSTICIAN','CORDOBA_METADATA_NOT_BOUND',str(exc)[:200],{'status':'UNVERIFIED'})
        routing=p03_routes(data['axis'].tolist(),data['X'][0].tolist(),input_identity,registry)
        from .unified_catalog import inventory, candidate_routes
        from .unified_runtime import invoke as invoke_model, after_critic, public_view, preserve_private
        unified_inventory=inventory(registry,ROOT)
        unified_candidates=candidate_routes(data['axis'].tolist(),data['X'][0].tolist(),instrument,unified_inventory)
        write(run/'UNIFIED_MODEL_CATALOG.json',unified_inventory)
        from .cereal_classifier import reviewed_input_identity
        try:classifier_identity=reviewed_input_identity(dataset_id,meta,data['axis'].tolist()) or input_identity
        except (ValueError,OSError,KeyError) as exc:
            classifier_identity=input_identity;trace(run,'DIAGNOSTICIAN','CORDOBA_SOURCE_REVIEW_INVALID',str(exc)[:200],{'status':'UNVERIFIED'})
        classification_result=invoke_model('CORDOBA_CLASSIFIER',target='cereal',X=data['X'],axis=data['axis'],metadata=classifier_identity,registry=registry,asset_root=ROOT,routes=unified_candidates)
        from .cereal_classifier import review as review_cereal
        classification_result['critic_review']=review_cereal(classification_result)
        after_critic(classification_result)
        preserve_private(run,'cordoba_classification',classification_result)
        classification_result=public_view(classification_result)
        trace(run,'MODELER','CLASSIFICATION_ELIGIBILITY','Classifier output is shown only after compatibility and critic review.',classification_result)
        trace(run,'ORCHESTRATOR','UNIFIED_CATALOG','Read-only candidate index; actual inference remains subject to existing model guards.',{'candidates':unified_candidates})
        trace(run,'ORCHESTRATOR','P03_MODEL_ROUTING','Unknown input provenance or model representation is not authorization for a new quantitative prediction.',{'targets':routing})
        if diagnosis['channels']==700:
            try:
                from webapp.corn_applicability import screen
                diagnosis['distribution_screen']=screen(data['X'])
                diagnosis['distribution_screen']['limitation_for_upload']='DESCRIPTIVE_ONLY_UNLESS_INSTRUMENT_AND_REPRESENTATION_ARE_REVIEWED'
            except (ValueError,OSError,KeyError,ImportError) as exc:
                diagnosis['distribution_screen']={'status':'UNKNOWN','reason':str(exc)[:200]}
        else:diagnosis['distribution_screen']={'status':'UNKNOWN','reason':'NON_M5_CHANNEL_COUNT'}
        trace(run,'DIAGNOSTICIAN','INSPECT','Existing upload and axis diagnostics; no chemical identification.',diagnosis)
        reference=history_evidence();write(run/'HISTORICAL_OIL_REFERENCE.json',reference)
        predictions=({'status':'REPLAY_NO_NEW_PREDICTION','targets':[],'unlabelled_sample_metrics':'NOT_AVAILABLE'}
                     if replay_archive is not None or research_preview else reviewed_predictions(dataset_id,root,bool(ys)))
        trace(run,'MODELER','REVIEWED_INFERENCE','Only original reviewed-model adapters may return a prediction.',predictions)
        shadow=None;p03_issues=[]
        trace(run,'PREPROCESSOR','MODEL_EMBEDDED_PREPROCESSING','Use the saved model pipeline; explanation may reapply its preprocessing without fitting.',{'preprocessing':'MODEL_EMBEDDED','fits':0})
        if shadow_archives is not None and not m5_requested:
            if bool(ys):raise ValueError('SHADOW_INPUT_MUST_BE_UNLABELED')
            if set(shadow_archives)!={'targets','protein'}:raise ValueError('SHADOW_ARCHIVE_BINDING_REQUIRED')
            shadow={'scope':'RESEARCH_PREVIEW_UNVALIDATED' if research_preview else 'DEVELOPMENT_ONLY_NONBLIND','status':'UNREVIEWED_NOT_DEPLOYMENT','targets':[]}
            for target in ('moisture','oil','protein','starch'):
                try:
                    result=invoke_model('M5_SHADOW',target=target,X=data['X'],axis=data['axis'],metadata={'instrument':(meta['corn']['instruments'][0] if len(meta['corn']['instruments'])==1 else None),'axis_unit':meta['diagnostic']['axis_unit']},target_archive=shadow_archives['targets'],protein_archive=shadow_archives['protein'],research_preview=research_preview,sample_id=data['sample_ids'].tolist()[0] if len(data['sample_ids'])==1 else None,routes=unified_candidates)
                except (ValueError,KeyError,OSError,ImportError) as exc:result={'target':target,'status':'ABSTAIN','scope':'DEVELOPMENT_ONLY_NONBLIND','reason':str(exc)[:240],'ood':{'status':'NOT_RUN'},'modeler_allowed':False,'model_predict_called':False,'sample_identity':{'status':'OVERLAP_UNKNOWN'}}
                try:result['critic_check']=critic.check_shadow(result,diagnosis['distribution_screen'])
                except (ValueError,KeyError,TypeError) as exc:
                    result.pop('raw_prediction',None);result['status']='ABSTAIN';result['modeler_allowed']=False
                    result['critic_check']={'status':'REJECTED','reason':str(exc)[:240]}
                if result.get('status') not in ('ABSTAIN',None):
                    from .p03_critic import review as p03_review
                    from .shadow_models import MODELS
                    registered=next((r for r in registry['records'] if r.get('source_dataset')=='CARGILL_CORN_M5' and r.get('target')==target),{})
                    audit={'diagnosis':{'channels':diagnosis['channels'],'axis_status':'MATCHED' if data['axis'].tolist()==list(range(1100,2500,2)) else 'UNVERIFIED','finite':True,'n_samples':diagnosis['n_samples'],'constant_channels':diagnosis['constant_channels'],'source_status':input_identity['status'],'representation_status':result.get('representation',registered.get('representation','UNKNOWN'))},
                           'model':{'model_sha256':result.get('model_sha256'),'expected_model_sha256':registered.get('model_sha256',MODELS[target]),'preprocessing_sha256':result.get('preprocessing_sha256','UNKNOWN'),'expected_preprocessing_sha256':registered.get('preprocessing_sha256','UNKNOWN'),'authorized':result.get('modeler_allowed') is True},
                           'result':{'predict_called':result.get('model_predict_called'),'prediction':result.get('raw_prediction'),'unit':result.get('unit'),'basis':result.get('dry_wet_basis')},'reasoning':{},'figure':{}}
                    result['p03_critic_review']=p03_review(audit);p03_issues.extend(result['p03_critic_review']['issues'])
                    if not result['p03_critic_review']['accepted'] and result.get('status')!='TRAINING_REPLAY_ONLY':
                        result.pop('raw_prediction',None);result.pop('contribution',None);result['status']='ABSTAIN';result['reason']='P03_CRITIC_REJECTION';result['modeler_allowed']=False
                    trace(run,'CRITIC','P03_STRUCTURED_CHECK','Unverified input and preprocessing cannot authorize a new quantitative result; training replay remains historical evidence.',result['p03_critic_review'])
                if result.get('contribution',{}).get('status')=='SUPPORTED':
                    from .scientific_evidence import check_contribution,check_chemistry
                    try:
                        result['contribution']['critic_check']=check_contribution(result['contribution'],result['raw_prediction'],target)
                        result['contribution']['chemistry_critic_check']=check_chemistry(result['contribution'],reference)
                    except (ValueError,KeyError,TypeError) as exc:result['contribution']={'status':'UNSUPPORTED','reason':'CRITIC_REJECTED:'+str(exc)[:200]}
                trace(run,'CRITIC','SHADOW_INPUT_CHECK','Independent consistency check of the recorded OOD and sample identity evidence.',{'target':target,'check':result['critic_check']})
                after_critic(result)
                preserve_private(run,'shadow_'+target,result)
                result=public_view(result)
                shadow['targets'].append(result)
            trace(run,'MODELER','DEVELOPMENT_ONLY_SHADOW','Unreviewed raw numerical outputs are not validated content.',shadow)
        cordoba=[]
        if research_preview and len(data['X'])==1 and not m5_requested:
            from .p03_critic import review as p03_review
            for target in ('Moisture','Protein_RAW'):
                value=invoke_model('CORDOBA',target=target,X=data['X'],axis=data['axis'],metadata=input_identity,registry=registry,asset_root=ROOT,routes=unified_candidates)
                if value.get('status')=='RESEARCH_PREVIEW_UNVALIDATED':
                    registered=next(r for r in registry['records'] if r.get('source_dataset')=='CORDOBA_141' and r.get('target')==target)
                    audit={'scope':value['scope'],'diagnosis':{'channels':diagnosis['channels'],'axis_status':'MATCHED' if data['axis'].tolist()==list(range(1100,2500,2)) else 'UNVERIFIED','finite':True,'n_samples':diagnosis['n_samples'],'constant_channels':diagnosis['constant_channels'],'source_status':value['source_profile'],'representation_status':value['representation']},'model':{'model_sha256':value['model_sha256'],'expected_model_sha256':registered['model_sha256'],'preprocessing_sha256':value['preprocessing_sha256'],'expected_preprocessing_sha256':registered['preprocessing_sha256'],'authorized':registered.get('deployment_status')=='REVIEWED_RESEARCH_PREVIEW'},'result':{'predict_called':value['model_predict_called'],'prediction':value['prediction'],'unit':value['unit'],'basis':value['basis'],'contribution_claim':True,'contribution_model_sha256':value['model_sha256']},'ood':value['ood'],'reasoning':{},'figure':{}}
                    value['critic_review']=p03_review(audit)
                    if not value['critic_review']['accepted']:
                        p03_issues.extend(value['critic_review']['issues']);value.pop('prediction',None);value.pop('contribution',None);value['status']='ABSTAIN';value['reason']='P03_CRITIC_REJECTION'
                else:
                    value['critic_review']={'accepted':False,'issues':[{'code':'PREVIEW_ABSTAIN','detail':value.get('reason','UNKNOWN')}],'scope':'DETERMINISTIC_GUARD'}
                    p03_issues.extend(value['critic_review']['issues'])
                after_critic(value)
                preserve_private(run,'cordoba_'+target,value)
                value=public_view(value)
                cordoba.append(value)
                trace(run,'PREPROCESSOR','CORDOBA_BOUND_PIPELINE','The model-embedded transform is reused without fitting.',{'target':target,'preprocessing_sha256':value.get('preprocessing_sha256'),'new_fits':0})
                trace(run,'MODELER','CORDOBA_RESEARCH_PREVIEW','A compatible profile is not proof of material or source identity.',value)
                trace(run,'CRITIC','CORDOBA_REVIEW','Checks research-preview scope, evidence binding and applicability.',{'target':target,'review':value.get('critic_review'),'status':value['status'],'reason':value.get('reason')})
            write(run/'P03_INFERENCE_RECEIPT.json',{'scope':'RESEARCH_PREVIEW_UNVALIDATED','receipt_status':'PRE_DECISION_CANDIDATES_NOT_FINAL_APPROVAL','targets':cordoba})
            trace(run,'DIAGNOSTICIAN','CORDOBA_CHEMISTRY','Model contribution does not establish chemical identity; unsupported assignments remain unknown.',{'chemical_assignment':'UNKNOWN','evidence_scope':'MODEL_ASSOCIATION_ONLY'})
        if m5_requested:
            from .m5_candidate import review as review_m5
            from .role_transport import invoke as invoke_role
            from study_runtime.runtime_contract import model_for_environment
            role_model=model_for_environment(environment='SERVER_DSH_SELF')
            role=invoke_role('ORCHESTRATOR',{'diagnosis':{'channels':diagnosis['channels'],'axis_unit':meta['diagnostic'].get('axis_unit'),'n_samples':diagnosis['n_samples']},'policy':'Use source-native research prediction only; chemistry and units unverified.'},role_model,transport(cfg),run/'science'/'m5_role_orchestrator','LIVE')
            if role.get('mode')!='LIVE':raise ValueError('LIVE_ROLE_REQUIRED')
            trace(run,'ORCHESTRATOR','LLM_RESEARCH_PLAN','Actual Headless decision; no model fitting authorized.',role)
            raw=(root/'datasets'/dataset_id/'source.csv').read_bytes()
            trace(run,'PREPROCESSOR','M5_PIPELINE_CONTRACT','The candidate applies its own SG0 and fitted scalers; no external transform or fit.',{'preprocessing':'SG0_EMBEDDED','external_preprocessing':False,'new_fits':0})
            m5=invoke_model('M5_CANDIDATE',target='moisture',X=data['X'],axis=data['axis'],metadata={'axis_unit':meta['diagnostic'].get('axis_unit'),'representation':meta['corn'].get('representation_declared')},raw=raw,source_declaration=meta['mapping'].get('owner'),routes=unified_candidates) if role['decision']['action']=='PLAN' else {'target':'moisture','status':'ABSTAIN','reason':'ORCHESTRATOR_ABSTAIN','model_predict_called':False}
            trace(run,'MODELER','M5_CANDIDATE_CALL','Source and input gates precede the candidate call; result awaits Critic review.',dict(public_view(m5),audit_state='PENDING_CRITIC_REVIEW'))
            if m5['status']=='RESEARCH_CANDIDATE_PREDICTION':
                m5['critic_review']=review_m5(raw,meta['diagnostic'].get('axis_unit'),meta['corn'].get('representation_declared'),m5,meta['mapping'].get('owner'))
                if not m5['critic_review']['accepted']:
                    p03_issues.extend({'code':x,'detail':'M5_CANDIDATE_REJECTED'} for x in m5['critic_review']['issues']);m5.pop('prediction',None);m5['status']='ABSTAIN';m5['reason']='M5_CRITIC_REJECTION'
            else:
                m5['critic_review']={'accepted':False,'issues':[m5.get('reason','M5_INPUT_INVALID')],'status':'ABSTAIN'}
                p03_issues.append({'code':'M5_CANDIDATE_ABSTAIN','detail':m5.get('reason','UNKNOWN')})
            after_critic(m5)
            preserve_private(run,'m5_moisture',m5)
            m5=public_view(m5)
            m5['other_targets']=[{'target':x,'status':'ABSTAIN','reason':'NO_COMPATIBLE_REVIEWED_MODEL'} for x in ('oil','protein','starch')]
            m5['input_artifact']='datasets/'+dataset_id+'/source.csv'
            m5['receipt_scope']='PRE_LLM_DECISION;RESEARCH_ONLY;NOT_FORMAL_APPROVAL'
            trace(run,'CRITIC','M5_INDEPENDENT_REVIEW','Rechecks source identity, OOD receipt, model binding and research-only result.',m5['critic_review'])
            trace(run,'CHEMISTRY','REVIEW_EXISTING_EVIDENCE','Existing Oil literature was checked but cannot establish this sample or moisture assignment.',{'status':'UNKNOWN','history_source':'HISTORICAL_OIL_REFERENCE.json','reason':'NO_VERIFIED_SAMPLE_SPECIFIC_MOISTURE_ASSIGNMENT'})
            write(run/'M5_CANDIDATE_RECEIPT.json',m5)
        trace(run,'DIAGNOSTICIAN','HISTORICAL_CHEMICAL_EVIDENCE','Oil research evidence is historical and not transferred to other targets or asserted for this sample.',{'status':'REFERENCE_ONLY','source':'HISTORICAL_OIL_REFERENCE.json'})
        replay=None
        if research_preview and data['sample_ids'].tolist()==['CORN_P01']:
            archived=ROOT/'task_input/references/SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip'
            if archived.is_file():replay_archive=archived
        if replay_archive is not None:
            if ys:raise ValueError('REPLAY_REQUIRES_UNLABELLED_INPUT')
            from .replay_evidence import load_replay
            replay=load_replay(replay_archive,data['X'],data['axis'],data['sample_ids'].tolist(),reference,diagnosis['distribution_screen'],run)
            write(run/'SEALED_REPLAY_EVIDENCE.json',replay)
            trace(run,'PREPROCESSOR','CHECK_SEALED_PIPELINES','Read the verified model-embedded preprocessing and component settings; do not transform or refit.',{'pipelines':[{'target':x['target'],'preprocessing':x['candidate']['preprocessing'],'model':x['candidate']['model'],'params':x['candidate']['params']} for x in replay['targets']]})
            trace(run,'MODELER','REUSE_SEALED_RESULTS','Archived P01 outputs; no new prediction or fit.',{'source':'SEALED_REPLAY_EVIDENCE.json','new_predict_calls':0,'targets':[x['target'] for x in replay['targets']]})
            trace(run,'DIAGNOSTICIAN','MAP_EVIDENCE','Target-specific literature candidates remain hypotheses, not chemical identification.',{'source':'SEALED_REPLAY_EVIDENCE.json','scope':replay['scope']})
            trace(run,'CRITIC','REJECT_FORMAL_OUTPUT','Range and independent validation are unverified; historical replay is not a new prediction.',{'checks':replay['critic_checks'],'feedback':'ABSTAIN_FORMAL_QUANTITATION'})
        trace(run,'CRITIC','CHEMISTRY_LIMIT','Historical Oil evidence is not evidence about this upload; source membership alone does not validate an LLM explanation.',
              {'current_sample_band_assignment':'UNKNOWN','chemical_causation':'NOT_ESTABLISHED',
               'prediction_vs_chemistry':'NOT_COMPARABLE_WITHOUT_SAMPLE_LINKED_EVIDENCE'})
        summary={'action':'ABSTAIN','issues':['NO_MEASUREMENTS'],'model_validation':'UNKNOWN'}
        if replay is not None:summary={'action':'ABSTAIN','issues':['OUTPUT_RANGE_UNVERIFIED','TRAINING_REPLAY_ONLY','VIP_INDEPENDENT_FORMULA_NOT_VERIFIED'],'model_validation':'UNKNOWN'}
        if p03_issues:
            summary['issues']=sorted(set(summary['issues']+[i['code'] for i in p03_issues]));summary['p03_structured_issues']=p03_issues
            trace(run,'ORCHESTRATOR','RECEIVE_CRITIC_FEEDBACK','Review findings are included in the next real decision request.',{'issues':p03_issues})
        checks=[];reason='MAXIMUM_DECISIONS';max_turns=1 if m5_requested else 2 if replay is not None or mode in ('CLASSICAL','FULL_SPECAGENT') or research_preview else 3
        trace(run,'ORCHESTRATOR','PLAN','Use native candidate/fit/LLM limits; no holdout and no hidden fits.',{'mode':mode,'max_decisions':max_turns,'fits_authorized':bool(allow_fits)})
        for turn in range(max_turns):
            if (run/'CANCEL').exists():reason='USER_PAUSED';break
            q=science.make_request(run,root)
            q=request_with_feedback(q,mode,summary,allow_fits,digest,diagnosis=diagnosis,history=reference,predictions=predictions,shadow=shadow,cordoba=cordoba if research_preview and not m5_requested else None,m5=m5)
            if replay is not None:
                q.pop('request_id',None);q.pop('request_sha256',None)
                q['critic_evidence']['shadow_training_replay']=True
                q['sealed_replay_evidence']={'scope':replay['scope'],'new_predict_calls':0,'formal_quantitation':'ABSTAIN',
                    'targets':[{k:x[k] for k in ('target','model_sha256','global_peak_vip','largest_local_among_15','output_screen')} for x in replay['targets']]}
                q['policy']+=' These are verified archived training-replay model outputs, not new predictions or independent validation. Outputs have no reviewed range, units or dry/wet basis; never assert formal concentrations or chemical identities.'
                q['request_id']=digest(q);q['request_sha256']=digest(q)
            if mode=='CLASSICAL':
                folder=run/'science/requests'/('turn_%02d'%turn);folder.mkdir(parents=True,exist_ok=False)
                write(folder/'REQUEST.json',q);decision=science.fixed_decision(q);write(folder/'DECISION.json',decision)
                source='FIXED_RULE_NO_LLM'
            else:
                decision,folder=science.infer_decision(run,q,cfg);source='REAL_HEADLESS_LLM'
            science.validate_decision(decision,q)
            trace(run,'ORCHESTRATOR','SCIENTIFIC_DECISION','Decision is a proposal until the native tool result is recorded.',
                  {'request_id':q['request_id'],'source':source,'decision':decision,'request_path':str(folder.relative_to(run)/'REQUEST.json')})
            review=None
            if mode!='CLASSICAL' or decision['action']=='STOP':
                review=critic.review_decision(decision,q['critic_evidence'])
                write(folder/'CRITIC_DECISION_REVIEW.json',review)
                trace(run,'CRITIC','ACCEPT_DECISION' if review['accepted'] else 'REJECT_DECISION','Structured claims and STOP grounds checked against current diagnostics; rule-based scope is limited.',review)
                if not review['accepted']:
                    result={'action':'CRITIC_REJECTED','status':'NO_TOOL_EXECUTED','request_id':q['request_id'],'decision_source':source,'critic_review':review,'counts':science.counts(run)}
                    result['result_sha256']=digest(result);write(folder/'RESULT.json',result)
                    summary={'action':'RETRY_OPTION','issues':review['issues'],'model_validation':'UNKNOWN','critic_rejected_request':q['request_id'],
                             'data_limit':review['data_limit'],'model_limit':review['model_limit']}
                    reason='CRITIC_REJECTION_LIMIT_ABSTAIN'
                    continue
            if decision['action']=='TEST':
                candidate=science.request_candidate(q,decision['candidate_id'])
                trace(run,'PREPROCESSOR','CHOOSE_REGISTERED_PLAN','Real scientific decision; validation and fold-local processing are native.',
                      {'request_id':q['request_id'],'candidate_id':decision['candidate_id'],'preprocessing':candidate['preprocessing'],'sg':candidate['sg']})
                trace(run,'MODELER','CALL_REGISTERED_TOOL','Native budget and fit ledger own the experiment.',
                      {'request_id':q['request_id'],'candidate_id':decision['candidate_id'],'target':decision['target'],'band_id':decision['band_id']})
            result=science.execute_decision(run,q,decision,root)
            result.update(request_id=q['request_id'],counts=science.counts(run),decision_source=source)
            result['result_sha256']=digest(result);write(folder/'RESULT.json',result)
            checks=audit_receipts(science,run,root,digest)
            counts=science.counts(run);summary=critic.recommendation(checks,science.pairs(run),4-counts['attempted_candidates'])
            conflicts=critic.model_conflicts(science.receipts(run))
            if conflicts:
                summary['issues']=sorted(set(summary['issues']+conflicts))
                summary['action']='RETRY_OPTION' if counts['attempted_candidates']<4 else 'ABSTAIN'
            summary['independent_checks']=checks
            summary['decision_review']=review
            trace(run,'CRITIC',summary['action'],'Recomputed from hash-checked train-side receipts, not from LLM conclusions.',summary)
            if decision['action'] in ('STOP','HYPOTHESIS_ONLY'):
                reason=decision['action'];break
        if reason=='USER_PAUSED':
            write(run/'STATUS.json',{'state':'PAUSED','reason':reason,'counts':science.counts(run)})
        else:
            science.save_report(run,reason,root);write(run/'STATUS.json',{'state':'COMPLETE','counts':science.counts(run)})
        if reason=='CRITIC_REJECTION_LIMIT_ABSTAIN':
            if m5 is not None and m5.get('status')=='RESEARCH_CANDIDATE_PREDICTION':
                m5.pop('prediction',None);m5['status']='ABSTAIN';m5['reason']='CRITIC_REJECTION_LIMIT_ABSTAIN'
            for value in cordoba:
                if value.get('status')=='RESEARCH_PREVIEW_UNVALIDATED':
                    value.pop('prediction',None);value.pop('contribution',None);value['status']='ABSTAIN';value['reason']='CRITIC_REJECTION_LIMIT_ABSTAIN'
        figure_index=figures(run,data,meta,science.receipts(run))
        from .historical_figures import copy_oof
        try:
            historical_oof=copy_oof(ROOT/'task_input/references/SPECAGENT_CORDOBA_V11_FORMAL_RESULT.zip',run)
        except (ValueError,OSError,KeyError) as exc:
            historical_oof={'status':'UNAVAILABLE','reason':str(exc)[:200],'files':[]}
        write(run/'HISTORICAL_OOF_FIGURES.json',historical_oof)
        trace(run,'REPORTER','HISTORICAL_OOF_FIGURES','Historical development results; not a validation of the uploaded sample.',{'status':historical_oof['status'],'file_count':len(historical_oof['files'])})
        if cordoba:
            from .p03_inference import render as render_cordoba
            for value in cordoba:
                if value.get('status')!='RESEARCH_PREVIEW_UNVALIDATED':continue
                try:
                    rendered=render_cordoba(value,data['axis'],run/'p03_contributions')
                    for file in rendered['files']:
                        if file['path'].endswith('.png'):figure_index.append(dict(rendered,kind=file['kind'],path='p03_contributions/'+file['path']))
                except (ValueError,OSError,KeyError,ImportError) as exc:figure_index.append({'kind':'CORDOBA_CONTRIBUTION','target':value['target'],'status':'NOT_AVAILABLE','reason':type(exc).__name__+':'+str(exc)[:180]})
        if replay is not None:figure_index.append({'kind':'SEALED_REPLAY_FIGURES','source':'SEALED_REPLAY_EVIDENCE.json','directory':replay['figure_dir'],'scope':replay['scope']})
        if research_preview and shadow is not None:
            from .preview_figures import create as preview_figures
            try:
                preview_index=preview_figures(run,shadow,ROOT/'task_input/references/SPECAGENT_CORN_CONTRIB4_REPLAY_RESULT.zip')
                figure_index.extend(preview_index)
            except (ValueError,OSError,KeyError,ImportError) as exc:
                figure_index.append({'kind':'PREVIEW_CONTRIBUTIONS','status':'NOT_AVAILABLE','reason':type(exc).__name__+':'+str(exc)[:180]})
        v4_archive=ROOT/'task_input/references/SPECAGENT_MAIZE_V4_RESULT.zip'
        if v4_archive.is_file():
            try:
                from .p03_oof import render as render_p03_oof
                for fig in render_p03_oof(v4_archive,run/'p03_oof'):
                    fig['path']='p03_oof/'+fig['files'][0]['path'];figure_index.append(fig)
                trace(run,'CRITIC','P03_OOF_EVIDENCE_CHECK','OOF source hash, sample identities and RMSE recomputed from the fixed-baseline archived predictions; figures describe historical development OOF.',{'scope':'HISTORICAL_DEVELOPMENT_OOF_NOT_NEW_SAMPLE','model_sha256':'NOT_YET_FITTED'})
            except (ValueError,OSError,KeyError,ImportError) as exc:
                figure_index.append({'kind':'HISTORICAL_CORDOBA_OOF','status':'NOT_AVAILABLE','reason':type(exc).__name__+':'+str(exc)[:180]})
        if reason=='CRITIC_REJECTION_LIMIT_ABSTAIN':p03_stop='ABSTAIN_CRITIC_REJECTION'
        elif m5 and m5.get('status')=='RESEARCH_CANDIDATE_PREDICTION':p03_stop='STOP_SUCCESS_RESEARCH_CANDIDATE'
        elif m5 and m5.get('status')=='ABSTAIN':p03_stop='ABSTAIN_M5_CANDIDATE'
        elif len(cordoba)==2 and all(x.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' for x in cordoba):p03_stop='STOP_SUCCESS_RESEARCH_PREVIEW'
        elif any(x.get('reason') in ('ABSTAIN_INPUT_INVALID','AXIS_UNIT_NOT_VERIFIED') for x in cordoba):p03_stop='ABSTAIN_INPUT_INVALID'
        elif any(x.get('reason')=='ABSTAIN_OOD' for x in cordoba):p03_stop='ABSTAIN_OOD'
        elif reason=='MAXIMUM_DECISIONS':p03_stop='STOP_BUDGET_EXHAUSTED'
        elif predictions['targets'] and all(p.get('status')=='REVIEWED_PREDICTION' for p in predictions['targets']):p03_stop='STOP_SUCCESS'
        elif all(x['status']=='ABSTAIN' for x in routing):p03_stop='ABSTAIN_NO_COMPATIBLE_MODEL'
        else:p03_stop='ABSTAIN_INSUFFICIENT_EVIDENCE'
        report={'schema':'CORN_MULTI_AGENT_REPORT_V1','run_id':run.name,'mode':mode,'state':'PAUSED' if reason=='USER_PAUSED' else 'COMPLETE',
                'scope':'UPLOADED_DEVELOPMENT_INNER_ONLY;NO_INDEPENDENT_TEST',
                'diagnosis':diagnosis,'critic':summary,'reviewed_predictions':predictions,'unified_catalog':'UNIFIED_MODEL_CATALOG.json','unified_candidates':unified_candidates,'classification_result':classification_result,'p03_model_routing':routing,'cordoba_preview':cordoba,'m5_candidate':m5,
                'development_shadow':shadow,'sealed_training_replay':replay,
                'scientific_outcome':'RESEARCH_CANDIDATE_PREDICTION' if m5 and m5.get('status')=='RESEARCH_CANDIDATE_PREDICTION' else 'RESEARCH_PREVIEW_UNVALIDATED' if len(cordoba)==2 and all(x.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' for x in cordoba) else 'RESEARCH_PREVIEW_PARTIAL' if any(x.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' for x in cordoba) else 'REVIEWED_PREDICTION_WITH_LIMITS' if any(p['status']=='REVIEWED_PREDICTION' for p in predictions['targets']) else 'INNER_EXPLORATORY_ONLY' if summary['action']=='ACCEPT_EXPLORATORY' else 'ABSTAIN',
                'historical_oil_reference':'HISTORICAL_OIL_REFERENCE.json',
                'figures':figure_index,'historical_oof_figures':historical_oof,
                'stop_reason':reason,'p03_stop_status':p03_stop,'counts':science.counts(run),'elapsed_seconds':time.monotonic()-started,
                'tokens':'UNKNOWN','fee':'UNKNOWN','final_refit':'NOT_PERFORMED','llm_accounting':{'native_decision_attempts':science.counts(run).get('llm_transport_attempts','UNKNOWN'),'m5_orchestrator_attempts':1 if m5_requested else 0,'total_budget':2 if m5_requested else 'SEE_CONFIG','model_calls':'UNKNOWN_UNLESS_PROVIDER_REPORTS'},
                'limitations':['LLM hypotheses are not facts.','No unique chemical assignment or causal proof.',
                  'INNER scores are not independent validation.','Historical Oil evidence does not identify the uploaded sample.',
                  'Target units and dry/wet basis must be independently verified.']}
        from .inference_status import summarize_inference
        report.update(summarize_inference(report))
        trace(run,'REPORTER','WRITE_REPORT','Raw and structured evidence remain in the run directory.',{'stop_reason':reason,'state':report['state']})
        from .spectrum_report import render as render_spectrum_report
        (run/'SPECAGENT_SPECTRUM_ANALYSIS_REPORT.md').write_text(render_spectrum_report(report),encoding='utf-8')
        write(run/'MULTI_AGENT_REPORT.json',report)
        (run/'MULTI_AGENT_REPORT.md').write_text('# Corn multi-agent report\n\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        export_trace(run)
        return report
    except BaseException as exc:
        if run is not None:
            if isinstance(exc,ValueError) and str(exc) in ('SPECTRUM_OR_AXIS_MISSING','INVALID_SPECTRAL_AXIS','SPECTRUM_MISSING_OR_NONFINITE','CONSTANT_SPECTRUM'):
                report={'schema':'CORN_MULTI_AGENT_REPORT_V1','run_id':run.name,'mode':mode,'state':'COMPLETE','scope':'RESEARCH_PREVIEW_UNVALIDATED','scientific_outcome':'ABSTAIN','stop_reason':'ABSTAIN_INPUT_INVALID','p03_stop_status':'ABSTAIN_INPUT_INVALID','reason':str(exc),'cordoba_preview':[],'figures':[],'counts':science.counts(run)}
                from .inference_status import summarize_inference
                report.update(summarize_inference(report))
                trace(run,'CRITIC','ABSTAIN_INPUT_INVALID','Input diagnosis failed; no prediction is accepted.',{'reason':str(exc)})
                trace(run,'REPORTER','WRITE_REPORT','Input-invalid outcome is retained without invented results.',{'stop_reason':'ABSTAIN_INPUT_INVALID'})
                write(run/'MULTI_AGENT_REPORT.json',report);write(run/'STATUS.json',{'state':'COMPLETE','reason':'ABSTAIN_INPUT_INVALID','counts':science.counts(run)});export_trace(run)
                return report
            write(run/'STATUS.json',{'state':'BLOCKED','error_class':type(exc).__name__,'reason':str(exc)[:300],'no_auto_retry':True})
            trace(run,'CRITIC','ABSTAIN','Error or unknown interruption: preserve native evidence and do not automatically retry.',{'error_class':type(exc).__name__,'reason':str(exc)[:300]})
            export_trace(run)
        raise
    finally:
        lock.close()
        if run is not None:(run/'WORKER.lock').unlink(missing_ok=True)
        global_lock.unlink(missing_ok=True)
