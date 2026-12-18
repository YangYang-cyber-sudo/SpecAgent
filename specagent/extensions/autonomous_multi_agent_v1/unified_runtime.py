"""Controlled dispatch to existing adapters, with auditable normalized receipts."""
import copy

def normalize(target,raw,model_id,route):
    raw=copy.deepcopy(raw);result=dict(raw)
    result['target']=target;result['status']=raw.get('status','ABSTAIN')
    result['prediction']=raw.get('prediction',raw.get('raw_prediction'))
    result['model_id']=model_id;result['model_sha256']=raw.get('model_sha256','UNKNOWN')
    result['preprocessing']=raw.get('preprocessing',raw.get('preprocessing_candidate','UNKNOWN'))
    result['applicability']=raw.get('ood',raw.get('compatibility',{'status':'UNKNOWN'}))
    result['critic_review']=raw.get('critic_review',raw.get('critic_check',{'status':'NOT_RUN'}))
    result['receipt']={'adapter_output':raw,'route':copy.deepcopy(route)}
    result['abstain_reason']=raw.get('reason') if result['status'] in ('ABSTAIN','BLOCKED') else None
    return result

def invoke(kind, *, target, X, axis, metadata=None, registry=None, asset_root=None,
           raw=None, target_archive=None, protein_archive=None, research_preview=False,
           sample_id=None, source_declaration=None, routes=None):
    meta=metadata or {};names={'CORDOBA':'CORDOBA_141/'+str(target),'M5_CANDIDATE':'CARGILL_CORN_M5/moisture_SG0_PLSR20','M5_SHADOW':'CARGILL_CORN_M5/'+str(target),'CORDOBA_CLASSIFIER':'CORDOBA/cereal_classifier'}
    model_id=names.get(kind,'UNKNOWN');matches=[r for r in (routes or []) if r.get('name')==model_id]
    if len(matches)!=1:return normalize(target,{'status':'ABSTAIN','reason':'ROUTE_MISSING_OR_AMBIGUOUS','model_predict_called':False},model_id,{'status':'ABSTAIN'})
    route=matches[0];status=route.get('status','UNKNOWN')
    if not status.startswith('PENDING_'):return normalize(target,{'status':'ABSTAIN','reason':status,'model_predict_called':False},model_id,route)
    if kind=='CORDOBA':
        if target not in ('Moisture','Protein_RAW'):return normalize(target,{'status':'ABSTAIN','reason':'NO_COMPATIBLE_SAVED_MODEL','model_predict_called':False},model_id,route)
        from .p03_inference import infer
        result=infer(target,X,axis,meta,registry,asset_root)
    elif kind=='M5_CANDIDATE':
        if target!='moisture':return normalize(target,{'status':'ABSTAIN','reason':'NO_COMPATIBLE_REVIEWED_MODEL','model_predict_called':False},model_id,route)
        from .m5_candidate import predict_moisture
        result=predict_moisture(raw,meta.get('axis_unit'),meta.get('representation'),X,axis,source_declaration)
    elif kind=='M5_SHADOW':
        if not target_archive or not protein_archive:return normalize(target,{'status':'ABSTAIN','reason':'MODEL_ARCHIVE_UNAVAILABLE','model_predict_called':False},model_id,route)
        if research_preview:
            from .research_preview import predict
            result=predict(target,X,axis,sample_id,target_archive,protein_archive,instrument=meta.get('instrument'),axis_unit=meta.get('axis_unit'))
        else:
            from .shadow_models import predict_shadow
            result=predict_shadow(target,X,axis,target_archive,protein_archive,allow_shadow=True,sample_id=sample_id)
    elif kind=='CORDOBA_CLASSIFIER':
        from .cereal_classifier import infer
        result=infer(X,axis,meta,asset_root)
    else:return normalize(target,{'status':'ABSTAIN','reason':'NO_COMPATIBLE_SAVED_MODEL','model_predict_called':False},model_id,route)
    return normalize(target,result,model_id,route)

def after_critic(result):
    """Fail closed on rejected or absent review; raw adapter output stays in receipt."""
    receipt=(result.get('receipt') or {}).get('adapter_output') or {}
    checks=[]
    for key in ('critic_review','critic_check','p03_critic_review'):
        check=result.get(key)
        # normalize() creates a NOT_RUN placeholder when no adapter review exists.
        if key=='critic_review' and check=={'status':'NOT_RUN'} and key not in receipt and result.get('critic_check') is not None:
            continue
        if check is not None: checks.append(check)
    def rejected(c):
        return isinstance(c,dict) and (c.get('accepted') is False or str(c.get('status','')).upper() in ('REJECTED','REJECT','FAIL','FAILED','ABSTAIN','BLOCKED','ERROR'))
    def accepted(c):
        return isinstance(c,dict) and (c.get('accepted') is True or str(c.get('status','')).upper() in ('PASS','PASSED','ACCEPTED','APPROVED'))
    denied=any(rejected(c) for c in checks)
    reviewed=any(accepted(c) for c in checks) and all(accepted(c) or (isinstance(c,dict) and str(c.get('status','')).upper()=='CHECKED') for c in checks)
    previously_blocked=result.get('status') in ('ABSTAIN','BLOCKED')
    if denied or not reviewed or previously_blocked:
        result['status']='ABSTAIN'
        reason=result.get('reason','ABSTAIN') if previously_blocked else ('CRITIC_REJECTED' if denied else 'CRITIC_NOT_RUN_OR_UNCONFIRMED')
        result['reason']=reason;result['abstain_reason']=reason
        for key in ('prediction','raw_prediction','predicted_class','class_probabilities','contribution'):result.pop(key,None)
        result['viewer_prediction_allowed']=False
    else:
        result['viewer_prediction_allowed']=True
    return result

def public_view(result):
    """Remove private raw receipt for non-approved outputs; caller stores it separately."""
    value=copy.deepcopy(result)
    if not value.get('viewer_prediction_allowed',False):
        for key in ('prediction','raw_prediction','predicted_class','class_probabilities','contribution'):value.pop(key,None)
        receipt=value.get('receipt')
        if isinstance(receipt,dict) and 'adapter_output' in receipt:
            receipt['adapter_output']={'status':'WITHHELD_PRIVATE_AUDIT'}
    return value


def preserve_private(run,name,result):
    """Store full adapter receipt outside the exposed artifact namespace."""
    import json
    from pathlib import Path
    folder=Path(run)/'_private_model_receipts';folder.mkdir(exist_ok=True)
    if not str(name).replace('_','').isalnum():raise ValueError('PRIVATE_RECEIPT_NAME_INVALID')
    (folder/(name+'.json')).write_text(json.dumps(result.get('receipt',{}),ensure_ascii=False,indent=2),encoding='utf-8')
