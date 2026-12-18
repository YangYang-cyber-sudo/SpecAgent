"""Read-only index of existing adapters. This never deserializes a model."""
from pathlib import Path
import hashlib
import math

def inventory(registry,root):
    records=[]
    for r in registry.get('records',[]):
        source=r.get('source_dataset','UNKNOWN'); target=r.get('target','UNKNOWN')
        if source not in ('CARGILL_CORN_M5','CORDOBA_141'):continue
        records.append({'name':str(source)+'/'+str(target),'dataset':source,'material':'CORN','task':'REGRESSION','target':target,
         'channels':r.get('spectral_axis',{}).get('channels','UNKNOWN'),'spectral_axis':r.get('spectral_axis','UNKNOWN'),
         'instrument':r.get('instrument','UNKNOWN'),'representation':r.get('input_representation_status',r.get('representation','UNKNOWN')),
         'preprocessing':r.get('preprocessing',r.get('configuration','UNKNOWN')),'unit':r.get('unit','UNKNOWN'),
         'basis':r.get('dry_wet_basis','UNKNOWN'),'validation_scope':r.get('validation_scope','UNKNOWN'),
         'metrics':r.get('oof_metrics','UNKNOWN'),'model_path':r.get('model_path','UNKNOWN'),
         'model_sha256':r.get('model_sha256','UNKNOWN'),'eligibility':r.get('deployment_status','UNKNOWN')})
    p=Path(root)/'extensions/autonomous_multi_agent_v1/m5_moisture_assets/moisture_candidate.joblib'
    digest=hashlib.sha256(p.read_bytes()).hexdigest().upper() if p.is_file() else 'UNKNOWN'
    records.append({'name':'CARGILL_CORN_M5/moisture_SG0_PLSR20','dataset':'CARGILL_CORN_M5','material':'CORN','task':'REGRESSION','target':'moisture','channels':700,'spectral_axis':{'start_nm':1100,'end_nm':2498,'step_nm':2,'channels':700},'instrument':'M5','representation':'UNKNOWN_AS_STORED','preprocessing':'SG0_EMBEDDED_PLSR20','unit':'UNKNOWN','basis':'UNKNOWN','validation_scope':'DEVELOPMENT_AND_RETROSPECTIVE_NOT_BLIND','metrics':'SEE_MODEL_RECEIPT','model_path':str(p.relative_to(root)),'model_sha256':digest,'eligibility':'RESEARCH_CANDIDATE' if digest=='FB1E0FDE970BBEFDC2A8C4AB4148F82E1864237C8387FEEBFC3162EC3859A411' else 'ABSTAIN_ASSET_MISSING_OR_SHA_MISMATCH'})
    classifier={'name':'CORDOBA/cereal_classifier','dataset':'CORDOBA_141','material':'UNKNOWN','task':'CLASSIFICATION','target':'maize_barley_wheat','channels':700,'spectral_axis':{'start_nm':1100,'end_nm':2498,'step_nm':2,'channels':700},'instrument':'FOSS_NIRSystem5000','representation':'AS_STORED_EXPORT_UNVERIFIED','preprocessing':'UNKNOWN','unit':'NOT_APPLICABLE','basis':'NOT_APPLICABLE','validation_scope':'HISTORICAL_OOF_ONLY','metrics':'HISTORICAL_OOF_ONLY','model_path':'UNKNOWN','model_sha256':'UNKNOWN','eligibility':'ABSTAIN_NO_FINAL_MODEL'}
    folder=Path(root)/'task_input/references/CORDOBA_CEREAL_CLASSIFIER'
    try:
        import json
        review=json.loads((folder/'CLASSIFIER_REVIEW.json').read_text(encoding='utf8'));meta_path=folder/'cereal_classifier_metadata.json';meta=json.loads(meta_path.read_text(encoding='utf8'));model=folder/'cereal_classifier.joblib'
        if review.get('status')=='REVIEWED_RESEARCH_PREVIEW' and review.get('reviewer') and review.get('metadata_sha256')==hashlib.sha256(meta_path.read_bytes()).hexdigest() and meta.get('schema')=='CORDOBA_CEREAL_CLASSIFIER_V1' and meta.get('model_sha256')==hashlib.sha256(model.read_bytes()).hexdigest():
            classifier.update(model_path=str(model.relative_to(root)),model_sha256=meta['model_sha256'],preprocessing=meta['chosen_parameters'],validation_scope=meta['validation_scope'],eligibility='RESEARCH_PREVIEW_DOMAIN_LIMITED')
    except (OSError,ValueError,KeyError,TypeError):pass
    records.append(classifier)
    return {'scope':'RESEARCH_CATALOG_NOT_APPROVAL','records':records}

def candidate_routes(axis,spectrum,instrument,catalog):
    try:
        x=[float(v) for v in spectrum];w=[float(v) for v in axis]
        valid=len(x)==700 and len(w)==700 and all(math.isfinite(v) for v in x+w) and w==list(range(1100,2500,2)) and max(x)>min(x)
    except (TypeError,ValueError):valid=False
    ret=[]
    for r in catalog['records']:
        if not valid:status='ABSTAIN_INPUT_INVALID'
        elif r['eligibility'].startswith('ABSTAIN'):status=r['eligibility']
        elif r['eligibility']=='TRAINING_REPLAY_ONLY':status='PENDING_REPLAY_ADAPTER_CHECKS'
        elif instrument in (None,'UNKNOWN',''):status='PENDING_ADAPTER_INSTRUMENT_UNVERIFIED'
        elif r['instrument'] in (None,'UNKNOWN',''):status='PENDING_ADAPTER_MODEL_INSTRUMENT_UNVERIFIED'
        elif str(instrument).casefold()!=str(r['instrument']).casefold():status='ABSTAIN_INSTRUMENT_MISMATCH'
        else:status='PENDING_EXISTING_ADAPTER_CHECKS'
        ret.append({'name':r['name'],'target':r['target'],'dataset':r['dataset'],'instrument_declared':instrument or 'UNKNOWN','model_instrument':r['instrument'],'compatibility':'NOT_VERIFIED','status':status,'limitation':'Mere instrument declaration and axis match do not prove physical compatibility or authorize prediction.'})
    return ret
