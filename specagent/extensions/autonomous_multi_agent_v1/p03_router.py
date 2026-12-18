"""P03.1 candidate routing: a profile is not authenticated source identity."""
import json,math
from pathlib import Path

def routes(axis,spectrum,identity,registry=None):
    records=(registry or json.loads((Path(__file__).resolve().parents[2]/'research_preview_models.json').read_text(encoding='utf-8')))['records']
    try:valid=(len(axis)==700 and len(spectrum)==700 and all(math.isfinite(float(v)) for v in list(axis)+list(spectrum)) and all(float(x)==1100+2*i for i,x in enumerate(axis)))
    except (TypeError,ValueError):valid=False
    identity=identity if isinstance(identity,dict) else {};out=[]
    for r in records:
        issues=[]
        if not valid:issues.append('INPUT_AXIS_OR_VALUES_INVALID')
        if r.get('source_dataset')=='CORDOBA_141':
            if identity.get('instrument') in ('M5','MP5','MP6'):issues.append('DECLARED_INSTRUMENT_INCOMPATIBLE')
            if identity.get('axis_unit')!='nm':issues.append('AXIS_UNIT_NOT_VERIFIED')
            if r.get('representation')!='PROBABLE_ABSORBANCE_LIKE_AS_STORED_NOT_VERIFIED':issues.append('MODEL_REPRESENTATION_UNSUPPORTED')
            if r.get('deployment_status')!='REVIEWED_RESEARCH_PREVIEW':issues.append('RESEARCH_MODEL_NOT_REVIEWED')
            if r.get('model_sha256') in (None,'UNKNOWN','NOT_YET_FITTED') or r.get('preprocessing_sha256') in (None,'UNKNOWN','NOT_YET_FITTED'):issues.append('MODEL_ASSET_UNAVAILABLE')
            status='ABSTAIN' if issues else 'PROFILE_SCREEN_REQUIRED'
        else:
            issues.append('CARGILL_TRAINING_REPLAY_ONLY');status='ABSTAIN'
        out.append({'target':r.get('target'),'source_dataset':r.get('source_dataset'),'status':status,'issues':issues,'source_identity':identity.get('status','UNKNOWN'),'physical_source_authenticated':False})
    return out
