"""Bounded material discovery; no numerical inference or inferred material identity."""
from .corn_science import literature
CATALOG={
 'CORN':dict(material='Corn',spectrum='NIR',candidate_properties=['moisture','oil','protein','starch'],source='EVRI_CORN',label_unit='SOURCE_NATIVE_REFERENCE_VALUE; basis unknown',instrument='M5/MP5/MP6 only when independently bound',validated_models=[]),
 'TECATOR':dict(material='Tecator meat',spectrum='NIR',candidate_properties=['fat'],source='ARCHIVED_TECATOR_TASK',label_unit='SOURCE_NATIVE_REFERENCE_VALUE; verify dataset definition',instrument='unverified',validated_models=[]),
 'OSSL':dict(material='soil',spectrum='NIR',candidate_properties=['clay'],source='ARCHIVED_OSSL_CLAY_TASK',label_unit='SOURCE_NATIVE_REFERENCE_VALUE; verify dataset definition',instrument='unverified',validated_models=[]),
}

def discover(material,unit='UNKNOWN'):
 if not isinstance(material,str) or not isinstance(unit,str):raise ValueError('NIR_DISCOVERY_FIELDS')
 key=material.strip().upper();row=CATALOG.get(key)
 if not row:return dict(material='UNKNOWN_MATERIAL',candidate_properties=[],bands=[],validated_models=[],message='材料未知；不推断成分，也不提供定量预测。')
 data=dict(row)
 from .common import ROOT,read
 data['validated_models']=[]
 for e in read(ROOT/'nir_science/validated_models.json').get('models',[]):
  if e.get('material')==key:
   try:
    item=approved_model(e['run_id'],key);data['validated_models'].append({k:item[k] for k in ('run_id','target','unit')})
   except (ValueError,KeyError,OSError):pass
 data['bands']=[] # Declared units alone never verify an nm-to-channel mapping.
 data['band_status']='AXIS_BINDING_REQUIRED_FOR_NM_INTERVALS'
 data.update(material_key=key,axis_unit=unit,axis_mapping='UNVERIFIED_UNTIL_BOUND',prediction='AVAILABLE_WITH_EXACT_COMPATIBILITY_CHECK' if data['validated_models'] else 'NO_COMPATIBLE_VALIDATED_MODEL',supervised_metrics='NOT_AVAILABLE_FOR_UNLABELED_DATA')
 return data


def approved_model(run_id,material,root=None):
    # This controlled local registry starts empty; it cannot be supplied through the web API.
    from .common import ROOT,STORE,read,key,within,sha
    root=STORE if root is None else root
    reg=read(ROOT/'nir_science/validated_models.json')
    if reg.get('schema')!='REVIEWED_NIR_MODELS_V1':raise ValueError('NIR_VALIDATED_MODEL_REGISTRY_INVALID')
    entries=[x for x in reg['models'] if x.get('run_id')==run_id and x.get('material')==material]
    if len(entries)!=1:raise ValueError('NIR_NO_REVIEWED_VALIDATED_MODEL')
    e=entries[0]
    if set(e)!={'run_id','material','target','unit','model_sha256','validation_path','validation_sha256'}:raise ValueError('NIR_MODEL_REGISTRY_ENTRY_INVALID')
    run=within(root/'runs'/key(run_id),root/'runs');vpath=within(run/e['validation_path'],run)
    if sha(vpath)!=e['validation_sha256']:raise ValueError('NIR_VALIDATION_EVIDENCE_DRIFT')
    proof=read(vpath);binding=read(run/'native/MODEL_BINDING.json')
    if proof.get('status')!='VERIFIED' or proof.get('scope') not in ('INDEPENDENT_OUTER','INDEPENDENT_EXTERNAL_TEST') or proof.get('model_sha256')!=e['model_sha256'] or proof.get('target')!=e['target'] or proof.get('unit')!=e['unit'] or binding.get('sha256')!=e['model_sha256']:
        raise ValueError('NIR_INDEPENDENT_VALIDATION_REQUIRED')
    model=within(binding['path'],run/'native')
    if sha(model)!=e['model_sha256']:raise ValueError('NIR_MODEL_DRIFT')
    return e
