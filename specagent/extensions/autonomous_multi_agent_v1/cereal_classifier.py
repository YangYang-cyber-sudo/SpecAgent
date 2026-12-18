"""Hash-bound research-only classifier. Input identity is never inferred from spectra."""
import hashlib,json
from pathlib import Path
import numpy as np

def _sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reviewed_input_identity(dataset_id,meta,axis):
 """Read an existing server-side reviewed source record, never upload claims."""
 from webapp.common import ROOT,key,read,sha,within,digest
 root=ROOT/'nir_science';p=root/'input_identity_cordoba'/(key(dataset_id)+'.json')
 if not p.is_file():return None
 v=read(within(p,root))
 if v.get('status')!='VERIFIED' or not v.get('reviewer') or v.get('dataset_id')!=dataset_id or v.get('packet_sha256')!=meta.get('packet_sha256') or v.get('source_sha256')!=meta.get('source_sha256') or v.get('axis_sha256')!=digest(list(axis)) or v.get('instrument')!='FOSS_NIRSystem5000' or v.get('representation')!='AS_STORED_EXPORT_UNVERIFIED' or v.get('representation_compatibility')!='INDEPENDENTLY_VERIFIED':raise ValueError('CORDOBA_INPUT_IDENTITY_INVALID')
 evidence=within(ROOT/v.get('evidence_path',''),root)
 if not v.get('evidence_sha256') or sha(evidence)!=v['evidence_sha256']:raise ValueError('CORDOBA_INPUT_EVIDENCE_DRIFT')
 if meta.get('diagnostic',{}).get('axis_unit')!='nm' or meta.get('corn',{}).get('instruments')!=['FOSS_NIRSYSTEM5000']:raise ValueError('CORDOBA_INPUT_DECLARATION_MISMATCH')
 return {'source_identity_status':'INDEPENDENTLY_VERIFIED','source_dataset':'CORDOBA','instrument':'FOSS_NIRSystem5000','axis_unit':'nm','representation':'AS_STORED_EXPORT_UNVERIFIED','representation_compatibility':'INDEPENDENTLY_VERIFIED'}

def infer(X,axis,meta,root):
 result={'status':'ABSTAIN','model_predict_called':False,'scope':'RESEARCH_PREVIEW_DOMAIN_LIMITED'}
 try:
  if not isinstance(meta,dict) or meta.get('source_identity_status')!='INDEPENDENTLY_VERIFIED' or meta.get('source_dataset')!='CORDOBA':raise ValueError('CORDOBA_SOURCE_NOT_INDEPENDENTLY_VERIFIED')
  if meta.get('instrument')!='FOSS_NIRSystem5000' or meta.get('axis_unit')!='nm' or meta.get('representation')!='AS_STORED_EXPORT_UNVERIFIED' or meta.get('representation_compatibility')!='INDEPENDENTLY_VERIFIED':raise ValueError('INSTRUMENT_OR_REPRESENTATION_UNVERIFIED')
  x=np.asarray(X,float);axis=np.asarray(axis,float)
  if x.shape!=(1,700) or axis.shape!=(700,) or not np.isfinite(x).all() or not np.array_equal(axis,np.arange(1100.,2500.,2.)):raise ValueError('INPUT_AXIS_OR_VALUE_INVALID')
  folder=(Path(root).resolve()/'task_input/references/CORDOBA_CEREAL_CLASSIFIER').resolve();base=Path(root).resolve()
  if base not in folder.parents:raise ValueError('ASSET_PATH_INVALID')
  review=json.loads((folder/'CLASSIFIER_REVIEW.json').read_text(encoding='utf8'))
  metadata=folder/'cereal_classifier_metadata.json';model=folder/'cereal_classifier.joblib';reference=folder/'training_spectra.npy'
  if review.get('status')!='REVIEWED_RESEARCH_PREVIEW' or not review.get('reviewer') or review.get('metadata_sha256')!=_sha(metadata):raise ValueError('CLASSIFIER_REVIEW_REQUIRED')
  info=json.loads(metadata.read_text(encoding='utf8'))
  if info.get('schema')!='CORDOBA_CEREAL_CLASSIFIER_V1' or info.get('independent_validation') is not False or info.get('instrument')!='FOSS_NIRSystem5000' or info.get('model_sha256')!=_sha(model) or info.get('training_spectra_sha256')!=_sha(reference):raise ValueError('CLASSIFIER_ASSET_BINDING_INVALID')
  ref=np.load(reference,allow_pickle=False)
  if ref.shape!=(468,700) or not np.isfinite(ref).all():raise ValueError('CLASSIFIER_REFERENCE_INVALID')
  from webapp.corn_applicability import screen
  raw=screen(x,reference=ref,reference_metadata={'reference':'CORDOBA_CEREAL_468_TRAINING_SPECTRA','source_sha256':info['training_spectra_sha256']})
  if raw['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('ABSTAIN_OOD')
  from webapp.reviewed_handoff import require_approved_runtime
  require_approved_runtime()
  import joblib
  pipe=joblib.load(model);z=lambda a:pipe.named_steps['scale'].transform(pipe.named_steps['spectral'].transform(a))
  ood=screen(x,reference=ref,reference_metadata={'reference':'CORDOBA_CEREAL_468_TRAINING_SPECTRA','source_sha256':info['training_spectra_sha256']},preprocessed_pair=(z(ref),z(x)))
  if ood['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('ABSTAIN_OOD')
  # A record overlap is replay, never a new independent prediction.
  replay=bool(np.any(np.all(ref==x[0],axis=1)))
  pred=pipe.predict(x);label=str(pred[0])
  if label not in ('barley','maize','wheat'):raise ValueError('PREDICTED_CLASS_INVALID')
  probabilities=None
  if hasattr(pipe,'predict_proba'):
   values=np.asarray(pipe.predict_proba(x),float)
   if values.shape!=(1,3) or not np.isfinite(values).all() or np.any(values<0) or not np.isclose(values.sum(),1):raise ValueError('INVALID_PROBABILITIES')
   probabilities={str(k):float(v) for k,v in zip(pipe.classes_,values[0])}
  result.update(status='TRAINING_REPLAY_ONLY' if replay else 'RESEARCH_PREVIEW_UNVALIDATED',prediction=label,predicted_class=label,class_probabilities=probabilities,model_predict_called=True,model_sha256=info['model_sha256'],preprocessing=info['chosen_parameters'],source_domain='CORDOBA',compatibility_status='INDEPENDENTLY_VERIFIED',ood=ood,training_replay_only=replay,independent_validation=False,receipt={'model_sha256':info['model_sha256'],'reference_sha256':info['training_spectra_sha256'],'input_sha256':hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()})
 except Exception as exc:result.update(reason=str(exc)[:200],error_class=type(exc).__name__)
 return result

def review(result):
 good=(result.get('status')=='RESEARCH_PREVIEW_UNVALIDATED' and result.get('model_predict_called') is True and result.get('prediction') in ('maize','barley','wheat') and result.get('compatibility_status')=='INDEPENDENTLY_VERIFIED' and result.get('ood',{}).get('status')=='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS' and result.get('independent_validation') is False)
 return {'accepted':good,'status':'PASS' if good else 'REJECTED','scope':'DETERMINISTIC_RESEARCH_PREVIEW_CHECK'}
