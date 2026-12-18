"""Target-specific reviewed Corn models; no automatic registration or arbitrary paths."""
import csv,hashlib,io,zipfile
import numpy as np
from .common import ROOT,STORE,read,sha,within,boot_engine,digest
from .reviewed_handoff import require_approved_runtime
from .handoff_audit import audit
from .pilot_evidence import inspect,EXPECTED
from .corn_axis import ARCHIVE_SHA,CSV_SHA
from .intake import load_dataset
TARGETS=('moisture','oil','starch')

def approved(target,root=STORE,registry=None):
 if target not in TARGETS:raise ValueError('MODEL_TARGET_INVALID')
 if registry is None:registry=read(ROOT/'nir_science/validated_models.json')
 if registry.get('schema')!='REVIEWED_NIR_MODELS_V1':raise ValueError('REGISTRY_INVALID')
 items=[e for e in registry.get('models',[]) if e.get('kind')=='REVIEWED_CORN_TARGET_V1' and e.get('target')==target]
 if len(items)!=1:raise ValueError('NO_REVIEWED_MODEL')
 e=items[0]
 if set(e)!={'kind','target','model_sha256','binding_path','binding_sha256','review_path','review_sha256'}:raise ValueError('MODEL_REGISTRY_SCHEMA')
 review=within(ROOT/e['review_path'],ROOT/'nir_science')
 if sha(review)!=e['review_sha256']:raise ValueError('REVIEW_DRIFT')
 p=read(review)
 if p.get('status')!='APPROVED' or p.get('target')!=target or p.get('model_sha256')!=e['model_sha256'] or p.get('instrument')!='M5' or p.get('validation_scope') not in ('INDEPENDENT_OUTER','INDEPENDENT_EXTERNAL_TEST') or p.get('reference_basis')!='SOURCE_NATIVE_REFERENCE_VALUE' or p.get('spectral_representation') not in ('ABSORBANCE','REFLECTANCE') or not p.get('reviewer') or not p.get('applicability'):raise ValueError('REVIEW_INCOMPLETE')
 for field in ('representation_evidence','validation_receipt'):
  file=within(ROOT/p.get(field+'_path',''),ROOT/'nir_science')
  if not p.get(field+'_sha256') or sha(file)!=p[field+'_sha256']:raise ValueError('REVIEW_EVIDENCE_DRIFT')
  if field=='validation_receipt':
   v=read(file)
   if v.get('status')!='VERIFIED' or v.get('scope')!=p['validation_scope'] or v.get('model_sha256')!=e['model_sha256'] or v.get('target')!=target or 'M5' not in v.get('approved_instruments',[]):raise ValueError('INDEPENDENT_VALIDATION_REQUIRED')
 binding_path=within(root/e['binding_path'],root/'target_pilots')
 if binding_path.name!='MODEL_BINDING.json' or sha(binding_path)!=e['binding_sha256']:raise ValueError('BINDING_DRIFT')
 b=read(binding_path);historical=inspect();best=historical['targets'][target]['best']['candidate'];ids=audit('corn_m5_protein__frz_v283_outer_f0')['training_ids']
 if b.get('schema')!='CORN_FINAL_REFIT_DEVELOPMENT_V2' or b.get('target')!=target or b.get('candidate')!=best or b.get('source_archive_sha256')!=EXPECTED or b.get('training_source_sha256')!=CSV_SHA or b.get('fold_sha256')!=historical['fold_sha256'] or b.get('training_ids_sha256')!=digest(ids) or b.get('model_sha256')!=e['model_sha256'] or b.get('actual_estimator_fits')!=1:raise ValueError('MODEL_TRAIN_BINDING_INVALID')
 modelpath=within(binding_path.parent/'selected_model.joblib',root/'target_pilots')
 if sha(modelpath)!=e['model_sha256']:raise ValueError('MODEL_DRIFT')
 return p,b,modelpath,ids

def load_approved_model(binding,modelpath,ids):
 require_approved_runtime();boot_engine()
 from study_runtime.baselines import RegisteredBaselineRegressor
 import joblib
 model=joblib.load(modelpath)
 if type(model) is not RegisteredBaselineRegressor or model.candidate!=binding['candidate'] or model.training_ids!=ids or model.metadata()!=binding['model_metadata'] or not np.array_equal(np.asarray(model.axis,float),np.arange(1100.,2500.,2.)) or list(model.channel_ids)!=['nm_'+str(float(x)) for x in np.arange(1100.,2500.,2.)] or not all(hasattr(model,k) for k in ('prep','x_scaler','y_scaler','model')):raise ValueError('MODEL_OBJECT_IDENTITY')
 return model

def predict(target,dataset_id,root=STORE,with_model=False):
 from .corn_applicability import output_screen
 output_screen([0.0],target,require_verified=True)
 proof,b,modelpath,ids=approved(target,root);data,meta=load_dataset(dataset_id,root);src=meta.get('chat_upload',{})
 if meta['diagnostic']['target_available']:raise ValueError('QUERY_MUST_BE_UNLABELED')
 if src.get('instrument_declared')!='M5':raise ValueError('M5_INSTRUMENT_REQUIRED')
 if src.get('representation')!=proof['spectral_representation']:raise ValueError('SPECTRAL_REPRESENTATION_MISMATCH_OR_UNKNOWN')
 if meta['diagnostic']['axis_unit']!='nm' or not np.array_equal(data['axis'],np.arange(1100.,2500.,2.)):raise ValueError('WAVELENGTH_AXIS_OR_ORDER_MISMATCH')
 from .corn_applicability import screen,output_screen,input_identity
 input_identity(dataset_id,meta)
 applicability=screen(data['X'])
 if applicability['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('STATISTICAL_OUT_OF_DOMAIN')
 if set(data['group_ids'].tolist())&set(ids):raise ValueError('QUERY_TRAIN_ENTITY_OVERLAP')
 from .corn_applicability import training_spectra
 reference,reference_ids=training_spectra()
 if reference_ids!=ids:raise ValueError('TRAINING_SOURCE_IDENTITY_MISMATCH')
 if any(np.array_equal(q,row) for q in data['X'] for row in reference):raise ValueError('QUERY_TRAIN_EXACT_DUPLICATE')
 model=load_approved_model(b,modelpath,ids)
 values=np.asarray(model.predict(data['X']),float).reshape(-1)
 if len(values)!=len(data['X']) or not np.isfinite(values).all():raise ValueError('PREDICTION_INVALID')
 output_screen(values,target,require_verified=True)
 result=dict(target=target,unit='SOURCE_NATIVE_REFERENCE_VALUE',basis='dry/wet basis unverified',model_sha256=b['model_sha256'],candidate_id=b['candidate']['candidate_id'],validation_scope=proof['validation_scope'],input_dataset_id=dataset_id,query_sha256=meta['packet_sha256'],predictions=[dict(sample_id=i,y_pred=float(v)) for i,v in zip(data['sample_ids'].tolist(),values)],metrics='NOT_AVAILABLE_FOR_UNLABELLED_SAMPLE',independence='UNPROVEN_FOR_UNKNOWN_PHYSICAL_SAMPLE',new_fits=0)
 result['applicability']=applicability
 return (result,model) if with_model else result
