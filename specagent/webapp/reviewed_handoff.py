"""Reviewed frozen handoff adapter. No arbitrary model uploads or implicit registration."""
import io,json,sys,hashlib
import numpy as np
from .common import ROOT,STORE,read,sha,verify_engine,boot_engine,within
from .handoff_audit import audit,read_archive
from .intake import load_dataset

ALIAS='corn_m5_protein__frz_v283_outer_f0'
PYTHON_SHA='3D456D297B702CEDFABA9E566885AC9CFB8A94AD652B24713C186D452BC8B242'
def require_approved_runtime():
 if tuple(sys.version_info[:3])!=(3,10,20) or sha(sys.executable)!=PYTHON_SHA:raise ValueError('APPROVED_PYTHON_31020_REQUIRED')
 from importlib import metadata
 for name,version in (('numpy','2.1.3'),('scipy','1.14.1'),('scikit-learn','1.7.2'),('joblib','1.5.3')):
  if metadata.version(name)!=version:raise ValueError('APPROVED_DEPENDENCY_VERSION_MISMATCH:'+name)
 verify_engine()

def approved_review(registry=None):
 if registry is None:registry=read(ROOT/'nir_science/validated_models.json')
 if registry.get('schema')!='REVIEWED_NIR_MODELS_V1':raise ValueError('REGISTRY_INVALID')
 rows=[r for r in registry.get('models',[]) if r.get('kind')=='REVIEWED_HANDOFF_V1' and r.get('alias')==ALIAS]
 if len(rows)!=1:raise ValueError('NO_REVIEWED_MODEL')
 e=rows[0]
 if set(e)!={'kind','alias','model_sha256','review_path','review_sha256'}:raise ValueError('MODEL_REGISTRY_SCHEMA')
 review=within(ROOT/e['review_path'],ROOT/'nir_science')
 if sha(review)!=e['review_sha256']:raise ValueError('MODEL_REVIEW_DRIFT')
 proof=read(review);a=audit(ALIAS)
 if e['model_sha256']!=a['model_sha256'] or proof.get('model_sha256')!=a['model_sha256'] or proof.get('status')!='APPROVED' or proof.get('target')!='protein' or proof.get('instrument')!='M5' or proof.get('validation_scope') not in ('INDEPENDENT_OUTER','INDEPENDENT_EXTERNAL_TEST'):raise ValueError('MODEL_REVIEW_NOT_APPROVED')
 if proof.get('reference_basis')!='SOURCE_NATIVE_REFERENCE_VALUE' or proof.get('spectral_representation') not in ('ABSORBANCE','REFLECTANCE') or not proof.get('representation_evidence') or not proof.get('reviewer') or not proof.get('applicability'):
  raise ValueError('MODEL_REVIEW_INPUT_PROVENANCE_INCOMPLETE')
 representation_evidence=within(ROOT/proof.get('representation_evidence',''),ROOT/'nir_science')
 if not proof.get('representation_evidence_sha256') or sha(representation_evidence)!=proof['representation_evidence_sha256']:raise ValueError('REPRESENTATION_EVIDENCE_DRIFT')
 evidence=within(ROOT/proof.get('validation_receipt_path',''),ROOT/'nir_science')
 if not proof.get('validation_receipt_sha256') or sha(evidence)!=proof['validation_receipt_sha256']:raise ValueError('INDEPENDENT_VALIDATION_EVIDENCE_DRIFT')
 receipt=read(evidence)
 if receipt.get('status')!='VERIFIED' or receipt.get('scope')!=proof['validation_scope'] or receipt.get('model_sha256')!=a['model_sha256'] or receipt.get('target')!='protein' or 'M5' not in receipt.get('approved_instruments',[]):raise ValueError('INDEPENDENT_VALIDATION_EVIDENCE_REQUIRED')
 return a,proof

def load_model(a):
 require_approved_runtime();boot_engine()
 from study_runtime.baselines import RegisteredBaselineRegressor
 with read_archive() as z:blob=z.read('assets/'+ALIAS+'/selected_model.joblib')
 if hashlib.sha256(blob).hexdigest().upper()!=a['model_sha256']:raise ValueError('MODEL_BYTES_DRIFT')
 import joblib
 model=joblib.load(io.BytesIO(blob)) # pinned, individually reviewed source only
 if type(model) is not RegisteredBaselineRegressor or model.candidate!=a['candidate'] or model.training_ids!=a['training_ids'] or model.metadata()!=a['deployment']['fitted_state']:raise ValueError('MODEL_OBJECT_BINDING_MISMATCH')
 if not np.array_equal(np.asarray(model.axis,float),np.arange(1100.,2500.,2.)) or list(model.channel_ids)!=a['config']['train_binding']['axis_channel_ids']:raise ValueError('MODEL_AXIS_BINDING_MISMATCH')
 if not all(hasattr(model,x) for x in ('prep','x_scaler','y_scaler','model')):raise ValueError('MODEL_PREPROCESSING_NOT_EMBEDDED')
 return model

def predict_reviewed(dataset_id,root=STORE,with_model=False):
 from .corn_applicability import output_screen
 output_screen([0.0],'protein',require_verified=True)
 a,proof=approved_review();data,meta=load_dataset(dataset_id,root);src=meta.get('chat_upload',{})
 if meta['diagnostic']['target_available']:raise ValueError('QUERY_MUST_BE_UNLABELED')
 if src.get('instrument_declared')!='M5':raise ValueError('M5_INSTRUMENT_REQUIRED')
 if src.get('representation')!=proof['spectral_representation']:raise ValueError('SPECTRAL_REPRESENTATION_MISMATCH_OR_UNKNOWN')
 if meta['diagnostic']['axis_unit']!='nm' or not np.array_equal(data['axis'],np.arange(1100.,2500.,2.)):raise ValueError('WAVELENGTH_AXIS_OR_ORDER_MISMATCH')
 from .corn_applicability import screen,output_screen,input_identity
 input_identity(dataset_id,meta)
 applicability=screen(data['X'])
 if applicability['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('STATISTICAL_OUT_OF_DOMAIN')
 if any(g in set(a['training_ids']) for g in data['group_ids'].tolist()):raise ValueError('QUERY_TRAIN_ENTITY_OVERLAP')
 # No reference label fields are parsed on prediction paths.
 from .corn_applicability import training_spectra
 reference,reference_ids=training_spectra()
 if reference_ids!=a['training_ids']:raise ValueError('TRAINING_SOURCE_IDENTITY_MISMATCH')
 if any(np.array_equal(q,row) for q in data['X'] for row in reference):raise ValueError('QUERY_TRAIN_EXACT_DUPLICATE')
 model=load_model(a);y=np.asarray(model.predict(data['X']),float).reshape(-1)
 if len(y)!=len(data['X']) or not np.isfinite(y).all():raise ValueError('MODEL_PREDICTION_INVALID')
 output_screen(y,'protein',require_verified=True)
 result=dict(target='protein',unit='SOURCE_NATIVE_REFERENCE_VALUE',basis='dry/wet basis unverified',model_sha256=a['model_sha256'],candidate_id=a['candidate']['candidate_id'],validation_scope=proof['validation_scope'],historical_score_scope='DEVELOPMENT_OUTER_NOT_FINAL',input_dataset_id=dataset_id,query_sha256=meta['packet_sha256'],predictions=[dict(sample_id=k,y_pred=float(v)) for k,v in zip(data['sample_ids'].tolist(),y)],metrics='NOT_AVAILABLE_FOR_UNLABELLED_SAMPLE',independence='UNPROVEN_FOR_UNKNOWN_PHYSICAL_SAMPLE',new_fits=0)
 result['applicability']=applicability
 return (result,model) if with_model else result
