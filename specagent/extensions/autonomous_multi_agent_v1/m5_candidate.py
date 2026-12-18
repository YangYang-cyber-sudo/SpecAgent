"""Cargill M5 research candidate: sealed provenance, no fits or formal approval."""
import csv,hashlib,importlib.util,io,json,math,sys,time
from pathlib import Path
import numpy as np

MODEL='FB1E0FDE970BBEFDC2A8C4AB4148F82E1864237C8387FEEBFC3162EC3859A411'
ASSET_HASHES={'final_model.py':'B0C6852EE6079FADC2E91A441C2D2D5EF3DE76E2FCBE651BCC95CC4F3E567D7A','moisture_candidate.joblib':MODEL,'MODEL_CANDIDATE.json':'2F07E64AF4BC15DBB0B2E69DD7265782B6776FC03451E9CF2CD96EF162CE6EDC','MODEL_FREEZE.json':'8924F6E5B961A2B9D4176F1BDED2FD3E9255256176F0417A4C215791F521A38D','MODEL_FREEZE.sha256':'25817F3CD98E3705F578DBB9188EF8E98BEE2D83BF3ACB724F8800099D281045','REGISTRATION_CANDIDATE.json':'053774AEBDCF59EEC657FF9AC7C8ACCA03E31C484787B2FBF4E8F6E02EBB17E8'}
def digest(b):return hashlib.sha256(b).hexdigest().upper()
def assets():
 from webapp.common import ROOT
 base=(Path(__file__).resolve().parent/'m5_moisture_assets').resolve(strict=True);root=Path(ROOT).resolve()
 if not base.is_relative_to(root):raise ValueError('TRUSTED_ASSET_DIRECTORY_INVALID')
 result={}
 for name,expected in ASSET_HASHES.items():
  p=(base/name).resolve(strict=True)
  if p.parent!=base or digest(p.read_bytes())!=expected:raise ValueError('TRUSTED_ASSET_SHA_MISMATCH:'+name)
  result[name]=p
 return result

def validate_input(raw,axis_unit,representation,*,registry=None,source_declaration=None):
 if not isinstance(raw,bytes) or len(raw)>32*1024*1024:raise ValueError('CSV_INPUT_INVALID')
 try:rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
 except (UnicodeError,csv.Error):raise ValueError('CSV_FORMAT_INVALID')
 if len(rows)!=2:raise ValueError('EXACTLY_ONE_SPECTRUM_REQUIRED')
 header,row=rows
 if len(header)!=702 or len(row)!=702:raise ValueError('EXPECTED_700_SPECTRAL_CHANNELS')
 if header[:2]!=['sample_id','instrument']:raise ValueError('EXPECTED_SAMPLE_ID_AND_INSTRUMENT_COLUMNS')
 try:axis=np.asarray([float(x) for x in header[2:]],float);X=np.asarray([float(x) for x in row[2:]],dtype='<f8')
 except (TypeError,ValueError):raise ValueError('WAVELENGTH_OR_SIGNAL_NOT_NUMERIC')
 if not np.isfinite(axis).all() or len(set(axis.tolist()))!=700 or not np.array_equal(axis,np.arange(1100.,2500.,2.)):raise ValueError('WAVELENGTH_AXIS_OR_ORDER_MISMATCH')
 if not np.isfinite(X).all():raise ValueError('SPECTRUM_NONFINITE')
 if np.ptp(X)<=1e-12:raise ValueError('CONSTANT_SPECTRUM')
 if axis_unit!='nm':raise ValueError('AXIS_UNIT_NOT_CONFIRMED_NM')
 if row[1]!='M5':raise ValueError('INSTRUMENT_MISMATCH_M5_REQUIRED')
 if representation not in ('UNKNOWN','AS_STORED'):raise ValueError('SIGNAL_REPRESENTATION_INCOMPATIBLE_OR_UNVERIFIED')
 if source_declaration in ('SIMULATED','USER_DECLARED_SOURCE_SIMULATED'):raise ValueError('SIMULATED_SOURCE_NOT_REAL_M5')
 if registry is None:
  p=Path(__file__).resolve().parent/'m5_moisture_assets'/'source_registry.json'
  registry=json.loads(p.read_text(encoding='utf-8')) if p.is_file() and digest(p.read_bytes())=='1C324A872C90C02B7C1A0E85EAC10EF5DC439ED5DA80A1DFBA4464B6D8ABD83A' else {'schema':'M5_REVIEWED_SOURCE_FINGERPRINTS_V1','instrument':'M5','samples':[]}
 if registry.get('schema')!='M5_REVIEWED_SOURCE_FINGERPRINTS_V1' or registry.get('instrument')!='M5':raise ValueError('SOURCE_REGISTRY_INVALID')
 spectrum_sha=digest(X.tobytes());matches=[x for x in registry['samples'] if x['sample_id']==row[0] and x['spectra_sha256']==spectrum_sha]
 if len(matches)>1:raise ValueError('AMBIGUOUS_HISTORICAL_IDENTITY')
 if not matches and source_declaration not in ('USER_DECLARED_SOURCE_PUBLIC','USER_DECLARED_SOURCE_SELF','PUBLIC','SELF'):raise ValueError('M5_SOURCE_DECLARATION_REQUIRED')
 evidence=matches[0] if matches else {'scope':'RESEARCH_ONLY_NEW_SPECTRUM','status':'USER_DECLARED_NOT_INDEPENDENTLY_VERIFIED','warning':'Source, acquisition and physical representation remain unverified.'}
 return {'sample_id':row[0],'instrument':'M5','axis':axis,'X':X.reshape(1,-1),'source_sha256':digest(raw),'spectrum_sha256':spectrum_sha,'source_evidence':evidence,'representation':'UNKNOWN_AS_STORED','axis_unit':'nm'}

def require_candidate_runtime():
 from importlib import metadata
 if tuple(sys.version_info[:3])!=(3,10,20):raise ValueError('CANDIDATE_PYTHON_31020_REQUIRED')
 for name,ver in (('numpy','2.1.3'),('scipy','1.14.1'),('scikit-learn','1.7.2')):
  if metadata.version(name)!=ver:raise ValueError('CANDIDATE_RUNTIME_MISMATCH:'+name)
 if metadata.version('joblib') not in ('1.5.3','1.6.0'):raise ValueError('CANDIDATE_RUNTIME_MISMATCH:joblib')

def load_candidate(paths):
 config=json.loads(paths['MODEL_CANDIDATE.json'].read_text(encoding='utf-8'));freeze=json.loads(paths['MODEL_FREEZE.json'].read_text(encoding='utf-8'));reg=json.loads(paths['REGISTRATION_CANDIDATE.json'].read_text(encoding='utf-8'))
 if paths['MODEL_FREEZE.sha256'].read_text().strip()!=ASSET_HASHES['MODEL_FREEZE.json'] or freeze['model_sha256']!=MODEL or freeze['config_sha256']!=ASSET_HASHES['MODEL_CANDIDATE.json'] or config['model_sha256']!=MODEL or reg['model_sha256']!=MODEL or reg['independent_validation'] is not False:raise ValueError('MODEL_FREEZE_BINDING_MISMATCH')
 candidate={'prep':'SG0','model':'PLSR','params':{'n_components':20}}
 if config['candidate']!=candidate or config['training_count']!=64 or config['representation']!='UNKNOWN_AS_STORED' or config['spectral_axis_nm']!={'start':1100,'end':2498,'step':2,'channels':700}:raise ValueError('MODEL_CONTRACT_MISMATCH')
 require_candidate_runtime()
 py=paths['final_model.py'];existing=sys.modules.get('final_model')
 if existing is not None and (not getattr(existing,'__file__',None) or Path(existing.__file__).resolve()!=py):raise ValueError('MODEL_MODULE_CONFLICT')
 if existing is None:
  spec=importlib.util.spec_from_file_location('final_model',py);module=importlib.util.module_from_spec(spec);sys.modules['final_model']=module
  try:spec.loader.exec_module(module)
  except BaseException:sys.modules.pop('final_model',None);raise
 import joblib
 obj=joblib.load(paths['moisture_candidate.joblib'])
 if type(obj) is not sys.modules['final_model'].MoistureCandidate or obj.candidate!=candidate or getattr(obj,'effective_n_components',None)!=20 or getattr(obj.estimator,'n_components',None)!=20:raise ValueError('LOADED_MODEL_BINDING_MISMATCH')
 return obj

def predict_moisture(raw,axis_unit,representation,dataset_X=None,dataset_axis=None,source_declaration=None):
 result={'target':'moisture','status':'ABSTAIN','scope':'RESEARCH_CANDIDATE','unit':'SOURCE_NATIVE_VALUE_UNIT_UNVERIFIED','basis':'UNKNOWN','independent_validation':False,'deployment_approved':False,'model_predict_invoked':False,'model_predict_called':False,'preprocessing_execution':'MODEL_EMBEDDED_ONLY','output_range':'UNVERIFIED','confidence':'NOT_CALIBRATED'};start=time.monotonic()
 try:
  inp=validate_input(raw,axis_unit,representation,source_declaration=source_declaration)
  if dataset_X is not None and (not np.array_equal(np.asarray(dataset_X),inp['X']) or not np.array_equal(np.asarray(dataset_axis),inp['axis'])):raise ValueError('UPLOADED_DATASET_BINDING_MISMATCH')
  from webapp.corn_applicability import screen,output_screen
  ood=screen(inp['X']);result['ood']=ood
  if ood['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':raise ValueError('ABSTAIN_OOD')
  paths=assets();model=load_candidate(paths);result['model_predict_invoked']=True
  prediction=np.asarray(model.predict(inp['X']),float).reshape(-1)
  if prediction.shape!=(1,) or not np.isfinite(prediction).all():raise ValueError('PREDICTION_NONFINITE_OR_SHAPE')
  result['model_predict_called']=True;out=output_screen(prediction,'moisture')
  result.update(status='RESEARCH_CANDIDATE_PREDICTION',prediction=float(prediction[0]),model_sha256=MODEL,input_sha256=inp['source_sha256'],spectrum_sha256=inp['spectrum_sha256'],sample_id=inp['sample_id'],source_evidence=inp['source_evidence'],representation=inp['representation'],compatibility={'status':'RESEARCH_ONLY_UNVERIFIED','instrument':'USER_DECLARED_M5','training_representation':'UNKNOWN','input_representation':'UNKNOWN_AS_STORED','warning':'Identical acquisition and export representation are not verified; not valid for formal quantitation.'},axis_unit='nm',channels=700,preprocessing={'name':'SG0','window':11,'polyorder':2,'derivative':0,'execution':'EMBEDDED_NO_EXTERNAL_TRANSFORM'},output_screen=out)
 except Exception as exc:
  result.pop('prediction',None);result.update(status='ABSTAIN',reason=str(exc)[:240] or type(exc).__name__,error_class=type(exc).__name__)
 result['elapsed_seconds']=time.monotonic()-start
 return result

def review(raw,axis_unit,representation,result,source_declaration=None):
 issues=[]
 try:
  inp=validate_input(raw,axis_unit,representation,source_declaration=source_declaration)
  from webapp.corn_applicability import screen
  independent=screen(inp['X']);recorded=result.get('ood',{})
  if independent!=recorded or independent['status']!='DEVELOPMENT_DISTRIBUTION_SCREEN_PASS':issues.append('OOD_SCREEN_INCONSISTENT_OR_BLOCKED')
  if result.get('input_sha256')!=inp['source_sha256'] or result.get('spectrum_sha256')!=inp['spectrum_sha256']:issues.append('INPUT_RECEIPT_BINDING_MISMATCH')
 except Exception as exc:issues.append('INPUT_OR_OOD_REJECTED:'+str(exc)[:160])
 try:
  verified=assets();config=json.loads(verified['MODEL_CANDIDATE.json'].read_text(encoding='utf-8'))
  if config.get('model_sha256')!=MODEL:issues.append('MODEL_CONFIG_MISMATCH')
 except Exception as exc:issues.append('MODEL_ASSET_RECHECK_FAILED:'+str(exc)[:140])
 if result.get('model_sha256')!=MODEL:issues.append('MODEL_SHA_MISMATCH')
 expected_prep={'name':'SG0','window':11,'polyorder':2,'derivative':0,'execution':'EMBEDDED_NO_EXTERNAL_TRANSFORM'}
 if result.get('preprocessing_execution')!='MODEL_EMBEDDED_ONLY' or result.get('preprocessing')!=expected_prep:issues.append('PREPROCESSING_CONTRACT_MISMATCH')
 if result.get('status')!='RESEARCH_CANDIDATE_PREDICTION' or result.get('model_predict_called') is not True or not isinstance(result.get('prediction'),(float,int)) or isinstance(result.get('prediction'),bool) or not math.isfinite(result['prediction']):issues.append('PREDICTION_INVALID_OR_NOT_EXECUTED')
 if result.get('unit')!='SOURCE_NATIVE_VALUE_UNIT_UNVERIFIED' or result.get('basis')!='UNKNOWN' or result.get('deployment_approved') is not False or result.get('independent_validation') is not False:issues.append('UNSUPPORTED_FORMAL_CLAIM')
 return {'accepted':not issues,'issues':issues,'status':'RESEARCH_REVIEW_ONLY','limitations':'M5 source and representation may be user-declared and unverified. OOD is heuristic; no calibrated uncertainty or formal validation.'}
