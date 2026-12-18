"""Strict CSV/TSV intake; never deserialize uploaded pickle/model/archive."""
import csv,io,math,re,uuid
import numpy as np
from .common import STORE,read,write,sha,digest,blobsha,key,boot_engine
MAX_UPLOAD=32*1024*1024
def parse(raw,mapping):
 if len(raw)>MAX_UPLOAD:raise ValueError('UPLOAD_TOO_LARGE')
 if raw.startswith(bytes.fromhex('D0CF11E0A1B11AE1')):raise ValueError('OLD_XLS_NOT_SUPPORTED_EXPORT_VALUES_AS_XLSX_OR_CSV')
 if set(mapping)-{'features','axis','id','group','target','target_unit','axis_unit','owner','delimiter','sheet'}:raise ValueError('MAPPING_KEYS')
 if not isinstance(mapping.get('owner'),str) or not 1<=len(mapping['owner'].strip())<=1000:raise ValueError('DATA_SOURCE_DECLARATION_REQUIRED')
 conversion=None
 if raw.startswith(b'PK'):
  from .xlsx_input import to_csv
  raw,conversion=to_csv(raw,mapping.get('sheet'))
 text=raw.decode('utf-8-sig');delimiter=',' if conversion else mapping.get('delimiter',',')
 if delimiter not in (',','\t'):raise ValueError('CSV_OR_TSV_ONLY')
 rows=list(csv.reader(io.StringIO(text),delimiter=delimiter))
 if len(rows)<2:raise ValueError('EMPTY_DATA')
 header=rows[0]
 if len(set(header))!=len(header) or any(not s or len(s)>128 for s in header):raise ValueError('DUPLICATE_OR_INVALID_COLUMNS')
 body=rows[1:]
 if len(body)>10000 or len(header)>4000 or any(len(r)!=len(header) for r in body):raise ValueError('RECTANGULAR_DATA_REQUIRED')
 features=mapping.get('features')
 reserved=[mapping.get(k) for k in ('id','group','target') if mapping.get(k)]
 if features is None:features=[h for h in header if h not in reserved]
 if not isinstance(features,list) or len(features)<3 or len(features)!=len(set(features)) or set(features)&set(reserved):raise ValueError('EXPLICIT_SPECTRAL_COLUMNS_REQUIRED')
 if any(h not in header for h in features+reserved):raise ValueError('UNKNOWN_COLUMN')
 axis=mapping.get('axis')
 if axis is None:
  try:axis=[float(h.removeprefix('nm_') if hasattr(h,'removeprefix') else h.replace('nm_','',1)) for h in features]
  except ValueError:raise ValueError('EXPLICIT_AXIS_REQUIRED')
 axis=np.asarray(axis,float)
 if axis.shape!=(len(features),) or not np.isfinite(axis).all() or not np.all(np.diff(axis)>0):raise ValueError('AXIS_ORDER_OR_LENGTH')
 ix=[header.index(h) for h in features]
 try:
  X=np.array([[float(row[i]) for i in ix] for row in body],float)
  y=np.array([float(row[header.index(mapping['target'])]) for row in body],float) if mapping.get('target') else None
 except (TypeError,ValueError):raise ValueError('NUMERIC_VALUES_REQUIRED_NO_SILENT_IMPUTATION')
 if not np.isfinite(X).all() or (y is not None and not np.isfinite(y).all()):raise ValueError('NONFINITE_DATA')
 ids=[row[header.index(mapping['id'])] for row in body] if mapping.get('id') else ['UPLOAD_%06d'%i for i in range(len(body))]
 if len(set(ids))!=len(ids) or any(not s or len(s)>128 for s in ids):raise ValueError('SAMPLE_IDENTITY')
 groups=[row[header.index(mapping['group'])] for row in body] if mapping.get('group') else list(ids)
 if any(not g or len(g)>128 for g in groups):raise ValueError('GROUP_IDENTITY')
 seen={};duplicates=[]
 for i,row in enumerate(X):
  h=digest(row.tolist())
  if h in seen:
   j=seen[h];duplicates.append([ids[j],ids[i]])
   if groups[i]!=groups[j]:raise ValueError('DUPLICATE_SPECTRUM_GROUP_LEAKAGE;PROVIDE_SHARED_GROUP')
  seen[h]=i
 # Explicit train-only task, not an outer split or recreated historical dataset.
 uniform=len(axis)>=5 and bool(np.allclose(axis,np.linspace(axis[0],axis[-1],len(axis)),rtol=0,atol=5.1e-5))
 ready=y is not None and len(X)>=12 and len(set(groups))>=6 and float(np.std(y))>0 and uniform
 d=dict(X=X,y=y,ids=ids,groups=groups,axis=axis,features=features)
 diagnostic=dict(n_samples=len(X),channels=len(axis),target_available=y is not None,conversion=conversion,
  target=mapping.get('target'),unit=mapping.get('target_unit','SOURCE_NATIVE_REFERENCE_VALUE'),axis_unit=mapping.get('axis_unit','UNKNOWN'),
  negative_spectral_values=int((X<0).sum()),constant_channels=int((np.std(X,axis=0)<1e-12).sum()) if len(X)>=2 else None,
  constant_channels_status='DEFINED_ACROSS_SAMPLES' if len(X)>=2 else 'UNDEFINED_FOR_SINGLE_SAMPLE',
  constant_spectrum_samples=int((np.ptp(X,axis=1)<1e-12).sum()),
  missing_values=0,duplicate_pairs=duplicates,group_semantics='USER_DECLARED_PHYSICAL_OR_BATCH_GROUPS' if mapping.get('group') else 'SAMPLE_LEVEL_CV_NOT_VERIFIED_PHYSICAL_GROUPS',
  ready_for_research=ready,training_scope='UPLOADED_DEVELOPMENT_ONLY;NO_FINAL_HOLDOUT',
  reason='READY' if ready else 'UNLABELED_INSPECT_ONLY' if y is None else 'FROZEN_ENGINE_REQUIRES_UNIFORM_CONTIGUOUS_AXIS' if not uniform else 'INSUFFICIENT_DATA_OR_CONSTANT_TARGET',
  native_axis_supported=uniform,
  preview=dict(axis=axis.tolist(),spectra=X[:min(5,len(X))].tolist(),shown_samples=min(5,len(X)),total_samples=len(X)),
  chemical_assignments='UNVERIFIED',warnings=['No physical identity can be inferred from row order.','INNER scores are selection estimates, not independent generalization.'])
 if diagnostic['axis_unit'].strip().upper() in ('','UNKNOWN','UNSPECIFIED'):
  diagnostic['warnings'].append('Spectral axis unit is unverified; saved-model prediction is blocked until a compatible known unit is supplied.')
  if y is not None:diagnostic.update(ready_for_research=False,reason='AXIS_UNIT_UNVERIFIED_DIAGNOSTICS_ONLY')
 if len(X)<=1200:
  z=X-X.mean(axis=1,keepdims=True);norm=np.linalg.norm(z,axis=1);den=norm[:,None]*norm[None,:]
  corr=np.divide(z@z.T,den,out=np.zeros_like(den),where=den>1e-24)
  pairs=np.argwhere(np.triu(corr>=.999999,k=1))
  diagnostic['high_similarity_pairs']=[[ids[i],ids[j]] for i,j in pairs[:100]]
  diagnostic['high_similarity_total']=len(pairs)
  if any(groups[i]!=groups[j] for i,j in pairs):
   diagnostic['ready_for_research']=False;diagnostic['reason']='SIMILARITY_REVIEW_REQUIRED';diagnostic['warnings'].append('Highly similar spectra cross declared groups. Review entity mapping; no automatic regrouping.')
 else:diagnostic.update(high_similarity_total='NOT_COMPUTED_SIZE_LIMIT',ready_for_research=False,reason='SIMILARITY_REVIEW_REQUIRED_LARGE_UPLOAD')
 return d,diagnostic
def save_upload(raw,mapping,root=STORE):
 data,qc=parse(raw,mapping);dataset_id='ds_'+uuid.uuid4().hex
 p=root/'datasets'/dataset_id;p.mkdir(parents=True)
 (p/'source.csv').write_bytes(raw)
 np.savez_compressed(p/'train.npz',X=data['X'],y=data['y'] if data['y'] is not None else np.array([]),
  sample_ids=np.array(data['ids']),group_ids=np.array(data['groups']),axis=data['axis'],channel_ids=np.array(data['features']))
 meta=dict(dataset_id=dataset_id,source_sha256=blobsha(raw),packet_sha256=sha(p/'train.npz'),mapping=mapping,diagnostic=qc)
 write(p/'DATASET.json',meta);return meta
def load_dataset(dataset_id,root=STORE):
 p=root/'datasets'/key(dataset_id);m=read(p/'DATASET.json')
 if sha(p/'train.npz')!=m['packet_sha256'] or sha(p/'source.csv')!=m['source_sha256']:raise ValueError('UPLOAD_IDENTITY_DRIFT')
 with np.load(p/'train.npz',allow_pickle=False) as a:d={k:a[k].copy() for k in a.files}
 return d,m
def training(dataset_id,seed,root=STORE):
 boot_engine()
 from specagent_v4.data import Data,group_folds,verify_cell
 a,m=load_dataset(dataset_id,root)
 if m.get('chat_upload',{}).get('training_authorized') is False:raise ValueError('CHAT_UPLOAD_INSPECTION_ONLY_REUPLOAD_WITH_TRAINING_ATTESTATION')
 if not m['diagnostic']['ready_for_research']:raise ValueError(m['diagnostic']['reason'])
 data=Data(a['X'],a['y'],tuple(a['sample_ids'].tolist()),tuple(a['group_ids'].tolist()),a['axis'],tuple(a['channel_ids'].tolist()),
  m['mapping']['target'],m['diagnostic']['unit'],False)
 data.validate();cell=dict(seed=seed,fold=0,train_ids=list(data.ids),validation_ids=[],inner=group_folds(data.ids,data.groups,seed+1000))
 native=root/'datasets'/dataset_id/'NATIVE_INNER_BINDING.json'
 if native.exists():
  frozen=read(native)
  from study_runtime.train_view import view_identity
  if frozen['schema']!='APPROVED_TRAIN_INNER_ONLY_V1' or frozen['cell']['seed']!=seed or frozen['cell']['validation_ids'] or list(data.ids)!=frozen['cell']['train_ids']:raise ValueError('APPROVED_INNER_IDENTITY')
  if view_identity(data,frozen['cell'])['dataset_values_sha']!=frozen['dataset_values_sha']:raise ValueError('APPROVED_TRAIN_VALUES_CHANGED')
  cell=frozen['cell'];m['native_inner_binding_sha256']=sha(native)
 if any(len(f['validation_ids'])<2 or len(f['train_ids'])<4 for f in cell['inner']):raise ValueError('INSUFFICIENT_FOLD_POPULATION')
 verify_cell(data,cell);return data,cell,m
