"""Frozen two-branch, train-only sensitivity. No outer-test labels, refits or LLM."""
import argparse,csv,hashlib,io,json,os,platform,sys,zipfile
from pathlib import Path
import joblib
import numpy as np
from maize_v2 import cordoba_models as cm,preprocess as pp

SOURCE_ZIP_SHA256='BDA1CA9A392EABEAFF3F10503F0233711B72BA6BEC3BA61BCFD479D1F14BE9FE'
TARGETS={'Moisture':{'model':'SVR_RBF','param':{'C':1.0,'gamma':'scale','epsilon':0.05},'pre':'A_SG_SNV','basis':'DRY_BASIS'},'Protein_RAW':{'model':'PLSR','param':10,'pre':'A_SG','basis':'REPORTED_BASIS_UNKNOWN'}}
BRANCHES=('DECLARED_REFLECTANCE_R_TO_A','STORED_VALUES_AS_IS')
def sha(b):return hashlib.sha256(b).hexdigest().upper()
def filehash(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest().upper()
def jbytes(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def verified_inputs(archive,run):
 if filehash(archive)!=SOURCE_ZIP_SHA256:raise ValueError('SOURCE_ZIP_SHA_MISMATCH')
 with zipfile.ZipFile(archive) as z:
  if len(z.namelist())!=len(set(z.namelist())):raise ValueError('DUPLICATE_ZIP_MEMBER')
  m=json.loads(z.read('MANIFEST.json'));entries={x['arcname']:x for x in m['files']}
  if len(entries)!=len(m['files']):raise ValueError('DUPLICATE_MANIFEST_MEMBER')
  for mod,name in ((cm,'cordoba_models.py'),(pp,'preprocess.py')):
   if filehash(mod.__file__)!=entries['logs/code/'+name]['sha256']:raise ValueError('REUSED_SOURCE_DRIFT:'+name)
  if not (Path(run)/'COMPLETE').is_file() or filehash(Path(run)/'COMPLETE')!=entries['run_001/COMPLETE']['sha256']:raise ValueError('ORIGINAL_RUN_NOT_COMPLETE')
  names=['V0_RAW.npy','V1_A.npy','Moisture_split.json','Protein_RAW_split.json','fit_ledger.jsonl','Moisture_model.joblib','Protein_RAW_model.joblib']
  for name in names:
   e=entries['run_001/'+name];p=Path(run)/name
   if p.stat().st_size!=e['bytes'] or filehash(p)!=e['sha256']:raise ValueError('RUN_INPUT_HASH_MISMATCH:'+name)
 return names

def split_and_folds(run,target):
 sp=json.loads((Path(run)/(target+'_split.json')).read_text(encoding='utf-8-sig'));tr=sp['train'];te=sp['test']
 if len(tr)!=98 or len(te)!=43 or len(set(tr))!=98 or set(tr)&set(te) or sorted(tr+te)!=list(range(141)):raise ValueError('INVALID_OUTER_SPLIT')
 allowed=set(tr);folds={};valid_counts={}
 with (Path(run)/'fit_ledger.jsonl').open(encoding='utf-8-sig') as f:
  for line in f:
   r=json.loads(line)
   if r.get('phase')!='INNER' or r.get('status')!='COMPLETE':continue
   a=r['train_index'];b=r['validation_index']
   if set(a)|set(b)!=allowed:continue
   if set(a)&set(b) or len(set(a))!=len(a) or len(set(b))!=len(b):raise ValueError('INNER_FOLD_OVERLAP')
   key=int(r['fold']);candidate=(a,b)
   if key in folds and folds[key]!=candidate:raise ValueError('HISTORICAL_FOLD_DRIFT')
   folds[key]=candidate;valid_counts[key]=valid_counts.get(key,0)+1
 if set(folds)!=set(range(5)) or sum(len(folds[k][1]) for k in folds)!=98 or set(i for k in folds for i in folds[k][1])!=allowed or any(valid_counts[k]!=40 for k in folds):raise ValueError('HISTORICAL_FOLDS_INCOMPLETE')
 return sp,folds

def _selected_fields(line,wanted,nfields):
 """Decode only requested fields. Reject multiline/malformed CSV records."""
 fields={};buf=bytearray();idx=0;inside=False;closed=False;i=0;line=line.rstrip(b'\r\n')
 while i<len(line):
  c=line[i]
  if inside:
   if c==34:
    if i+1<len(line) and line[i+1]==34:
     if idx in wanted:buf.append(34)
     i+=1
    else:inside=False;closed=True
   elif idx in wanted:buf.append(c)
  elif c==44:
   if idx in wanted:fields[idx]=buf.decode('utf-8-sig')
   idx+=1;buf=bytearray();closed=False
  elif c==34:
   if closed or (idx in wanted and buf):raise ValueError('CSV_QUOTE_INVALID')
   inside=True
  elif closed:raise ValueError('CSV_TRAILING_AFTER_QUOTE')
  elif idx in wanted:buf.append(c)
  i+=1
 if inside:raise ValueError('CSV_MULTILINE_NOT_SUPPORTED')
 if idx in wanted:fields[idx]=buf.decode('utf-8-sig')
 if idx+1!=nfields:raise ValueError('CSV_FIELD_COUNT_MISMATCH')
 return fields

def read_train_labels(path,indices,target):
 selected=set(indices);rows={};col='Moisture' if target=='Moisture' else 'Protein'
 with Path(path).open('rb') as f:
  header=next(csv.reader([f.readline().decode('utf-8-sig')]))
  if len(header)!=len(set(header)) or not {'ID',col}.issubset(header):raise ValueError('CSV_HEADER_INVALID')
  idcol=header.index('ID');ycol=header.index(col)
  count=0
  for i,line in enumerate(f):
   count+=1
   if i not in selected:continue # Outer-test records are not decoded or parsed.
   selected_values=_selected_fields(line,{idcol,ycol},len(header));sid=selected_values[idcol];value=float(selected_values[ycol])
   if not sid or not np.isfinite(value):raise ValueError('TRAIN_LABEL_INVALID')
   if target=='Moisture':
    if not 0<value<100:raise ValueError('MOISTURE_OUT_OF_RANGE')
    value=100.0*value/(100.0-value)
   rows[i]=(sid,value)
 if count!=141 or set(rows)!=selected or len(set(v[0] for v in rows.values()))!=98:raise ValueError('TRAIN_ROWS_MISMATCH')
 return rows

def validate_training_binding(target,run,sp,R,labels):
 path=Path(run)/(target+'_model.joblib')
 # The pinned artifact still requires the existing approved execution environment.
 from webapp.reviewed_handoff import require_approved_runtime
 require_approved_runtime()
 # File is pinned by verified_inputs. joblib is executable: never accept an arbitrary archive.
 asset=joblib.load(path);tr=sp['train'];info=TARGETS[target];ids=[labels[i][0] for i in tr];y=np.asarray([labels[i][1] for i in tr],float)
 if asset.get('target')!=target or asset.get('status')!='OUTER_TRAIN_EVALUATION_ARTIFACT_NOT_DEPLOYMENT_READY' or asset.get('training_indices')!=tr or asset.get('training_sample_ids')!=ids or asset.get('target_basis')!=info['basis'] or asset.get('selected_model')!=info['model'] or asset.get('selected_parameters')!=info['param'] or asset.get('preprocessing')!=info['pre']:raise ValueError('ORIGINAL_MODEL_TRAINING_BINDING_MISMATCH')
 if asset.get('sg_parameters')!={'window':11,'polyorder':3,'deriv':0} or asset.get('outer_split_sha256')!=sha(jbytes(sp)):raise ValueError('ORIGINAL_PIPELINE_OR_SPLIT_MISMATCH')
 meta={'schema':'TRAINING_F64_V1','target':target,'shape':[98,700],'ids':ids,'indices':tr};chunks=[jbytes(meta),np.ascontiguousarray(np.asarray(R,dtype='<f8')).tobytes(),np.ascontiguousarray(np.asarray(y,dtype='<f8')).tobytes()];h=hashlib.sha256()
 for b in chunks:h.update(len(b).to_bytes(8,'big'));h.update(b)
 if h.hexdigest().upper()!=asset['training_data_sha256']:raise ValueError('TRAINING_DATA_IDENTITY_MISMATCH')
 return y

def _append(path,row):
 with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def run(archive,run_dir,csv_path,out):
 archive=Path(archive);run_dir=Path(run_dir);out=Path(out)
 if not archive.is_file() or not run_dir.is_dir() or not Path(csv_path).is_file():raise ValueError('INPUT_MISSING')
 if out.exists() and (not out.is_dir() or any(out.iterdir())):raise ValueError('OUTPUT_MUST_BE_NEW_OR_EMPTY')
 if out.resolve()==run_dir.resolve() or run_dir.resolve() in out.resolve().parents:raise ValueError('OUTPUT_INSIDE_HISTORY_DENIED')
 verified_inputs(archive,run_dir)
 splits={t:split_and_folds(run_dir,t) for t in TARGETS}
 raw=np.load(run_dir/'V0_RAW.npy',mmap_mode='r',allow_pickle=False);a0=np.load(run_dir/'V1_A.npy',mmap_mode='r',allow_pickle=False)
 if raw.shape!=(141,700) or a0.shape!=(141,700):raise ValueError('SPECTRAL_SHAPE_MISMATCH')
 # Read only each target's training labels; check both complete before the first fit.
 data={}
 for target in TARGETS:
  sp,folds=splits[target];trainR=np.asarray(raw[sp['train']],float);trainA=np.asarray(a0[sp['train']],float)
  derived,_=pp.to_absorbance_like(trainR,'REPR_FROM_R')
  if not np.allclose(derived,trainA,rtol=1e-12,atol=1e-12):raise ValueError('TRAIN_R_A_MISMATCH')
  labels=read_train_labels(csv_path,sp['train'],target);y=validate_training_binding(target,run_dir,sp,trainR,labels)
  data[target]=(sp,folds,trainR,trainA,dict(zip(sp['train'],y)))
 out.mkdir(parents=True,exist_ok=True);(out/'STARTED').open('x').close();ledger=out/'fit_ledger.jsonl';records=[];count=0
 try:
  for target,info in TARGETS.items():
   sp,folds,R,A,ymap=data[target];positions={v:i for i,v in enumerate(sp['train'])}
   for branch in BRANCHES:
    matrix=A if branch==BRANCHES[0] else R
    for fold in range(5):
     tr,va=folds[fold];it=[positions[i] for i in tr];iv=[positions[i] for i in va];ytr=np.asarray([ymap[i] for i in tr]);yva=np.asarray([ymap[i] for i in va])
     Xt=pp.build(matrix[it],'REPR_AS_STORED',info['pre'])['X'];Xv=pp.build(matrix[iv],'REPR_AS_STORED',info['pre'])['X']
     est=cm.make_estimator('SVR_RBF',ytr,svr_params=info['param']) if info['model']=='SVR_RBF' else cm.make_estimator('PLSR',ytr,n_components=info['param'])
     if count>=20:raise ValueError('FIT_BUDGET_EXCEEDED')
     row={'target':target,'branch':branch,'fold':fold,'train_index':tr,'validation_index':va,'status':'STARTED'};_append(ledger,row);count+=1
     try:
      est.fit(Xt,ytr);pred=np.asarray(est.predict(Xv),float).reshape(-1);rmse=float(np.sqrt(np.mean((pred-yva)**2)))
      if not np.isfinite(rmse):raise ValueError('NONFINITE_RMSE')
     except Exception as e:_append(ledger,dict(row,status='FAILED',error_class=type(e).__name__));raise
     _append(ledger,dict(row,status='COMPLETE',rmse=rmse));records.append({'target':target,'branch':branch,'fold':fold,'rmse':rmse,'n_train':len(tr),'n_validation':len(va)})
  summary={}
  for target in TARGETS:
   a=np.array([x['rmse'] for x in records if x['target']==target and x['branch']==BRANCHES[0]]);b=np.array([x['rmse'] for x in records if x['target']==target and x['branch']==BRANCHES[1]]);delta=b-a
   relative=None if a.mean()==0 else float(100*(b.mean()-a.mean())/a.mean())
   if relative is not None and abs(relative)<1.0:conclusion='NO_MATERIAL_DIFFERENCE_KEEP_R_TO_A'
   elif relative is not None and relative<=-1.0 and np.all(delta<0):conclusion='REPRESENTATION_SENSITIVITY_WARNING'
   else:conclusion='INCONCLUSIVE_OR_NO_B_ADVANTAGE_RETAIN_MAIN_PENDING_REVIEW'
   summary[target]={'A_mean_rmse':float(a.mean()),'A_sd_rmse':float(a.std(ddof=1)),'B_mean_rmse':float(b.mean()),'B_sd_rmse':float(b.std(ddof=1)),'paired_B_minus_A':delta.tolist(),'relative_change_percent':relative,'conclusion':conclusion,'limitation':'Dependent folds; descriptive only. Predictive difference does not certify physical representation.'}
  with (out/'fold_scores.csv').open('x',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=['target','branch','fold','rmse','n_train','n_validation']);w.writeheader();w.writerows(records)
  report={'schema':'MAIZE_REP_SENSITIVITY_V1','scope':'OUTER_TRAIN_ONLY_EXPLORATORY','source_zip_sha256':SOURCE_ZIP_SHA256,'planned_fits':20,'actual_fits':count,'final_refits':0,'outer_test_labels_parsed':0,'fold_count':5,'results':summary,'warning_rule':'Predeclared operational rule: abs(relative change)<1% is small; B at least 1% lower and lower in all five folds triggers warning. Descriptive, not statistical significance.','note':'No automated change to the main representation.'}
  (out/'REP_SENSITIVITY.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');plot(records,out);(out/'COMPLETE').open('x').close();return report
 except BaseException as e:
  (out/'FAILED.json').write_text(json.dumps({'error':type(e).__name__,'message':str(e),'fits_started':count,'no_retry':True},indent=2),encoding='utf-8');raise

def plot(records,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'svg.fonttype':'none','font.family':'sans-serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
 for target in TARGETS:
  a=[r['rmse'] for r in records if r['target']==target and r['branch']==BRANCHES[0]];b=[r['rmse'] for r in records if r['target']==target and r['branch']==BRANCHES[1]]
  fig,ax=plt.subplots(figsize=(4.2,3.6))
  for x,y in zip(a,b):ax.plot([0,1],[x,y],color='#84909a',lw=.8,marker='o',markersize=4)
  ax.set_xticks([0,1],['R to A','Stored as-is']);ax.set_ylabel('INNER fold RMSE (unit UNKNOWN)');ax.set_title(target+' | '+TARGETS[target]['basis']+'\nouter-train only | 5 paired folds',fontsize=9);fig.tight_layout()
  for ext in ('png','svg'):fig.savefig(Path(out)/(target+'_representation_comparison.'+ext),dpi=300,bbox_inches='tight')
  plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('--source-zip',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--source-csv',required=True);p.add_argument('--out',required=True);p.add_argument('--allow-training-labels',action='store_true');a=p.parse_args()
 if not a.allow_training_labels:raise SystemExit('EXPLICIT_TRAINING_LABEL_AUTHORIZATION_REQUIRED')
 report=run(a.source_zip,a.run_dir,a.source_csv,a.out);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
