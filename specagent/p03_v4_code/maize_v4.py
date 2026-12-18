"""Train-only nested OOF development; stored spectra remain on source numeric scale."""
import argparse,csv,hashlib,json,os,zipfile,platform,sys
import scipy,sklearn
from pathlib import Path
import joblib
import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import representation_sensitivity as legacy
from maize_v2 import preprocess as pp

METHODS=('AS_STORED','SG0','SNV','SG0_SNV','MSC','SG0_MSC','SG1')
PLS=(2,4,6,8,10,12,15,18)
C=(.1,1.,10.,100.);GAMMA=('scale',.01,.1);EPS=(.02,.05,.1)
MAX_FITS=2*5*(5*len(METHODS)*(len(PLS)+len(C)*len(GAMMA)*len(EPS))+2)
BASELINES={
 'Moisture':{'preprocessing':'SG0_SNV','model':'SVR_RBF','params':{'C':1.0,'gamma':'scale','epsilon':.05}},
 'Protein_RAW':{'preprocessing':'SG0','model':'PLSR','params':{'n_components':10}},
}

from v4_preprocessing import SpectralTransform

def candidates():
 for method in METHODS:
  for k in PLS:yield {'preprocessing':method,'model':'PLSR','params':{'n_components':k}}
  for c in C:
   for g in GAMMA:
    for eps in EPS:yield {'preprocessing':method,'model':'SVR_RBF','params':{'C':c,'gamma':g,'epsilon':eps}}

def estimator(c):
 model=PLSRegression(n_components=c['params']['n_components'],scale=False) if c['model']=='PLSR' else SVR(kernel='rbf',cache_size=500,**c['params'])
 return Pipeline([('preprocessing',SpectralTransform(c['preprocessing'])),('scale',StandardScaler()),('model',model)])

def labels_raw(path,indices,target):
 selected=set(indices);rows={};column='Moisture' if target=='Moisture' else 'Protein'
 with Path(path).open('rb') as f:
  header=next(csv.reader([f.readline().decode('utf-8-sig')]))
  if len(header)!=len(set(header)) or not {'ID',column}.issubset(header):raise ValueError('CSV_HEADER_INVALID')
  i_id,i_y=header.index('ID'),header.index(column);count=0
  for i,line in enumerate(f):
   count+=1
   if i not in selected:continue
   fields=legacy._selected_fields(line,{i_id,i_y},len(header));sid=fields[i_id];y=float(fields[i_y])
   if not sid or not np.isfinite(y):raise ValueError('INVALID_TRAIN_LABEL')
   if target=='Moisture' and not 0<y<100:raise ValueError('MOISTURE_OUT_OF_RANGE')
   rows[i]=(sid,y)
 if count!=141 or set(rows)!=selected or len(set(v[0] for v in rows.values()))!=98:raise ValueError('TRAIN_ROWS_MISMATCH')
 return rows

def _write_event(path,event):
 with path.open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n');f.flush()

def metrics(y,p):
 y=np.asarray(y,float);p=np.asarray(p,float);d=p-y
 return {'n':int(len(y)),'RMSE':float(np.sqrt(np.mean(d*d))),'MAE':float(np.mean(np.abs(d))),'R2':float(r2_score(y,p)),'Bias':float(np.mean(d))}

def run(source_zip,run_dir,source_csv,out):
 out=Path(out);run_dir=Path(run_dir)
 if out.exists() and (not out.is_dir() or any(out.iterdir())):raise ValueError('OUTPUT_MUST_BE_NEW_OR_EMPTY')
 if out.resolve()==run_dir.resolve() or run_dir.resolve() in out.resolve().parents:raise ValueError('OUTPUT_INSIDE_HISTORY_DENIED')
 legacy.verified_inputs(source_zip,run_dir)
 raw=np.load(run_dir/'V0_RAW.npy',mmap_mode='r',allow_pickle=False)
 if raw.shape!=(141,700):raise ValueError('INPUT_SHAPE_INVALID')
 prepared={}
 for target in ('Moisture','Protein_RAW'):
  sp,outer=legacy.split_and_folds(run_dir,target);rows=labels_raw(source_csv,sp['train'],target);X=np.asarray(raw[sp['train']],float)
  if target=='Moisture':
   dry={k:(sid,100.0*y/(100.0-y)) for k,(sid,y) in rows.items()};legacy.validate_training_binding(target,run_dir,sp,X,dry)
  else:legacy.validate_training_binding(target,run_dir,sp,X,rows)
  prepared[target]=(sp,outer,X,rows)
 out.mkdir(parents=True,exist_ok=True);(out/'STARTED').open('x').close();ledger=out/'fit_ledger.jsonl';actual=0;results={};comparisons={};plot_data={}
 try:
  for target in ('Moisture','Protein_RAW'):
   sp,outer,X,rows=prepared[target];position={idx:i for i,idx in enumerate(sp['train'])};y=np.array([rows[idx][1] for idx in sp['train']],float);prediction=np.full(98,np.nan);baseline_prediction=np.full(98,np.nan);fold_data=[];rank={}
   for outer_id in range(5):
    ot,ov=outer[outer_id];tr=np.array([position[i] for i in ot]);va=np.array([position[i] for i in ov]);inner=list(KFold(n_splits=5,shuffle=True,random_state=42).split(tr));best=None
    for c in candidates():
     scores=[]
     for inner_id,(it,iv) in enumerate(inner):
      train=tr[it];valid=tr[iv]
      if c['model']=='PLSR' and c['params']['n_components']>min(len(train)-1,700):raise ValueError('PLS_COMPONENTS_EXCEED_FOLD')
      if actual>=MAX_FITS:raise ValueError('FIT_BUDGET_EXCEEDED')
      ev={'target':target,'phase':'INNER_SELECTION','outer_fold':outer_id,'inner_fold':inner_id,'candidate':c,'training_indices':[sp['train'][i] for i in train],'validation_indices':[sp['train'][i] for i in valid],'status':'STARTED'};_write_event(ledger,ev);actual+=1
      try:
       model=estimator(c);model.fit(X[train],y[train]);pred=np.asarray(model.predict(X[valid]),float).reshape(-1);score=float(np.sqrt(np.mean((pred-y[valid])**2)))
       if not np.isfinite(score):raise ValueError('NONFINITE_INNER_SCORE')
      except Exception as exc:_write_event(ledger,dict(ev,status='FAILED',error_class=type(exc).__name__));raise
      ref=getattr(model.named_steps['preprocessing'],'reference_',None);refhash=None if ref is None else hashlib.sha256(np.asarray(ref,dtype='<f8').tobytes()).hexdigest()
      _write_event(ledger,dict(ev,status='COMPLETE',rmse=score,msc_reference_sha256=refhash));scores.append(score)
     mean=float(np.mean(scores)); pooled=float(np.sqrt(np.average(np.square(scores),weights=[len(iv) for _,iv in inner])));key=json.dumps(c,sort_keys=True,separators=(',',':'));rank.setdefault(key,[]).append(pooled)
     if best is None or pooled<best['inner_oof_rmse']:best={'candidate':c,'inner_oof_rmse':pooled,'inner_mean_rmse':mean,'inner_fold_rmse':scores}
    if actual>=MAX_FITS:raise ValueError('FIT_BUDGET_EXCEEDED')
    ev={'target':target,'phase':'OUTER_FOLD_REFIT','outer_fold':outer_id,'candidate':best['candidate'],'training_indices':ot,'validation_indices':ov,'status':'STARTED'};_write_event(ledger,ev);actual+=1
    try:
     model=estimator(best['candidate']);model.fit(X[tr],y[tr]);pred=np.asarray(model.predict(X[va]),float).reshape(-1)
     if pred.shape!=(len(va),) or not np.isfinite(pred).all():raise ValueError('INVALID_OUTER_PREDICTION')
    except Exception as exc:_write_event(ledger,dict(ev,status='FAILED',error_class=type(exc).__name__));raise
    ref=getattr(model.named_steps['preprocessing'],'reference_',None);refhash=None if ref is None else hashlib.sha256(np.asarray(ref,dtype='<f8').tobytes()).hexdigest()
    prediction[va]=pred;_write_event(ledger,dict(ev,status='COMPLETE',msc_reference_sha256=refhash));modelpath=out/(target+'_fold'+str(outer_id)+'.joblib')
    joblib.dump({'schema':'MAIZE_V4_OUTER_FOLD_MODEL_V1','status':'DEVELOPMENT_ONLY_NOT_DEPLOYMENT','target':target,'representation':'AS_STORED_PROBABLE_ABSORBANCE_LIKE_NOT_VERIFIED','candidate':best['candidate'],'pipeline':model,'outer_train_indices':ot,'outer_validation_indices':ov,'training_sample_ids':[rows[i][0] for i in ot],'source_v2_zip_sha256':legacy.SOURCE_ZIP_SHA256,'software':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__},'axis_nm':{'start':1100,'end':2498,'step':2},'basis':'WET_AS_IS_PERCENT' if target=='Moisture' else 'BASIS_UNKNOWN_PERCENT'},modelpath,compress=3)
    best['model_file']=modelpath.name;best['model_sha256']=legacy.filehash(modelpath);best['outer_metrics']=metrics(y[va],pred);best['outer_fold']=outer_id;fold_data.append(best)
    if actual>=MAX_FITS:raise ValueError('FIT_BUDGET_EXCEEDED')
    ev={'target':target,'phase':'FIXED_BASELINE_OUTER_FOLD','outer_fold':outer_id,'candidate':BASELINES[target],'training_indices':ot,'validation_indices':ov,'status':'STARTED'};_write_event(ledger,ev);actual+=1
    try:
     baseline=estimator(BASELINES[target]);baseline.fit(X[tr],y[tr]);base_pred=np.asarray(baseline.predict(X[va]),float).reshape(-1)
     if base_pred.shape!=(len(va),) or not np.isfinite(base_pred).all():raise ValueError('INVALID_BASELINE_PREDICTION')
    except Exception as exc:_write_event(ledger,dict(ev,status='FAILED',error_class=type(exc).__name__));raise
    baseline_prediction[va]=base_pred;_write_event(ledger,dict(ev,status='COMPLETE',rmse=metrics(y[va],base_pred)['RMSE']))
   if not np.isfinite(prediction).all() or not np.isfinite(baseline_prediction).all():raise ValueError('INCOMPLETE_OOF')
   pooled=metrics(y,prediction);pooled['fold_RMSE_sd']=float(np.std([f['outer_metrics']['RMSE'] for f in fold_data],ddof=1))
   p=out/(target+'_oof.csv')
   with p.open('x',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['sample_id','original_index','outer_fold','y_true','y_pred','residual','basis','unit'])
    folds_by_id={idx:k for k,(_,valid) in outer.items() for idx in valid};basis='WET_AS_IS' if target=='Moisture' else 'BASIS_UNKNOWN'
    for i,idx in enumerate(sp['train']):w.writerow([rows[idx][0],idx,folds_by_id[idx],float(y[i]),float(prediction[i]),float(prediction[i]-y[i]),basis,'PERCENT'])
   baseline_path=out/(target+'_baseline_oof.csv')
   with baseline_path.open('x',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['sample_id','original_index','outer_fold','y_true','y_pred','residual','basis','unit'])
    for i,idx in enumerate(sp['train']):w.writerow([rows[idx][0],idx,folds_by_id[idx],float(y[i]),float(baseline_prediction[i]),float(baseline_prediction[i]-y[i]),basis,'PERCENT'])
   with p.open(encoding='utf-8',newline='') as f:tuned_rows=list(csv.DictReader(f))
   with baseline_path.open(encoding='utf-8',newline='') as f:baseline_rows=list(csv.DictReader(f))
   identity_fields=('sample_id','original_index','outer_fold','y_true','basis','unit')
   if len(tuned_rows)!=98 or len(baseline_rows)!=98 or any(any(a[k]!=b[k] for k in identity_fields) for a,b in zip(tuned_rows,baseline_rows)):raise ValueError('BASELINE_TUNED_OOF_IDENTITY_MISMATCH')
   base_metrics=metrics(y,baseline_prediction);tuned_metrics=metrics(y,prediction)
   comparisons[target]={'baseline_configuration':BASELINES[target],'label_definition':'V4_CURRENT_NOT_V3_HISTORICAL_REPRODUCTION','baseline':base_metrics,'tuned':tuned_metrics,'rmse_relative_change_percent_tuned_vs_baseline':None if base_metrics['RMSE']==0 else 100*(tuned_metrics['RMSE']-base_metrics['RMSE'])/base_metrics['RMSE'],'folds':[{'outer_fold':k,'baseline_rmse':metrics(y[[position[i] for i in outer[k][1]]],baseline_prediction[[position[i] for i in outer[k][1]]])['RMSE'],'tuned_rmse':metrics(y[[position[i] for i in outer[k][1]]],prediction[[position[i] for i in outer[k][1]]])['RMSE']} for k in range(5)],'paired_samples':[{'sample_id':rows[idx][0],'original_index':idx,'outer_fold':folds_by_id[idx],'baseline_prediction':float(baseline_prediction[i]),'tuned_prediction':float(prediction[i]),'prediction_difference_tuned_minus_baseline':float(prediction[i]-baseline_prediction[i])} for i,idx in enumerate(sp['train'])],'baseline_oof_csv':baseline_path.name,'baseline_oof_sha256':legacy.filehash(baseline_path),'tuned_oof_csv':p.name,'tuned_oof_sha256':legacy.filehash(p)}
   plot_data[target]=(y,baseline_prediction,prediction)
   ranked=sorted(({'candidate':json.loads(k),'mean_inner_oof_rmse_across_outer_folds':float(np.mean(v)),'n_outer_folds':len(v)} for k,v in rank.items()),key=lambda a:a['mean_inner_oof_rmse_across_outer_folds'])
   results[target]={'scope':'NESTED_OOF_DEVELOPMENT_TRAIN_ONLY','n':98,'pooled_oof':pooled,'folds':fold_data,'candidate_ranking_scope':'INNER_SELECTION_DIAGNOSTIC_NOT_UNBIASED_MODEL_COMPARISON','candidate_ranking':ranked,'oof_csv':p.name,'oof_sha256':legacy.filehash(p)}
   plot(target,y,prediction,out)
  (out/'BASELINE_COMPARISON.json').write_text(json.dumps({'scope':'TRAIN_ONLY_NESTED_OOF;NOT_INDEPENDENT_EXTERNAL','relative_change_definition':'100 * (tuned_RMSE - baseline_RMSE) / baseline_RMSE; negative is improvement','targets':comparisons},indent=2)+'\n',encoding='utf-8')
  plot_baseline_comparison(plot_data,out)
  (out/'RESULT.json').write_text(json.dumps({'scope':'TRAIN_ONLY_NESTED_OOF;NOT_INDEPENDENT_EXTERNAL','representation':'PROBABLE_ABSORBANCE_LIKE_NOT_VERIFIED;AS_STORED','prior_outer_test_labels_parsed':0,'actual_fit_calls':actual,'expected_fit_calls':MAX_FITS,'results':results},indent=2)+'\n',encoding='utf-8')
  if actual!=MAX_FITS:raise ValueError('FIT_COUNT_INCOMPLETE')
  (out/'COMPLETE').open('x').close()
 except BaseException as exc:
  (out/'FAILED.json').write_text(json.dumps({'error':type(exc).__name__,'message':str(exc),'fit_calls_started':actual,'no_automatic_retry':True},indent=2),encoding='utf-8');raise

def plot_baseline_comparison(data,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for kind in ('scatter','residual'):
  fig,axes=plt.subplots(1,2,figsize=(9.4,4.2))
  for ax,(target,(y,baseline,tuned)) in zip(axes,data.items()):
   ax.scatter(y,baseline if kind=='scatter' else baseline-y,s=17,alpha=.65,label='Fixed baseline',color='#008CA4')
   ax.scatter(y,tuned if kind=='scatter' else tuned-y,s=17,alpha=.65,label='Tuned',color='#E07964')
   if kind=='scatter':
    lo=float(min(y.min(),baseline.min(),tuned.min()));hi=float(max(y.max(),baseline.max(),tuned.max()));ax.plot([lo,hi],[lo,hi],ls='--',color='gray');ax.set_aspect('equal',adjustable='box');ax.set_ylabel('OOF prediction (%)')
   else:ax.axhline(0,ls='--',color='gray');ax.set_ylabel('OOF residual (%)')
   ax.set_xlabel('Reference (%)');ax.set_title(target+' | paired development OOF | n=98',fontsize=9);ax.legend(fontsize=8)
  fig.tight_layout()
  for ext in ('png','svg'):fig.savefig(out/('baseline_vs_tuned_'+kind+'.'+ext),dpi=300,bbox_inches='tight')
  plt.close(fig)

def plot(target,y,p,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'svg.fonttype':'none','font.family':'sans-serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
 for kind in ('oof_scatter','oof_residual'):
  fig,ax=plt.subplots(figsize=(4.8,4.2));ax.scatter(y,p if kind=='oof_scatter' else p-y,s=20,alpha=.8,color='#008CA4')
  if kind=='oof_scatter':
   lo=float(min(y.min(),p.min()));hi=float(max(y.max(),p.max()));ax.plot([lo,hi],[lo,hi],ls='--',color='gray');ax.set_aspect('equal',adjustable='box');ax.set_ylabel('OOF prediction (%)')
  else:ax.axhline(0,ls='--',color='gray');ax.set_ylabel('OOF residual (%)')
  ax.set_xlabel('Reference (%)');ax.set_title(target+' | nested OOF | n=98\nDevelopment train only, not external',fontsize=9);fig.tight_layout()
  for ext in ('png','svg'):fig.savefig(out/(target+'_'+kind+'.'+ext),dpi=300,bbox_inches='tight')
  plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('--source-zip',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--source-csv',required=True);p.add_argument('--out',required=True);p.add_argument('--allow-training-labels',action='store_true');a=p.parse_args()
 if not a.allow_training_labels:raise SystemExit('EXPLICIT_TRAINING_LABEL_AUTHORIZATION_REQUIRED')
 run(a.source_zip,Path(a.run_dir),a.source_csv,a.out)
if __name__=='__main__':main()
