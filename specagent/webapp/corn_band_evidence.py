"""Read completed study evidence; recompute paired metrics and verify fit ledgers."""
import json,math
from .common import STORE,read,sha,digest
from .corn_applicability import training
from .handoff_audit import audit
from .reviewed_handoff import ALIAS
from .pilot_evidence import inspect
from .auto_analysis import _metrics

def load(root=STORE):
 from tools.corn_band_study import BANDS
 p=root/'corn_band_studies/frozen_v3';result_path=p/'RESULT.json'
 if not result_path.exists():return None
 r=read(result_path);plan=read(p/'PLAN.json');hist=inspect();a=audit(ALIAS);folds=a['config']['train_binding']['cell']['inner'];ids=a['training_ids'];_,ys=training();truth={t:dict(zip(ids,y.tolist())) for t,y in ys.items()}
 if r.get('status')!='COMPLETE' or r.get('actual_fits')!=24 or r.get('holdout_reads')!=0 or r.get('LLM')!=0 or plan.get('sha256')!=digest({k:v for k,v in plan.items() if k!='sha256'}) or r.get('plan_sha256')!=plan['sha256'] or plan.get('fold_sha256')!=hist['fold_sha256'] or plan.get('bands')!={k:list(v) for k,v in BANDS.items()}:raise ValueError('BAND_STUDY_IDENTITY')
 for name,h in r.get('artifact_sha256',{}).items():
  from .common import within
  if sha(within(p/name,p))!=h:raise ValueError('BAND_STUDY_ARTIFACT_DRIFT')
 for t in BANDS:
  expected=a['candidate'] if t=='protein' else hist['targets'][t]['best']['candidate']
  if plan['candidates'][t]!=expected:raise ValueError('BAND_CANDIDATE_DRIFT')
  full=[];deleted=[]
  for i,fold in enumerate(folds):
   paired=[]
   for name,rows in (('full',full),('deleted',deleted)):
    d=p/t/('fold_%d'%i)/name;complete=read(d/'COMPLETE.json');pred=read(d/'PREDICTIONS.json');ledger=[json.loads(x) for x in (d/'fit_ledger.jsonl').read_text().splitlines() if x.strip()];calls=[x for x in ledger if x.get('event')=='ESTIMATOR_INVOKED']
    if complete.get('fits')!=1 or complete.get('predictions_sha256')!=sha(d/'PREDICTIONS.json') or len(calls)!=1 or calls[0].get('phase')!='INNER' or calls[0].get('training_ids')!=fold['train_ids'] or [x['sample_id'] for x in pred]!=fold['validation_ids'] or any(x['y_true']!=truth[t][x['sample_id']] or x['physical_id']!=x['sample_id'] for x in pred):raise ValueError('BAND_PAIR_FOLD_IDENTITY')
    rows.extend(pred)
    paired.append(_metrics(pred))
   recorded=r['targets'][t]['folds'][i]
   if recorded['fold']!=i or any(not math.isclose(paired[j][k],recorded[name][k],rel_tol=1e-9,abs_tol=1e-9) for j,name in enumerate(('full','deleted')) for k in ('RMSE','MAE','R2')) or not math.isclose(recorded['delta_rmse'],paired[1]['RMSE']-paired[0]['RMSE'],rel_tol=1e-9,abs_tol=1e-9):raise ValueError('BAND_FOLD_METRIC_DRIFT')
  f=_metrics(full);d=_metrics(deleted);record=r['targets'][t]
  if any(not math.isclose(f[k],record['full'][k],rel_tol=1e-9,abs_tol=1e-9) or not math.isclose(d[k],record['deleted'][k],rel_tol=1e-9,abs_tol=1e-9) for k in ('RMSE','MAE','R2')) or not math.isclose(record['delta_pooled_rmse'],d['RMSE']-f['RMSE'],rel_tol=1e-9,abs_tol=1e-9):raise ValueError('BAND_RESULT_DRIFT')
 return r
