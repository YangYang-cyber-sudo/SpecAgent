"""Verify archived pilot's exact train membership, receipts, OOF metrics and ledger; no fits."""
import csv,hashlib,io,json,math,zipfile
from .common import ROOT,sha,digest
from .handoff_audit import audit
from .corn_axis import ARCHIVE_SHA,CSV_SHA
from .auto_analysis import _metrics
PATH=ROOT/'task_input/references/SPECAGENT_CORN_MODEL_INTEGRATION_V1_ACCEPTANCE.zip'
EXPECTED='7197B64C44DBB6FDC635E2457F9218D9D641FE56A0EB0A1152A5F351E0549A9F'
TARGETS=('moisture','oil','starch')
def inspect():
 if sha(PATH)!=EXPECTED:raise ValueError('PILOT_ARCHIVE_DRIFT')
 old=ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip'
 if sha(old)!=ARCHIVE_SHA:raise ValueError('TRAIN_ARCHIVE_DRIFT')
 with zipfile.ZipFile(old) as z:raw=z.read('data/corn_m5_approved_train.csv')
 if hashlib.sha256(raw).hexdigest().upper()!=CSV_SHA:raise ValueError('TRAIN_CSV_DRIFT')
 train=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))));conf=audit('corn_m5_protein__frz_v283_outer_f0')['config'];cell=conf['train_binding']['cell'];ids=[r['sample_id'] for r in train]
 if ids!=cell['train_ids'] or len(ids)!=64 or any(r['sample_id']!=r['physical_id'] for r in train):raise ValueError('TRAIN_IDENTITIES')
 with zipfile.ZipFile(PATH) as z:
  manifest=json.loads(z.read('MANIFEST.json'));entries={x['arcname']:x for x in manifest['files']}
  if len(entries)!=manifest['count']:raise ValueError('ARCHIVE_MANIFEST_INVALID')
  for n,e in entries.items():
   b=z.read(n)
   if hashlib.sha256(b).hexdigest().upper()!=e['sha256'] or len(b)!=e['bytes']:raise ValueError('ARCHIVE_MEMBER_DRIFT')
  def j(n):return json.loads(z.read(n))
  plan=j('pilot/PLAN.json');results=j('pilot/RESULT.json')
  if plan['plan_sha256']!=digest({k:v for k,v in plan.items() if k!='plan_sha256'}) or plan['fold_sha256']!=digest(cell['inner']) or plan['source_sha256']!=CSV_SHA or results['outer_truth_read']!=0 or results['final_refit']!=0 or results['new_llm']!=0:raise ValueError('PILOT_PLAN_BINDING')
  summaries={}
  for target in TARGETS:
   prefix='pilot/runs/'+target+'/';status=j(prefix+'STATUS.json');run=j(prefix+'RUN.json');result=results['targets'][target]
   if status['state']!='CREATED' or run['run_id']!=plan['runs'][target] or result['run_id']!=run['run_id']:raise ValueError('RUN_IDENTITY')
   ledger=[json.loads(x) for x in z.read(prefix+'fit_ledger.jsonl').splitlines()];calls=[x for x in ledger if x.get('event')=='ESTIMATOR_INVOKED']
   if len(calls)!=12 or any(x['phase']!='INNER' for x in calls) or len({x['identity'] for x in calls})!=12:raise ValueError('FIT_LEDGER_IDENTITY')
   entries=[];truth={r['sample_id']:float(r[target.capitalize()]) for r in train}
   for rec in result['records']:
    folder=prefix+'evaluations/'+rec['receipt_id']+'/';r=j(folder+'receipt.json')
    if r!=rec or r['status']!='VALID' or r['target']!=target or r['split_sha256']!=plan['fold_sha256'] or r['candidate'] not in plan['candidates'][target] or digest({k:v for k,v in r.items() if k!='receipt_sha256'})!=r['receipt_sha256']:raise ValueError('CANDIDATE_RECEIPT_DRIFT')
    for n,h in r['evidence'].items():
     if hashlib.sha256(z.read(folder+n)).hexdigest().upper()!=h:raise ValueError('RECEIPT_FILES_DRIFT')
    rows=j(folder+'inner_predictions.json');folds=j(folder+'inner_fold_results.json')
    if len(rows)!=64 or set(x['sample_id'] for x in rows)!=set(ids) or len({x['sample_id'] for x in rows})!=64 or len(folds)!=3:raise ValueError('OOF_MEMBERS')
    for row in rows:
     k=row['inner_fold'];
     if k not in (0,1,2) or row['sample_id'] not in cell['inner'][k]['validation_ids'] or row['physical_id']!=row['sample_id'] or row['y_true']!=truth[row['sample_id']]:raise ValueError('OOF_TRAIN_TRUTH_OR_SPLIT')
    for k,f in enumerate(folds):
     if f['inner_fold']!=k or f['train_ids']!=cell['inner'][k]['train_ids'] or f['validation_ids']!=cell['inner'][k]['validation_ids'] or set(f['train_ids'])&set(f['validation_ids']):raise ValueError('INNER_FOLD_MEMBERSHIP')
     if {x['sample_id'] for x in rows if x['inner_fold']==k}!=set(f['validation_ids']):raise ValueError('OOF_FOLD_IDENTITY')
     if f.get('fitted_state',{}).get('training_ids')!=f['train_ids']:raise ValueError('FOLD_TRAINING_IDENTITY')
     fold_metric=_metrics([x for x in rows if x['inner_fold']==k])
     if any(not math.isclose(fold_metric[name],f['metrics'][name],rel_tol=1e-10,abs_tol=1e-10) for name in ('RMSE','MAE','R2')):raise ValueError('FOLD_METRIC_MISMATCH')
    metrics=_metrics(rows)
    if any(not math.isclose(metrics[k],r['inner_metrics'][k],rel_tol=1e-10,abs_tol=1e-10) for k in ('RMSE','MAE','R2')):raise ValueError('METRIC_MISMATCH')
    expected={r['receipt_id']+':inner'+str(k) for k in (0,1,2)}
    if not expected <= {x['identity'] for x in calls}:raise ValueError('FIT_CANDIDATE_IDENTITY')
    entries.append(r)
   if len(entries)!=4 or len({r['candidate_id'] for r in entries})!=4 or result['best']!=min(entries,key=lambda r:(r['inner_metrics']['RMSE'],r['candidate_id'])):raise ValueError('PILOT_SELECTION')
   summaries[target]=dict(run_id=run['run_id'],stored_state=status['state'],candidates=4,fits=12,best=result['best'],scope='EXPLORATORY_INNER_TRAIN_ONLY')
  return dict(schema='AUDITED_CORN_3TARGET_PILOT_V1',archive_sha256=EXPECTED,fold_sha256=plan['fold_sha256'],targets=summaries,real_fits_in_archive=36,new_fits=0,outer_truth_read=0)
