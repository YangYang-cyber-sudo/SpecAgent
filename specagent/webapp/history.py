"""Read-only archive adapters. REPLAY never opens server-indexed paths."""
import csv,io,json,math,re,zipfile
from .common import ROOT,sha,digest,blobsha
REF=ROOT/'task_input/references'
FILES={'paper':'SPECAGENT_PAPER_DATA_V1.zip','fixed':'SPECAGENT_FIXED_BUDGET_V1(1).zip','freeze':'SPECAGENT_FINAL_FREEZE_V2.zip','corn_v11':'SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip'}
def raw(archive,member):
 if archive not in FILES:raise ValueError('ARCHIVE_NOT_REGISTERED')
 if archive=='corn_v11':
  from .corn_axis import ARCHIVE_SHA
  if sha(REF/FILES[archive])!=ARCHIVE_SHA:raise ValueError('CORN_ACCEPTANCE_ARCHIVE_DRIFT')
 if '..' in member.replace('\\','/').split('/') or member.startswith(('/','\\')):raise ValueError('ARCHIVE_PATH')
 with zipfile.ZipFile(REF/FILES[archive]) as z:
  info=z.getinfo(member)
  if info.file_size>32*1024*1024:raise ValueError('ARTIFACT_SIZE_LIMIT')
  return z.read(member)
def table(archive,member):return list(csv.DictReader(io.StringIO(raw(archive,member).decode('utf-8-sig'))))
def document(archive,member):return json.loads(raw(archive,member))
def members(archive):
 with zipfile.ZipFile(REF/FILES[archive]) as z:return z.namelist()
def metrics(rows):
 a=[float(r['y_true']) for r in rows];b=[float(r['y_pred']) for r in rows]
 if not a or len({r['sample_id'] for r in rows})!=len(a) or not all(math.isfinite(v) for v in a+b):raise ValueError('PREDICTION_IDENTITY')
 e=[v-u for u,v in zip(a,b)];m=sum(a)/len(a);ss=sum((u-m)**2 for u in a)
 return dict(n=len(a),RMSE=math.sqrt(sum(x*x for x in e)/len(e)),MAE=sum(abs(x) for x in e)/len(e),
  R2=1-sum(x*x for x in e)/ss if ss else None,BIAS=sum(e)/len(e))
def catalog():
 decisions=table('paper','tables/agent_decisions.csv');candidates=table('paper','tables/agent_executed_candidates.csv')
 runs={}
 for row in decisions:
  rid=row['run_id'];entry=runs.setdefault(rid,dict(run_id=rid,mode='REPLAY',dataset=row['dataset'],fold=row['fold'],release=row['release'],decisions=0,candidates=0,raw_status='原始文本未随包提供'))
  entry['decisions']+=1
  if row.get('timestamp_utc') and (not entry.get('created_at') or row['timestamp_utc']<entry['created_at']):entry['created_at']=row['timestamp_utc']
 for row in candidates:
  if row['run_id'] in runs:runs[row['run_id']]['candidates']+=1
 traces=document('fixed','TRACE_INDEX.json')
 for row in decisions:
  if linked_raw(row,traces):runs[row['run_id']]['raw_status']='ARCHIVED_RAW_LINKED_BY_REQUEST_ID_AND_SHA'
 for t in traces:
  rid='archive_'+t['cell']+'_'+t['arm'];e=runs.setdefault(rid,dict(run_id=rid,mode='REPLAY',dataset=t['cell'],fold=t['cell'].split('_f')[-1],release=t['arm'],decisions=0,candidates='SEE_ORIGINAL_RESULT',raw_status='ARCHIVED_RAW_AVAILABLE'))
  e['decisions']+=1
 return list(runs.values())
def linked_raw(row,traces):
 for t in traces:
  if t['arm']!='full' or t['request_id']!=row['request_id']:continue
  prefix=t['dir'].replace('\\','/')+'/'
  if document('fixed',prefix+'REQUEST.json')['request_sha256']!=row['request_sha256']:continue
  for n in set(t['files']):
   if ('RAW' in n) and blobsha(raw('fixed',prefix+n))==row['raw_response_sha256']:
    return dict(archive='fixed',member=prefix+n)
 return None
def detail(rid):
 runs=catalog()
 if rid not in {r['run_id'] for r in runs}:raise ValueError('REPLAY_NOT_FOUND')
 entry=next(r for r in runs if r['run_id']==rid)
 if rid.startswith('archive_'):
  ev=[]
  for t in document('fixed','TRACE_INDEX.json'):
   if rid!='archive_'+t['cell']+'_'+t['arm']:continue
   prefix=t['dir'].replace('\\','/')+'/'
   req=document('fixed',prefix+'REQUEST.json')
   names=sorted(set(t['files']),key=lambda n:(0 if n=='REQUEST.json' else 1 if 'PROMPT' in n else 2 if 'RAW' in n else 3 if 'DECISION' in n else 4,n))
   for n in names:
    if n=='DECISION_FORMAT.json':continue
    ev.append(dict(request_id=t['request_id'],type=n,origin='ORIGINAL_ARCHIVED_FILE',
      source=dict(archive='fixed',member=prefix+n),timestamp='SEE_ORIGINAL_RECEIPT',revision_order=req['request_id']))
  # Index is an archive file index, not chronological order. Use measured boundaries.
  def order(e):
   q=document('fixed',e['source']['member'].rsplit('/',1)[0]+'/REQUEST.json')
   return (q['payload']['budget']['evaluated'],e['request_id'],ev.index(e))
  ev=sorted(ev,key=order)
  return dict(**entry,events=ev,order_basis='REQUEST.payload.budget.evaluated THEN SOURCE FILE PHASE;NOT INVENTED_TIMESTAMP')
 ds=[r for r in table('paper','tables/agent_decisions.csv') if r['run_id']==rid]
 cs=[r for r in table('paper','tables/agent_executed_candidates.csv') if r['run_id']==rid]
 # CSV contains concise original reasons, NOT verbatim model output.
 traces=document('fixed','TRACE_INDEX.json');events=[]
 for r in sorted(ds,key=lambda x:int(x['decision'])):
  original=linked_raw(r,traces)
  events.append(dict(type='ARCHIVED_DECISION_SUMMARY',origin='CSV_ORIGINAL_SUMMARY_NOT_RAW',timestamp=r['timestamp_utc'],decision=r,
   source=original or dict(archive='paper',member='tables/agent_decisions.csv'),csv_source=dict(archive='paper',member='tables/agent_decisions.csv'),
   raw_exists=bool(original),raw_message='Linked original RAW by exact request identity and byte SHA.' if original else '原始文本未随包提供；不从服务器索引路径读取文件。'))
 return dict(**entry,events=events,candidate_records=cs)
def results():
 return dict(mode='REPLAY',scope='FROZEN_DEVELOPMENT_OUTER_NOT_PRISTINE_BLIND_TEST',
  per_fold=table('paper','tables/fig1_per_fold.csv'),summary=table('paper','tables/fig1_task_summary.csv'),
  ablation=table('fixed','THREE_ARM_PAIRED.csv'),cost=table('paper','tables/fig4_cost_vs_performance.csv'),
  supplier_tokens='UNKNOWN',supplier_fee='UNKNOWN',warnings=['Different task units must not be pooled.','Historical baselines can differ in catalogue and cost; retain version labels.'])
def verify_predictions():
 out=[]
 for n in members('paper'):
  if n.startswith('fig5_predictions/') and n.endswith('.csv'):out.append(dict(member=n,**metrics(table('paper',n))))
 if len(out)!=34:raise ValueError('EXPECTED_34_ARCHIVED_PREDICTIONS')
 # Receipt matching from full freeze and paired table, never historical result selection.
 pairs=table('fixed','PAIRED_FIVE_CELLS.csv')
 for r in pairs:
  target='Tecator' if r['cell'].startswith('tec') else 'OSSL'
  tag='frz_tec_f'+r['fold'] if target=='Tecator' else 'ossl_f'+r['fold']+'_comb_001'
  n='fig5_predictions/%s_f%s_%s.csv'%(target,r['fold'],tag)
  actual=next(v for v in out if v['member']==n)['RMSE']
  if abs(actual-float(r['full_outer_RMSE']))>1e-10:raise ValueError('OUTER_RECEIPT_MISMATCH')
 return out
