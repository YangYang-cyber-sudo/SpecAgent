"""Read-only verification of the user-provided frozen asset handoff. Never loads joblib."""
import hashlib,json,zipfile
from .common import ROOT,digest
ARCHIVE=ROOT/'task_input/references/SPECAGENT_MODEL_ASSET_HANDOFF.zip'
ARCHIVE_SHA='F2AE094D0E1ADA8C894D6B2FFC20EE6679088EDF094F3E713356E9ACCC75117B'
ALIASES=('corn_m5_protein__frz_v283_outer_f0','corn_m5_protein__official_001_outer0_agent','tecator_fat__frz_v283_outer_f1','tecator_fat__official_001_outer0_agent')
def read_archive():
 raw=ARCHIVE.read_bytes()
 if hashlib.sha256(raw).hexdigest().upper()!=ARCHIVE_SHA:raise ValueError('HANDOFF_ARCHIVE_DRIFT')
 return zipfile.ZipFile(__import__('io').BytesIO(raw))
def audit(alias):
 if alias not in ALIASES:raise ValueError('UNKNOWN_MODEL_ASSET')
 prefix='assets/'+alias+'/'
 with read_archive() as z:
  manifest=json.loads(z.read('MANIFEST.json'));es={e['arcname']:e for e in manifest['files']}
  if len(es)!=manifest['count']:raise ValueError('HANDOFF_MANIFEST_INVALID')
  for name,e in es.items():
   b=z.read(name)
   if len(b)!=e['bytes'] or hashlib.sha256(b).hexdigest().upper()!=e['sha256']:raise ValueError('HANDOFF_MEMBER_DRIFT')
  def j(n):return json.loads(z.read(prefix+n))
  asset=j('ASSET.json');config=j('RUN_CONFIG.json');binding=j('MODEL_BINDING.json');selection=j('selection_seal.json');deployment=j('deployment_seal.json');receipt=j('DEPLOYED_CANDIDATE_RECEIPT.json');blob=z.read(prefix+'selected_model.joblib')
  for obj,k in ((config,'config_sha'),(selection,'selection_sha256'),(deployment,'deployment_sha256')):
   if obj[k]!=digest({a:b for a,b in obj.items() if a!=k}):raise ValueError('SEAL_DIGEST_MISMATCH')
  sha=hashlib.sha256(blob).hexdigest().upper();cell=config['train_binding']['cell'];cand=deployment['deployed_candidate']
  if sha!=binding['sha256'] or sha!=asset['model']['sha256'] or binding['candidate_id']!=cand['candidate_id'] or receipt['candidate_id']!=binding['candidate_id'] or receipt['candidate']!=cand or deployment['fitted_state']['candidate']!=cand or receipt['status']!='VALID':raise ValueError('MODEL_CANDIDATE_BINDING_MISMATCH')
  if deployment['selection_sha256']!=selection['selection_sha256'] or binding['selection_sha']!=selection['selection_sha256']:raise ValueError('MODEL_SELECTION_BINDING_MISMATCH')
  if deployment['training_ids']!=cell['train_ids'] or deployment['fitted_state']['training_ids']!=cell['train_ids'] or selection['training_ids']!=cell['train_ids'] or binding['training_ids_sha']!=digest(cell['train_ids']) or cell['validation_ids']:raise ValueError('MODEL_TRAINING_MEMBERS_MISMATCH')
  if deployment['outer_feedback_used'] is not False:raise ValueError('OUTER_FEEDBACK_USED')
  score=j('SCORE_RECEIPT.json') if prefix+'SCORE_RECEIPT.json' in z.namelist() else None
  if score and (score['config_sha']!=config['config_sha'] or score['exposure']!='DEVELOPMENT_ONLY_NOT_FINAL'):raise ValueError('SCORE_BINDING_MISMATCH')
  return dict(alias=alias,model_sha256=sha,dataset_id=asset['dataset_id'],candidate=cand,training_ids=cell['train_ids'],binding=binding,config=config,selection=selection,deployment=deployment,score=score,inner_metrics=receipt['inner_metrics'],deserialized=False)
