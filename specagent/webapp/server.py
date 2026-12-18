"""Loopback-only stdlib HTTP API + SSE. No cloud, shell, arbitrary-file API."""
import argparse,base64,json,mimetypes,os,secrets,sys,time
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit,parse_qs,unquote
from pathlib import Path
from .common import ROOT,STORE,read,write,key,events,within
from .store import Store
from . import history,evidence,conversation
from .intake import save_upload,load_dataset,MAX_UPLOAD
# Windows registry MIME associations are not authoritative for application assets.
MIME={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.mjs':'text/javascript; charset=utf-8',
 '.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.md':'text/markdown; charset=utf-8',
 '.csv':'text/csv; charset=utf-8','.png':'image/png','.svg':'image/svg+xml','.pdf':'application/pdf',
 '.ico':'image/x-icon','.txt':'text/plain; charset=utf-8'}
def mime_for(p):
 return MIME.get(Path(p).suffix.lower()) or mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
class App:
 def __init__(self,config):self.config=within(config,ROOT);self.store=Store();self.token=secrets.token_urlsafe(32)
 def status(self):
  cfg=read(self.config)
  return dict(mode='LOCAL_SERVER',live_enabled=cfg['enable_live'],transport_configured=bool(cfg['transport']),
   single_agent_llm_configured=bool(os.environ.get('SPECAGENT_SINGLE_LLM_ENDPOINT') and os.environ.get('SPECAGENT_SINGLE_LLM_MODEL')),
   version='1.1',live_acceptance='V1_SERVER_ACCEPTED;V11_REAL_LLM_ACCEPTANCE_NOT_RUN',
   allowed_tools=['inspect_dataset','native_BO_SOBOL','native_inner_evaluate','native_feedback_and_revise','native_refit','read_report'],
   execution='ONE_OWNED_WORKER;COOPERATIVE_CANCEL',provider_usage='UNKNOWN',
   upload_scope='DEVELOPMENT_ONLY;NO_FINAL_HOLDOUT',model_prediction='AVAILABLE_ONLY_FOR_SERVER_TRUSTED_COMPATIBLE_MODEL;NO_MODEL_UPLOAD')
class Handler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def log_message(self,*args):pass # No query/raw/credential logging.
 @property
 def app(self):return self.server.app
 def send(self,value,status=200,content_type='application/json; charset=utf-8',filename=None):
  b=json.dumps(value,ensure_ascii=False,allow_nan=False).encode() if not isinstance(value,bytes) else value
  self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(b)))
  self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
  self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
  if filename:self.send_header('Content-Disposition','attachment; filename="'+filename.replace('"','')+'"')
  self.end_headers();self.wfile.write(b)
 def checks(self,mutating=False):
  host=self.headers.get('Host','');allowed={'127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port)}
  if host not in allowed:raise PermissionError('LOOPBACK_HOST_REQUIRED')
  if self.headers.get('X-App-Token')!=self.app.token:raise PermissionError('LOCAL_APP_TOKEN_REQUIRED')
  origin=self.headers.get('Origin')
  if origin and origin not in {'http://'+h for h in allowed}:raise PermissionError('CROSS_ORIGIN_DENIED')
  if mutating and self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('JSON_BODY_REQUIRED')
 def do_GET(self):
  try:self.get()
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as e:self.send(dict(error=str(e)[:400],type=type(e).__name__),403 if isinstance(e,PermissionError) else 400)
 def get(self):
  u=urlsplit(self.path);parts=[unquote(x) for x in u.path.split('/') if x];qs=parse_qs(u.query)
  if u.path=='/api/bootstrap':
   host=self.headers.get('Host','')
   if host not in ('127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port)):raise PermissionError('HOST_DENIED')
   return self.send(dict(token=self.app.token,**self.app.status()))
  if not parts or parts[0]!='api':
   rel='index.html' if not parts else '/'.join(parts);p=within(ROOT/'static'/rel,ROOT/'static')
   if p.suffix not in ('.html','.css','.js'):raise ValueError('STATIC_TYPE')
   return self.send(p.read_bytes(),content_type=mime_for(p))
  self.checks()
  if len(parts)==5 and parts[:3]==['api','m5','research-preview'] and parts[4]=='artifact':
   from .common import sha
   rid=key(parts[3]);name=qs.get('name',[''])[0]
   folder=within(self.app.store.root/'m5_research_preview'/rid,self.app.store.root/'m5_research_preview')
   manifest=read(folder/'SHA256_MANIFEST.json')
   if name not in manifest:raise ValueError('PREVIEW_ARTIFACT_NOT_REGISTERED')
   f=within(folder/name,folder)
   if sha(f)!=manifest[name]:raise ValueError('PREVIEW_ARTIFACT_HASH_MISMATCH')
   return self.send(f.read_bytes(),content_type=mime_for(f),filename=f.name)
  if len(parts)==5 and parts[:3]==['api','single-agent','runs'] and parts[4]=='artifact':
   from .single_agent import artifact
   f=artifact(key(parts[3]),qs.get('name',[''])[0],self.app.store.root)
   return self.send(f.read_bytes(),content_type=mime_for(f),filename=f.name)
  if parts==['api','history']:
   from .corn_replay import catalog as corn_catalog
   return self.send(history.catalog()+evidence.archived_catalog()+corn_catalog())
  if parts==['api','results']:return self.send(history.results())
  if parts==['api','nir','capabilities']:
   from .nir_catalog import CATALOG
   return self.send(CATALOG)
  if parts==['api','runs']:return self.send(self.app.store.list())
  if parts==['api','worker-status']:return self.send(self.app.store.worker_status())
  if parts==['api','corn','literature']:
   from .corn_science import literature
   return self.send(literature())
  if parts==['api','datasets']:return self.send([read(p) for p in sorted((STORE/'datasets').glob('*/DATASET.json'))])
  if parts[:2]==['api','history'] and len(parts)==3:
   rid=key(parts[2])
   if rid=='corn_v11_run_ef8060d2f5eb4ece97eff326ee3857c6':
    from .corn_replay import detail
    return self.send(detail())
   return self.send(evidence.view(evidence.archived_path(rid),True) if rid.startswith('server_') else history.detail(rid))
  if len(parts)==4 and parts[:2]==['api','conversations'] and parts[3]=='messages':return self.send(conversation.history_messages(key(parts[2])))
  if parts==['api','archive']:
   a=qs.get('archive',[''])[0];m=qs.get('member',[''])[0]
   if a=='server':
    allowed={r['member']:r for r in read(evidence.ACCEPTANCE/'INDEX.json')['files']}
    if m not in allowed:raise ValueError('ARCHIVED_MEMBER_NOT_REGISTERED')
    from .common import sha
    f=within(evidence.ACCEPTANCE/m,evidence.ACCEPTANCE)
    if sha(f)!=allowed[m]['sha256']:raise ValueError('ARCHIVED_EVIDENCE_DRIFT')
    return self.send(f.read_bytes(),content_type=mime_for(f),filename=f.name)
   return self.send(history.raw(a,m),content_type='application/octet-stream',filename=m.rsplit('/',1)[-1])
  if parts==['api','corn','figures']:
   from .common import sha
   fid=key(qs.get('set',[''])[0]);name=qs.get('file',[''])[0];folder=within(self.app.store.root/'derived'/fid,self.app.store.root/'derived');idx=read(folder/'SOURCE_INDEX.json')
   if name not in idx['artifact_sha256']:raise ValueError('CORN_FIGURE_NOT_REGISTERED')
   f=within(folder/name,folder)
   if sha(f)!=idx['artifact_sha256'][name]:raise ValueError('CORN_FIGURE_DRIFT')
   return self.send(f.read_bytes(),content_type=mime_for(f),filename=f.name)
  if parts==['api','figures']:
   return self.send([p.name for p in (ROOT/'paper_figures').glob('*') if p.suffix in ('.png','.pdf','.svg','.json','.csv','.md')])
  if parts[:2]==['api','figure'] and len(parts)==3:
   p=within(ROOT/'paper_figures'/parts[2],ROOT/'paper_figures')
   return self.send(p.read_bytes(),content_type=mime_for(p),filename=p.name)
  if len(parts)>=3 and parts[:2]==['api','runs']:
   rid=key(parts[2]);p=self.app.store.path(rid)
   if len(parts)==3:return self.send(self.app.store.get(rid))
   if parts[3]=='auto' and len(parts)==4:
    from .common import sha
    name=qs.get('file',[''])[0];report=read(p/'auto/AUTO_REPORT.json')
    if name not in report['artifact_sha256']:raise ValueError('AUTO_ARTIFACT_NOT_REGISTERED')
    f=within(p/'auto'/name,p/'auto')
    if sha(f)!=report['artifact_sha256'][name]:raise ValueError('AUTO_ARTIFACT_DRIFT')
    return self.send(f.read_bytes(),content_type=mime_for(f),filename=f.name)
   if parts[3]=='view':return self.send(evidence.view(p))
   if parts[3]=='events':return self.send(events(p))
   if parts[3]=='stream':return self.sse(p)
   if parts[3]=='artifacts':
    allowed=[]
    for f in sorted(p.rglob('*')):
     if f.is_file() and '_private_model_receipts' not in (part.lower() for part in f.parts) and f.suffix.lower() in ('.json','.jsonl','.txt','.csv','.md','.html','.bin') and f.name not in ('STATUS.json',):allowed.append(f.relative_to(p).as_posix())
    return self.send(allowed)
   if parts[3]=='artifact':
    f=self.app.store.artifact(rid,qs.get('path',[''])[0]);return self.send(f.read_bytes(),content_type='application/octet-stream',filename=f.name)
  raise ValueError('ENDPOINT_NOT_FOUND')
 def sse(self,p):
  try:cursor=int(self.headers.get('Last-Event-ID','0'))
  except ValueError:raise ValueError('INVALID_EVENT_CURSOR')
  self.send_response(200);self.send_header('Content-Type','text/event-stream; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Connection','close');self.end_headers()
  end=time.monotonic()+20
  while time.monotonic()<end:
   rows=[r for r in events(p) if r['event_id']>cursor]
   for r in rows:
    self.wfile.write(('id: %s\ndata: %s\n\n'%(r['event_id'],json.dumps(r,ensure_ascii=False))).encode());cursor=r['event_id']
   if not rows:self.wfile.write(b': heartbeat\n\n')
   self.wfile.flush();time.sleep(.5)
  self.close_connection=True
 def do_POST(self):
  try:
   self.checks(True);size=int(self.headers.get('Content-Length','0'))
   if not 0<size<MAX_UPLOAD*2:raise ValueError('BODY_SIZE')
   v=json.loads(self.rfile.read(size));parts=[unquote(x) for x in urlsplit(self.path).path.split('/') if x]
   if parts==['api','m5','research-preview']:
    if set(v)!={'content_base64'}:raise ValueError('M5_RESEARCH_PREVIEW_FIELDS')
    from .m5_research_preview import run_preview
    import uuid
    rid='m5preview_'+uuid.uuid4().hex
    result=run_preview(base64.b64decode(v['content_base64'],validate=True),self.app.store.root/'m5_research_preview'/rid)
    result['run_id']=rid
    return self.send(result)
   if parts==['api','single-agent','analyze']:
    if set(v)!={'content_base64','axis_unit','representation','source'}:raise ValueError('SINGLE_AGENT_FIELDS')
    from .single_agent import analyze
    return self.send(analyze(base64.b64decode(v['content_base64'],validate=True),v['axis_unit'],v['representation'],v['source'],root=self.app.store.root))
   if parts==['api','nir','chat']:
    if v:raise ValueError('NIR_CHAT_FIELDS')
    from .nir_inspect import create_chat
    return self.send(create_chat(self.app.store))
   if parts==['api','nir','chat-upload']:
    if not {'content_base64','filename','source','axis_unit'}<=set(v) or set(v)-{'content_base64','filename','source','axis_unit','instrument','representation'}:raise ValueError('NIR_CHAT_UPLOAD_FIELDS')
    from .chat_upload import upload
    return self.send(upload(base64.b64decode(v['content_base64'],validate=True),v['filename'],v['source'],v['axis_unit'],self.app.store.root,v.get('instrument',''),v.get('representation','UNKNOWN')))
   if parts==['api','nir','auto']:
    if set(v)!={'run_id'}:raise ValueError('NIR_AUTO_FIELDS')
    from .auto_analysis import generate
    return self.send(generate(key(v['run_id']),self.app.store.root))
   if parts==['api','nir','inspect']:
    if set(v)!={'dataset_id','material','question'}:raise ValueError('NIR_INSPECT_FIELDS')
    from .nir_inspect import create
    return self.send(create(self.app.store,key(v['dataset_id']),v['material'],v['question']))
   if parts==['api','nir','discover']:
    if set(v)!={'material','axis_unit'}:raise ValueError('NIR_DISCOVERY_FIELDS')
    from .nir_catalog import discover
    return self.send(discover(v['material'],v['axis_unit']))
   if parts==['api','corn','figures']:
    if set(v)!={'run_id','archive'} or type(v['archive']) is not bool:raise ValueError('CORN_FIGURE_FIELDS')
    from .auto_analysis import generate_corn
    return self.send(generate_corn(key(v['run_id']),v['archive'],self.app.store.root))
   if parts==['api','corn','datasets']:
    if set(v)!={'content_base64','mapping','development_only_confirmed'} or v['development_only_confirmed'] is not True:raise ValueError('DEVELOPMENT_ONLY_ATTESTATION_REQUIRED')
    from .corn_data import save_corn
    return self.send(save_corn(base64.b64decode(v['content_base64'],validate=True),v['mapping'],self.app.store.root))
   if parts==['api','corn','multi-agent','runs']:
    if set(v) not in ({'dataset_id','goal','seed','authorize_real_llm','development_only_confirmed','sealed_p01_replay'},{'dataset_id','goal','seed','authorize_real_llm','development_only_confirmed','sealed_p01_replay','research_preview'},{'dataset_id','goal','seed','authorize_real_llm','development_only_confirmed','sealed_p01_replay','research_preview','m5_candidate'}) or type(v.get('research_preview',False)) is not bool or type(v.get('m5_candidate',False)) is not bool or (v.get('research_preview',False) and v.get('sealed_p01_replay')) or (v.get('m5_candidate',False) and not v.get('research_preview',False)) or v['authorize_real_llm'] is not True or v['development_only_confirmed'] is not True or type(v['sealed_p01_replay']) is not bool:raise ValueError('MULTI_AGENT_EXPLICIT_AUTHORIZATION_REQUIRED')
    from .native import app_config
    from .corn_data import load_corn
    from .corn_science import create
    app_config(self.app.config)
    uid=key(v['dataset_id']);_,ys,_=load_corn(uid,self.app.store.root)
    if ys:raise ValueError('MULTI_AGENT_UNLABELLED_ONLY_NO_FIT')
    with self.app.store.lock:
     info=create(self.app.store,uid,v['goal'],'ACTIVE_AGENT',v['seed'],research_preview=v.get('research_preview',False));path=self.app.store.path(info['run_id']);record=read(path/'RUN.json')
     record['multi_agent']={'mode':'FULL_SPECAGENT','allow_fits':False,'sealed_p01_replay':v['sealed_p01_replay'],'real_llm_authorized':True,'research_preview':v.get('research_preview',False),'m5_candidate':v.get('m5_candidate',False)};write(path/'RUN.json',record)
    return self.send(self.app.store.get(info['run_id']))
   if parts==['api','corn','runs']:
    if set(v)!={'dataset_id','goal','science_mode','seed'}:raise ValueError('CORN_RUN_FIELDS')
    from .corn_science import create
    return self.send(create(self.app.store,key(v['dataset_id']),v['goal'],v['science_mode'],v['seed']))
   if parts==['api','datasets']:
    if set(v)!={'content_base64','mapping','development_only_confirmed'} or v['development_only_confirmed'] is not True:raise ValueError('DEVELOPMENT_ONLY_ATTESTATION_REQUIRED')
    return self.send(save_upload(base64.b64decode(v['content_base64'],validate=True),v['mapping']))
   if parts==['api','runs']:
    if set(v)!={'dataset_id','goal','cap','seed'}:raise ValueError('RUN_FIELDS')
    from .native import app_config
    app_config(self.app.config,require_live=False) # Creating a task is not authorization to train.
    _,meta=load_dataset(key(v['dataset_id']))
    if meta.get('chat_upload',{}).get('training_authorized') is False:raise ValueError('CHAT_UPLOAD_INSPECTION_ONLY_REUPLOAD_WITH_TRAINING_ATTESTATION')
    if not meta['diagnostic']['ready_for_research']:
     if not meta['diagnostic'].get('target_available'):raise ValueError('UNLABELED_SUPERVISED_TRAINING_REQUIRES_LABELS_USE_CORN_HYPOTHESIS_ONLY')
     raise ValueError(meta['diagnostic']['reason'])
    return self.send(self.app.store.create(v['dataset_id'],v['goal'],v['cap'],v['seed']))
   if parts==['api','nir','predict']:
    if set(v)!={'run_id','dataset_id','material'}:raise ValueError('NIR_PREDICTION_FIELDS')
    from .nir_catalog import approved_model
    approved_model(key(v['run_id']),v['material'],self.app.store.root)
    # Existing sealed-model engine enforces axis, channel, unit and sample identity.
    v={'run_id':v['run_id'],'dataset_id':v['dataset_id']};parts=['api','predict']
   if parts==['api','predict']:
    if set(v)!={'run_id','dataset_id'}:raise ValueError('PREDICTION_FIELDS')
    import subprocess
    rid=key(v['run_id']);uid=key(v['dataset_id'])
    cmd=[sys.executable,'-X','utf8','-B','-s','-m','webapp.predict','--run-id',rid,'--dataset-id',uid]
    proc=subprocess.run(cmd,cwd=ROOT,capture_output=True,shell=False,timeout=90)
    if proc.returncode:return self.send(dict(error='PREDICTION_BLOCKED_IDENTITY_OR_COMPATIBILITY;NO_FIT_EXECUTED',message='当前没有与该光谱兼容且经过验证的定量模型，因此不能可靠预测成分含量。',type='ValueError'),400)
    return self.send(json.loads(proc.stdout))
   if len(parts)==4 and parts[:2]==['api','conversations']:
    rid=key(parts[2]);action=parts[3]
    if action=='ask':
     if set(v)!={'text','engine','authorize_real_llm'}:raise ValueError('QA_FIELDS')
     if v['engine']=='RECEIPTS' and v['authorize_real_llm'] is False:return self.send(conversation.lookup(rid,v['text']))
     if v['engine']=='HEADLESS' and v['authorize_real_llm'] is True:
      from .native import app_config
      app_config(self.app.config)
      return self.send(self.app.store.launch_qa(rid,v['text'],self.app.config))
     raise ValueError('EXPLICIT_READ_ONLY_LLM_AUTHORIZATION_REQUIRED')
    if action=='modify':
     if set(v)!={'text','confirmed'}:raise ValueError('MODIFICATION_FIELDS')
     return self.send(conversation.modify(rid,v['text'],v['confirmed']))
    raise ValueError('CONVERSATION_ACTION')
   if len(parts)==4 and parts[:2]==['api','runs']:
    rid=key(parts[2]);action=parts[3]
    if action=='message':
     if set(v)!={'text'} or not isinstance(v['text'],str) or not 1<=len(v['text'])<=2000:raise ValueError('MESSAGE_LENGTH')
     if read(self.app.store.path(rid)/'RUN.json').get('kind')=='CORN_SCIENCE_V1' and len(v['text'].encode('utf-16-le'))//2>500:raise ValueError('CORN_USER_NOTE_MAX_500_UTF16_NO_SILENT_TRUNCATION')
     from .common import event
     return self.send(event(self.app.store.path(rid),'USER_MESSAGE',v['text'],scope='ADVISORY_NEXT_REQUEST_NOT_RAW_OVERRIDE'))
    if v:raise ValueError('NO_EXTRA_ACTION_ARGUMENTS')
    if action in ('start','resume'):return self.send(self.app.store.launch(rid,self.app.config))
    if action=='cancel':return self.send(self.app.store.cancel(rid))
   raise ValueError('ENDPOINT_NOT_FOUND')
  except Exception as e:
   code=str(e)[:400];messages={
    'EXPLICIT_SPECTRAL_COLUMNS_REQUIRED':'请上传标准宽表：每行一个样本，至少三列递增波长；聊天附件另支持 wavelength/absorbance 两列纵表。',
    'EXPLICIT_AXIS_REQUIRED':'无法识别光谱列的波长。请用数字/nm_波长列名，或显式填写同长度的递增波长轴。',
    'AXIS_ORDER_OR_LENGTH':'波长轴必须为有限数字、严格递增，且与光谱列数量一致。',
    'NUMERIC_VALUES_REQUIRED_NO_SILENT_IMPUTATION':'光谱和标签必须是数值；请检查空值、文本和列映射。',
    'NONFINITE_DATA':'数据包含缺失或非有限数值，请检查后重新上传。',
    'RECTANGULAR_DATA_REQUIRED':'每一行的列数必须与表头一致。',
    'EMPTY_DATA':'文件至少需要表头和一条样本。',
    'DATA_SOURCE_DECLARATION_REQUIRED':'请填写数据来源与合法使用依据。'}
   self.send(dict(error=code,message=messages.get(code,code),type=type(e).__name__),403 if isinstance(e,PermissionError) else 400)
def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--config',default=str(ROOT/'WEB_CONFIG.json'));a=p.parse_args()
 if not 1024<=a.port<=65535:raise ValueError('PORT_RANGE')
 app=App(a.config);http=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);http.daemon_threads=True;http.app=app
 print('SpecAgent http://127.0.0.1:%d  LIVE requires operator-enabled config; no experiment auto-started.'%a.port,flush=True)
 try:http.serve_forever()
 finally:http.server_close()
if __name__=='__main__':main()
