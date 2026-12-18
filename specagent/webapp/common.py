import hashlib,json,os,re,time,sqlite3
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ENGINE=ROOT/'engine'
STORE=ENGINE/'web_data'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def blobsha(b):return hashlib.sha256(b).hexdigest().upper()
def sha(p):return blobsha(Path(p).read_bytes())
def digest(v):return blobsha(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 raw=json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2).encode('utf-8')
 t=p.with_name(p.name+'.'+os.urandom(6).hex()+'.tmp')
 with t.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def within(p,root):
 p=Path(p).absolute();root=Path(root).resolve()
 for q in (p,*p.parents):
  if q.exists() and (q.is_symlink() or getattr(q.lstat(),'st_file_attributes',0)&0x400):raise ValueError('REPARSE_DENIED')
 p=p.resolve();p.relative_to(root);return p
def key(v):
 if not isinstance(v,str) or not re.fullmatch('[A-Za-z0-9_-]{1,100}',v):raise ValueError('INVALID_ID')
 return v
def stamp():
 from datetime import datetime,timezone
 return datetime.now(timezone.utc).isoformat()
def boot_engine():
 import sys
 if str(ENGINE) not in sys.path:sys.path.insert(0,str(ENGINE))
 import study_runtime.frozen
 return study_runtime.frozen
def verify_engine():
 m=read(ENGINE/'SOURCE_MANIFEST.json')
 for n,e in m['files'].items():
  p=within(ENGINE/n,ENGINE)
  if sha(p)!=e['sha256'] or p.stat().st_size!=e['size']:raise ValueError('FROZEN_SOURCE_DRIFT:'+n)
 return len(m['files'])
def event(run,type,summary,**extra):
 p=Path(run)/'events.sqlite';p.parent.mkdir(parents=True,exist_ok=True)
 with sqlite3.connect(p,timeout=20) as c:
  c.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT,payload TEXT NOT NULL)')
  c.execute('BEGIN IMMEDIATE')
  v=dict(timestamp=stamp(),mode='LIVE',type=type,summary=summary,**extra)
  cur=c.execute('INSERT INTO events(payload) VALUES (?)',(json.dumps(v,ensure_ascii=False,allow_nan=False),))
  v['event_id']=cur.lastrowid
  c.execute('UPDATE events SET payload=? WHERE id=?',(json.dumps(v,ensure_ascii=False,allow_nan=False),v['event_id']))
 return v
def events(run):
 p=Path(run)/'events.sqlite'
 if not p.exists():return []
 with sqlite3.connect(p,timeout=20) as c:
  return [json.loads(v[0]) for v in c.execute('SELECT payload FROM events ORDER BY id')]
