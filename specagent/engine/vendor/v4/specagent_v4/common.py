import hashlib
import json
import os
from pathlib import Path
import numpy as np


class Blocked(RuntimeError): pass


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest().upper()


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest().upper()


def read(p):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise Blocked('DUPLICATE_JSON_KEY')
            d[k]=v
        return d
    return json.loads(Path(p).read_text(encoding='utf-8-sig'),object_pairs_hook=pairs,
        parse_constant=lambda s:(_ for _ in ()).throw(Blocked('NONFINITE_JSON')))


def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:
        json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=2); f.flush(); os.fsync(f.fileno())


def safe(p):
    p=Path(p)
    if not p.is_absolute(): raise Blocked('ABSOLUTE_PATH_REQUIRED')
    for q in (p,)+tuple(p.parents):
        if q.exists() and (q.is_symlink() or getattr(q.lstat(),'st_file_attributes',0)&0x400): raise Blocked('REPARSE_PATH_DENIED')
    return p.resolve()


def within(p,root):
    try: safe(p).relative_to(safe(root)); return True
    except ValueError: return False


def bound(b):
    if set(b)!={'path','sha256'} or sha(safe(b['path']))!=b['sha256']: raise Blocked('FILE_BINDING_DRIFT')
    return safe(b['path'])


def tree(root): return {p.relative_to(root).as_posix():sha(safe(p)) for p in sorted(safe(root).rglob('*.py'))}


def metrics(y,p):
    y,p=np.asarray(y,float).ravel(),np.asarray(p,float).ravel()
    if y.shape!=p.shape or not len(y) or not np.isfinite(np.r_[y,p]).all(): raise Blocked('INVALID_PREDICTIONS')
    error=p-y; sst=float(np.sum((y-y.mean())**2))
    return dict(n=len(y),RMSE=float(np.sqrt(np.mean(error**2))),MAE=float(np.mean(abs(error))),
        R2=float(1.-np.sum(error**2)/sst) if sst>0 else None,BIAS=float(error.mean()))


def event(path,kind,**kw):
    from datetime import datetime,timezone
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(event=kind,timestamp_utc=datetime.now(timezone.utc).isoformat(),**kw),allow_nan=False)+'\n'); f.flush()
