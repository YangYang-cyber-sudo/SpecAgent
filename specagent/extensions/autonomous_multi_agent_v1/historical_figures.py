"""Copy pinned historical OOF figure triplets; never treat as upload truth."""
from pathlib import Path
import hashlib,zipfile
EXPECTED='abf5c4cb1a0f7b731ddf2492346be3da5a07d78730e024446834c9c02bdfea76'

def copy_oof(archive,run):
    archive=Path(archive);run=Path(run)
    if not archive.is_file():return {'status':'UNAVAILABLE','reason':'FORMAL_OOF_ARCHIVE_MISSING','files':[]}
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=EXPECTED:raise ValueError('HISTORICAL_OOF_ARCHIVE_HASH_MISMATCH')
    copied=[]
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        for task in ['classification','Moisture','Protein']:
            prefix='runs/formal_'+task+'/figures/'
            for png in sorted(n for n in names if n.startswith(prefix) and n.endswith('.png')):
                base=png[:-4]
                if base+'.svg' not in names or base+'.csv' not in names:continue
                stem=Path(base).name
                for ext in ('.png','.svg','.csv'):
                    payload=z.read(base+ext);dest=run/'historical_oof'/task/(stem+ext);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
                    copied.append({'path':dest.relative_to(run).as_posix(),'sha256':hashlib.sha256(payload).hexdigest(),'historical_scope':'DEVELOPMENT_OOF_NOT_CURRENT_SAMPLE_NOT_MODEL_SPECIFIC_VALIDATION'})
    return {'status':'AVAILABLE' if copied else 'NO_COMPLETE_TRIPLETS','archive_sha256':digest,'files':copied,'limitation':'Historical OOF plots are not upload-sample truth and need not validate the currently loaded model.'}
