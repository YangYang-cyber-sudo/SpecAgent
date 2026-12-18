"""Immutable copy of the user-provided server acceptance, only REPLAY."""
from .common import ROOT,read,sha
from .corn_axis import ARCHIVE_SHA
ID='corn_v11_run_ef8060d2f5eb4ece97eff326ee3857c6'
RUN=ROOT/'evidence/corn_v11/run_v11'

def catalog():
    if not (RUN/'RUN.json').exists():return []
    info=read(RUN/'RUN.json')
    return [dict(run_id=info['run_id'],archive_id=ID,mode='REPLAY',state=read(RUN/'STATUS.json')['state'],dataset='Corn M5 · 真实服务器验收',fold='INNER',created_at=info['created_at'],read_only=True)]

def detail():
    if sha(ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip')!=ARCHIVE_SHA:raise ValueError('CORN_ACCEPTANCE_ARCHIVE_DRIFT')
    # Verify each copied run member against the archive before projecting it.
    import zipfile,hashlib
    with zipfile.ZipFile(ROOT/'task_input/references/SPECAGENT_CORN_MVP_V11_ACCEPTANCE.zip') as z:
        for p in RUN.rglob('*'):
            if p.is_file():
                member='run_v11/'+p.relative_to(RUN).as_posix()
                if hashlib.sha256(z.read(member)).hexdigest().upper()!=sha(p):raise ValueError('CORN_REPLAY_EVIDENCE_DRIFT')
    from .corn_science import view
    return view(RUN,archived=True)
