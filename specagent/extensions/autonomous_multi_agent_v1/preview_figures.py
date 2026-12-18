"""Render only this input's checked local contributions; copy pinned global figures."""
import hashlib,io,zipfile
from pathlib import Path
import numpy as np
from .shadow_models import MODELS
from .scientific_evidence import check_contribution
from .replay_evidence import ARCHIVE_SHA

def create(run, shadow, archive):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from webapp.auto_analysis import _save
    out=Path(run)/'preview_contribution_figures';out.mkdir(exist_ok=False)
    figures=[];ref=None;manifest={}
    if Path(archive).is_file():
        raw=Path(archive).read_bytes()
        if hashlib.sha256(raw).hexdigest().upper()!=ARCHIVE_SHA:raise ValueError('PREVIEW_FIGURE_ARCHIVE_MISMATCH')
        ref=zipfile.ZipFile(io.BytesIO(raw))
        import json
        manifest={x['arcname']:x for x in json.loads(ref.read('MANIFEST.json'))['files']}
    try:
        for r in shadow['targets']:
            t=r.get('target');c=r.get('contribution',{})
            if t not in MODELS or r.get('status') not in ('TRAINING_REPLAY_ONLY','DEVELOPMENT_ONLY_SHADOW') or r.get('model_sha256')!=MODELS[t] or r.get('critic_check',{}).get('status')!='CHECKED' or c.get('status')!='SUPPORTED':continue
            check_contribution(c,r['raw_prediction'],t)
            local=np.asarray(c['local_contributions'],float);axis=np.asarray(c['axis_nm'],float)
            fig,ax=plt.subplots(figsize=(4.4,3.4));ax.plot(axis,local,color='#137f94',lw=.9);ax.axhline(0,color='#555',lw=.6,ls='--')
            ax.set(xlabel='Wavelength (nm)',ylabel='Contribution to prediction (unit UNKNOWN)',title=t+' | TRAINING REPLAY ONLY');fig.tight_layout()
            stem=t+'_local_contribution';_save(fig,out/stem);figures.append({'target':t,'kind':'LOCAL_CONTRIBUTION','source':'CURRENT_MODEL_CALCULATION','source_receipt':'MULTI_AGENT_REPORT.json','source_target':t,'path':'preview_contribution_figures/'+stem+'.png','sha256':hashlib.sha256((out/(stem+'.png')).read_bytes()).hexdigest().upper()})
            if ref:
                for kind in ('vip','standardized_coefficient'):
                    name='figures_600dpi/'+t+'_'+kind+'.png';b=ref.read(name);e=manifest[name]
                    if hashlib.sha256(b).hexdigest().upper()!=e['sha256'].upper() or len(b)!=e['bytes']:raise ValueError('PREVIEW_FIGURE_MEMBER_MISMATCH')
                    dest=t+'_'+kind+'.png';(out/dest).write_bytes(b);figures.append({'target':t,'kind':kind.upper(),'source':'PINNED_ARCHIVED_SAME_MODEL','path':'preview_contribution_figures/'+dest,'sha256':hashlib.sha256(b).hexdigest().upper(),'archive_sha256':ARCHIVE_SHA})
    finally:
        if ref:ref.close()
    return figures
