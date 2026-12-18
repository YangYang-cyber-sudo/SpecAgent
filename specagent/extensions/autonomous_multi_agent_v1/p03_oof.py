"""Verify and render the archived fixed-baseline developmental OOF only."""
import csv,hashlib,io,json,math,zipfile
from pathlib import Path
from .p03_refit import V4_SHA,BASE,sha

def load_verified(archive):
    if sha(archive)!=V4_SHA:raise ValueError('V4_RESULT_ARCHIVE_MISMATCH')
    out={}
    with zipfile.ZipFile(archive) as z:
        cmp=json.loads(z.read('run_001/BASELINE_COMPARISON.json'))['targets']
        for target in BASE:
            c=cmp[target];data=z.read('run_001/'+target+'_baseline_oof.csv')
            if c['baseline_configuration']!=BASE[target] or hashlib.sha256(data).hexdigest().upper()!=c['baseline_oof_sha256'].upper():raise ValueError('OOF_EVIDENCE_BINDING_MISMATCH:'+target)
            rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))));ids=[r['sample_id'] for r in rows]
            if len(rows)!=98 or len(set(ids))!=98 or set(r['outer_fold'] for r in rows)!=set(map(str,range(5))):raise ValueError('OOF_IDENTITY_OR_FOLDS_INVALID:'+target)
            y=[float(r['y_true']) for r in rows];p=[float(r['y_pred']) for r in rows]
            if any(not math.isfinite(x) for x in y+p):raise ValueError('OOF_NONFINITE')
            rmse=math.sqrt(sum((a-b)**2 for a,b in zip(y,p))/len(y))
            if not math.isclose(rmse,float(c['baseline']['RMSE']),rel_tol=1e-10,abs_tol=1e-12):raise ValueError('OOF_METRIC_MISMATCH:'+target)
            from .critic import metrics
            recomputed=metrics(rows)
            for key,source_key in (('n','n'),('RMSE','RMSE'),('MAE','MAE'),('R2','R2'),('BIAS','Bias')):
                if source_key not in c['baseline']:raise ValueError('OOF_METRIC_MISSING:'+target+':'+key)
                value=recomputed[key];recorded=c['baseline'][source_key]
                if value is None or recorded is None:
                    if value is not None or recorded is not None:raise ValueError('OOF_METRIC_MISMATCH:'+target+':'+key)
                elif not math.isclose(float(value),float(recorded),rel_tol=1e-10,abs_tol=1e-12):raise ValueError('OOF_METRIC_MISMATCH:'+target+':'+key)
            out[target]={'rows':rows,'oof_sha256':hashlib.sha256(data).hexdigest().upper(),'metrics':c['baseline'],'configuration':BASE[target]}
    return out

def render(archive,out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=load_verified(archive);out=Path(out);out.mkdir(parents=True,exist_ok=False);figures=[]
    for target,v in data.items():
        y=[float(r['y_true']) for r in v['rows']];p=[float(r['y_pred']) for r in v['rows']]
        for kind in ('scatter','residual'):
            fig,ax=plt.subplots(figsize=(4.5,4));ax.scatter(y,p if kind=='scatter' else [b-a for a,b in zip(y,p)],s=16,alpha=.7)
            if kind=='scatter':
                lo=min(y+p);hi=max(y+p);ax.plot([lo,hi],[lo,hi],'--',color='gray');ax.set_ylabel('OOF prediction (%)')
            else:ax.axhline(0,ls='--',color='gray');ax.set_ylabel('OOF residual (%)')
            ax.set_xlabel('Reference (%)');ax.set_title(target+' | historical development OOF | n=98\nFixed baseline, not external validation',fontsize=9);fig.tight_layout()
            paths=[]
            for ext in ('png','svg'):
                f=out/(target+'_'+kind+'.'+ext);fig.savefig(f,dpi=300,bbox_inches='tight');paths.append({'path':f.name,'sha256':sha(f)})
            plt.close(fig);figures.append({'target':target,'kind':kind,'files':paths,'source_oof_sha256':v['oof_sha256'],'baseline_configuration':v['configuration'],'model_sha256':'NOT_YET_FITTED','scope':'HISTORICAL_DEVELOPMENT_OOF_NOT_NEW_SAMPLE'})
    return figures
