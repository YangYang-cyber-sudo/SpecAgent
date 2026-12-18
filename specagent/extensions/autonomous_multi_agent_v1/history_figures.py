"""Render isolated historical development evidence. Never used by Agent search."""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
PINS={'paper':'2DF93EBA30F0FFE534D664294F03315A526310CBC63877F47CCAA6CFDBAF3A53','four':'CC4E8FDC4F7C44F11A731F63816C8A329E2F148C7F23F246DEE650CAD5EE5617','oil':'048CD8927E216964512C76600B3DB1EA4825F993C689714516958CC5217D90CB'}
def archive(path,kind):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest().upper()!=PINS[kind]:raise ValueError('ARCHIVE_IDENTITY:'+kind)
    z=zipfile.ZipFile(io.BytesIO(b))
    if len(z.namelist())!=len(set(z.namelist())):raise ValueError('DUPLICATE_ARCHIVE_MEMBER')
    return z
def rows(data):return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline='')))
def metrics(rr):
    a=np.array([float(r['y_true']) for r in rr]);b=np.array([float(r['y_pred']) for r in rr]);d=b-a
    if len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all() or np.sum((a-a.mean())**2)==0:raise ValueError('INVALID_ROWS')
    return {'n':len(a),'RMSE':float(np.sqrt(np.mean(d*d))),'MAE':float(np.mean(np.abs(d))),'R2':float(1-np.sum(d*d)/np.sum((a-a.mean())**2)),'bias_pred_minus_true':float(np.mean(d))}
def validate(rr, expected, require_physical):
    ids=[x['sample_id'] for x in rr]
    if len(rr)!=expected or len(set(ids))!=len(ids):raise ValueError('COUNT_OR_DUPLICATE_SAMPLE')
    physical=[x.get('physical_id','') for x in rr]
    if require_physical and (not all(physical) or len(set(physical))!=len(physical)):raise ValueError('PHYSICAL_ID_MISSING_OR_DUPLICATE')
    if all(physical) and len(set(physical))!=len(physical):raise ValueError('DUPLICATE_PHYSICAL_ID')
    return 'PRESENT_UNIQUE' if all(physical) else 'UNVERIFIED_NOT_IN_SOURCE'
def save(rr,target,scope,out,source):
    n=80 if target=='protein' else 42 if target=='oil' else 64
    physical=validate(rr,n,target!='protein');m=metrics(rr);dest=out/target;dest.mkdir(parents=True,exist_ok=False)
    with (dest/'plot_data.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','physical_id','fold','y_true','y_pred','residual_pred_minus_true','source']);w.writeheader()
        for r in rr:w.writerow({'sample_id':r['sample_id'],'physical_id':r.get('physical_id','UNKNOWN_NOT_IN_SOURCE'),'fold':r.get('fold',r.get('inner_fold','UNKNOWN')),'y_true':r['y_true'],'y_pred':r['y_pred'],'residual_pred_minus_true':float(r['y_pred'])-float(r['y_true']),'source':r.get('source',source)})
    y=np.array([float(r['y_true']) for r in rr]);p=np.array([float(r['y_pred']) for r in rr]);lo=min(y.min(),p.min());hi=max(y.max(),p.max())
    for kind in ('scatter','residual'):
        fig,ax=plt.subplots(figsize=(3.5,3.4));ax.scatter(y,p if kind=='scatter' else p-y,s=17,color='#137f94',alpha=.75)
        if kind=='scatter':ax.plot([lo,hi],[lo,hi],ls='--',lw=.8,color='#555555')
        else:ax.axhline(0,ls='--',lw=.8,color='#555555')
        ax.set_xlabel('Reference (unit UNKNOWN)');ax.set_ylabel('Prediction (unit UNKNOWN)' if kind=='scatter' else 'Prediction − reference (unit UNKNOWN)')
        ax.set_title(target.capitalize()+' | '+scope+'\nn='+str(n)+'; nonblind historical evaluation' + ('; multiple models' if target in ('oil','protein') else ''),fontsize=9)
        fig.tight_layout()
        fig.savefig(dest/(kind+'.svg'))
        fig.savefig(dest/(kind+'.pdf'))
        fig.savefig(dest/(kind+'.png'),dpi=600)
        plt.close(fig)
    return {'target':target,'scope':scope,'metrics':m,'physical_id':physical,'source':source,'independent_blind_test':False,'unit':'UNKNOWN','dry_wet_basis':'UNKNOWN','linked_to_current_model':'NOT_ESTABLISHED'}
def run(paper,four,oil,out):
    out=Path(out)
    if out.exists():raise ValueError('OUTPUT_ALREADY_EXISTS')
    out.mkdir(parents=True)
    results=[]
    with archive(four,'four') as z:
        index=json.loads(z.read('figures/SOURCE_INDEX.json'))['figures']
        for target in ('moisture','starch'):
            entry=index[target]; rr=rows(z.read('figures/'+entry['table'])); calc=metrics(rr)
            for k in ('RMSE','MAE','R2'):
                if not math.isclose(calc[k],entry['metrics'][k],rel_tol=1e-9,abs_tol=1e-10):raise ValueError('SOURCE_RECEIPT_MISMATCH:'+target+':'+k)
            results.append(save(rr,target,'INNER OOF',out,entry['source_member']))
    with archive(oil,'oil') as z:
        rr=rows(z.read('figures_query/FIG_F_plot_data.csv'))
        if {int(r['fold']) for r in rr}!={1,2} or any(sum(int(x['fold'])==f for x in rr)!=21 for f in (1,2)):raise ValueError('OIL_FOLD_MEMBERSHIP')
        results.append(save(rr,'oil','DEVELOPMENT OUTER',out,'Oil V3: figures_query/FIG_F_plot_data.csv'))
    with archive(paper,'paper') as z:
        index=json.loads(z.read('fig5_predictions/INDEX.json')); entries=[r for r in index if r.get('dataset')=='CORN_80X700_M5']
        if len(entries)!=5 or {r['fold'] for r in entries}!=set(range(5)):raise ValueError('PROTEIN_FOLD_INDEX')
        rr=[]
        for e in entries:
            raw=z.read('fig5_predictions/'+e['file'])
            if hashlib.sha256(raw).hexdigest().upper()!=e['sha256'].upper():raise ValueError('PROTEIN_RECEIPT_HASH')
            part=rows(raw)
            if len(part)!=e['n']:raise ValueError('PROTEIN_FOLD_COUNT')
            for row in part:row.update(fold=e['fold'],source=e['file'])
            rr+=part
        results.append(save(rr,'protein','DEVELOPMENT OUTER',out,'frozen 5-fold Agent predictions, 5 models; not f0 shadow model validation'))
    (out/'HISTORY_METRICS.json').write_text(json.dumps({'results':results,'predictions_are_historical':True,'agent_search_access':'PROHIBITED','new_fits':0},indent=2)+'\n',encoding='utf-8')
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paper',required=True);p.add_argument('--four',required=True);p.add_argument('--oil',required=True);p.add_argument('--out',required=True);p.add_argument('--confirm-historical-nonblind',action='store_true');a=p.parse_args()
    if not a.confirm_historical_nonblind:raise SystemExit('EXPLICIT_HISTORICAL_REPORT_CONFIRMATION_REQUIRED')
    print(json.dumps(run(a.paper,a.four,a.oil,a.out),indent=2))
