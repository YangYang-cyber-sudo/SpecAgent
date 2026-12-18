"""Compare already-generated historical descriptive plot rows to prior score receipts."""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from .history_figures import metrics,PINS
SCORES={1:('73E02825AE521C48A8A4481B7BA6440ACE80DC81001446AEC9854B30866521E3','4_scores/AGENT/SCORE.json'),2:('3DB004788A3B39628EEB337412E3014F3863159EDE710453F167E536F8D98C66','3_scores/AGENT/SCORE.json')}
def readcsv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def compare(actual,expected):
    for a,b in [('RMSE','RMSE'),('MAE','MAE'),('R2','R2')]:
        if not math.isclose(actual[a],float(expected[b]),rel_tol=1e-8,abs_tol=1e-9):raise ValueError('SCORE_DISAGREEMENT:'+a)
def run(plots,paper,fold1,fold2):
    plots=Path(plots);out=[]
    with zipfile.ZipFile(paper) as z:
        if hashlib.sha256(Path(paper).read_bytes()).hexdigest().upper()!=PINS['paper']:raise ValueError('PAPER_IDENTITY')
        records=readcsv(z.read('tables/fig1_per_fold.csv'))
        for fold in range(5):
            matches=[x for x in records if x['task']=='Corn-M5' and x['arm']=='AGENT_FROZEN' and int(x['fold'])==fold]
            if len(matches)!=1:raise ValueError('PROTEIN_RECEIPT_AMBIGUOUS')
            pred=[x for x in readcsv((plots/'protein/plot_data.csv').read_bytes()) if int(x['fold'])==fold]
            expected={k:matches[0][k.lower()] for k in ('RMSE','MAE','R2')};compare(metrics(pred),expected)
            out.append({'target':'protein','fold':fold,'n':len(pred),'status':'METRICS_MATCH_PUBLISHED_FROZEN_FOLD_TABLE','source':'tables/fig1_per_fold.csv'})
    for fold,path in ((1,fold1),(2,fold2)):
        raw=Path(path).read_bytes();expected_hash,member=SCORES[fold]
        if hashlib.sha256(raw).hexdigest().upper()!=expected_hash:raise ValueError('OIL_RECEIPT_ARCHIVE_IDENTITY')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:receipt=json.loads(z.read(member))
        if receipt['fold']!=fold or receipt['arm']!='AGENT' or receipt['scope']!='DEVELOPMENT_ONLY_NONBLIND':raise ValueError('OIL_RECEIPT_IDENTITY')
        pred=[x for x in readcsv((plots/'oil/plot_data.csv').read_bytes()) if int(x['fold'])==fold];m=metrics(pred);compare(m,receipt['metrics'])
        if not math.isclose(m['bias_pred_minus_true'],receipt['metrics']['BIAS'],abs_tol=1e-9):raise ValueError('OIL_BIAS_MISMATCH')
        out.append({'target':'oil','fold':fold,'n':len(pred),'status':'METRICS_AND_BIAS_MATCH_SCORE_RECEIPT','source':member})
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plots',required=True);p.add_argument('--paper',required=True);p.add_argument('--fold1',required=True);p.add_argument('--fold2',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    dest=Path(a.output)
    if dest.exists():raise ValueError('OUTPUT_EXISTS')
    result=run(a.plots,a.paper,a.fold1,a.fold2);dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
