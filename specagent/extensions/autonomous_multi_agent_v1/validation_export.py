"""Independent plotting-data export; never feeds outer labels into an Agent."""
import argparse
import csv
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--target',required=True,choices=('moisture','oil','protein','starch'))
    p.add_argument('--archive',required=True);p.add_argument('--paired');p.add_argument('--fold',type=int)
    p.add_argument('--out',required=True);p.add_argument('--confirm-nonblind-development-only',action='store_true');a=p.parse_args()
    if not a.confirm_nonblind_development_only:raise SystemExit('NONBLIND_DEVELOPMENT_CONFIRMATION_REQUIRED')
    from .validation_data import get
    v=get(a.target,a.archive,a.paired,a.fold);out=Path(a.out)
    if out.exists():raise SystemExit('OUTPUT_ALREADY_EXISTS')
    out.mkdir(parents=True);rows=v.pop('rows')
    with (out/'plot_data.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','y_true','y_pred']);w.writeheader()
        for row in rows:w.writerow({k:row[k] for k in w.fieldnames})
    v['title']=a.target+' | '+v['scope']+' | '+v['model_relation']+' | DEVELOPMENT_ONLY_NONBLIND; NOT AN INDEPENDENT BLIND TEST'
    (out/'plot_data_metadata.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(v['title'])

if __name__=='__main__':main()
