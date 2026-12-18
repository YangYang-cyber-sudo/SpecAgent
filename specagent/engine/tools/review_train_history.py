"""Read only original training receipts; no outer predictions, labels or model load."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,safe,sha,read,write,digest,new_output,metrics


def review(config,config_sha,out):
    p=safe(config)
    if sha(p)!=config_sha:raise Blocked('CONFIG_SHA')
    c=read(p)
    if digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha'] or digest(c['train_binding'])!=c['contract']['train_binding_sha']:raise Blocked('SOURCE_TRAIN_BINDING')
    b=c['train_binding'];task=b['source'];root=safe(c['output']);packet=task['train']
    from study_runtime.dataset_profiles import train_bound
    with np.load(train_bound(packet),allow_pickle=False) as a:
        ids=a['sample_ids'].tolist();groups=a['group_ids'].tolist();truth=dict(zip(ids,a['y'].tolist()))
    if ids!=b['cell']['train_ids'] or set(ids)&set(b['cell']['validation_ids']):raise Blocked('TRAIN_ONLY_SCOPE')
    rows=[]
    for folder in sorted(root.glob('candidate_*')):
        folder=safe(folder);folder.relative_to(root)
        if not folder.is_dir() or not (folder/'receipt.json').exists():continue
        r=read(folder/'receipt.json');item=dict(index=len(rows),candidate=r['candidate'],status=r['status'],fit_episodes=r['fit_episodes'])
        if r['status']=='VALID':
            path=folder/'inner_predictions.json'
            if sha(path)!=r['evidence']['inner_predictions_sha256']:raise Blocked('INNER_PREDICTION_SHA')
            oof=read(path)
            if len(oof)!=len(ids) or {v['sample_id'] for v in oof}!=set(ids) or any(v['y_true']!=truth[v['sample_id']] for v in oof):raise Blocked('OOF_NOT_TRAIN_ONLY')
            for i,f in enumerate(b['cell']['inner']):
                if [v['sample_id'] for v in oof if v['inner_fold']==i]!=f['validation_ids']:raise Blocked('OOF_SPLIT')
            m=metrics([v['y_true'] for v in oof],[v['y_pred'] for v in oof])
            if m!=r['inner_metrics']:raise Blocked('INNER_METRICS')
            item['inner_metrics']=m
        rows.append(item)
    decisions=[]
    for request in root.glob('requests/*/REQUEST.json'):
        q=read(request)
        if digest({k:v for k,v in q.items() if k!='request_sha256'})!=q['request_sha256']:raise Blocked('REQUEST_SHA')
        for path in request.parent.glob('DECISION_*.json'):
            d=read(path)
            if d['request_sha256']!=q['request_sha256']:raise Blocked('DECISION_REQUEST_BINDING')
            decisions.append(dict(boundary=q['payload']['budget']['evaluated'],card=d['card'],plan=d['plan'],request_sha256=q['request_sha256']))
    snapshots=[]
    for n in sorted({min(k,len(rows)) for k in (4,8,12,16,20,24)}):
        valid=[r for r in rows[:n] if r['status']=='VALID']
        snapshots.append(dict(position=n,model_attempts={m:sum(r['candidate']['model']==m for r in rows[:n]) for m in c['contract']['models']},
            best_inner=min((r['inner_metrics']['RMSE'] for r in valid),default=None)))
    value=dict(schema='V24_READONLY_TRAIN_HISTORY_V1',config_sha256=config_sha,dataset=c['contract']['dataset_id'],
        target=task['target'],unit=task['unit'],group_semantics=task['group_semantics'],actual_train_group_count=len(set(groups)),
        cell=dict(seed=b['cell']['seed'],fold=b['cell']['fold']),source_profile_sha=task.get('profile_sha256'),
        candidates=rows,decisions=sorted(decisions,key=lambda r:r['boundary']),prefix_summaries=snapshots,
        outer_files_opened=0,fits=0,LLM=0,claim='RETROSPECTIVE_TRAIN_DIAGNOSIS;NO_NEW_EFFECT_OR_GENERALIZATION_PROOF',
        target_provenance='DECLARED_FROZEN_TASK;RAW_CORN_REFERENCE_COLUMN_NOT_IN_THIS_REVIEW')
    target=new_output(out);write(target/'TRAIN_HISTORY_REVIEW.json',value);return value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--config-sha',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();v=review(a.config,a.config_sha,a.out);print(json.dumps(dict(output=a.out,candidates=len(v['candidates']),dataset=v['dataset'],target=v['target'],unit=v['unit'],actual_train_group_count=v['actual_train_group_count'],fits=0),ensure_ascii=True))


if __name__=='__main__':main()
