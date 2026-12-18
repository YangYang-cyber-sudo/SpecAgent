"""Zero-fit selection, payload and metric correction using pinned train evidence."""
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from study_runtime.common import read,write,sha,digest,new_output
from study_runtime.adaptive import rank_rows,BAND
from study_runtime.targeted_selection import conditional_rank
from study_runtime.compact_feedback import compact
import v27

def run(evidence,out):
    root=Path(evidence);target=new_output(out);groups={};sources={}
    for p in sorted((root/'actual/cost_reports').glob('*.json')):
        r=read(p);sources[str(p.relative_to(root))]=sha(p)
        key=digest(dict(dataset=r['dataset'],protocol=r['protocol_identity']))
        groups.setdefault(key,[]).append(r)
    tables=[];selection=[];compression=[];allocation=[]
    for key,reports in groups.items():
        ref=min(c['pooled_rmse'] for r in reports for c in r['candidates'] if c['status']=='VALID')
        for r in reports:
            rows=[c for c in r['candidates'] if c['status']=='VALID'];best=min(c['pooled_rmse'] for c in rows);final=r['selected']['pooled_rmse']
            tables.append(dict(dataset=r['dataset'],method=r['method'],config_sha=r['config_sha'],common_reference=ref,
                common_reference_members=[x['config_sha'] for x in reports],search_best=best,selected=final,
                search_gap_percent=100*(best-ref)/ref,selection_loss_percent=100*(final-best)/best,
                final_gap_percent=100*(final-ref)/ref,cost_to_common=v27.anytime(r['candidates'],ref),
                note='Different denominators: percentages are not additive. Search hits concern best observed, not final policy deployment.'))
            if r['dataset']=='MELAMINE_TURBIDITY':
                if all(c.get('recipe_evidence') for c in rows):
                    ordered,detail=conditional_rank(rows,.10)
                    selection.append(dict(view=r['config_sha'],before=r['selected'],after=ordered[0],decision=detail))
                else:selection.append(dict(view=r['config_sha'],status='NOT_REPLAYED_MISSING_RECIPE_LABELLED_EVIDENCE'))
    with (root/'historical/MELAMINE_ALL_CANDIDATES.csv').open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    sources['historical/MELAMINE_ALL_CANDIDATES.csv']=sha(root/'historical/MELAMINE_ALL_CANDIDATES.csv')
    for view in sorted({r['view'] for r in raw}):
        rows=[]
        for r in raw:
            if r['view']!=view:continue
            g=[dict(recipe=k,n=int(r['n_'+k]),RMSE=float(r['rmse_'+k]),BIAS=float(r['bias_'+k])) for k in ('R562','R568','R861','R862') if r['n_'+k]]
            rows.append(dict(index=int(r['idx']),status='VALID',candidate_id=r['candidate_id'],pooled_rmse=float(r['pooled_rmse']),worst_recipe_rmse=float(r['worst_recipe_rmse']),groups=g))
        before=rank_rows(rows,dict(policy=BAND,tolerance=.10))[0];after,decision=conditional_rank(rows,.10)
        selection.append(dict(view=view,before=before,after=after[0],decision=decision,evidence_precision='ROUNDED_CSV_SUMMARIES;NO_FULL_OOF_VALIDATION'))
    for p in sorted((root/'actual/decisions').glob('*/REQUEST.json')):
        q=read(p);payload=compact(q['payload'])
        before=len(json.dumps(q,ensure_ascii=False,indent=2).encode());new=dict(q,payload=payload)
        after=len(json.dumps(new,ensure_ascii=False,indent=2).encode())
        compression.append(dict(task=p.parent.name,raw_file_bytes=p.stat().st_size,before_json_bytes=before,after_json_bytes=after,
            reduction_fraction=1-after/before,original_request_sha=q['request_sha256'],new_payload_sha=digest(payload),
            status='OFFLINE_PAYLOAD_REPLAY_NOT_A_SUBMITTABLE_REQUEST',LLM_calls=0))
        if p.parent.name=='TECATOR':
            from types import SimpleNamespace
            import numpy as np
            from study_runtime.adaptive import families,config
            from study_runtime.research_v28 import enrich
            source=read(root/'actual/cost_reports/V2.8_TECATOR_AGENT.COST_REPORT.json');space=q['payload']['space']
            domain=SimpleNamespace(catalogue=source['protocol_identity']['models'],pls_max=space['pls_n_components'][1],windows=space['sg_windows'],pcs=space['pca_components'])
            for n in (8,12,16,19,23):
                prefix=json.loads(json.dumps(source['candidates'][:n]))
                for row in prefix:
                    errors=[f['RMSE'] for f in row['validation_fold_metrics']]
                    row['validation_stability']=dict(fold_RMSE_sd=float(np.std(errors,ddof=1)))
                fs=families(prefix,domain.catalogue,config(source['dataset']));enrich(prefix,fs,domain)
                allocation.append(dict(K=n,source=source['config_sha'],family_summary=fs,future_results_used=False,
                    new_candidate_RMSE='UNKNOWN;NO_COUNTERFACTUAL_SEARCH'))
    result=dict(metrics=tables,selection_replay=selection,request_compression=compression,allocation_prefix_replay=allocation,input_sha256=sources,
        new_spectral_fits=0,LLM=0,outer_reads=0,performance='NO_NEW_SEARCH_OR_GENERALIZATION_CLAIM')
    write(target/'TARGETED_REPLAY.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    run(a.evidence,a.out);print('ZERO_FIT_TARGETED_REPLAY_COMPLETE')
