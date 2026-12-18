"""Zero-fit prefix diagnosis. No training data, future-based online choices or LLM."""
import argparse,sys
from statistics import mean,stdev
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import read,write,sha,digest,new_output,Blocked
from study_runtime.controlled_domain import ControlledDomain
from study_runtime.adaptive import families,config
from study_runtime.research_v28 import enrich
from study_runtime.combination_design import summary


def export_rows(report):
    # The export has per-fold metrics, not the live summary's derived stability.
    # Recompute only descriptive statistics; never synthesize missing fold results.
    rows=[]
    for value in report['candidates']:
        r=dict(value);folds=r.get('validation_fold_metrics');r['validation_stability']=None
        if folds:
            rmse=[f['RMSE'] for f in folds]
            r['validation_stability']=dict(fold_RMSE_sd=stdev(rmse) if len(rmse)>1 else None,
                fold_RMSE_mean=mean(rmse),worst_fold_RMSE=max(rmse),interpretation='DESCRIPTIVE;NOT_INDEPENDENT_REPLICATES')
        rows.append(r)
    return rows


def diagnose(report,requests,domain):
    rows=export_rows(report);events=[]
    if [r['index'] for r in rows]!=list(range(len(rows))):raise Blocked('NONCONTIGUOUS_HISTORY')
    for q in sorted(requests,key=lambda q:q['payload']['budget']['evaluated']):
        n=q['payload']['budget']['evaluated'];prefix=rows[:n]
        fs=families(prefix,domain.catalogue,config(report['dataset']));enrich(prefix,fs,domain)
        comb=summary(prefix,domain,fs)
        events.append(dict(K=n,request_id=q['request_id'],prefix_sha256=digest(prefix),family_summary=fs,
            original_request_family_summary=q['payload'].get('family_summary','NOT_EXPORTED'),
            combination_summary=comb,online_inputs_end_at_K=n,future_performance_used=False,
            observed_best=min((r['pooled_rmse'] for r in prefix if r['status']=='VALID'),default=None),
            new_LLM_decision='NOT_RUN',unmeasured_candidate_RMSE='UNKNOWN'))
    return events


def run(folder,out):
    folder=Path(folder);p=folder/'cost_reports/V2.8.2_TECATOR.COST_REPORT.json';report=read(p)
    requests=[read(f) for f in (folder/'requests').glob('*/REQUEST.json')]
    if not requests:raise Blocked('MISSING_HISTORICAL_REQUESTS')
    # Reuse the exported registry, without inventing actual training fold sizes.
    first=min(requests,key=lambda q:q['payload']['budget']['evaluated'])['payload'];space=first['space']
    domain=ControlledDomain(first['task']['channels'],space['pls_n_components'][1]+1,space['models'])
    domain.pls_max=space['pls_n_components'][1];domain.windows=space['sg_windows'];domain.pcs=space['pca_components'];domain.max_batch_candidates=12
    replay=diagnose(report,requests,domain);realized=[]
    for f in (folder/'requests').glob('*/DECISION_0.json'):
        q=read(f.with_name('REQUEST.json'));d=read(f);n=q['payload']['budget']['evaluated'];plan=d.get('plan')
        if not plan:continue
        count=plan['budget']['candidate_count'];following=report['candidates'][n:n+count]
        realized.append(dict(K=n,requested_models=plan['models'],requested_pipelines=plan['pipeline_ids'],
            measured_positions=[r['index']+1 for r in following],
            realized_models=[r['candidate']['model'] for r in following],
            requested_models_not_measured=sorted(set(plan['models'])-{r['candidate']['model'] for r in following}),
            scope='RETROSPECTIVE_PLAN_EXECUTION_DIAGNOSIS;NOT_AVAILABLE_BEFORE_THESE_MEASUREMENTS'))
    value=dict(schema='V283_COMBINATION_PREFIX_DIAGNOSIS',inputs={str(f.relative_to(folder)):sha(f) for f in [p]+sorted((folder/'requests').glob('*/*.json'))},
        prefix_replay=replay,requested_vs_realized=sorted(realized,key=lambda x:x['K']),
        findings=['A union of legal families is a pool constraint, not an executable allocation.',
            'K8 requested GPR and SVR; K9-K11 actually measured SVR only.',
            'KRR two observations use different preprocessing/features/parameters; no measured family ceiling.',
            'K12 late gain rules out a fixed six-no-gain mandatory STOP.',
            'Explicit LLM-selected strata guarantee allocation; midpoint is not an optimality guarantee.'],
        bottleneck='MIXED_PLAN_MEMBERSHIP_DOES_NOT_GUARANTEE_REPRESENTATIVE_COMBINATIONS',
        timing_limit='No raw per-operation timings in supplied result export; residual wall cause UNKNOWN. Checkpoint integrity unchanged.',
        actual_new_fits=0,actual_LLM_calls=0,training_packet_reads=0,outer_holdout_reads=0,
        new_performance='NOT_ESTABLISHED',counterfactual_RMSE='UNKNOWN')
    target=new_output(out);write(target/'COMBINATION_REPLAY.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    run(a.evidence,a.out);print('ZERO_FIT_COMBINATION_DIAGNOSIS_COMPLETED')
