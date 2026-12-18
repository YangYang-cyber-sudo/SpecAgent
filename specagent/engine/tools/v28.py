"""Read-only replay/common references; delegated V2.8 config and receipt tools."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import v27
from study_runtime.common import read,write,sha,digest,new_output,Blocked
from study_runtime.research_v28 import stop_rows

def replay_reports(folder,out):
    reports=[];bindings={}
    for p in sorted(Path(folder).glob('*.COST_REPORT.json')):
        r=read(p);bindings[p.name]=sha(p)
        key=digest(dict(dataset=r['dataset'],identity=r['protocol_identity']))
        reports.append((key,r))
    result=[]
    for key in sorted({key for key,r in reports}):
        matched=[r for k,r in reports if k==key];reference=min(c['pooled_rmse'] for r in matched for c in r['candidates'] if c['status']=='VALID')
        arms=[]
        for r in matched:
            rows=r['candidates'];rankbest=min(c['pooled_rmse'] for c in rows if c['status']=='VALID')
            selected=r['selected'];timeline=[]
            for n in range(1,len(rows)+1):
                prefix=rows[:n];assessment=stop_rows(prefix,r['protocol_identity']['models'])
                future=min((c['pooled_rmse'] for c in rows[n:] if c['status']=='VALID'),default=None)
                current=assessment['best_inner_RMSE']
                timeline.append(dict(K=n,assessment=assessment,
                    retrospective_missed_gain=max(0.,current-future) if current is not None and future is not None else None,
                    future_used_in_decision=False))
            arms.append(dict(method=r['method'],config_sha=r['config_sha'],
                search_gap_to_common=rankbest-reference,selection_regret_within_observed_pool=selected['pooled_rmse']-rankbest,
                final_gap_to_common=selected['pooled_rmse']-reference,
                common_reference_anytime=v27.anytime(rows,reference),stop_opportunities=timeline,
                actual_LLM_STOP='NOT_OBSERVED_IN_THIS_REPLAY',counterfactual_LLM_decision='UNKNOWN',
                selected_recipe_evidence=selected.get('recipe_evidence','NOT_EXPORTED;FOLD_RMSE_BIAS_AVAILABLE_IN_INPUT'),
                costs=r['costs']))
        result.append(dict(protocol_sha=key,reference_RMSE=reference,
            reference_scope='FINITE_UNION_OF_LISTED_MATCHED_TRAIN_RECEIPTS;RETROSPECTIVE_ONLY',
            contributing_configs=[r['config_sha'] for r in matched],arms=arms))
    if not reports:raise Blocked('NO_COST_REPORTS')
    target=new_output(out);value=dict(schema='V28_PREFIX_AND_COMMON_REFERENCE_REPLAY',inputs=bindings,groups=result,
        real_fits=0,LLM_calls=0,outer_reads=0,claim='Offline eligibility and observed missed gains; no new performance or actual LLM stop.')
    write(target/'REPLAY_COMMON_REFERENCE.json',value);return value

def main():
    if len(sys.argv)>1 and sys.argv[1]=='replay-reports':
        p=argparse.ArgumentParser();p.add_argument('command');p.add_argument('--reports',required=True);p.add_argument('--out',required=True);a=p.parse_args()
        replay_reports(a.reports,a.out);print('ZERO_FIT_REPLAY_COMPLETED')
    else:v27.main()
if __name__=='__main__':main()
