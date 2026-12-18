"""Approved-runtime, explicitly synthetic, zero-fit four-model shadow check."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--target-archive',required=True);p.add_argument('--protein-archive',required=True)
    p.add_argument('--out',required=True);p.add_argument('--confirm-synthetic-shadow-only',action='store_true')
    p.add_argument('--training-replay-sample');p.add_argument('--confirm-training-replay-only',action='store_true');a=p.parse_args()
    if not a.confirm_synthetic_shadow_only:raise SystemExit('SYNTHETIC_SHADOW_AUTHORIZATION_REQUIRED')
    if a.training_replay_sample and not a.confirm_training_replay_only:raise SystemExit('TRAINING_REPLAY_AUTHORIZATION_REQUIRED')
    out=Path(a.out)
    if out.exists():raise SystemExit('OUTPUT_ALREADY_EXISTS')
    import numpy as np
    from .shadow_models import inspect_asset,predict_shadow
    from .critic import check_shadow
    axis=np.arange(1100.,2500.,2.);X=np.linspace(.1,.9,700).reshape(1,-1)
    results=[]
    for target in ('moisture','oil','protein','starch'):
        row={'target':target,'hash':'NOT_RUN','synthetic_ramp_gate':'NOT_RUN','training_replay':'NOT_RUN'}
        try:
            asset=inspect_asset(target,a.target_archive,a.protein_archive)
            row.update(sha256=asset['model_sha256'],hash='PASS')
            result=predict_shadow(target,X,axis,a.target_archive,a.protein_archive,allow_shadow=True,sample_id='SYNTHETIC_RAMP')
            row['ramp_evidence']=result
            check_shadow(result)
            if result.get('status')!='ABSTAIN' or result.get('reason')!='STATISTICAL_OUT_OF_DOMAIN' or result.get('model_predict_called') is not False:raise ValueError('RAMP_GATE_DID_NOT_BLOCK')
            row.update(synthetic_ramp_gate='PASS_BLOCKED')
            if a.training_replay_sample:
                from webapp.corn_applicability import training_spectra
                reference,_=training_spectra();idx=asset['training_ids'].index(a.training_replay_sample)
                replay=predict_shadow(target,reference[idx:idx+1],axis,a.target_archive,a.protein_archive,allow_shadow=True,sample_id=a.training_replay_sample)
                row['training_replay_evidence']=replay
                check_shadow(replay)
                if replay.get('status')!='TRAINING_REPLAY_ONLY' or replay.get('sample_identity',{}).get('status')!='TRAINING_SAMPLE_CONFIRMED':raise ValueError('TRAINING_REPLAY_NOT_CONFIRMED')
                row.update(training_replay='PASS_NOT_INDEPENDENT')
        except (ValueError,OSError,ImportError,KeyError,TypeError) as exc:
            if row['hash']=='NOT_RUN':row['hash']='FAIL'
            row['reason']=str(exc)[:300]
        results.append(row)
    out.mkdir(parents=True)
    report={'schema':'CORN_SHADOW_PREFLIGHT_V1','input':'SYNTHETIC_RAMP_AND_TRAINING_REPLAY' if a.training_replay_sample else 'SYNTHETIC_NOT_REAL_SAMPLE',
            'scope':'DEVELOPMENT_ONLY_NONBLIND','new_fits':0,'real_llm_calls':0,'holdout_reads':0,
            'outputs_not_reliable_content':True,'models':results}
    (out/'SHADOW_PREFLIGHT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'targets':len(results),'ramp_blocked':sum(x.get('synthetic_ramp_gate')=='PASS_BLOCKED' for x in results),'scope':report['scope']}))
    if any(x.get('synthetic_ramp_gate')!='PASS_BLOCKED' or (a.training_replay_sample and x.get('training_replay')!='PASS_NOT_INDEPENDENT') for x in results):raise SystemExit(2)

if __name__=='__main__':main()
