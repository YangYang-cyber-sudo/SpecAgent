"""Explicit approved-runtime zero-fit training replay; no LLM or held-out truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from . import shadow_models,critic
from .scientific_evidence import check_contribution,check_chemistry
from .workflow import history_evidence

def contribution_figures(out,target,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=r['contribution'];axis=c['axis_nm']
    for name,key,label in (('vip','vip','VIP'),('standardized_coefficient','coefficient_standardized_x_and_y','Standardized coefficient'),('local_contribution','local_contributions','Contribution to prediction (unit UNKNOWN)')):
        fig,ax=plt.subplots(figsize=(4.4,3.4));ax.plot(axis,c[key],color='#137f94',lw=.9)
        if name!='vip':ax.axhline(0,color='#555555',lw=.6,ls='--')
        ax.set(xlabel='Wavelength (nm)',ylabel=label,title=target+' | TRAINING REPLAY ONLY')
        fig.tight_layout()
        for ext in ('svg','pdf','png'):fig.savefig(out/(target+'_'+name+'.'+ext),dpi=300)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--targets',required=True);p.add_argument('--protein',required=True);p.add_argument('--out',required=True);p.add_argument('--sample-id',default='CORN_P01');p.add_argument('--confirm-training-replay-only',action='store_true');a=p.parse_args()
    if not a.confirm_training_replay_only:raise ValueError('EXPLICIT_TRAINING_REPLAY_REQUIRED')
    out=Path(a.out)
    if out.exists():raise ValueError('OUTPUT_ALREADY_EXISTS')
    out.mkdir(parents=True)
    from webapp.corn_applicability import training_spectra
    reference,_=training_spectra();axis=np.arange(1100.,2500.,2.)
    events=[];results=[]
    def trace(role, action, detail):
        event={'role':role,'action':action,'detail':detail,'source':'PYTHON_VALIDATION_NOT_LLM'};events.append(event)
        with (out/'TRACE.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')
    trace('ORCHESTRATOR','PLAN',{'scope':'TRAINING_REPLAY_ONLY','fits':0,'real_llm_calls':0})
    for target in ('moisture','oil','protein','starch'):
        asset=shadow_models.inspect_asset(target,a.targets,a.protein)
        i=asset['training_ids'].index(a.sample_id)
        if i>=len(reference):raise ValueError('TRAINING_INDEX_OUT_OF_RANGE')
        trace('DIAGNOSTICIAN','IDENTITY_AND_OOD_REQUEST',{'target':target,'sample_id':a.sample_id})
        trace('PREPROCESSOR','MODEL_EMBEDDED_ONLY',{'target':target,'no_new_fits':True})
        r=shadow_models.predict_shadow(target,reference[i:i+1],axis,a.targets,a.protein,allow_shadow=True,sample_id=a.sample_id)
        (out/(target+'_receipt.json')).write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
        trace('MODELER','PREDICT_AND_EXPLAIN',{'target':target,'status':r.get('status'),'contribution_status':r.get('contribution',{}).get('status','NOT_RUN')})
        c=critic.check_shadow(r)
        if r.get('status')!='TRAINING_REPLAY_ONLY' or r.get('sample_identity',{}).get('status')!='TRAINING_SAMPLE_CONFIRMED':raise ValueError('TRAINING_REPLAY_GATE:'+target)
        contribution=r.get('contribution',{})
        if contribution.get('status')!='SUPPORTED':raise ValueError('MODEL_CONTRIBUTION_UNSUPPORTED:'+target+':'+str(contribution.get('reason')))
        check=check_contribution(contribution,r['raw_prediction'],target)
        chemistry_check=check_chemistry(contribution,history_evidence())
        trace('CRITIC','CHECK_OOD_AND_ADDITIVITY',{'target':target,'shadow':c,'contribution':check,'chemistry':chemistry_check})
        with (out/(target+'_contribution.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['wavelength_nm','vip','coefficient_standardized_x_and_y','coefficient_preprocessed_y_units','local_contribution'])
            w.writerows(zip(contribution['axis_nm'],contribution['vip'],contribution['coefficient_standardized_x_and_y'],contribution['coefficient_preprocessed_y_units'],contribution['local_contributions']))
        contribution_figures(out,target,r)
        results.append(r)
    trace('REPORTER','SAVE_TRAINING_REPLAY_ONLY',{'targets':4,'interpretation':'NOT_INDEPENDENT_VALIDATION'})
    (out/'RESULT.json').write_text(json.dumps({'scope':'TRAINING_REPLAY_ONLY','results':results,'new_fits':0,'real_llm_calls':0,'holdout_reads':0},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS_TRAINING_REPLAY_ONLY','targets':len(results),'new_fits':0}))
if __name__=='__main__':main()
