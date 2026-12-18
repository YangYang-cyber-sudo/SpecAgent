"""Small, prospective matched-configuration checks; never infer unmeasured scores."""
import numpy as np
from .common import Blocked,clone,digest,read,sha,metrics
from .controlled_domain import PIPELINES

POLICY=dict(id='DESCRIPTIVE_MATCHED_INNER_V21',relative_floor=.01,numerical_absolute=1e-10,
    numerical_relative=1e-8,minimum_inner_folds=3,
    support='POOLED_GAIN_AT_LEAST_FLOOR_AND_EVERY_FOLD_GAIN_POSITIVE_ABOVE_NUMERICAL_FLOOR',
    inference='EXPLORATORY_LOCAL_CONFIGURATION_ONLY;NO_CAUSAL_CHEMISTRY_OR_INDEPENDENT_GENERALIZATION')


def validate_test(test,plan,records):
    if test is None:return None
    if type(test) is not dict or set(test)!={'kind','control_candidate_id','treatment_pipeline_id','treatment_sg'} or \
            test['kind']!='MATCHED_PREPROCESSING_CONTRAST':raise Blocked('HYPOTHESIS_TEST_SCHEMA')
    control=next((r['candidate'] for r in records if r['status']=='VALID' and r['candidate_id']==test['control_candidate_id']),None)
    if control is None:raise Blocked('HYPOTHESIS_CONTROL_NOT_ALREADY_MEASURED')
    pipeline=test['treatment_pipeline_id'];sg=test['treatment_sg']
    if pipeline not in PIPELINES or pipeline==control['preprocessing']:raise Blocked('HYPOTHESIS_TREATMENT_PIPELINE')
    if 'SG' in pipeline:
        if type(sg) is not dict or set(sg)!={'window','polyorder'}:raise Blocked('HYPOTHESIS_SG_REQUIRED')
    elif sg is not None:raise Blocked('HYPOTHESIS_UNUSED_SG')
    if control['sg'] is not None and sg is not None and control['sg']!=sg:raise Blocked('HYPOTHESIS_SG_CONFOUND')
    if plan is None or plan['models']!=[control['model']] or plan['pipeline_ids']!=[pipeline] or \
            plan['budget']['candidate_count']!=1 or plan['search']['mode']!='GLOBAL':raise Blocked('HYPOTHESIS_REQUIRES_SINGLE_EXACT_TREATMENT_PLAN')
    bounds=plan['parameter_bounds'][control['model']]
    for name,value in control['params'].items():
        if bounds[name]!=([value] if control['model']=='GPR' and name=='kernel' else [value,value]):raise Blocked('HYPOTHESIS_PARAMETER_CONFOUND')
    f=control['feature']
    if plan['features']!=dict(kinds=[f['kind']],pca_components=[f['n_components']] if f['kind']=='PCA' else []):
        raise Blocked('HYPOTHESIS_FEATURE_CONFOUND')
    if sg is not None and plan['sg']!=dict(window_choices=[sg['window']],polyorder_choices=[sg['polyorder']]):
        raise Blocked('HYPOTHESIS_PLAN_SG_MISMATCH')
    return clone(test)


def verified_oof(root,records,record):
    index=next(i for i,r in enumerate(records) if r['candidate_id']==record['candidate_id'])
    folder=root/('candidate_%03d'%index)
    for name,key in (('inner_predictions.json','inner_predictions_sha256'),('inner_fold_results.json','inner_fold_results_sha256')):
        if sha(folder/name)!=record['evidence'][key]:raise Blocked('HYPOTHESIS_EVIDENCE_DRIFT')
    rows=read(folder/'inner_predictions.json');folds=read(folder/'inner_fold_results.json')
    pooled=metrics([p['y_true'] for p in rows],[p['y_pred'] for p in rows])
    if pooled!=record['inner_metrics']:raise Blocked('HYPOTHESIS_RECOMPUTED_METRIC_MISMATCH')
    if len(folds)!=3 or len(set(p['sample_id'] for p in rows))!=len(rows):raise Blocked('HYPOTHESIS_FOLD_OR_SAMPLE_MEMBERSHIP')
    for i,f in enumerate(folds):
        part=[p for p in rows if p['inner_fold']==i]
        if f['inner_fold']!=i or [p['sample_id'] for p in part]!=f['validation_ids'] or set(f['train_ids'])&set(f['validation_ids']):
            raise Blocked('HYPOTHESIS_INNER_MEMBERSHIP')
        if metrics([p['y_true'] for p in part],[p['y_pred'] for p in part])!=f['metrics']:raise Blocked('HYPOTHESIS_FOLD_METRIC_DRIFT')
    return rows,folds


def contrast(root,records,control,treatment):
    a,b=control['candidate'],treatment['candidate']
    if a['model']!=b['model'] or a['params']!=b['params'] or a['feature']!=b['feature'] or \
            a['preprocessing']==b['preprocessing'] or (a['sg'] is not None and b['sg'] is not None and a['sg']!=b['sg']):
        return dict(status='INSUFFICIENT_EVIDENCE',reason='UNMATCHED_PARAMETERS_OR_PREPROCESSING_CONFOUND',measured_pair=False)
    ra,fa=verified_oof(root,records,control);rb,fb=verified_oof(root,records,treatment)
    if [(p['sample_id'],p['inner_fold'],p['y_true']) for p in ra]!=[(p['sample_id'],p['inner_fold'],p['y_true']) for p in rb] or \
            [(f['train_ids'],f['validation_ids']) for f in fa]!=[(f['train_ids'],f['validation_ids']) for f in fb]:
        raise Blocked('HYPOTHESIS_PAIR_NOT_SAME_TRAIN_FOLDS_OR_TARGETS')
    gains=[x['metrics']['RMSE']-y['metrics']['RMSE'] for x,y in zip(fa,fb)]
    pooled_gain=control['inner_metrics']['RMSE']-treatment['inner_metrics']['RMSE']
    numeric=max(POLICY['numerical_absolute'],POLICY['numerical_relative']*abs(control['inner_metrics']['RMSE']))
    floor=max(numeric,POLICY['relative_floor']*control['inner_metrics']['RMSE'])
    status=('SUPPORTED_LOCAL_EXPLORATORY' if pooled_gain>=floor and min(gains)>numeric else
        'NOT_SUPPORTED_LOCAL_EXPLORATORY' if pooled_gain<=-floor and max(gains)<-numeric else 'INSUFFICIENT_EVIDENCE')
    return dict(status=status,measured_pair=True,control_candidate_id=a['candidate_id'],treatment_candidate_id=b['candidate_id'],
        control_metrics=control['inner_metrics'],treatment_metrics=treatment['inner_metrics'],fold_RMSE_gains=gains,
        fold_gain_sd=float(np.std(gains,ddof=1)),pooled_gain=pooled_gain,meaningful_floor=floor,
        fold_dependence='THREE_OVERLAPPING_TRAINING_FOLDS_NOT_INDEPENDENT_REPLICATES',
        policy=clone(POLICY),source_evidence=dict(control=control['evidence'],treatment=treatment['evidence']))


def scientific_chain(root,records,requests,applied):
    chain=[]
    for request_id,entry in requests.items():
        q=entry['request'];n=q['payload']['budget']['evaluated']
        for item in applied.get(request_id,{}).values():
            if item['status']!='APPLIED_NO_AUTOMATIC_FIT':continue
            d=item['decision'];outcome=item.get('outcome') or {};plan=outcome.get('effective_plan')
            end=min(24,outcome.get('approved_until',n+(plan['budget']['candidate_count'] if outcome.get('guidance_enabled') else 2)))
            executed=records[n:min(end,len(records))]
            # A cancelled partial batch must not borrow later plan evaluations.
            own_sha=outcome.get('plan_sha');events=root/'search_events.jsonl'
            if events.exists():
                import json
                allowed={e['record']['candidate_id'] for e in (json.loads(line) for line in events.read_text(encoding='utf-8').splitlines())
                    if e['event']=='V2_EXECUTION_RESULT' and e.get('request_id')==request_id and e.get('plan_sha')==own_sha and n<e['position']<=end}
                executed=[r for r in executed if r['candidate_id'] in allowed]
            test=d.get('hypothesis_test');evaluation=dict(status='INSUFFICIENT_EVIDENCE',reason='NO_PROSPECTIVE_MATCHED_TEST_SPECIFIED')
            if d['card']=='STOP':executed=[];evaluation=dict(status='NOT_TESTED',reason='STOP_HAS_NO_EXPERIMENT')
            elif test:
                control=next((r for r in records[:n] if r['candidate_id']==test['control_candidate_id'] and r['status']=='VALID'),None)
                treatments=[r for r in executed if r['status']=='VALID' and r['candidate']['preprocessing']==test['treatment_pipeline_id'] and r['candidate']['sg']==test['treatment_sg']]
                if control and len(treatments)==1:evaluation=contrast(root,records,control,treatments[0])
                else:evaluation=dict(status='INSUFFICIENT_EVIDENCE',reason='PLANNED_MATCHED_TREATMENT_NOT_COMPLETED_OR_UNIQUE')
            before=[r for r in records[:n] if r['status']=='VALID'];after=[r for r in executed if r['status']=='VALID']
            best_before=min((r['inner_metrics']['RMSE'] for r in before),default=None)
            best_after=min((r['inner_metrics']['RMSE'] for r in before+after),default=None)
            chain.append(dict(request_id=request_id,raw_sha=item['raw_sha'],scientific_question=d['hypothesis'],
                operational_reason=d['reason'],
                diagnosis_evidence_refs=d['evidence_refs'],hypothesis=d['hypothesis'],expected_effect_unverified=d['expected_effect'],
                falsification=d['falsification'],hypothesis_test=test,tool=plan.get('optimizer','BO_GP_EI') if plan else 'NO_EXPERIMENT',
                plan=plan,plan_sha=own_sha,decision_position=n,executed_records=clone(executed),evaluation=evaluation,
                observed_best_before=best_before,observed_best_after=best_after,
                measured_best_so_far_gain=best_before-best_after if best_before is not None and best_after is not None else None,
                observed_best_of_this_batch=min((r['inner_metrics']['RMSE'] for r in after),default=None),
                optimization_gain_is_not_single_factor_causality=True))
    for i,row in enumerate(chain):row['next_request_id']=chain[i+1]['request_id'] if i+1<len(chain) else None
    return chain
