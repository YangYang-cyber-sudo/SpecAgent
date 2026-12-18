"""One frozen selected candidate, inner3 only. Never opens query/outer artifacts."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import Blocked,read,write,sha,digest,safe,clone,metrics,new_output

BASE_MODEL_SHA='87CB75EA3DCD7987DB0CC819E813401E1502B36BCB208372C6BAD124872D3AA5'


def inputs(config_path,expected,old_release):
    p=safe(config_path);old_root=safe(old_release)
    if sha(p)!=expected:raise Blocked('OLD_CONFIG_SHA')
    c=read(p)
    if digest({k:v for k,v in c.items() if k!='config_sha'})!=c['config_sha']:raise Blocked('OLD_CONFIG_IDENTITY')
    if c['contract']['dataset_id']!='MELAMINE_TURBIDITY' or c['train_binding']['cell']['fold']!=0 or c['contract']['seed']!=42:
        raise Blocked('ONLY_FROZEN_MELAMINE_F0_TRAIN_VALIDATION')
    if c['source_identity'].get('study_runtime/v24_models.py')!=BASE_MODEL_SHA:raise Blocked('SERVER_MODEL_SOURCE_DIFFERS_RETURN_SOURCE_NO_GUESSING')
    for rel,h in c['source_identity'].items():
        q=safe(old_root/rel)
        if not q.is_relative_to(old_root) or sha(q)!=h:raise Blocked('OLD_RELEASE_SOURCE_DRIFT')
    if sha(old_root/'REUSE_MANIFEST.json')!=c['reuse_manifest_sha'] or sha(ROOT/'REUSE_MANIFEST.json')!=c['reuse_manifest_sha']:
        raise Blocked('FROZEN_DEPENDENCY_DRIFT')
    if digest(c['train_binding'])!=c['contract']['train_binding_sha']:raise Blocked('OLD_TRAIN_BINDING')
    if c.get('provenance_upgrade') or c.get('decision_route'):raise Blocked('USE_ORIGINAL_NATIVE_CONFIG_NOT_MIGRATED_SESSION')
    run=safe(c['output']);seal=read(run/'selection_seal.json')
    if digest({k:v for k,v in seal.items() if k!='selection_sha256'})!=seal['selection_sha256']:
        raise Blocked('OLD_SELECTION_SEAL_SHA')
    candidate=seal['candidate']
    if candidate['model']!='INV_PLSR':raise Blocked('ORIGINAL_SELECTION_NOT_INV_PLSR_NO_RESELECT')
    records=read(run/'candidate_ledger.json');hits=[i for i,r in enumerate(records) if r['candidate_id']==candidate['candidate_id']]
    if digest(records)!=seal['records_sha256'] or digest(c['train_binding']['cell']['inner'])!=seal['inner_sha256'] or seal['training_ids']!=c['train_binding']['cell']['train_ids']:
        raise Blocked('OLD_SELECTION_TRAIN_OR_RECORDS_DRIFT')
    if len(hits)!=1:raise Blocked('OLD_SELECTED_RECORD_IDENTITY')
    folder=run/('candidate_%03d'%hits[0]);record=read(folder/'receipt.json')
    if record!=records[hits[0]] or record['candidate']!=candidate or record['status']!='VALID':raise Blocked('OLD_SELECTED_RECORD')
    for name,key in [('inner_predictions.json','inner_predictions_sha256'),('inner_fold_results.json','inner_fold_results_sha256')]:
        if sha(folder/name)!=record['evidence'][key]:raise Blocked('OLD_INNER_EVIDENCE_SHA')
    folds=read(folder/'inner_fold_results.json')
    if len(folds)!=3 or any(r['train_ids']!=f['train_ids'] or r['validation_ids']!=f['validation_ids'] for r,f in zip(folds,c['train_binding']['cell']['inner'])):
        raise Blocked('OLD_INNER_FOLD_IDENTITIES')
    old_pred=read(folder/'inner_predictions.json')
    return c,candidate,record,old_pred,records,dict(old_config_sha256=sha(p),old_model_source_sha256=BASE_MODEL_SHA,
        old_selection_sha256=seal['selection_sha256'],old_receipt_sha256=sha(folder/'receipt.json'),
        old_inner_prediction_sha256=sha(folder/'inner_predictions.json'),old_inner_results_sha256=sha(folder/'inner_fold_results.json'))


def run(config_path,expected,old_release,out,execute=False):
    c,candidate,old_record,old_pred,old_pool,refs=inputs(config_path,expected,old_release)
    target=safe(out)
    if target.exists() or not target.is_relative_to(ROOT/'runs'):raise Blocked('EXCLUSIVE_NEW_VALIDATION_OUTPUT_REQUIRED')
    if not execute:
        root=new_output(target);value=dict(status='PREPARED_NOT_EXECUTED',references=refs,candidate=candidate,
            planned_candidates=1,planned_inner_fits=3,final_refit=0,LLM=0,outer_holdout_reads=0,
            rank='TO_BE_DERIVED_FROM_FROZEN_INNER_TRAIN_GROUPS;NO_RANK_SEARCH')
        write(root/'VALIDATION_PLAN.json',value);return value
    from study_runtime.runner import environment_identity,verify_config,open_state
    from study_runtime.checkpoint import source_identity
    from study_runtime.v24_models import projection_contract
    if c['environment']!=environment_identity(c['contract']['method'],c['contract']['models']):raise Blocked('APPROVED_ENVIRONMENT_DRIFT')
    new=clone(c);new.update(source_identity=source_identity(),output=str(target));new.pop('config_sha')
    new['config_sha']=digest(new);verify_config(new)
    # This existing loader reads an independently bound TRAIN-ONLY NPZ, not the
    # all-recipe pickle, an outer query, deployment model or any final label file.
    state=open_state(new,create=True);data=state.engine.training
    if 'R862' in data.groups:raise Blocked('R862_NOT_PERMITTED_IN_THIS_F0_VALIDATION')
    policy=projection_contract(data,state.engine.inner)
    write(target/'RANK_VALIDATION_IDENTITY.json',dict(references=refs,rank_policy=policy,candidate=candidate,
        new_source_identity=source_identity(),new_config_sha256=new['config_sha'],planned_inner_fits=3,
        scope='FIXED_PRESELECTED_CANDIDATE_CORRECTNESS_CHECK;NOT_AGENT_SEARCH_OR_PROMOTION'))
    state.evaluate(candidate,source='ENGINEERING_MANUAL');record=state.engine.records[0]
    if record['status']!='VALID' or len(state.engine.budget.fits)!=3:raise Blocked('RANK_VALIDATION_INCOMPLETE_NO_FABRICATED_RESULT')
    new_pred=read(target/'candidate_000/inner_predictions.json');folds=read(target/'candidate_000/inner_fold_results.json')
    if [(r['sample_id'],r['inner_fold']) for r in new_pred]!=[(r['sample_id'],r['inner_fold']) for r in old_pred]:raise Blocked('PAIRED_OOF_IDS')
    if any(a['y_true']!=b['y_true'] for a,b in zip(old_pred,new_pred)):raise Blocked('PAIRED_TRAIN_TRUTH_DRIFT')
    delta=max(abs(a['y_pred']-b['y_pred']) for a,b in zip(old_pred,new_pred))
    if metrics([r['y_true'] for r in old_pred],[r['y_pred'] for r in old_pred])!=old_record['inner_metrics']:
        raise Blocked('OLD_INNER_METRICS_RECOMPUTATION')
    value=dict(status='TRAIN_INNER_VALIDATED',references=refs,candidate=candidate,rank_policy=policy,
        before_inner=old_record['inner_metrics'],after_inner=record['inner_metrics'],
        after_recipe_stability=state.engine.selection(record),
        old_pool_best_inner=min(r['inner_metrics']['RMSE'] for r in old_pool if r['status']=='VALID'),
        model_selection_scope='ONE_PRESELECTED_CANDIDATE;OLD_POOL_READONLY_REFERENCE_NOT_NEW_K24_SEARCH',
        effective_inner_ranks=[r['fitted_state']['projection_rank_control']['effective_rank'] for r in folds],
        maximum_paired_prediction_difference=delta,inner_numerical_equivalence=delta<=1e-9,
        actual_inner_fits=len(state.engine.budget.fits),real_LLM_calls=0,final_refit=0,outer_holdout_reads=0,
        interpretation='Corrects deployment structure; does not establish new outer performance or better inner RMSE.')
    state.stop();write(target/'RANK_VALIDATION_RESULT.json',value)
    if delta>1e-9:raise Blocked('UNEXPECTED_INNER_CHANGE_PRESERVE_OUTPUT_AND_STOP_NO_TUNING')
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old-config',required=True);p.add_argument('--old-sha',required=True)
    p.add_argument('--old-release',required=True);p.add_argument('--out',required=True);p.add_argument('--execute-inner',action='store_true');a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):value=run(a.old_config,a.old_sha,a.old_release,a.out,a.execute_inner)
    print(__import__('json').dumps(value,ensure_ascii=True,allow_nan=False,indent=2))
