"""Sealed development deployment/prediction and a separate development-only scorer."""
from .common import Blocked, clone, digest, write, read, metrics, sha, new_output
from .runtime_contract import assert_capability


def seal_fixture_predictions(state, sample_ids, predictions, query_binding, output):
    if state.status != 'STOPPED' or not state.engine.training.synthetic:
        raise Blocked('PREDICTION_REQUIRES_SYNTHETIC_STOP_SEAL')
    if query_binding.get('evidence_kind') != 'SYNTHETIC_QUERY' or query_binding['sample_ids_sha'] != digest(sample_ids):
        raise Blocked('QUERY_BINDING')
    if set(sample_ids) & set(state.engine.training.ids) or len(set(sample_ids)) != len(sample_ids):
        raise Blocked('QUERY_TRAIN_OVERLAP')
    if len(sample_ids) != len(predictions):
        raise Blocked('PREDICTION_SHAPE')
    # Finite validation without inventing any scientific measurement.
    metrics(predictions, predictions)
    root = new_output(output)
    selection = read(state.root/'selection_seal.json')
    rows = [dict(sample_id=s, y_pred=float(p)) for s,p in zip(sample_ids,predictions)]
    write(root/'predictions.json', rows)
    seal = dict(schema='DEV_PREDICTION_SEAL_V1', evidence_kind='SYNTHETIC_FIXTURE',
                selection_sha=selection['selection_sha256'], deployed_candidate_id=selection['candidate']['candidate_id'],
                prediction_sha=sha(root/'predictions.json'), query_binding=query_binding,
                sample_ids_sha=digest(sample_ids), counts=state.counts(), model_fitted_here=False)
    seal['seal_sha'] = digest(seal)
    write(root/'prediction_seal.json', seal)
    return root


def evaluate_fixture(prediction_root, truth_rows, output):
    seal = read(prediction_root/'prediction_seal.json')
    if seal.get('evidence_kind') != 'SYNTHETIC_FIXTURE' or sha(prediction_root/'predictions.json') != seal['prediction_sha']:
        raise Blocked('PREDICTION_SEAL_IDENTITY')
    payload = {k:v for k,v in seal.items() if k!='seal_sha'}
    if digest(payload) != seal['seal_sha']:
        raise Blocked('PREDICTION_SEAL_DIGEST')
    rows = read(prediction_root/'predictions.json')
    if [r['sample_id'] for r in rows] != [r['sample_id'] for r in truth_rows]:
        raise Blocked('TRUTH_PREDICTION_IDS_OR_ORDER')
    if len({r['sample_id'] for r in truth_rows}) != len(truth_rows):
        raise Blocked('DUPLICATE_TRUTH_IDS')
    result = metrics([r['y_true'] for r in truth_rows], [r['y_pred'] for r in rows])
    root = new_output(output)
    write(root/'paired_predictions.json', [dict(p, y_true=t['y_true']) for p,t in zip(rows,truth_rows)])
    write(root/'SCORE_RECEIPT.json', dict(schema='DEV_SCORE_V1', evidence_kind='SYNTHETIC_FIXTURE',
                                       prediction_seal_sha=seal['seal_sha'], metrics=result,
                                       paired_sha=sha(root/'paired_predictions.json'),
                                       exposure='DEVELOPMENT_ONLY_NOT_FINAL'))
    return root


def predict_development(state, query_binding=None, deployment_binding=None, output=None):
    assert_capability(state.contract, 'development_prediction')
    # Retained production interface, never entered under this zero-fit release policy.
    import numpy as np
    import joblib
    from .common import safe
    if state.status != 'DEPLOYED' or not query_binding or not deployment_binding:
        raise Blocked('SEALED_DEPLOYMENT_REQUIRED')
    if set(query_binding)!={'path','sha256','partition','sample_ids_sha','axis_sha','channels_sha'} or query_binding['partition']!='DEVELOPMENT_OUTER':
        raise Blocked('DEV_QUERY_BINDING_ONLY')
    if set(deployment_binding)!={'path','sha256','selection_sha','candidate_id','training_ids_sha'}:
        raise Blocked('DEPLOYMENT_BINDING')
    selection=read(state.root/'selection_seal.json')
    model_path=safe(deployment_binding['path'])
    model_path.relative_to(state.root)
    if sha(model_path)!=deployment_binding['sha256'] or deployment_binding['selection_sha']!=selection['selection_sha256']:
        raise Blocked('MODEL_OR_SELECTION_IDENTITY')
    query_path=safe(query_binding['path'])
    if sha(query_path)!=query_binding['sha256']:
        raise Blocked('QUERY_SHA')
    with np.load(query_path,allow_pickle=False) as a:
        if set(a.files)!={'X','sample_ids','axis','channel_ids'}:
            raise Blocked('QUERY_NO_LABEL_FIELDS')
        ids=a['sample_ids'].tolist(); X=a['X'].copy()
        if (digest(ids)!=query_binding['sample_ids_sha'] or digest(a['axis'].tolist())!=query_binding['axis_sha']
                or digest(a['channel_ids'].tolist())!=query_binding['channels_sha']
                or not np.array_equal(a['axis'],state.engine.training.axis)
                or a['channel_ids'].tolist()!=list(state.engine.training.channels)
                or X.shape!=(len(ids),len(state.engine.training.axis))
                or len(set(ids))!=len(ids) or set(ids)&set(state.engine.training.ids) or not np.isfinite(X).all()):
            raise Blocked('QUERY_ID_AXIS_OR_SHAPE')
    # A misleading DEVELOPMENT_OUTER label must not unlock the existing final set.
    from .common import read as read_json
    from .provenance_upgrade import active_run_config
    config=active_run_config(state.root)
    binding=config['train_binding'];source=binding.get('source') or {}
    snapshot_binding=source.get('split_snapshot') if binding.get('schema')=='PROFILE_TRAIN_BINDING_V1' else (source.get('source_provenance') or {}).get('split_snapshot')
    if not isinstance(snapshot_binding,dict) or set(snapshot_binding)!={'path','sha256'}:raise Blocked('SPLIT_SNAPSHOT_POINTER')
    snapshot_path=safe(snapshot_binding['path'])
    if sha(snapshot_path)!=snapshot_binding['sha256']:raise Blocked('SPLIT_SNAPSHOT_DRIFT')
    snapshot=read_json(snapshot_path)
    if set(ids)&set(snapshot.get('final_ids') or []):raise Blocked('FINAL_HOLDOUT_QUERY_FORBIDDEN')
    if binding.get('schema')=='PROFILE_TRAIN_BINDING_V1':
        if len(ids)!=len(snapshot['excluded_ids']) or set(ids)!=set(snapshot['excluded_ids']):raise Blocked('QUERY_NOT_EXACT_FROZEN_OUTER_SET')
        # Full source roster is hash-only. Check the actual queried feature rows,
        # physical groups and order-to-identity, not merely the file's own digest.
        roster_binding=source['source_identity'];roster_path=safe(roster_binding['path'])
        if sha(roster_path)!=roster_binding['sha256']:raise Blocked('SOURCE_IDENTITY_DRIFT')
        roster=read_json(roster_path);gm=dict(zip(roster['sample_ids'],roster['group_ids']))
        hm=dict(zip(roster['sample_ids'],roster['spectrum_sha256']))
        if {gm[s] for s in ids}&set(state.engine.training.groups) or {gm[s] for s in ids}!=set(snapshot['excluded_groups']):raise Blocked('QUERY_PHYSICAL_GROUP_LEAKAGE')
        if any(digest(row.tolist())!=hm[s] for s,row in zip(ids,X)):raise Blocked('QUERY_SOURCE_ROW_IDENTITY')
    train_rows={digest(row.tolist()) for row in state.engine.training.X}
    if any(digest(row.tolist()) in train_rows for row in X):raise Blocked('QUERY_TRAIN_EXACT_DUPLICATE')
    # Only a locally produced, explicitly hash-bound trusted model is loadable.
    model=joblib.load(model_path)
    from specagent_v4.numerical import SpectralRegressor
    from .baselines import RegisteredBaselineRegressor
    from .v24_models import V24Regressor
    if type(model) not in (SpectralRegressor,RegisteredBaselineRegressor,V24Regressor) or model.candidate['candidate_id']!=deployment_binding['candidate_id'] or digest(model.training_ids)!=deployment_binding['training_ids_sha'] or list(model.training_ids)!=list(state.engine.training.ids):
        raise Blocked('DEPLOYED_MODEL_IDENTITY')
    prediction=model.predict(X)
    metrics(prediction,prediction)
    root=new_output(output)
    write(root/'predictions.json',[dict(sample_id=i,y_pred=float(p)) for i,p in zip(ids,prediction)])
    seal=dict(schema='DEV_PREDICTION_SEAL_V1',evidence_kind='REAL_DEVELOPMENT',
              selection_sha=selection['selection_sha256'],deployment_binding=deployment_binding,
              prediction_sha=sha(root/'predictions.json'),sample_ids_sha=digest(ids),counts=state.counts(),
              query_partition='DEVELOPMENT_OUTER',target=state.engine.training.target,unit=state.engine.training.unit,
              config_sha=config['config_sha'])
    seal['seal_sha']=digest(seal); write(root/'prediction_seal.json',seal)
    return root


def refit_development(state):
    """Same Budget/Guard; original bounded convergence recovery; never see query y."""
    from .checkpoint import command_lock,inspect,commit
    from .common import event
    from specagent_v4.engine import final_refit
    import joblib
    assert_capability(state.contract,'final_refit')
    with command_lock(state.root):
        inspect(state.root)
        if state.status=='DEPLOYED':
            value=read(state.root/'MODEL_BINDING.json')
            if sha(value['path'])!=value['sha256']:raise Blocked('MODEL_DRIFT')
            return value
        if state.status!='STOPPED':raise Blocked('REFIT_ONLY_AFTER_SELECTION_SEAL')
        operation='%06d_final_refit'%(state.revision+1)
        write(state.root/'operations'/(operation+'_STARTED.json'),dict(operation_id=operation,before_revision=state.revision,before_counts=state.counts()))
        try:
            selection=read(state.root/'selection_seal.json')
            if 'v24_options' in state.contract:
                from .v24_refit import final_refit as v24_final_refit
                model,deployment=v24_final_refit(state,selection)
            else:model,deployment=final_refit(state.engine.training,state.engine.records,selection,state.engine.budget,state.root)
            path=state.root/'selected_model.joblib'
            with path.open('xb') as stream:joblib.dump(model,stream)
            binding=dict(path=str(path),sha256=sha(path),selection_sha=selection['selection_sha256'],
                candidate_id=deployment['deployed_candidate']['candidate_id'],training_ids_sha=digest(model.training_ids))
            write(state.root/'MODEL_BINDING.json',binding)
            state.status='DEPLOYED';state.revision+=1;receipt=commit(state,operation)
            write(state.root/'operations'/(operation+'_COMPLETED.json'),dict(operation_id=operation,checkpoint_sha=receipt['checkpoint_sha256']))
            return binding
        except BaseException as exc:
            state.status='BLOCKED_UNKNOWN'
            event(state.root/'failure_ledger.jsonl','FINAL_REFIT_BLOCKED',reason=str(exc),counts=state.counts(),no_automatic_retry=True)
            raise


def score_development(prediction_root,truth_binding,output):
    """Separate scorer entry: no Session/Agent/config or training-data input."""
    import csv
    from .common import safe
    if set(truth_binding)!={'path','sha256','partition','unit'} or truth_binding['partition']!='DEVELOPMENT_OUTER':
        raise Blocked('FINAL_HOLDOUT_SCORING_FORBIDDEN')
    path=safe(truth_binding['path'])
    if any('holdout' in p.lower() or p.lower() in ('final_labels','final_labels.csv','final_labels.json') for p in path.parts):
        raise Blocked('FINAL_HOLDOUT_PATH_FORBIDDEN')
    if sha(path)!=truth_binding['sha256']:raise Blocked('DEV_TRUTH_SHA')
    seal=read(prediction_root/'prediction_seal.json')
    if seal['evidence_kind']!='REAL_DEVELOPMENT' or digest({k:v for k,v in seal.items() if k!='seal_sha'})!=seal['seal_sha'] or sha(prediction_root/'predictions.json')!=seal['prediction_sha']:
        raise Blocked('PREDICTION_SEAL')
    if seal.get('query_partition')!='DEVELOPMENT_OUTER' or truth_binding['unit']!=seal.get('unit'):
        raise Blocked('DEV_SCORE_PARTITION_OR_UNIT')
    if path.suffix.lower()=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as stream:truth=list(csv.DictReader(stream))
    else:truth=read(path)
    rows=read(prediction_root/'predictions.json')
    if [r['sample_id'] for r in rows]!=[r['sample_id'] for r in truth] or len({r['sample_id'] for r in truth})!=len(truth):
        raise Blocked('DEV_SCORE_IDS')
    result=metrics([float(r['y_true']) for r in truth],[r['y_pred'] for r in rows])
    root=new_output(output);paired=[dict(p,y_true=float(t['y_true'])) for p,t in zip(rows,truth)]
    write(root/'paired_predictions.json',paired)
    write(root/'SCORE_RECEIPT.json',dict(schema='DEV_SCORE_V1',evidence_kind='REAL_DEVELOPMENT',
        prediction_seal_sha=seal['seal_sha'],truth_sha=truth_binding['sha256'],unit=truth_binding['unit'],
        config_sha=seal['config_sha'],sample_ids_sha=seal['sample_ids_sha'],
        metrics=result,paired_sha=sha(root/'paired_predictions.json'),exposure='DEVELOPMENT_ONLY_NOT_FINAL'))
    return result


def evaluate_development(contract, prediction_root=None, truth_binding=None, output=None):
    assert_capability(contract, 'outer')
    from .common import safe
    if not truth_binding or set(truth_binding)!={'path','sha256','partition','unit'} or truth_binding['partition']!='DEVELOPMENT_OUTER':
        raise Blocked('ONLY_DEV_TRUTH_BINDING')
    truth_path=safe(truth_binding['path'])
    if sha(truth_path)!=truth_binding['sha256']:
        raise Blocked('DEV_TRUTH_SHA')
    seal=read(prediction_root/'prediction_seal.json')
    if seal['evidence_kind']!='REAL_DEVELOPMENT' or digest({k:v for k,v in seal.items() if k!='seal_sha'})!=seal['seal_sha'] or sha(prediction_root/'predictions.json')!=seal['prediction_sha']:
        raise Blocked('REAL_PREDICTION_SEAL')
    truth=read(truth_path); rows=read(prediction_root/'predictions.json')
    if [r['sample_id'] for r in rows]!=[r['sample_id'] for r in truth] or len({r['sample_id'] for r in truth})!=len(truth):
        raise Blocked('DEV_SCORE_ID_MISMATCH')
    root=new_output(output)
    paired=[dict(p,y_true=t['y_true']) for p,t in zip(rows,truth)]
    write(root/'paired_predictions.json',paired)
    write(root/'SCORE_RECEIPT.json',dict(schema='DEV_SCORE_V1',evidence_kind='REAL_DEVELOPMENT',
          prediction_seal_sha=seal['seal_sha'],truth_sha=truth_binding['sha256'],unit=truth_binding['unit'],
          metrics=metrics([r['y_true'] for r in paired],[r['y_pred'] for r in paired]),
          paired_sha=sha(root/'paired_predictions.json'),exposure='DEVELOPMENT_ONLY_NOT_FINAL'))
    return root
