"""Immutable JSON relay; no network transport, no model-generated metrics authority."""
from .common import Blocked, clone, digest, write, read, bytes_sha, parse_bytes,sha,metrics
from .runtime_contract import assert_capability
from .bo_adapter import BOContinuation
from .cards import register_menu, apply_card
from specagent_v4.search import diagnostics


def unknown_usage(request_id, raw_path, raw_sha):
    unknown = dict(value=None, status='UNKNOWN', source_ref=None)
    return dict(schema='llm_usage_evidence_v1', request_id=request_id,
                raw_path=raw_path, raw_sha=raw_sha, observed_submission=True,
                provider_call_count=clone(unknown), input_tokens=clone(unknown),
                output_tokens=clone(unknown), total_tokens=clone(unknown),
                estimated_cost=dict(amount=None, currency=None, status='UNKNOWN', price_basis_ref=None),
                token_cap_enforced=False, cost_complete=False)


def measured_feedback(state):
    """Compact, recomputable training-only evidence. Nothing from other arms/future."""
    import numpy as np
    rows=[]
    for index,record in enumerate(state.engine.records):
        if record['status']!='VALID':continue
        folder=state.root/('candidate_%03d'%index)
        for name,key in (('inner_fold_results.json','inner_fold_results_sha256'),('inner_predictions.json','inner_predictions_sha256')):
            if sha(folder/name)!=record['evidence'][key]:raise Blocked('FEEDBACK_RECEIPT_DRIFT')
        folds=read(folder/'inner_fold_results.json');oof=read(folder/'inner_predictions.json')
        y=np.asarray([p['y_true'] for p in oof]);error=np.asarray([p['y_pred']-p['y_true'] for p in oof])
        rows.append(dict(candidate_id=record['candidate_id'],fold_metrics=[f['metrics'] for f in folds],
            fold_RMSE_sd=float(np.std([f['metrics']['RMSE'] for f in folds],ddof=1)),
            residual_quantiles=np.quantile(error,[0,.25,.5,.75,1]).tolist(),
            residual_target_correlation=float(np.corrcoef(error,y)[0,1]) if np.std(error)>1e-12 and np.std(y)>1e-12 else None,
            scope='DESCRIPTIVE_TRAIN_INNER_ONLY_NOT_CAUSAL_OR_INDEPENDENT_GENERALIZATION',evidence=record['evidence']))
    # This reference is a constant training-fold mean, not an extra estimator fit.
    data=state.engine.training;pos={sid:i for i,sid in enumerate(data.ids)};truth=[];pred=[]
    for fold in state.engine.inner:
        value=float(np.mean([data.y[pos[s]] for s in fold['train_ids']]))
        truth.extend(float(data.y[pos[s]]) for s in fold['validation_ids']);pred.extend([value]*len(fold['validation_ids']))
    return dict(candidate_feedback=rows,constant_mean_reference=metrics(truth,pred),
                constant_reference_estimator_fits=0,unmeasured_candidate_scores='UNKNOWN')


def make_request(state, *, synthetic_fixture=False):
    if state.contract['method'] != 'TOOL_SHARED_INIT18_V1':
        raise Blocked('ONLY_TOOL_METHOD_HAS_LLM_REQUESTS')
    if not synthetic_fixture:
        assert_capability(state.contract, 'real_llm')
    if synthetic_fixture and not state.engine.training.synthetic:
        raise Blocked('FIXTURE_REQUEST_FOR_REAL_TRAIN_FORBIDDEN')
    if len(state.requests) >= 8:
        raise Blocked('NORMAL_REQUEST_CAP')
    if len(state.engine.records) not in (18, 21):
        raise Blocked('REQUEST_BOUNDARY_ONLY_18_OR_21')
    bo = BOContinuation(state)
    bo._ensure_cursor()
    bo._ensure_stage()
    menu = register_menu(state)
    from .checkpoint import source_identity
    run_identity = digest(dict(output_root=str(state.root.resolve()), production_sources=source_identity()))
    payload = dict(scope='CURRENT_TRAIN_INNER_ONLY',
                   task=dict(dataset_id=state.contract.get('dataset_id','SYNTHETIC_FIXTURE'),
                       seed=state.engine.identity['seed'],target=state.engine.training.target,unit=state.engine.training.unit,
                       n_training_samples=len(state.engine.training.ids),inner_folds=len(state.engine.inner),
                       group_semantics='SAMPLE_LEVEL_KEYS_NOT_VERIFIED_PHYSICAL_GROUPS' if state.engine.training.ids==state.engine.training.groups else 'SOURCE_GROUP_KEYS_NO_NEW_INDEPENDENCE_CLAIM',
                       input_representation='TRAIN_X_DIAGNOSTICS_AND_MEASURED_INNER_RECEIPTS',raw_spectra_sent=False,
                       raw_labels_sent=False,chemical_assignments='UNVERIFIED'),
                   train_diagnostics=diagnostics(state.engine.training),
                   coverage=state.engine.coverage(),
                   records=[dict(candidate=r['candidate'], status=r['status'],
                                 inner_metrics=r.get('inner_metrics'), evidence=r.get('evidence'))
                            for r in state.engine.records],
                   menu=menu, candidate_budget=dict(K=24, attempted=len(state.engine.records), inner_fits=72))
    payload['measured_feedback']=measured_feedback(state)
    payload['response_format']=dict(schema='LIVE_SCIENTIFIC_DECISION_V1' if state.contract['profile']=='LIVE_DEVELOPMENT_V1' else 'SHARED18_DECISION_V1',
        request_sha256='COPY_FROM_REQUEST.request_sha256',model=clone(state.contract['model']),
        card='ONE_OF_PAYLOAD.menu.cards',option_id='FULL_REGISTERED_ID_ONLY_FOR_REGISTERED_PLAN_ELSE_NULL',
        reason='1_TO_600_CHARACTERS',evidence_refs='NONEMPTY_ARRAY_OF_SUPPLIED_REFERENCES')
    if state.contract['profile']=='LIVE_DEVELOPMENT_V1':
        payload['response_format'].update(hypothesis='1_TO_1000_CHARACTERS',expected_effect='1_TO_1000_CHARACTERS_WITH_UNCERTAINTY',
            falsification='1_TO_1000_CHARACTERS')
    payload['instructions']=(
        'Act as a spectral scientist. Compare measured inner CV and train diagnostics; state a falsifiable hypothesis, '
        'then choose one supplied strategy option or USE_DEFAULT_BO/KEEP_CURRENT_PLAN/ABSTAIN/CANCEL/STOP. '
        'ABSTAIN or CANCEL continues unchanged default BO; STOP ends search. No arbitrary code or invented metrics. '
        'The first 18 experiments are shared, only the remaining 6 can be scheduled at 18/21. '
        'A reason is not a measured gain. Return JSON only, preserve model and request SHA exactly. '
        'No hidden chain-of-thought; give concise operational reasons and supplied evidence references.')
    request = dict(schema='SHARED18_REQUEST_V1', state_id=state.state_id, revision=state.revision,
                   request_id=digest(dict(run=run_identity, state=state.state_id, revision=state.revision, index=len(state.requests))),
                   run_identity=run_identity,
                   model=clone(state.contract['model']), payload=payload, input_sha=digest(payload),
                   strategy_state_sha=digest(state.cursor),
                   evidence_kind='SYNTHETIC_FIXTURE_NOT_A_REAL_LLM_REQUEST' if synthetic_fixture else 'REAL_HARNESS_FILE_REQUEST',
                   usage_policy=state.contract['usage_policy'], outer_capability=False)
    request['request_sha256'] = digest(request)
    # The immutable request is operational evidence, not an attestation that a model ran.
    def action():
        folder = state.root/'requests'/request['request_id']
        folder.mkdir()
        write(folder/'REQUEST.json', request)
        state.requests[request['request_id']] = dict(request=request, attempts=[], applied=False)
    state.transact('request', action)
    return clone(request)


def submit_raw(state, request_id, raw, *, synthetic_fixture=False, attempt=0):
    if not synthetic_fixture:
        assert_capability(state.contract, 'real_llm')
    elif not state.engine.training.synthetic:
        raise Blocked('SYNTHETIC_RESPONSE_FOR_REAL_DATA_FORBIDDEN')
    if request_id not in state.requests or type(raw) is not bytes or type(attempt) is not int or attempt not in (0, 1):
        raise Blocked('REQUEST_OR_RAW_IDENTITY')
    if len(raw)>65536:raise Blocked('RAW_DECISION_SIZE_CAP')
    entry = state.requests[request_id]
    request = entry['request']
    raw_sha = bytes_sha(raw)
    if str(attempt) in state.applied.get(request_id, {}):
        result = state.applied[request_id][str(attempt)]
        if result['raw_sha'] != raw_sha:
            raise Blocked('IDEMPOTENT_RAW_MISMATCH')
        return clone(result)
    if entry['applied'] or attempt != len(entry['attempts']):
        raise Blocked('REQUEST_ALREADY_APPLIED_OR_ATTEMPT_ORDER')
    if attempt == 1:
        previous = state.applied.get(request_id, {}).get('0')
        if not previous or previous['status'] != 'REJECTED':
            raise Blocked('NO_FORMAT_CORRECTION_REQUIRED')
        if sum(len(r['attempts']) > 1 for r in state.requests.values()) >= 4:
            raise Blocked('CORRECTION_CAP')
    if request['payload']['candidate_budget']['attempted'] != len(state.engine.records):
        raise Blocked('STALE_REQUEST_CANDIDATE_STATE')
    # No other strategy decision may have intervened since the request.
    if state.cursor['slot'] != request['payload']['menu']['next_slot']:
        raise Blocked('STALE_REQUEST_SLOT')
    if digest(state.cursor) != request['strategy_state_sha']:
        raise Blocked('STALE_REQUEST_STRATEGY')
    path = state.root/'requests'/request_id/('RAW_%d.bin' % attempt)
    def persist():
        with path.open('xb') as f:
            f.write(raw)
            f.flush()
            __import__('os').fsync(f.fileno())
        entry['attempts'].append(raw_sha)
        state.usage.append(unknown_usage(request_id, str(path.relative_to(state.root)), raw_sha))
    state.transact('raw', persist)
    try:
        d = parse_bytes(raw)
        keys = {'schema','request_sha256','model','card','option_id','reason','evidence_refs'}
        live=state.contract['profile']=='LIVE_DEVELOPMENT_V1'
        if live:keys|={'hypothesis','expected_effect','falsification'}
        if not isinstance(d, dict) or set(d) != keys or d['schema'] != ('LIVE_SCIENTIFIC_DECISION_V1' if live else 'SHARED18_DECISION_V1'):
            raise Blocked('DECISION_SCHEMA_NO_MODEL_METRICS')
        if d['request_sha256'] != request['request_sha256'] or d['model'] != request['model']:
            raise Blocked('WRONG_REQUEST_OR_MODEL')
        if d['card'] not in request['payload']['menu']['cards']:
            raise Blocked('ILLEGAL_CARD')
        if (d['card']=='REGISTERED_PLAN') != (d['option_id'] is not None):
            raise Blocked('OPTION_SCHEMA')
        if d['option_id'] is not None and d['option_id'] not in request['payload']['menu']['options']:
            raise Blocked('ILLEGAL_OPTION_NO_CANDIDATE_OVERRIDE')
        if type(d['evidence_refs']) is not list or not d['evidence_refs'] or any(
                x not in request['payload']['menu']['evidence_refs'] for x in d['evidence_refs']):
            raise Blocked('WRONG_EVIDENCE')
        if not isinstance(d['reason'], str) or not 1 <= len(d['reason']) <= 600:
            raise Blocked('REASON_LENGTH')
        if live and any(not isinstance(d[k],str) or not 1<=len(d[k])<=1000 for k in ('hypothesis','expected_effect','falsification')):
            raise Blocked('SCIENTIFIC_RECORD_FIELDS')
    except Exception as exc:
        result = dict(status='REJECTED', raw_sha=raw_sha, reason=str(exc), fit_added=0)
        def reject():
            state.applied.setdefault(request_id, {})[str(attempt)] = result
            write(path.with_name('RESULT_%d.json' % attempt), result)
        state.transact('rejection', reject)
        return clone(result)
    # Validation above is complete. The selected legal option is never human-rewritten.
    outcome = apply_card(state, d['card'], d['option_id'], d['reason'], d['evidence_refs'])
    result = dict(status='APPLIED_NO_AUTOMATIC_FIT', raw_sha=raw_sha, decision=d,
                  outcome=outcome, fit_added=0, counts=state.counts())
    # STOP committed the terminal state; append its delivery record by a safe metadata commit.
    def finish():
        entry['applied'] = True
        state.applied.setdefault(request_id, {})[str(attempt)] = result
        write(path.with_name('DECISION_%d.json' % attempt), d)
        write(path.with_name('RESULT_%d.json' % attempt), result)
    if state.status == 'STOPPED':
        from .checkpoint import command_lock, commit, inspect
        with command_lock(state.root):
            inspect(state.root)
            finish()
            state.revision += 1
            commit(state)
    else:
        state.transact('decision_result', finish)
    return clone(result)


def save_feedback_result(state, request_id):
    """After an explicit bounded BO command, publish Python evidence, never LLM scores."""
    if request_id not in state.requests or not state.requests[request_id]['applied']:
        raise Blocked('NO_APPLIED_REQUEST')
    value = dict(schema='SHARED18_PYTHON_RESULT_V1', request_id=request_id,
                 records=clone(state.engine.records), counts=state.counts(), status=state.status,
                 evidence_kind='SYNTHETIC_FIXTURE' if state.engine.training.synthetic else 'REAL_INNER')
    def action():
        write(state.root/'requests'/request_id/('FEEDBACK_%06d.json' % state.revision), value)
    if state.status != 'ACTIVE':
        raise Blocked('FEEDBACK_REQUIRES_ACTIVE_OR_USE_STOP_SEAL')
    state.transact('feedback', action)
    return value
