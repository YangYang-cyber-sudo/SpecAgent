"""Real local-Harness decisions, server-Python execution; both may show UI 1017."""
from .common import Blocked,clone,digest,write,read,bytes_sha,parse_bytes
from .file_bridge import measured_feedback,unknown_usage
from .controlled_bo import ControlledBO
from .controlled_domain import registry
from .scientific_plan import default_plan,validate_plan
from .plan_schema import schema as plan_schema
from .cards import apply_scientific_plan
from .runtime_contract import assert_capability,AGENT_METHODS,effective_route,DECISION_ENVIRONMENTS
from .checkpoint import source_identity
from .scientific_diagnostics import ensure_diagnostics
from .hypothesis_evidence import validate_test,scientific_chain,POLICY

CARDS=['SET_PLAN','USE_DEFAULT_BO','KEEP_CURRENT_PLAN','ABSTAIN','CANCEL','STOP']
REFS=['train_diagnostics','inner_results','measured_feedback','coverage','budget','prior_decisions','hypothesis_reviews','selection_evidence']


def request_slots(state):
    return sum(not entry.get('superseded_by') for entry in state.requests.values())


def superseding_request(old,route,cursor,revision):
    """Reuse precisely the pending scientific input, issue a distinct identity."""
    if digest({k:v for k,v in old.items() if k!='request_sha256'})!=old['request_sha256'] or digest(old['payload'])!=old['input_sha']:
        raise Blocked('OLD_REQUEST_HASH_INVALID')
    q=clone(old)
    q.update(request_id=digest(dict(kind='PROVENANCE_REISSUE_V1',previous=old['request_id'],
        previous_sha=old['request_sha256'],route=route,source=source_identity(),revision=revision)),
        source_identity=source_identity(),strategy_state_sha=digest(cursor),model=route['model'],
        decision_environment=route['decision_environment'],manual_file_relay=route['decision_environment']=='LOCAL_DSH_HARNESS',
        provenance_status=route['provenance_status'],transport='NATIVE_JSON_FILE_SUBMISSION_NO_MODEL_API_ATTESTATION',
        logical_request_id=old.get('logical_request_id',old['request_id']),supersedes_request_id=old['request_id'],
        reissue_reason='EXPLICIT_SOURCE_AND_DECISION_PROVENANCE_UPGRADE_NO_SCIENTIFIC_INPUT_CHANGE')
    q.pop('request_sha256',None);q['request_sha256']=digest(q)
    return q


def make_request(s):
    assert_capability(s.contract,'real_llm')
    n=len(s.engine.records)
    ControlledBO(s).initialize()
    if s.contract['initialization_mode']=='COMMON_INITIAL4' and n<4:raise Blocked('COMMON_INITIAL_OBSERVATIONS_NOT_COMPLETE')
    if s.contract['method'] not in AGENT_METHODS or n>=24 or n<s.cursor['approved_until'] or request_slots(s)>=s.contract['max_normal_requests']:
        raise Blocked('V2_REQUEST_UNFINISHED_BATCH_OR_CAP')
    if any(not r['applied'] and not r.get('superseded_by') for r in s.requests.values()):raise Blocked('V2_REQUEST_ALREADY_PENDING')
    route=effective_route(s.contract,s.cursor)
    prior=[item['decision'] for attempts in s.applied.values() for item in attempts.values() if item['status']=='APPLIED_NO_AUTOMATIC_FIT']
    payload=dict(scope='TRAIN_INNER_ONLY',task=dict(dataset=s.contract['dataset_id'],seed=s.seed,target=s.engine.training.target,
        unit=s.engine.training.unit,n_samples=len(s.engine.training.ids),channels=len(s.engine.training.axis),
            grouping='SOURCE_KEYS;SAMPLE_LEVEL_IS_NOT_VERIFIED_PHYSICAL_GROUPING',chemical_assignments='UNVERIFIED',
            input_representation='TRAIN_X_SUMMARIES_AND_ACTUAL_INNER_RECEIPTS;NO_RAW_SPECTRA_OR_RAW_LABEL_ARRAY'),
        train_diagnostics=ensure_diagnostics(s),inner_results=clone(s.engine.records),
        measured_feedback=measured_feedback(s),coverage=s.engine.coverage(),prior_decisions=prior,
        hypothesis_reviews=scientific_chain(s.root,s.engine.records,s.requests,s.applied),
        current_plan=clone(s.cursor['plan']),space=registry(s.engine.domain),
        default_plan=default_plan(s.engine.domain),plan_json_schema=plan_schema(s.engine.domain),
        additional_validation='Bounds must stay inside the registry, parameter_bounds keys equal selected models. LOCAL requires one model/pipeline and a measured VALID matching anchor; PLSR has no PCA.',
        selection_policy=clone(s.contract.get('v24_options')),
        selection_evidence=[dict(candidate_id=r['candidate_id'],evidence=s.engine.selection(r)) for r in s.engine.records if r['status']=='VALID'] if hasattr(s.engine,'selection') else [],
        available_evidence_refs=REFS,budget=dict(K=24,evaluated=n,remaining=24-n,inner_fits_cap=72,
            logical_inner_fit_attempts=s.counts()['inner_fit_attempts'],shared_fits=s.counts()['shared_prefix_fit_attempts'],
            max_batch=4,consecutive_guided=s.cursor['consecutive_guided'],
            max_consecutive_guided=s.contract['max_consecutive_guided']),
        executable_tools=dict(data_qc='COMPUTED_TRAIN_SIDE_DIAGNOSTICS',
            preprocess='FOLD_LOCAL_VIA_PLAN_PIPELINE_SG',model_selection='PLAN_MODELS_AND_JOINT_BOUNDS',
            bo_optimize='SET_PLAN_OR_KEEP_CURRENT_PLAN;ORIGINAL_GP_EI;BATCH_1_TO_4',
            sobol_search='SET_PLAN_WITH_optimizer=SOBOL_QUASI_RANDOM;NO_GP_OR_EI;SAME_EVALUATOR_AND_BUDGET',
            evaluate='PYTHON_INNER3_ONLY;AUTOMATIC_TOOL_RESULT',
            scientific_diagnose='HYPOTHESIS_EVIDENCE_AND_FEEDBACK_RECORD;NO_FABRICATED_NUMBERS'),
        instructions='Analyze training diagnostics, propose a falsifiable scientific plan and select the registered BO tool. SET_PLAN constrains pipeline order, SG choices, models and joint bounds for your chosen 1-4 candidate batch. LOCAL requires a measured VALID matching anchor. GLOBAL means broad sampling within your declared bounds, not unconstrained search. Every seventh consecutively guided position is explicitly unrestricted as a safety override. No fixed K8 grid or 3:1 allocation. ABSTAIN/CANCEL run the bounded default BO; STOP ends. Do not invent metrics. Give concise operational rationale, not hidden reasoning. Expected gains are hypotheses until measured.',
        kernel_semantics=dict(SVR_KRR_gamma='gamma_factor / number_of_post_PCA_features',
            GPR_length='length_factor * sqrt(number_of_post_PCA_features)',SG_delta='physical_axis_spacing',
            scaling='original training-fold-only X/Y StandardScaler',PLSR='existing standardized PLSR, scale=False'))
    payload['instructions']+=' Choose optimizer BO_GP_EI or SOBOL_QUASI_RANDOM explicitly in SET_PLAN. Optional hypothesis_test makes an exact matched preprocessing contrast: use a previously VALID control, same model/parameters/features, a single treatment pipeline/SG and candidate_count=1. Different hyperparameters cannot establish a preprocessing effect. No matched test means INSUFFICIENT_EVIDENCE. Diagnostics are descriptive training evidence, not established chemistry.'
    payload['instructions']+=' V24 selection_policy is binding: a recipe risk score is not pooled RMSE. A nonzero family_floor reserves early in-budget attempts for missing model families and may explicitly override a focused plan; these interventions are logged. No additional candidate or fit budget is created.'
    payload['hypothesis_test_contract']=dict(policy=POLICY,optional_field='hypothesis_test',
        keys=['kind','control_candidate_id','treatment_pipeline_id','treatment_sg'],kind='MATCHED_PREPROCESSING_CONTRAST',
        rule='SET_PLAN only; control must be VALID before decision. Exact control model/parameter/feature bounds; GLOBAL, single candidate. If both pipelines have SG, window and polyorder must match.')
    from .adaptive import enabled,feedback,policy_choices
    if enabled(s):
        summary=feedback(s)
        payload['stop_assessment']=summary['stop_assessment']
        payload['family_summary']=summary['family_summary']
        payload.update(inner_results=summary['competitive_candidates'],measured_feedback=summary,
            prior_decisions=prior[-2:],hypothesis_reviews=payload['hypothesis_reviews'][-2:] if isinstance(payload['hypothesis_reviews'],list) else payload['hypothesis_reviews'],
            selection_evidence=summary['selection'],selection_policy=summary['selection']['rule'])
        payload['budget']['max_batch']=s.contract['max_batch_candidates']
        payload['executable_tools']['bo_optimize']='ORIGINAL_GP_EI;BATCH_1_TO_6;CURRENT_REAL_RECORDS'
        payload['instructions']=('Choose a genuine scientific direction using TRAIN diagnostics and family_summary. '
            'SET_PLAN hard-constrains legal pipeline/model/joint bounds, LOCAL requires a measured matching anchor. '
            'Choose 1-12 candidates per batch. Aim for 2-3 major scientific decisions when evidence permits, not a hard cap. Use shorter batches for unresolved risk. '
            'Two basic attempts per family and one stale-underexplored revisit reserve exploration inside K24. '
            'When a reservation matches your family, your pipeline/parameter constraints remain active; otherwise its explicit coverage override is logged. '
            'Every seventh consecutive guided proposal is global. Low-yield directions have advisory short batches; no permanent family exclusion. '
            'Prefer promising or improving families, but potential is a hypothesis, not measured performance. '
            'ABSTAIN/CANCEL continue default BO; review the TOP-LEVEL stop_assessment: STOP is legal once minimum evidence is complete. Plateau/instability/continued progress are decision evidence, not absolute STOP vetoes. Explain opportunity risk if stopping. '
            'Eligibility is NOT evidence of a global optimum; consider remaining uncertainty and real cost. '
            'Optional selection on SET_PLAN must exactly equal one selection_options object. '
            'Band selection uses pooled tolerance then worst REAL recipe; never apply recipe rules elsewhere. '
            'Numerical Guard is retained separately. No invented scores, no hidden reasoning. '
            'Unlisted past receipts remain on disk; provided champions/latest observations are a compact summary. '
            'Optional hypothesis_test retains the existing exact matched-contrast contract.')
    # Ablations remove scientific information before serialization, including
    # indirect target-dependent anchor selection. They cannot receive hidden receipts.
    if s.contract['method']=='AGENT_NO_DIAGNOSTICS_V2':payload['train_diagnostics']='WITHHELD_ABLATION'
    if s.contract['method']=='AGENT_NO_FEEDBACK_V2':
        for key in ('inner_results','measured_feedback','coverage','prior_decisions','hypothesis_reviews','selection_evidence','stop_assessment','family_summary'):
            payload[key]='WITHHELD_ABLATION'
        payload['current_plan']=None
        if enabled(s):
            payload['instructions']='NO_FEEDBACK_ABLATION: use training diagnostics and the legal schema, without measured performance feedback. No LOCAL anchors or matched tests. ABSTAIN continues default BO. STOP still faces the shared Python evidence gate; do not infer unobserved metrics. Optional selection must be one of the task-registered static options.'
            payload['selection_options']=policy_choices(s.contract['dataset_id'])
        payload['additional_validation']+=' NO_FEEDBACK: LOCAL anchors are disabled.'
    payload['available_evidence_refs']=[r for r in REFS if payload.get(r)!='WITHHELD_ABLATION']
    if enabled(s):
        from .compact_feedback import compact
        payload=compact(payload)
        payload['budget'].pop('max_consecutive_guided',None)
        payload['global_exploration_policy']='BASIC_FAMILY_EVIDENCE_ONLY;NO_EVERY_SEVENTH_OVERRIDE;LLM_MAY_CHOOSE_GLOBAL'
        payload['instructions']=payload['instructions'].replace('Every seventh consecutive guided proposal is global. ','')
        payload['instructions']=payload['instructions'].replace('Two basic attempts per family and one stale-underexplored revisit reserve exploration inside K24. ','Two initial attempts per family reserve basic evidence inside K24. Later family exploration is explicitly chosen by the LLM. ')
        payload['continuation_test_contract']=dict(optional_key='continuation_test',
            required_when='stop_assessment.continuation_test_required AND card is not STOP',
            keys=['kind','evidence_candidate_ids','hypothesis','falsification','value_for_end_to_end_cost'],
            kinds=['COMPETING_FAMILY_TEST','PARAMETER_REGION_CHANGE','PREPROCESSING_CHANGE'],
            limits='SET_PLAN; 1-4 measured VALID evidence IDs; three text fields 20-1000 chars. Stalled continuation <=3 candidates. Parameter/pipeline change must be real, not same failed region.')
        payload['instructions']+=' No fixed seventh-GLOBAL rule exists. A stalled champion is not automatically a valuable optimization target. Read continuation_cost: model fit is only one component; current transport cost becomes sunk after you reply. If continuation_test_required, choose STOP or SET_PLAN with a new testable continuation_test and an explicit value-for-end-to-end-cost justification. Do not repeat the same falsified local-region claim; consider a small competing-family, changed-region or pipeline test. No future reference scores are available.'
        payload['instructions']+=' Prefer pooled-first CONDITIONAL_RECIPE_RISK_V281 for Melamine; only measured severe group heterogeneity/bias permits a tolerance-band tradeoff. Read bias and group sizes, not worst RMSE alone. For families marked DEPRIORITIZE, prefer short discriminating tests rather than repeating a long weak-region batch. Give promising improving families LOCAL/joint optimization when justified. No family is permanently banned. Long approved batches need not be interrupted for unchanged information.'
        from .combination_design import SCHEMA,SAMPLING
        payload['comparison_design_contract']=dict(optional_key='comparison_design',schema=SCHEMA,sampling=SAMPLING,
            keys=['schema','sampling','strata'],strata='Ordered list of complete SCIENTIFIC_SEARCH_PLAN_V2 objects; exact subset of parent plan.',
            constraints='Each stratum: ONE model, ONE pipeline, ONE feature kind, ONE PCA count if used, ONE SG window/polyorder if used; budget 1-3. Same optimizer/search/acquisition as parent. Sum equals parent batch; <=12 and remaining K24. At initial SET_PLAN include all admitted models.',
            parameter_initialization='First point per stratum: joint registry/declared-bounds midpoint (geometric for log parameters). No historical champion injection. Subsequent points use the existing optimizer; a previously evaluated midpoint is skipped without a fit.',
            exhausted='STOP with explicit error and preserved evidence; never silently replace an exact stratum with global candidates.',
            decision_owner='LLM selects representations, legal bounds and in-budget counts; Python executes and checks actual configurations.')
        payload['instructions']+=' V283: Read combination_summary. Family scores describe tested configurations, not family ceilings. Two bad, unmatched points cannot exclude a model. For initial SET_PLAN supply comparison_design: select a small representative set of explicit strata, including all admitted models, and where scientifically appropriate compare competitors with the same pipeline/feature representation. YOU choose pipelines/SG/features and bounded parameter ranges from current training evidence; no particular family is preferred. Each stratum is actually executed in order, not just added to a mixed pool. Midpoints are score-independent experimental starting points, not established optimal parameters. After feedback use LOCAL on a promising measured combination, a short explicit competing-combination test, default BO, or STOP. Failed points still cost budget. No future or cross-method best scores are available. ABSTAIN/default BO remains legal. This design does not guarantee better RMSE.'
    request=dict(schema='CONTROLLED_AGENT_REQUEST_V2',request_id=digest(dict(root=str(s.root),state=s.state_id,revision=s.revision,index=len(s.requests))),
        state_id=s.state_id,model=route['model'],issuer_environment='SERVER_DSH_PYTHON',decision_environment=route['decision_environment'],
        payload=payload,input_sha=digest(payload),strategy_state_sha=digest(s.cursor),source_identity=source_identity(),
        provider_tokens='UNKNOWN',response_schema='CONTROLLED_AGENT_DECISION_V2',
        optional_decision_keys=['hypothesis_test','selection','continuation_test','comparison_design'] if enabled(s) else ['hypothesis_test'],manual_file_relay=route['decision_environment']=='LOCAL_DSH_HARNESS',
        provenance_status=route['provenance_status'],transport='NATIVE_JSON_FILE_SUBMISSION_NO_MODEL_API_ATTESTATION',
        allowed_cards=CARDS,decision_keys=['schema','request_sha256','model','decision_environment','card','plan','reason','evidence_refs','hypothesis','expected_effect','falsification'])
    request['request_sha256']=digest(request)
    def action():
        folder=s.root/'requests'/request['request_id'];folder.mkdir()
        write(folder/'REQUEST.json',request)
        write(folder/'DECISION_FORMAT.json',dict(schema='CONTROLLED_AGENT_DECISION_V2',request_sha256=request['request_sha256'],
            model=request['model'],decision_environment=route['decision_environment'],card='CHOOSE_SUPPLIED_CARD',
            plan='SCIENTIFIC_SEARCH_PLAN_V2_OBJECT_FOR_SET_PLAN_ELSE_NULL',reason='concise reason',
            evidence_refs=['budget'],hypothesis='falsifiable hypothesis',expected_effect='unverified expected effect and uncertainty',falsification='observable INNER disconfirmation',hypothesis_test=None))
        s.requests[request['request_id']]=dict(request=request,attempts=[],applied=False)
    s.transact('v2_request',action)
    return clone(request)


def submit_raw(s,request_id,raw,attempt=0,producer_environment='LOCAL_DSH_HARNESS'):
    assert_capability(s.contract,'real_llm')
    if request_id not in s.requests or type(raw) is not bytes or len(raw)>65536 or type(attempt) is not int or attempt not in (0,1) or producer_environment not in DECISION_ENVIRONMENTS:
        raise Blocked('V2_REQUEST_RAW_OR_ATTEMPT')
    entry=s.requests[request_id];q=entry['request'];raw_sha=bytes_sha(raw)
    if entry.get('superseded_by'):raise Blocked('REQUEST_SUPERSEDED_NO_SUBMISSION')
    old=s.applied.get(request_id,{}).get(str(attempt))
    if old:
        if old['raw_sha']!=raw_sha or old.get('submitted_producer_environment','LOCAL_DSH_HARNESS')!=producer_environment:raise Blocked('IDEMPOTENT_RAW_OR_PRODUCER_MISMATCH')
        return clone(old)
    if entry['applied'] or attempt!=len(entry['attempts']):raise Blocked('V2_ATTEMPT_ORDER')
    if attempt==1 and (s.applied.get(request_id,{}).get('0',{}).get('status')!='REJECTED' or
            sum(len(r['attempts'])>1 for r in s.requests.values())>=4):raise Blocked('V2_CORRECTION_CAP')
    if q['payload']['budget']['evaluated']!=len(s.engine.records) or q['strategy_state_sha']!=digest(s.cursor):
        raise Blocked('STALE_V2_REQUEST')
    path=s.root/'requests'/request_id/('RAW_%d.bin'%attempt)
    def persist():
        with path.open('xb') as f:f.write(raw);f.flush();__import__('os').fsync(f.fileno())
        entry['attempts'].append(raw_sha)
        usage=unknown_usage(request_id,str(path.relative_to(s.root)),raw_sha)
        usage.update(decision_environment=q['decision_environment'],submitted_producer_environment=producer_environment)
        s.usage.append(usage)
    s.transact('v2_raw',persist)
    try:
        d=parse_bytes(raw)
        if type(d) is not dict or not set(q['decision_keys']).issubset(d) or set(d)-set(q['decision_keys'])-set(q['optional_decision_keys']) or d['schema']!='CONTROLLED_AGENT_DECISION_V2':raise Blocked('V2_DECISION_SCHEMA_NO_METRICS')
        if d['request_sha256']!=q['request_sha256'] or d['model']!=q['model'] or d['decision_environment']!=q['decision_environment'] or producer_environment!=q['decision_environment']:
            raise Blocked('V2_REQUEST_MODEL_OR_PRODUCER_ENVIRONMENT')
        if d['card'] not in CARDS:raise Blocked('V2_ILLEGAL_CARD')
        if d['card']=='SET_PLAN':
            validate_plan(d['plan'],s.engine.domain,s.engine.records)
            if s.contract['method']=='AGENT_NO_FEEDBACK_V2' and d['plan']['search']['mode']=='LOCAL':raise Blocked('NO_FEEDBACK_LOCAL_ANCHOR_FORBIDDEN')
        elif d['plan'] is not None:raise Blocked('V2_ONLY_SET_PLAN_HAS_PLAN')
        if d.get('hypothesis_test') is not None:
            if d['card']!='SET_PLAN' or s.contract['method']=='AGENT_NO_FEEDBACK_V2':raise Blocked('HYPOTHESIS_TEST_WITHOUT_ALLOWED_FEEDBACK_PLAN')
            validate_test(d['hypothesis_test'],d['plan'],s.engine.records)
        if any(type(d[k]) is not str or not 1<=len(d[k])<=(600 if k=='reason' else 1000) for k in ('reason','hypothesis','expected_effect','falsification')):raise Blocked('V2_SCIENTIFIC_RECORD')
        if type(d['evidence_refs']) is not list or not d['evidence_refs'] or any(ref not in q['payload']['available_evidence_refs'] for ref in d['evidence_refs']):raise Blocked('V2_EVIDENCE_REFERENCE')
        from .adaptive import validate_action,enabled
        validate_action(s,d['card'],d['plan'],d.get('selection'))
        if enabled(s):
            from .combination_design import validate_design
            design=d.get('comparison_design')
            if design is not None and (d['card']!='SET_PLAN' or d.get('hypothesis_test') is not None):raise Blocked('COMPARISON_ONLY_SET_PLAN_NO_MATCHED_CONTRAST')
            if d['card']=='SET_PLAN':
                if not s.engine.records and design is None:raise Blocked('INITIAL_SET_PLAN_REQUIRES_REPRESENTATIVE_DESIGN_OR_USE_DEFAULT_BO')
                validate_design(design,d['plan'],s.engine.domain,s.engine.records)
            from .continuation_cost import validate_continuation
            validate_continuation(s,d,q['payload']['stop_assessment'])
    except Exception as exc:
        value=dict(status='REJECTED',raw_sha=raw_sha,reason=str(exc),fit_added=0,
            decision_environment=q['decision_environment'],submitted_producer_environment=producer_environment,
            provenance_status='DECLARED_HARNESS_ORIGIN_NO_PROVIDER_API_ATTESTATION')
        def reject():
            s.applied.setdefault(request_id,{})[str(attempt)]=value;write(path.with_name('RESULT_%d.json'%attempt),value)
        s.transact('v2_reject',reject);return clone(value)
    outcome=apply_scientific_plan(s,d['card'],d['plan'],d['reason'],d['evidence_refs'],request_id=request_id,selection=d.get('selection'),comparison_design=d.get('comparison_design'))
    value=dict(status='APPLIED_NO_AUTOMATIC_FIT',decision=d,raw_sha=raw_sha,outcome=outcome,fit_added=0,counts=s.counts(),execution_environment='SERVER_DSH_PYTHON',
        decision_environment=q['decision_environment'],submitted_producer_environment=producer_environment,
        provenance_status='DECLARED_HARNESS_ORIGIN_NO_PROVIDER_API_ATTESTATION')
    def finish():
        entry['applied']=True;s.applied.setdefault(request_id,{})[str(attempt)]=value
        write(path.with_name('DECISION_%d.json'%attempt),d);write(path.with_name('RESULT_%d.json'%attempt),value)
    if s.status=='STOPPED':
        from .checkpoint import command_lock,inspect,commit
        with command_lock(s.root):inspect(s.root);finish();s.revision+=1;commit(s)
    else:s.transact('v2_decision',finish)
    return clone(value)


def save_feedback_result(s,request_id):
    if request_id not in s.requests or not s.requests[request_id]['applied']:raise Blocked('V2_NO_APPLIED_DECISION')
    value=dict(schema='CONTROLLED_PYTHON_FEEDBACK_V2',execution_environment='SERVER_DSH_PYTHON',
        request_id=request_id,measured_feedback=measured_feedback(s),records=clone(s.engine.records),counts=s.counts(),
        decision_environment=s.requests[request_id]['request']['decision_environment'],
        hypothesis_reviews=scientific_chain(s.root,s.engine.records,s.requests,s.applied),
        status=s.status,selection_seal=read(s.root/'selection_seal.json') if (s.root/'selection_seal.json').exists() else None)
    if s.contract['method']=='AGENT_NO_FEEDBACK_V2':
        for key in ('measured_feedback','records','selection_seal','hypothesis_reviews'):value[key]='WITHHELD_ABLATION'
    if s.status=='ACTIVE':
        s.transact('v2_feedback',lambda:write(s.root/'requests'/request_id/('FEEDBACK_%06d.json'%s.revision),value))
    return value
