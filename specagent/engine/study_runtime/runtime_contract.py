"""Distinct immutable zero-fit profile and explicitly bound live development runs."""
from .common import Blocked, clone, digest
from .frozen import verify_frozen

BASELINE_METHODS=('PLSR_K24','SVR_K24','KRR_K24','GPR_K24','CNN1D_K24')
METHODS = ('BO_ONLY_V2','RULE_BO_V2','AGENT_BO_V2','AGENT_NO_DIAGNOSTICS_V2','AGENT_NO_FEEDBACK_V2','SOBOL_ONLY_V21')+BASELINE_METHODS
LIVE_METHODS=METHODS
AGENT_METHODS=tuple(m for m in METHODS if m.startswith('AGENT_'))
MODEL = dict(display_name='DeepSeek-V4.1-Flash', ui_id='1017',
             reasoning='High', api_model_id='UNKNOWN', source='USER_CONFIRMED_HARNESS_UI')
DECISION_ENVIRONMENTS=('LOCAL_DSH_HARNESS','SERVER_DSH_SELF')


def model_for_environment(model=None,environment='LOCAL_DSH_HARNESS'):
    if environment not in DECISION_ENVIRONMENTS:raise Blocked('DECISION_ENVIRONMENT_NOT_REGISTERED')
    identity=clone(model or MODEL)
    if model is None and environment=='SERVER_DSH_SELF':identity['source']='SERVER_DSH_SELF'
    expected_source='USER_CONFIRMED_HARNESS_UI' if environment=='LOCAL_DSH_HARNESS' else 'SERVER_DSH_SELF'
    if set(identity)!=set(MODEL) or any(type(v) is not str or not v.strip() for v in identity.values()):raise Blocked('LIVE_MODEL_IDENTITY')
    # No provider identity evidence is available on either Harness path. A guessed
    # internal API model ID must not become an authenticated provider claim.
    if identity['source']!=expected_source or identity['api_model_id']!='UNKNOWN':
        raise Blocked('DECISION_MODEL_SOURCE_OR_UNVERIFIED_API_ID')
    return identity


def make_route(base_model,environment):
    identity=clone(base_model)
    identity['source']='SERVER_DSH_SELF' if environment=='SERVER_DSH_SELF' else 'USER_CONFIRMED_HARNESS_UI'
    return dict(decision_environment=environment,model=model_for_environment(identity,environment),
        provenance_status='DECLARED_HARNESS_ORIGIN_NO_PROVIDER_API_ATTESTATION')


def validate_route(route,base_model):
    if type(route) is not dict or set(route)!={'decision_environment','model','provenance_status'} or \
            route!=make_route(base_model,route['decision_environment']):raise Blocked('DECISION_ROUTE_PROFILE_DRIFT')
    return clone(route)


def effective_route(contract,cursor=None):
    if cursor and cursor.get('decision_route'):
        return validate_route(cursor['decision_route'],contract['model'])
    return make_route(contract['model'],contract.get('decision_environment','LOCAL_DSH_HARNESS'))


def default_contract(method='AGENT_BO_V2'):
    return dict(schema='SHARED18_RUNTIME_V1', profile='ZERO_FIT_ACCEPTANCE', method=method,
                scope='train_inner_only', K=24, inner_folds=3, inner_fits=72,
                final_refit_attempts=4, max_seconds=7200, max_output_bytes=4294967296,
                max_normal_requests=24, max_corrections=4,
                usage_policy='UNSELECTED_BLOCK_REAL_LLM', model=clone(MODEL),
                allow_real_fit=False, allow_real_llm=False, allow_real_data=False,
                allow_outer=False, allow_final_refit=False, allow_holdout=False)


def validate_contract(c):
    if isinstance(c,dict) and c.get('profile')=='LIVE_CONTROLLED_V2':
        expected=development_contract(c.get('method'),c.get('dataset_id'),c.get('seed'),c.get('train_binding_sha'),c.get('model'),c.get('initialization_mode','AUTONOMOUS'),c.get('decision_environment','LOCAL_DSH_HARNESS'),c.get('model_catalogue'),c.get('v24_options'),c.get('adaptive_options'))
        if c!=expected:raise Blocked('LIVE_CONTRACT_DRIFT')
        verify_frozen()
        return clone(c)
    reference = default_contract(c.get('method')) if isinstance(c, dict) else {}
    if c != reference or c.get('method') not in METHODS:
        raise Blocked('CONTRACT_BLOCKED_RELEASE_HAS_NO_REAL_AUTHORITY')
    verify_frozen()
    return clone(c)


def development_contract(method,dataset_id,seed,train_binding_sha,model=None,initialization_mode='AUTONOMOUS',decision_environment='LOCAL_DSH_HARNESS',model_catalogue=None,v24_options=None,adaptive_options=None):
    from .dataset_profiles import NEW_PROFILES
    if method not in LIVE_METHODS or dataset_id not in ('GASOLINE_PLS_60','WHEAT_OHPL_100',*NEW_PROFILES) or type(seed) is not int or seed not in (42,43,44):
        raise Blocked('LIVE_DATASET_METHOD_SEED')
    if not isinstance(train_binding_sha,str) or len(train_binding_sha)!=64 or any(x not in '0123456789ABCDEF' for x in train_binding_sha):
        raise Blocked('LIVE_TRAIN_BINDING_REQUIRED')
    identity=model_for_environment(model,decision_environment)
    if initialization_mode not in ('AUTONOMOUS','COMMON_INITIAL4'):raise Blocked('INITIALIZATION_MODE')
    c=default_contract(method)
    c.update(profile='LIVE_CONTROLLED_V2',dataset_id=dataset_id,seed=seed,train_binding_sha=train_binding_sha,
        usage_policy='HARNESS_OBSERVABLE_REQUEST_LIMITS_USAGE_UNKNOWN_NO_HARD_TOKEN_CLAIM',model=identity,
        allow_real_fit=True,allow_real_llm=method in AGENT_METHODS,allow_real_data=True,
        allow_final_refit=True,allow_development_prediction=True)
    c.update(agent_first_decision=0,max_batch_candidates=4,max_consecutive_guided=6,
             default_batch_candidates=2,decision_timing='AFTER_APPROVED_BATCH_NOT_FIXED_K_GRID',
             baseline_initialization='ONE_RAW_PER_MODEL_SOBOL32_ROWS_0_TO_3',
             experiment_id='SCIENTIFIC_LOOP_V21',initialization_mode=initialization_mode,
             optimizer_tools=['BO_GP_EI','SOBOL_QUASI_RANDOM'],hypothesis_policy='DESCRIPTIVE_MATCHED_INNER_V21',
             models=['PLSR','SVR_RBF','KRR_RBF','GPR'])
    # The local default remains byte-compatible with existing contracts. Current
    # sessions use an explicit, checkpointed route upgrade instead of rewriting it.
    if decision_environment!='LOCAL_DSH_HARNESS':c['decision_environment']=decision_environment
    from .controlled_domain import CORE_MODELS
    from .v24_policy import options
    from .baselines import METHOD_FAMILY
    approved={'MELAMINE_TURBIDITY':['PLSR','KRR_RBF','INV_PLSR'],
              'OSSL_VISNIR_CLAY_ICRAF_V12':['PLSR','SVR_RBF','KRR_RBF','HGBR','XGBOOST','CATBOOST','CUBIST','CNN1D_V24','CNN_MULTI_V24']}.get(dataset_id,list(CORE_MODELS))
    default=['PLSR','SVR_RBF','KRR_RBF','HGBR'] if dataset_id=='OSSL_VISNIR_CLAY_ICRAF_V12' else approved
    expected=[METHOD_FAMILY[method]] if method in METHOD_FAMILY else list(model_catalogue or default)
    if len(set(expected))!=len(expected) or not expected or (method not in METHOD_FAMILY and not set(expected)<=set(approved)):raise Blocked('TASK_MODEL_CATALOGUE_MISMATCH')
    if method in METHOD_FAMILY and model_catalogue is not None and model_catalogue!=expected:raise Blocked('FIXED_BASELINE_MODEL_MISMATCH')
    c.update(model_catalogue=expected,models=expected,v24_options=options(dataset_id,v24_options),experiment_id='V24_TRAIN_SIDE_PERFORMANCE_DEVELOPMENT')
    if 'CNN_MULTI_V24' in expected and c['v24_options']['auxiliary'] is None:raise Blocked('MULTITASK_LABELS_NOT_BOUND')
    if method not in METHOD_FAMILY and expected!=list(CORE_MODELS):
        if initialization_mode=='COMMON_INITIAL4':raise Blocked('COMMON_INITIAL4_REQUIRES_FOUR_MODELS')
        c['baseline_initialization']='ONE_RAW_PER_ADMITTED_MODEL_SOBOL32_PREFIX'
    if method in METHOD_FAMILY:
        c.update(experiment_id='STANDALONE_FAMILY_K24_V22',initialization_mode='AUTONOMOUS',
            baseline_initialization='SIX_PIPELINES_X_FOUR_FIXED_SOBOL_CONFIGURATIONS',
            comparison_scope='FIT_BUDGET_MATCHED_NOT_EQUAL_MODEL_FAMILY_SEARCH_OPPORTUNITY')
    c['experiment_id']='V24_TRAIN_SIDE_PERFORMANCE_DEVELOPMENT'
    if adaptive_options is not None:
        from .adaptive import config
        c['adaptive_options']=config(dataset_id,adaptive_options)
        if dataset_id=='MELAMINE_TURBIDITY' and c['v24_options']['selection']!='RECIPE_BALANCED_SOFT_V1':
            raise Blocked('V27_REQUIRES_FROZEN_RECIPE_EVIDENCE;ACTIVE_SELECTION_IS_SEPARATE')
        c.update(experiment_id='V283_EXECUTABLE_COMBINATION_DEVELOPMENT',max_batch_candidates=12,default_batch_candidates=8)
    return c


def assert_capability(c, name):
    validate_contract(c)
    if not c.get('allow_' + name, False):
        raise Blocked('CAPABILITY_NOT_AUTHORIZED:' + name)


def contract_id(c):
    return digest(validate_contract(c))
