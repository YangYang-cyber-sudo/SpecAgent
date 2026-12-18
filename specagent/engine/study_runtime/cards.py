"""Finite strategy selection, unchanged V4 plan validator and proposal path."""
from itertools import combinations
from .common import Blocked, clone, digest
from specagent_v4.search import deterministic_plan, diagnostics
from specagent_v4.space import FAMILIES, MODELS
from specagent_v4.protocol import validate_plan


def plan_option(state, allocation, families, models, science):
    base = deterministic_plan(diagnostics(state.engine.training), state.engine.records, science)
    base.update(allocation=allocation, focus_families=list(families), focus_models=list(models))
    return base


def register_menu(state):
    n = len(state.engine.records)
    if n not in (18, 21) or not state.cursor:
        raise Blocked('STRATEGY_BOUNDARY_ONLY_18_OR_21')
    options = {}
    for allocation in ('BALANCED', 'DEPTH', 'UNCERTAINTY'):
        for families in combinations(range(6), 2):
            for models in combinations(MODELS, 2):
                for science in (False, True):
                    p = plan_option(state, allocation, families, models, science)
                    # Option identity covers the entire plan, not merely its rank fields.
                    options[digest(p)] = p
    result = dict(boundary=n, next_slot=state.cursor['slot'],
                  cards=['USE_DEFAULT_BO','KEEP_CURRENT_PLAN','REGISTERED_PLAN','ABSTAIN','CANCEL','STOP'],
                  options=options, evidence_refs=['train_diagnostics','inner_results','coverage','budget'])
    result['menu_sha256'] = digest(result)
    return result


def apply_card(state, card, option_id=None, reason='Structured operational choice', evidence_refs=None):
    state.assert_active()
    if state.contract['method'] == 'BO_JOINT_K24' and card != 'STOP':
        raise Blocked('BO_ONLY_HAS_NO_AGENT_CARDS')
    if card == 'STOP':
        return state.stop()
    menu = register_menu(state)
    if card not in menu['cards'] or (card == 'REGISTERED_PLAN') != (option_id is not None):
        raise Blocked('ILLEGAL_CARD_OR_OPTION')
    refs = evidence_refs if evidence_refs is not None else ['inner_results']
    if not refs or any(ref not in menu['evidence_refs'] for ref in refs):
        raise Blocked('UNSUPPLIED_EVIDENCE')
    if not isinstance(reason, str) or not 1 <= len(reason) <= 600:
        raise Blocked('REASON_LENGTH')
    if card == 'REGISTERED_PLAN' and option_id not in menu['options']:
        raise Blocked('UNREGISTERED_PLAN')

    def action():
        cur = state.cursor
        if card in ('ABSTAIN','CANCEL','USE_DEFAULT_BO','KEEP_CURRENT_PLAN','REGISTERED_PLAN'):
            p = (clone(cur['baseline']) if card in ('USE_DEFAULT_BO','ABSTAIN','CANCEL') else
                 clone(cur['plan']) if card == 'KEEP_CURRENT_PLAN' else clone(menu['options'][option_id]))
            p.update(schema='scientific_stage_v4', request_id=menu['menu_sha256'],
                     evidence_refs=refs, reason=reason)
            validate_plan(p, dict(request_id=menu['menu_sha256'], available_evidence_refs=menu['evidence_refs']), parsed=True)
            state.cancelled_plans.append(dict(plan=cur['plan'], boundary=menu['boundary']))
            cur['plan'] = p
            cur['approved_until'] = min(24, len(state.engine.records)+3)
            cur['paused'] = False
        result = dict(card=card, option_id=option_id, menu_sha=menu['menu_sha256'],
                      slot=cur['slot'], plan=clone(cur['plan']), automatic_fits=0)
        from .common import event
        event(state.root/'strategy_ledger.jsonl', 'CARD_APPLIED', **result)
        return result
    return state.transact('card', action)


def apply_scientific_plan(state,card,plan,reason,evidence_refs,request_id=None,selection=None,comparison_design=None):
    """V2 entry only; V1 strategy-card functions above are never used by V2."""
    from .scientific_plan import default_plan,validate_plan
    state.assert_active()
    n=len(state.engine.records)
    from .runtime_contract import AGENT_METHODS
    if state.contract['method'] not in AGENT_METHODS or n>=24 or n<state.cursor['approved_until']:
        raise Blocked('V2_AGENT_HAS_UNFINISHED_BATCH_OR_BUDGET')
    if card not in ('SET_PLAN','USE_DEFAULT_BO','KEEP_CURRENT_PLAN','ABSTAIN','CANCEL','STOP'):raise Blocked('V2_CARD')
    if card=='SET_PLAN':effective=validate_plan(plan,state.engine.domain,state.engine.records)
    elif plan is not None:raise Blocked('NONSET_CARD_HAS_PLAN')
    elif card=='KEEP_CURRENT_PLAN':effective=validate_plan(state.cursor['plan'] or default_plan(state.engine.domain),state.engine.domain,state.engine.records)
    else:effective=default_plan(state.engine.domain)
    from .adaptive import validate_action
    validate_action(state,card,plan,selection)
    from .combination_design import validate_design
    if comparison_design is not None and card!='SET_PLAN':raise Blocked('COMPARISON_ONLY_SET_PLAN')
    if 'adaptive_options' in state.contract and not state.engine.records and card=='SET_PLAN' and comparison_design is None:
        raise Blocked('INITIAL_SET_PLAN_REQUIRES_REPRESENTATIVE_DESIGN_OR_USE_DEFAULT_BO')
    design=validate_design(comparison_design,effective,state.engine.domain,state.engine.records)
    if card=='STOP':return state.stop()
    def action():
        if selection is not None:state.engine.active_selection=clone(selection)
        state.cancelled_plans.append(dict(plan=state.cursor.get('plan'),boundary=n,reason=card))
        # ABSTAIN/CANCEL/default continue a bounded default BO batch; not STOP.
        guided=card in ('SET_PLAN','KEEP_CURRENT_PLAN')
        count=effective['budget']['candidate_count'] if guided else state.contract['default_batch_candidates']
        state.cursor.update(plan=effective,stage_start=n,slot=0,approved_until=min(24,n+count),paused=False,guidance_enabled=guided,active_request_id=request_id,
            comparison_design=design)
        from .runtime_contract import effective_route
        state.engine.emit('V2_PLAN_APPLIED',actor=effective_route(state.contract,state.cursor)['decision_environment'],boundary=n,card=card,plan=effective,
            selection=selection,comparison_design=design,comparison_design_sha=digest(design) if design else None,
            plan_sha=digest(effective),guidance_enabled=guided,reason=reason,evidence_refs=evidence_refs)
        return dict(card=card,plan_sha=digest(effective),effective_plan=effective,guidance_enabled=guided,
            comparison_design=design,comparison_design_sha=digest(design) if design else None,
            approved_until=state.cursor['approved_until'],approved_candidate_count=state.cursor['approved_until']-n,automatic_fits=0)
    return state.transact('v2_scientific_plan',action)


def rule_choice(state):
    menu = register_menu(state)
    p = deterministic_plan(diagnostics(state.engine.training), state.engine.records, True)
    p['focus_families'] = sorted(p['focus_families'])
    p['focus_models'] = sorted(p['focus_models'], key=MODELS.index)
    option = digest(p)
    if option not in menu['options']:
        raise Blocked('RULE_PLAN_NOT_IN_SHARED_MENU')
    return dict(card='REGISTERED_PLAN', option_id=option)
