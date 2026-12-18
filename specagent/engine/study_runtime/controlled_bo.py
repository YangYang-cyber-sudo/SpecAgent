"""Constrained pool adapter using the original conditional GP and posterior/EI."""
import numpy as np
from .common import Blocked,digest,clone,REUSED,event
from .controlled_domain import MAKE_GP_V2
from .runtime_contract import AGENT_METHODS
from .scientific_plan import default_plan,validate_plan,constrained_pool,matches,rule_plan
from specagent_v4.search import PoolView
from .v24_policy import surrogate_records,exploration_model


class ControlledBO:
    def __init__(self,state):self.s=state
    def search_seed(self):return self.s.seed+1000003*self.s.contract.get('adaptive_options',{}).get('search_replicate',0)
    def initialize(self):
        s=self.s
        if s.cursor is not None:return
        def action():
            n=len(s.engine.records)
            s.cursor=dict(initial=s.engine.domain.initial(self.search_seed()),initial_index=0,slot=0,plan=None,
                baseline=default_plan(s.engine.domain),stage_start=n,paused=False,approved_until=n,
                guidance_enabled=False,consecutive_guided=0)
        s.transact('v2_cursor',action)

    def proposal(self,guided):
        import time
        clock=time.monotonic()
        s=self.s;records=surrogate_records(s);domain=s.engine.domain
        plan=s.cursor['plan'] or default_plan(domain)
        fallback=False
        from .combination_design import active
        stratum=active(s.cursor) if guided else None
        parent_plan=plan
        if stratum:plan=stratum['plan']
        explore=None if stratum else exploration_model(s)
        midpoint=False
        if stratum:
            # Execute the LLM's declared combinations, not merely their union.
            # Each first slot is a score-independent central joint parameter point.
            pool=constrained_pool(domain,records,self.search_seed(),len(records),plan,
                unit_points=[[.5]*12]) if stratum['offset']==0 else []
            midpoint=bool(pool)
            if not pool:pool=constrained_pool(domain,records,self.search_seed(),len(records),plan)
            if not pool:raise Blocked('COMPARISON_STRATUM_EXHAUSTED_REPLAN_REQUIRED')
        elif explore:
            if min(sum(r['candidate']['model']==m for r in s.engine.records) for m in domain.catalogue)>=2:
                s.cursor['uncertainty_probes']=s.cursor.get('uncertainty_probes',0)+1
            # Respect the LLM's actual subspace when the reserved family matches.
            adaptive='adaptive_options' in s.contract
            source_pool=constrained_pool(domain,records,self.search_seed(),len(records),plan) if adaptive and guided and explore in plan['models'] else domain.pool(records,self.search_seed(),len(records))
            pool=[c for c in source_pool if c['model']==explore]
            if not pool and adaptive:
                pool=[c for c in domain.pool(records,self.search_seed(),len(records)) if c['model']==explore]
                fallback=True
            if not pool:raise Blocked('V24_EXPLORATION_POOL_EMPTY')
            retained=adaptive and guided and explore in plan['models'] and not fallback
            s.engine.emit('V24_FAMILY_COVERAGE_RESERVATION',model=explore,position=len(records)+1,extra_fits=0,plan_constraints_retained=retained)
            guided=retained
        elif guided:
            pool=constrained_pool(domain,records,self.search_seed(),len(records),plan)
            if not pool:
                fallback=True
                s.engine.emit('PLAN_UNREALIZABLE_FALLBACK_GLOBAL',plan_sha=digest(plan),
                    reason='NO_UNEVALUATED_CANDIDATE_IN_DECLARED_SUBSPACE',observed_candidates=len(records))
                pool=domain.pool(records,self.search_seed(),len(records))
        else:pool=domain.pool(records,self.search_seed(),len(records))
        tool=plan['optimizer']
        if explore:tool='BO_GP_EI'
        if tool=='SOBOL_QUASI_RANDOM' and (not guided or fallback):
            pool=constrained_pool(domain,records,self.search_seed(),len(records),default_plan(domain))
        if not pool:raise Blocked('NO_UNEVALUATED_GLOBAL_CANDIDATE')
        valid=[r for r in records if r['status']=='VALID']
        if valid and tool=='BO_GP_EI' and not midpoint:
            candidates=[r['candidate'] for r in valid]+pool
            view=PoolView(domain,candidates)
            context=digest(dict(training=s.engine.context,pool=[c['candidate_id'] for c in candidates],registry='CONTROLLED_JOINT_V2'))
            gp=MAKE_GP_V2(REUSED,view,context,s.engine.emit);mu,sd,ei=gp.posterior(valid,context)
            s.gp_cost['gp_conditionings']+=gp.updates;s.gp_cost['gp_wall_seconds']+=gp.seconds
            idx=np.arange(len(valid),len(candidates))
            def unit(a):return (a-a.min())/np.ptp(a) if np.ptp(a)>1e-12 else np.zeros_like(a)
            weight=plan['acquisition']['uncertainty_weight'] if guided and not fallback else .05
            # Same normalized EI + uncertainty term used in V4 GLOBAL ranking;
            # no additional surrogate/optimizer and no narrative family bonus.
            scores=unit(ei[idx])+weight*unit(sd[idx]);i=int(idx[int(np.argmax(scores))]);c=candidates[i]
            posterior=dict(mu=float(mu[i]),sd=float(sd[i]),EI=float(ei[i]),uncertainty_weight=weight)
        else:c=pool[0];posterior=None
        domain.validate(c)
        if guided and not fallback and not matches(c,plan):raise Blocked('SELECTED_CANDIDATE_VIOLATES_HARD_PLAN')
        s.cursor['last_proposal']=dict(candidate_id=c['candidate_id'],requested_guided=guided,
            actual_guided=guided and not fallback,explicit_fallback=fallback,
            plan_sha=digest(parent_plan),executed_subplan_sha=digest(plan),
            comparison_stratum=stratum['index'] if stratum else None,registered_midpoint=midpoint,
            optimizer=tool,purpose='GUIDED_HARD_CONSTRAINT' if guided and not fallback else 'GLOBAL_EXPLORATION')
        s.engine.emit('V2_PROPOSAL',candidate=c,position=len(records)+1,block_slot=s.cursor['slot'],
            purpose='GUIDED_HARD_CONSTRAINT' if guided and not fallback else 'GLOBAL_EXPLORATION',
            plan_sha=digest(parent_plan),executed_subplan_sha=digest(plan),
            comparison_stratum=stratum['index'] if stratum else None,registered_midpoint=midpoint,
            hard_constraints_satisfied=matches(c,plan) if guided else None,
            explicit_fallback=fallback,pool_size=len(pool),posterior=posterior,optimizer=tool,
            posterior_status='REGISTERED_JOINT_MIDPOINT_NOT_GP_RANKED' if midpoint else 'NOT_COMPUTED_SOBOL_TOOL' if tool=='SOBOL_QUASI_RANDOM' else 'SURROGATE_NOT_MEASURED')
        if 'adaptive_options' in s.contract:
            from .research_v28 import timing
            timing(s.root,'CANDIDATE_GENERATION_GP_EI',time.monotonic()-clock)
        return c

    def run(self,max_new_candidates):
        s=self.s;s.assert_active();self.initialize()
        if type(max_new_candidates) is not int or not 1<=max_new_candidates<=24:raise Blocked('V2_ADVANCE_LIMIT')
        start=len(s.engine.records);agent=s.contract['method'] in AGENT_METHODS
        for _ in range(min(max_new_candidates,24-start)):
            cur=s.cursor;n=len(s.engine.records)
            if s.contract['initialization_mode']=='COMMON_INITIAL4' and n<len(cur['initial']):
                def seed_choice():
                    c=cur['initial'][n]
                    cur['last_proposal']=dict(candidate_id=c['candidate_id'],optimizer='FIXED_INITIAL4',
                        actual_guided=False,requested_guided=False,explicit_fallback=False,purpose='COMMON_INITIAL4',plan_sha=None)
                    s.engine.emit('COMMON_INITIAL4_CANDIDATE',candidate=c,position=n+1)
                    return c
                s.evaluate(seed_choice,source='BO',after=lambda:cur.update(initial_index=n+1))
                continue
            if n>=cur['approved_until']:
                if agent:break
                def next_block():
                    use_rule=s.contract['method']=='RULE_BO_V2' and n>=len(cur['initial'])
                    p=rule_plan(s.engine.domain,surrogate_records(s)) if use_rule else default_plan(s.engine.domain)
                    if use_rule and p['models']==['PLSR']:p['optimizer']='SOBOL_QUASI_RANDOM'
                    if s.contract['method']=='SOBOL_ONLY_V21':p['optimizer']='SOBOL_QUASI_RANDOM'
                    cur.update(plan=p,baseline=default_plan(s.engine.domain),stage_start=n,slot=0,active_request_id=None,
                        guidance_enabled=use_rule,
                        approved_until=min(24,n+p['budget']['candidate_count']))
                    s.engine.emit('V2_PLAN_APPLIED',actor='FIXED_RULE' if s.contract['method']=='RULE_BO_V2' else 'FIXED_BO',plan=p,plan_sha=digest(p),boundary=n)
                s.transact('v2_block',next_block)
            guided=cur['guidance_enabled']
            safety=guided and cur['consecutive_guided']>=s.contract['max_consecutive_guided'] and s.contract.get('adaptive_options',{}).get('schema') not in ('ADAPTIVE_RESEARCH_V282','ADAPTIVE_RESEARCH_V283')
            if safety:guided=False
            def choose():
                if 'adaptive_options' in s.contract and n>=len(cur['initial']):cur['initial_index']=len(cur['initial'])
                if safety:
                    s.engine.emit('GLOBAL_EXPLORATION_SAFEGUARD',position=n+1,
                        reason='MAX_CONSECUTIVE_GUIDED_REACHED',original_plan_sha=digest(cur['plan']))
                # Default BO initialization is shared as an available tool, never
                # imposed on a constrained scientific plan. Skip already measured seeds.
                if not guided and cur['plan']['optimizer']=='BO_GP_EI' and not exploration_model(s):
                    while cur['initial_index']<len(cur['initial']):
                        c=cur['initial'][cur['initial_index']];cur['initial_index']+=1
                        if not s.engine.has(c['candidate_id']):
                            cur['last_proposal']=dict(candidate_id=c['candidate_id'],requested_guided=False,
                                actual_guided=False,explicit_fallback=False,optimizer='FIXED_INITIAL4',plan_sha=digest(cur['plan']),purpose='DEFAULT_INITIALIZATION')
                            s.engine.emit('V2_PROPOSAL',candidate=c,position=n+1,
                                purpose='DEFAULT_INITIALIZATION',plan_sha=digest(cur['plan']),
                                hard_constraints_satisfied=None,explicit_fallback=False,posterior=None)
                            return c
                return self.proposal(guided)
            def after():
                actual=cur['last_proposal']['actual_guided']
                cur['slot']+=1;cur['consecutive_guided']=cur['consecutive_guided']+1 if actual else 0
                s.engine.emit('V2_EXECUTION_RESULT',position=len(s.engine.records),
                    plan_sha=digest(cur['plan']),request_id=cur.get('active_request_id'),record=s.engine.records[-1],
                    proposal=clone(cur['last_proposal']),safety_global=safety,budget=s.counts())
                if agent and 'adaptive_options' in s.contract and s.contract['method']!='AGENT_NO_FEEDBACK_V2':
                    from .research_v28 import decision_event
                    reason=decision_event(s)
                    if reason and len(s.engine.records)<cur['approved_until']:
                        cur['approved_until']=len(s.engine.records)
                        s.engine.emit('RESEARCH_REPLAN_EVENT',reason=reason,automatic_stop=False)
            s.evaluate(choose,source='BO',after=after)
        return dict(new_candidates=len(s.engine.records)-start,counts=s.counts())
