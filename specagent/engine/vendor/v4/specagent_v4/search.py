"""Continuous candidate-pool BO; reuses V3 posterior conditioning, not V3's finite grid."""
import math
import numpy as np
from .common import Blocked,digest
from .space import Domain,FAMILIES,MODELS,ARMS,identified


def diagnostics(training):
    X=training.X; axis=training.axis; span=max(float(np.std(X)),1e-12)
    z=(axis-axis.mean())/np.ptp(axis); row_sd=np.std(X,axis=1)
    f=dict(offset_spread=float(np.std(X.mean(axis=1))/span),slope_spread=float(np.std((X-X.mean(axis=1,keepdims=True)).dot(z)/z.dot(z))/span),
        multiplicative_spread=float(np.std(row_sd)/max(np.mean(row_sd),1e-12)),
        noise_ratio=float(np.median(np.std(np.diff(X,n=2,axis=1),axis=1)/np.maximum(row_sd,1e-12))),
        axis_min=float(axis.min()),axis_max=float(axis.max()),channels=len(axis))
    priors=[.5,f['multiplicative_spread']+f['offset_spread'],f['multiplicative_spread']+f['slope_spread'],f['noise_ratio'],
        f['slope_spread']+f['offset_spread']-.25*f['noise_ratio'],f['slope_spread']+f['multiplicative_spread']-.25*f['noise_ratio']]
    return dict(features=f,priority=sorted(range(6),key=lambda i:(-priors[i],i)),
        status='TRAIN_X_PROXY_HYPOTHESES_NOT_CHEMICAL_ASSIGNMENTS')


def deterministic_plan(diag,records,science):
    scores={f:[] for f in range(6)}
    model_scores={m:[] for m in MODELS}
    for r in records:
        if r['status']=='VALID':
            scores[FAMILIES.index(r['candidate']['preprocessing'])].append(r['inner_metrics']['RMSE'])
            model_scores[r['candidate']['model']].append(r['inner_metrics']['RMSE'])
    order=sorted(range(6),key=lambda f:(min(scores[f]) if scores[f] else float('inf'),f))
    if science: order=sorted(range(6),key=lambda f:(order.index(f)+.5*diag['priority'].index(f),f))
    models=sorted(MODELS,key=lambda m:(min(model_scores[m]) if model_scores[m] else float('inf'),MODELS.index(m)))
    return dict(family_priority=order,focus_families=order[:2],focus_models=list(models[:2]),allocation='BALANCED',
        hypothesis_id='BASELINE' if science else 'NEUTRAL',control_family=order[0],treatment_family=order[1],
        evidence_refs=['train_diagnostics' if science else 'inner_results'],reason='Python rule from current training evidence')


class PoolView:
    def __init__(self,domain,candidates):
        self.domain=domain; self.catalogue=candidates; self.by_id={c['candidate_id']:i for i,c in enumerate(candidates)}
        if len(self.by_id)!=len(candidates): raise Blocked('DUPLICATE_POOL')
    def record_indices(self,records): return [self.by_id[r['candidate_id']] for r in records]


def make_gp(reused,view,context,event):
    # Minimal V4 extension: conditional kernel construction. V3's tested Cholesky,
    # standardization, posterior uncertainty, EI and cache mechanics are unchanged.
    class ConditionalGP(reused.GP):
        def __init__(self):
            self.space,self.context,self.event=view,context,event
            C=view.catalogue; z=np.asarray([view.domain.encode(c) for c in C])
            prep=np.asarray([FAMILIES.index(c['preprocessing']) for c in C]); model=np.asarray([MODELS.index(c['model']) for c in C])
            feat=np.asarray([c['feature']['kind']=='PCA' for c in C])
            P=(prep[:,None]==prep[None,:]).astype(float); M=(model[:,None]==model[None,:]).astype(float); F=(feat[:,None]==feat[None,:]).astype(float)
            def rbf(cols):
                a=z[:,cols]; return np.exp(-np.sum((a[:,None,:]-a[None,:,:])**2,axis=2)/(2*.5**2))
            R=rbf(slice(0,4)); S=rbf(slice(4,6)); A=rbf(slice(6,8))
            self.kernel=.15+.20*P+.15*M+.10*F+.55*M*R+.25*P*M*R+.15*P*S+.10*M*F*A
            self.key=None; self.cached=None; self.updates=0; self.seconds=0.; self.cache_hits=0
    return ConditionalGP()


class Controller:
    def __init__(self,reused,arm,K,seed,client=None):
        if arm not in ARMS or K not in (24,48): raise Blocked('ARM_OR_BUDGET')
        llm=arm in ('FULL_AGENT','LLM_NO_DIAGNOSTICS','LLM_SCIENCE_STATIC')
        if llm!=(client is not None): raise Blocked('REAL_AGENT_CLIENT_REQUIRED_NO_FALLBACK')
        self.reused,self.arm,self.K,self.seed,self.client=reused,arm,K,int(seed),client
        self.gp_updates=0; self.gp_seconds=0.; self.events=[]
        self.hypothesis_results=[]

    def cost(self):
        co=self.client.cost() if self.client else dict(qwen_calls=0,total_tokens=0,usage_complete=True)
        return dict(co,gp_conditionings=self.gp_updates,gp_wall_seconds=self.gp_seconds)

    def direction(self,session,stage):
        from .protocol import validate_plan
        valid=[r for r in session.records if r['status']=='VALID']
        plan=deterministic_plan(self.diag,session.records,self.arm=='SCIENCE_RULE_BO')
        if self.client:
            def compact(r):
                c=r['candidate']; p=c['params']
                return [c['candidate_id'],MODELS.index(c['model']),FAMILIES.index(c['preprocessing']),c['sg'],c['feature'],
                    {k:float(format(v,'.10g')) if type(v) in (float,int) else v for k,v in p.items()},float(format(r['inner_metrics']['RMSE'],'.10g'))]
            payload=dict(stage_index=stage,family_names=list(FAMILIES),model_names=list(MODELS),remaining_candidates=self.K-len(session.records),
                task=dict(target=session.training.target,unit=session.training.unit),
                scope='CURRENT_TRAIN_INNER_ONLY',inner_result_columns=['candidate_id','model_index','family_index','sg','feature','params','RMSE'],inner_results=[compact(r) for r in valid],
                summary_precision='10 significant figures in messages only; raw Python scores unchanged',hypothesis_results=self.hypothesis_results[-5:],
                coverage=session.coverage(),available_evidence_refs=['inner_results','coverage','budget','train_diagnostics'])
            if self.arm=='LLM_NO_DIAGNOSTICS':
                payload['diagnostics_available']=False; payload['available_evidence_refs'].remove('train_diagnostics')
            else: payload['train_diagnostics']=self.diag
            plan=self.client.choose_stage(payload)
            validate_plan(plan,dict(payload,request_id=plan.get('request_id')),parsed=True)
        session.emit('STAGE_PLAN',stage=stage,plan=plan,planner='REAL_QWEN' if getattr(self.client,'is_real_transport',False) else 'SYNTHETIC_SCRIPT_ONLY' if self.client else 'PYTHON')
        return plan

    def propose(self,session,plan,slot):
        records=session.records; valid=[r for r in records if r['status']=='VALID']
        pool=self.domain.pool(records,self.seed,len(records))
        if not pool: raise Blocked('CONTINUOUS_PROPOSAL_POOL_EMPTY')
        if self.arm in ('RANDOM','LLM_SCIENCE_STATIC'):
            # Static arm's proposals must not exploit observed parameter winners.
            pool=self.domain.pool([],self.seed,len(records))
            seen={r['candidate_id'] for r in records}; pool=[c for c in pool if c['candidate_id'] not in seen]
            if self.arm=='LLM_SCIENCE_STATIC': pool.sort(key=lambda c:(plan['family_priority'].index(FAMILIES.index(c['preprocessing'])),c['candidate_id']))
            return pool[0]
        if not valid: return pool[0]
        candidates=[r['candidate'] for r in valid]+pool
        view=PoolView(self.domain,candidates); context=digest(dict(training=session.context,proposal_pool=[c['candidate_id'] for c in candidates]))
        gp=make_gp(self.reused,view,context,session.emit); mu,sd,ei=gp.posterior(valid,context)
        self.gp_updates+=gp.updates; self.gp_seconds+=gp.seconds
        ids=list(range(len(valid),len(candidates))); eligible=list(ids)
        purposes={'BALANCED':('GLOBAL','GLOBAL','EXPLOIT','EXPLOIT','RESCUE','GLOBAL'),
            'DEPTH':('GLOBAL','GLOBAL','EXPLOIT','EXPLOIT','EXPLOIT','RESCUE'),
            'UNCERTAINTY':('GLOBAL','GLOBAL','RESCUE','GLOBAL','RESCUE','EXPLOIT')}
        purpose=purposes[plan['allocation']][slot]
        if purpose=='EXPLOIT':
            x=[i for i in ids if FAMILIES.index(candidates[i]['preprocessing']) in plan['focus_families'] and candidates[i]['model'] in plan['focus_models']]
            if x: eligible=x
            else: session.emit('DIRECTION_UNREALIZABLE',reason='FOCUS_NOT_IN_CURRENT_POOL')
        if purpose=='RESCUE':
            def pair(i): return (candidates[i]['model'],FAMILIES.index(candidates[i]['preprocessing']))
            available=sorted({pair(i) for i in ids})
            outside=[v for v in available if v[0] not in plan['focus_models'] or v[1] not in plan['focus_families']]
            if outside: available=outside
            counts={v:sum((r['candidate']['model'],FAMILIES.index(r['candidate']['preprocessing']))==v for r in records) for v in available}
            minimum=min(counts.values()); available=[v for v in available if counts[v]==minimum]
            selected=max(available,key=lambda v:float(np.mean(sd[[i for i in ids if pair(i)==v]])))
            eligible=[i for i in ids if pair(i)==selected]
        def unit(a): return (a-a.min())/np.ptp(a) if np.ptp(a)>1e-12 else np.zeros_like(a)
        E=unit(ei[ids]); U=unit(sd[ids]); score={i:float(E[j]+(.2 if purpose=='RESCUE' else .05)*U[j]+.05*(5-plan['family_priority'].index(FAMILIES.index(candidates[i]['preprocessing'])))/5) for j,i in enumerate(ids)}
        i=max(eligible,key=lambda i:(score[i],-i))
        session.emit('CONTINUOUS_BO_PROPOSAL',purpose=purpose,candidate=candidates[i],eligible_count=len(eligible),pool_count=len(pool),
            posterior_mean=float(mu[i]),posterior_sd=float(sd[i]),EI=float(ei[i]),metric_type='SURROGATE_NOT_MEASURED')
        return candidates[i]

    def run(self,session):
        if not session.training.synthetic and self.client and not getattr(self.client,'is_real_transport',False): raise Blocked('FIXTURE_FORBIDDEN_IN_REAL_RUN')
        self.domain=Domain(session.training.X.shape[1],min(len(f['train_ids']) for f in session.inner))
        self.diag=diagnostics(session.training)
        if self.client: self.client.bind(session.root,session.identity,self.arm,self.K)
        plan=self.direction(session,0)
        initial=self.domain.initial(self.seed)
        # Same set of 18 initial candidates in every arm; direction may only reorder.
        initial.sort(key=lambda c:(plan['family_priority'].index(FAMILIES.index(c['preprocessing'])),MODELS.index(c['model'])))
        for c in initial: session.evaluate(c)
        if self.client: session.emit('INITIAL_HYPOTHESIS_EVIDENCE',paired_preprocessing_results=[dict(candidate_id=r['candidate_id'],candidate=r['candidate'],inner_metrics=r.get('inner_metrics'),status=r['status']) for r in session.records])
        stage=1
        while len(session.records)<self.K:
            if self.arm!='LLM_SCIENCE_STATIC': plan=self.direction(session,stage)
            start=len(session.records); stop=min(start+6,self.K)
            # Only science-bearing arms spend two reserved slots on a controlled contrast.
            if self.arm in ('FULL_AGENT','LLM_NO_DIAGNOSTICS','SCIENCE_RULE_BO') and any(r['status']=='VALID' for r in session.records):
                best=min([r for r in session.records if r['status']=='VALID'],key=lambda r:r['inner_metrics']['RMSE'])
                pair=self.domain.paired(best['candidate'],FAMILIES[plan['control_family']],FAMILIES[plan['treatment_family']])
                for c in pair:
                    if not session.has(c['candidate_id']) and len(session.records)<min(start+2,stop): session.evaluate(c)
                    else: session.emit('PAIR_REUSED',candidate_id=c['candidate_id'],previous_status=session.get(c['candidate_id'])['status'] if session.has(c['candidate_id']) else 'BUDGET_FULL')
                recs=[session.get(c['candidate_id']) for c in pair]
                if all(r and r['status']=='VALID' for r in recs):
                    delta=recs[1]['inner_metrics']['RMSE']-recs[0]['inner_metrics']['RMSE']
                    result=dict(hypothesis=plan['hypothesis_id'],control=pair[0]['candidate_id'],treatment=pair[1]['candidate_id'],
                        treatment_minus_control_inner_RMSE=delta,result='SUPPORTED_IN_THIS_CV' if delta<0 else 'NOT_SUPPORTED_IN_THIS_CV',claim='DESCRIPTIVE_NOT_CAUSAL_SIGNIFICANCE')
                    self.hypothesis_results.append(result); session.emit('HYPOTHESIS_TEST',**result)
            while len(session.records)<stop:
                c=self.propose(session,plan,len(session.records)-start); session.evaluate(c)
            stage+=1
        return 'FIXED_Q_EXHAUSTED_NOT_GLOBAL_OPTIMALITY'
