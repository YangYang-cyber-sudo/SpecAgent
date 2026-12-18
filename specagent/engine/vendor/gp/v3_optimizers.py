"""Finite-domain optimizers: joint GP and categorical joint-TPE variant."""
import math
import time
import numpy as np
from scipy.special import ndtr
from contracts import Blocked,digest


def unit(values):
    a=np.asarray(values,float)
    return np.zeros_like(a) if np.ptp(a)<=1e-12 else (a-a.min())/np.ptp(a)


class JointPosterior:
    def __init__(self,space,context,event):
        self.space,self.context,self.event=space,context,event
        f,p=space.family_of,space.joint_of
        z=space.joint_vectors[p]
        sim=.5*(p[:,None]==p[None,:])+.5*np.exp(-np.sum((z[:,None,:]-z[None,:,:])**2,axis=2)/(2*.5**2))
        family=(f[:,None]==f[None,:]).astype(float)
        self.kernel=.15+.30*family+.55*sim+.45*family*sim
        self.key=None;self.cached=None;self.updates=0;self.seconds=0.;self.cache_hits=0

    def posterior(self,records,context):
        if context!=self.context:raise Blocked('CROSS_CELL_CACHE_DENIED')
        indices=self.space.record_indices(records)
        scores=np.asarray([r['inner_metrics']['RMSE'] for r in records],float)
        if not len(scores) or not np.isfinite(scores).all():raise Blocked('SURROGATE_NEEDS_FINITE_INNER_EVIDENCE')
        key=digest(dict(context=context,indices=indices,scores=scores.tolist()))
        if key==self.key:
            self.cache_hits+=1;self.event('SURROGATE_CACHE_HIT',context_sha256=context,evidence_sha256=key)
            return tuple(a.copy() for a in self.cached)
        start=time.monotonic();mean=float(scores.mean());scale=max(float(scores.std()),1e-8)
        K=self.kernel[np.ix_(indices,indices)]+1e-6*np.eye(len(indices))
        L=np.linalg.cholesky(K)
        alpha=np.linalg.solve(L.T,np.linalg.solve(L,(scores-mean)/scale))
        cross=self.kernel[:,indices]
        mu=mean+scale*cross.dot(alpha)
        v=np.linalg.solve(L,cross.T)
        sd=scale*np.sqrt(np.maximum(np.diag(self.kernel)-np.sum(v*v,axis=0),1e-12))
        improvement=float(scores.min())-mu
        s=np.maximum(sd,1e-12);z=improvement/s
        ei=np.maximum(improvement*ndtr(z)+s*np.exp(-.5*z*z)/math.sqrt(2*math.pi),0.)
        if not np.isfinite(np.r_[mu,sd,ei]).all():raise Blocked('INVALID_GP_POSTERIOR')
        self.updates+=1;elapsed=time.monotonic()-start;self.seconds+=elapsed
        self.key,self.cached=key,(mu,sd,ei)
        self.event('SURROGATE_FIT',estimator='FIXED_JOINT_HIERARCHICAL_GP_CONDITIONING',fit_count=1,
            wall_seconds=elapsed,context_sha256=context,evidence_sha256=key,observations=len(indices))
        return tuple(a.copy() for a in self.cached)

    def family_summary(self,records,context):
        mu,sd,ei=self.posterior(records,context)
        unseen=self.space.unseen(records);indices=self.space.record_indices(records)
        result=[]
        for f in range(6):
            observed=[r['inner_metrics']['RMSE'] for r,i in zip(records,indices) if self.space.family_of[i]==f]
            left=[i for i in unseen if self.space.family_of[i]==f]
            result.append(dict(family_index=f,evaluated=len(observed),remaining=len(left),
                best_inner_RMSE=min(observed) if observed else None,
                mean_posterior_sd=float(np.mean(sd[left])) if left else 0.,
                best_lower_confidence=float(np.min(mu[left]-1.5*sd[left])) if left else None,
                maximum_EI=float(np.max(ei[left])) if left else 0.))
        return result


class FiniteJointTPE:
    """A declared finite categorical TPE variant, NOT Optuna/Hyperopt reproduction."""
    def __init__(self,space,event):self.space,self.event=space,event;self.updates=0;self.seconds=0.

    def choose(self,records):
        start=time.monotonic();indices=self.space.record_indices(records)
        ranked=sorted(zip(indices,records),key=lambda pair:(pair[1]['inner_metrics']['RMSE'],pair[0]))
        n_good=max(2,int(math.ceil(.25*len(ranked))))
        good=[i for i,r in ranked[:n_good]];bad=[i for i,r in ranked[n_good:]]
        if not bad:raise Blocked('TPE_BAD_SET_EMPTY')
        def density(rows):
            cf=np.ones(6);cp=np.ones(8);pair=np.ones((6,8))
            for i in rows:
                f,p=int(self.space.family_of[i]),int(self.space.joint_of[i])
                cf[f]+=1;cp[p]+=1;pair[f,p]+=1
            return .5*(cf/cf.sum())[:,None]*(cp/cp.sum())[None,:]+.5*pair/pair.sum()
        l,g=density(good),density(bad)
        unseen=self.space.unseen(records)
        score={i:float(np.log(l[self.space.family_of[i],self.space.joint_of[i]])-
            np.log(g[self.space.family_of[i],self.space.joint_of[i]])) for i in unseen}
        chosen=max(unseen,key=lambda i:(score[i],-i))
        self.updates+=1;elapsed=time.monotonic()-start;self.seconds+=elapsed
        self.event('TPE_DENSITY_UPDATE',good_candidates=good,bad_candidates=bad,alpha=1.,good_fraction=.25,
            joint_parameters_are_categorical=True,wall_seconds=elapsed,chosen_index=chosen)
        return chosen


def propose(space,records,posterior,context,plan,slot,event):
    """LLM chooses directions; Python scores complete legal parameter tuples."""
    unseen=space.unseen(records);mu,sd,ei=posterior.posterior(records,context)
    priority={f:(5-rank)/5 for rank,f in enumerate(plan['family_priority'])}
    modes={'BALANCED':('TRANSFER','EXPLOIT','EXPLOIT','RESCUE'),
        'DEPTH':('EXPLOIT','TRANSFER','EXPLOIT','RESCUE'),
        'UNCERTAINTY':('RESCUE','TRANSFER','EXPLOIT','RESCUE')}
    purpose=modes[plan['allocation']][slot%4];pool=list(unseen)
    cov=space.joint_coverage(records)
    if purpose=='EXPLOIT':
        focus=[i for i in pool if int(space.family_of[i]) in plan['focus_families']]
        if focus:pool=focus
        else:event('FOCUS_UNREALIZABLE',focus=plan['focus_families'],reason='EXHAUSTED_FAMILIES')
    elif purpose=='TRANSFER':
        best_joints=[]
        for r in sorted(records,key=lambda r:r['inner_metrics']['RMSE']):
            p=int(space.joint_of[next(i for i,c in enumerate(space.catalogue) if c['candidate_id']==r['candidate_id'])])
            if p not in best_joints:best_joints.append(p)
            if len(best_joints)==2:break
        transfer=[i for i in pool if int(space.joint_of[i]) in best_joints]
        if transfer:pool=transfer
        else:event('TRANSFER_UNREALIZABLE',reason='TOP_COMPLETE_TUPLES_EXHAUSTED')
    else:
        # Reserve a slot for a non-focus, under-sampled family even if its first score was poor.
        families=sorted({int(space.family_of[i]) for i in pool})
        outside=[f for f in families if f not in plan['focus_families']]
        if outside:families=outside
        minimum=min(cov['family_counts'][f] for f in families)
        families=[f for f in families if cov['family_counts'][f]==minimum]
        f=max(families,key=lambda f:(float(np.mean(sd[[i for i in pool if space.family_of[i]==f]])),priority[f],-f))
        pool=[i for i in pool if space.family_of[i]==f]
    ne,ns=unit(ei[unseen]),unit(sd[unseen])
    score={i:float(ne[j]+(.2 if purpose=='RESCUE' else .05)*ns[j]+.05*priority[int(space.family_of[i])])
        for j,i in enumerate(unseen)}
    chosen=max(pool,key=lambda i:(score[i],-i))
    event('JOINT_PROPOSAL',purpose=purpose,chosen_index=chosen,eligible_indices=pool,
        focus=plan['focus_families'],allocation=plan['allocation'],posterior_mean=float(mu[chosen]),
        posterior_sd=float(sd[chosen]),expected_improvement=float(ei[chosen]),
        note='SURROGATE_PREDICTION_NOT_OBSERVED_METRIC')
    return chosen
