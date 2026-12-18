"""Conditional continuous domain; no historic winner/candidate IDs."""
import copy
import math
import numpy as np
from scipy.stats import qmc
from .common import Blocked,digest

FAMILIES=('RAW','SNV','MSC_CENTERED_V1','SG0','SG1_SNV','SNV_SG1')
MODELS=('SVR_RBF','KRR_RBF','GPR')
WINDOWS=(5,7,11,15,21)
ARMS=('BO_ONLY','SCIENCE_RULE_BO','FULL_AGENT','RANDOM','LLM_NO_DIAGNOSTICS','LLM_SCIENCE_STATIC')


def controls():
    return dict(version='V4_CONTINUOUS_V1',budgets=[24,48],initial=18,batch=6,pool_global=128,pool_local=48,
        models=list(MODELS),families=list(FAMILIES),sg_windows=list(WINDOWS),sg_polyorders=[2,3],
        SVR=dict(log_C=[-2,5],log_gamma_factor=[-3,3],log_epsilon=[-3,math.log10(.5)],tol=1e-5,max_iter=200000),
        KRR=dict(log_alpha=[-8,2],log_gamma_factor=[-3,3]),
        GPR=dict(log_length_factor=[-2,2],log_signal_variance=[-2,2],log_noise_variance=[-6,-1],
                 kernels=['RBF','MATERN32'],optimizer=None,restarts=0,max_train_samples=1000,jitter=1e-10),
        feature=dict(kinds=['NONE','PCA'],pca_components=[8,16,32],pca_whiten=False),
        y_scaling='INNER_TRAIN_STANDARD_SCALER_INVERSE_BEFORE_METRICS',
        acquisition=dict(uncertainty=.05,priority=.05,rescue_uncertainty=.2),
        stop='FIXED_CANDIDATE_ATTEMPTS_NO_EARLY_ACCEPT',max_cell_seconds=7200,max_worker_seconds=345600,
        max_output_bytes=4294967296,max_total_tokens=150000,max_new_tokens=512,max_call_seconds=180,
        cross_cell_memory=False,external_retrieval=False,
        final_refit=dict(policy='V4_FINAL_REFIT_RECOVERY_V1',max_attempts=4,
            svr_max_iter=[500000,1000000],tol=1e-5,inner_max_iter=200000,
            recoverable_reason='SVR_NOT_CONVERGED',ranking='INNER_CHAMPION_THEN_RMSE_THEN_LEDGER_ORDER',
            extra_search=False,extra_llm_calls=False))


def logmap(z,lo,hi):
    if isinstance(z,(bool,np.bool_)) or not isinstance(z,(int,float,np.integer,np.floating)) or not math.isfinite(z) or not 0<=z<=1: raise Blocked('UNIT_PARAMETER_RANGE')
    return float(10.**(lo+z*(hi-lo)))


def category(z,items): return items[min(int(z*len(items)),len(items)-1)]


def identified(c):
    c=copy.deepcopy(c); c.pop('candidate_id',None)
    return dict(c,candidate_id=digest(c))


class Domain:
    def __init__(self,channels,min_training_rows):
        if channels<5 or min_training_rows<4: raise Blocked('DATA_TOO_SMALL')
        self.channels,self.min_training_rows=int(channels),int(min_training_rows)
        self.windows=[w for w in WINDOWS if w<=channels]
        self.pcs=[k for k in (8,16,32) if k<=min(channels,min_training_rows-1)]

    def decode(self,z,model=None,family=None,feature=None):
        if len(z)!=12 or any(not np.isfinite(v) or not 0<=v<=1 for v in z): raise Blocked('UNIT_VECTOR')
        model=model or category(z[0],MODELS); family=family or category(z[1],FAMILIES)
        feat=feature or ('PCA' if self.pcs and z[4]>=.5 else 'NONE')
        sg=dict(window=int(category(z[2],self.windows)),polyorder=int(category(z[3],(2,3)))) if 'SG' in family else None
        f=dict(kind=feat,n_components=int(category(z[5],self.pcs))) if feat=='PCA' and self.pcs else dict(kind=feat)
        if model=='SVR_RBF': p=dict(C=logmap(z[6],-2,5),gamma_factor=logmap(z[7],-3,3),epsilon=logmap(z[8],-3,math.log10(.5)))
        elif model=='KRR_RBF': p=dict(alpha=logmap(z[6],-8,2),gamma_factor=logmap(z[7],-3,3))
        elif model=='GPR': p=dict(length_factor=logmap(z[6],-2,2),signal_variance=logmap(z[7],-2,2),
            noise_variance=logmap(z[8],-6,-1),kernel=category(z[9],('RBF','MATERN32')))
        else: raise Blocked('MODEL_NOT_REGISTERED')
        c=identified(dict(model=model,preprocessing=family,sg=sg,feature=f,params=p)); self.validate(c); return c

    def validate(self,c):
        if set(c)!={'candidate_id','model','preprocessing','sg','feature','params'} or c!=identified(c): raise Blocked('CANDIDATE_ID_OR_SCHEMA')
        if c['model'] not in MODELS or c['preprocessing'] not in FAMILIES: raise Blocked('CANDIDATE_NAMESPACE')
        sg=c['sg']
        if 'SG' in c['preprocessing']:
            if not isinstance(sg,dict) or set(sg)!={'window','polyorder'} or type(sg['window']) is not int or type(sg['polyorder']) is not int or sg['window'] not in self.windows or sg['polyorder'] not in (2,3): raise Blocked('SG_PARAMETERS')
        elif sg is not None: raise Blocked('UNUSED_SG_PARAMETERS')
        f=c['feature']
        if f=={'kind':'NONE'}: pass
        elif set(f)=={'kind','n_components'} and f['kind']=='PCA' and type(f['n_components']) is int and f['n_components'] in self.pcs: pass
        else: raise Blocked('FEATURE_PARAMETERS')
        p=c['params']
        ranges={'SVR_RBF':dict(C=(1e-2,1e5),gamma_factor=(1e-3,1e3),epsilon=(1e-3,.5)),
            'KRR_RBF':dict(alpha=(1e-8,1e2),gamma_factor=(1e-3,1e3)),
            'GPR':dict(length_factor=(.01,100.),signal_variance=(.01,100.),noise_variance=(1e-6,.1))}[c['model']]
        if set(p)!=set(ranges)|({'kernel'} if c['model']=='GPR' else set()): raise Blocked('MODEL_PARAMETER_NAMES')
        for k,(lo,hi) in ranges.items():
            if type(p[k]) not in (int,float) or not math.isfinite(p[k]) or not lo*(1-1e-12)<=p[k]<=hi*(1+1e-12): raise Blocked('MODEL_PARAMETER_RANGE')
        if c['model']=='GPR' and p['kernel'] not in ('RBF','MATERN32'): raise Blocked('GPR_KERNEL')

    def encode(self,c):
        self.validate(c); p=c['params']
        if c['model']=='SVR_RBF': v=[(math.log10(p['C'])+2)/7,(math.log10(p['gamma_factor'])+3)/6,(math.log10(p['epsilon'])+3)/(math.log10(.5)+3),0.]
        elif c['model']=='KRR_RBF': v=[(math.log10(p['alpha'])+8)/10,(math.log10(p['gamma_factor'])+3)/6,0.,0.]
        else: v=[(math.log10(p['length_factor'])+2)/4,(math.log10(p['signal_variance'])+2)/4,(math.log10(p['noise_variance'])+6)/5,float(p['kernel']=='MATERN32')]
        sg=c['sg']; s=[(sg['window']-5)/16,float(sg['polyorder']-2)] if sg else [0.,0.]
        return np.asarray(v+s+[0. if c['feature']['kind']=='NONE' else 1.,c['feature'].get('n_components',0)/32.],float)

    def initial(self,seed):
        # Same model parameters across six preprocessings: comparable initial contrasts.
        points=qmc.Sobol(d=12,scramble=True,seed=int(seed)).random_base2(2)
        result=[]
        for mi,m in enumerate(MODELS):
            z=points[mi].copy(); z[2]=.5; z[3]=0.
            for f in FAMILIES: result.append(self.decode(z,m,f,'NONE'))
        return result

    def pool(self,records,seed,iteration):
        salt=int(digest(dict(seed=int(seed),iteration=iteration,purpose='V4_CONTINUOUS_POOL'))[:8],16)
        z=qmc.Sobol(d=12,scramble=True,seed=salt).random_base2(7)
        pool=[self.decode(row) for row in z]
        # Local *joint* perturbations around current INNER winners, never a past champion.
        valid=sorted([r for r in records if r['status']=='VALID'],key=lambda r:r['inner_metrics']['RMSE'])[:3]
        rng=np.random.RandomState(salt)
        for r in valid:
            c=r['candidate']; e=self.encode(c)
            for _ in range(16):
                row=rng.rand(12); row[6:9]=np.clip(e[:3]+rng.normal(0,.12,3),0,1)
                row[9]=e[3] if rng.rand()<.75 else row[9]
                pool.append(self.decode(row,c['model'],c['preprocessing'],c['feature']['kind']))
        seen={r['candidate_id'] for r in records}; unique={c['candidate_id']:c for c in pool if c['candidate_id'] not in seen}
        return list(unique.values())

    def paired(self,base,control,treatment):
        self.validate(base)
        if control not in FAMILIES or treatment not in FAMILIES or control==treatment: raise Blocked('PAIR_FAMILIES')
        a=[]
        for f in (control,treatment):
            c=copy.deepcopy(base); c['preprocessing']=f; c['feature']={'kind':'NONE'}
            c['sg']=base['sg'] or dict(window=self.windows[len(self.windows)//2],polyorder=2) if 'SG' in f else None
            c=identified(c); self.validate(c); a.append(c)
        return a
