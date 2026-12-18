"""Executable scientific plans; no free-text configuration, no implicit relaxation."""
import math
import numpy as np
from scipy.stats import qmc
from .common import Blocked,clone,digest
from .controlled_domain import MODELS_V2,PIPELINES
from .v24_registry import EXTRA,NO_PCA,bounds as extra_bounds
from specagent_v4.space import identified

RANGES={'SVR_RBF':{'C':[1e-2,1e5],'gamma_factor':[1e-3,1e3],'epsilon':[1e-3,.5]},
        'KRR_RBF':{'alpha':[1e-8,1e2],'gamma_factor':[1e-3,1e3]},
        'GPR':{'length_factor':[.01,100.],'signal_variance':[.01,100.],'noise_variance':[1e-6,.1]}}


def default_plan(domain):
    bounds=clone(RANGES);bounds['GPR']['kernel']=['RBF','MATERN32'];bounds['PLSR']={'n_components':[1,domain.pls_max]}
    bounds.update({m:extra_bounds(m,domain.pls_max) for m in EXTRA})
    models=list(domain.catalogue)
    bounds={k:v for k,v in bounds.items() if k in models}
    return dict(schema='SCIENTIFIC_SEARCH_PLAN_V2',optimizer='BO_GP_EI',pipeline_ids=list(PIPELINES),models=models,
        sg=dict(window_choices=list(domain.windows),polyorder_choices=[2,3]),
        features=dict(kinds=['NONE','PCA'] if domain.pcs else ['NONE'],pca_components=list(domain.pcs)),
        parameter_bounds=bounds,search=dict(mode='GLOBAL',anchor_candidate_id=None,radius_fraction=.15),
        budget=dict(candidate_count=2),
        acquisition=dict(uncertainty_weight=.05),empty_pool_action='GLOBAL_WITH_RECEIPT')


def _choices(value,allowed,label):
    if type(value) is not list or not value or len(value)!=len(set(value)) or any(x not in allowed for x in value):
        raise Blocked('PLAN_INVALID_CHOICES:'+label)


def validate_plan(p,domain,records):
    template=default_plan(domain)
    if type(p) is not dict or set(p)!=set(template) or p['schema']!=template['schema']:
        raise Blocked('V2_PLAN_SCHEMA')
    if p['optimizer'] not in ('BO_GP_EI','SOBOL_QUASI_RANDOM'):raise Blocked('UNREGISTERED_OPTIMIZER')
    _choices(p['pipeline_ids'],PIPELINES,'pipelines');_choices(p['models'],MODELS_V2,'models')
    if not set(p['models'])<=set(domain.catalogue):raise Blocked('MODEL_OUTSIDE_TASK_CATALOGUE')
    if set(p['sg'])!={'window_choices','polyorder_choices'}:raise Blocked('PLAN_SG_SCHEMA')
    _choices(p['sg']['window_choices'],domain.windows,'SG windows');_choices(p['sg']['polyorder_choices'],[2,3],'SG polyorders')
    if any(type(x) is not int for x in p['sg']['window_choices']+p['sg']['polyorder_choices']):raise Blocked('PLAN_SG_INTEGER')
    if set(p['features'])!={'kinds','pca_components'}:raise Blocked('PLAN_FEATURE_SCHEMA')
    _choices(p['features']['kinds'],['NONE','PCA'],'features')
    if type(p['features']['pca_components']) is not list or len(set(p['features']['pca_components']))!=len(p['features']['pca_components']) or \
            any(type(x) is not int or x not in domain.pcs for x in p['features']['pca_components']):raise Blocked('PLAN_PCA_COMPONENTS')
    if 'PCA' in p['features']['kinds'] and not p['features']['pca_components']:raise Blocked('PLAN_EMPTY_PCA')
    if 'PLSR' in p['models'] and 'NONE' not in p['features']['kinds']:raise Blocked('PLSR_PCA_NOT_REGISTERED')
    if set(p['models'])&set(NO_PCA) and 'NONE' not in p['features']['kinds']:raise Blocked('V24_MODEL_REQUIRES_NONE_FEATURE_OPTION')
    if type(p['parameter_bounds']) is not dict or set(p['parameter_bounds'])!=set(p['models']):raise Blocked('PLAN_PARAMETER_MODELS')
    for model,bounds in p['parameter_bounds'].items():
        original=template['parameter_bounds'][model]
        if type(bounds) is not dict or set(bounds)!=set(original):raise Blocked('PLAN_PARAMETER_NAMES:'+model)
        for name,pair in bounds.items():
            if model=='GPR' and name=='kernel':_choices(pair,['RBF','MATERN32'],'GPR kernels');continue
            if type(pair) is not list or len(pair)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in pair) or \
                    not original[name][0]<=pair[0]<=pair[1]<=original[name][1]:raise Blocked('PLAN_PARAMETER_BOUNDS:'+model+':'+name)
            integer=(model=='PLSR' or (model in EXTRA and EXTRA[model][name][2] in ('int','odd')))
            if integer and any(type(x) is not int for x in pair):raise Blocked('PLAN_MODEL_INTEGER')
            if model in EXTRA and EXTRA[model][name][2]=='odd' and any(x%2!=1 for x in pair):raise Blocked('PLAN_KERNEL_ODD')
    if type(p['budget']) is not dict or set(p['budget'])!={'candidate_count'} or \
            type(p['budget']['candidate_count']) is not int or not 1<=p['budget']['candidate_count']<=getattr(domain,'max_batch_candidates',4):
        raise Blocked('V2_BATCH_BUDGET_1_TO_4')
    if p['empty_pool_action']!='GLOBAL_WITH_RECEIPT':raise Blocked('UNREGISTERED_FALLBACK')
    if type(p['acquisition']) is not dict or set(p['acquisition'])!={'uncertainty_weight'} or \
            type(p['acquisition']['uncertainty_weight']) not in (int,float) or \
            p['acquisition']['uncertainty_weight'] not in (0.,.05,.2):raise Blocked('PLAN_ACQUISITION')
    s=p['search']
    if type(s) is not dict or set(s)!=set(template['search']) or s['mode'] not in ('LOCAL','GLOBAL') or \
            type(s['radius_fraction']) not in (int,float) or not .01<=s['radius_fraction']<=.5:raise Blocked('PLAN_SEARCH_SCHEMA')
    if s['mode']=='GLOBAL' and s['anchor_candidate_id'] is not None:raise Blocked('GLOBAL_HAS_NO_ANCHOR')
    if s['mode']=='LOCAL':
        anchors=[r['candidate'] for r in records if r['status']=='VALID' and r['candidate_id']==s['anchor_candidate_id']]
        if len(anchors)!=1 or len(p['models'])!=1 or len(p['pipeline_ids'])!=1 or not matches(anchors[0],p):
            raise Blocked('LOCAL_ANCHOR_NOT_MEASURED_OR_IN_PLAN')
    return clone(p)


def matches(c,p):
    if c['model'] not in p['models'] or c['preprocessing'] not in p['pipeline_ids']:return False
    if c['sg'] and (c['sg']['window'] not in p['sg']['window_choices'] or c['sg']['polyorder'] not in p['sg']['polyorder_choices']):return False
    if c['feature']['kind'] not in p['features']['kinds']:return False
    if c['feature']['kind']=='PCA' and c['feature']['n_components'] not in p['features']['pca_components']:return False
    for name,value in c['params'].items():
        bound=p['parameter_bounds'][c['model']][name]
        if c['model']=='GPR' and name=='kernel':
            if value not in bound:return False
        elif not bound[0]<=value<=bound[1]:return False
    return True


def constrained_pool(domain,records,seed,iteration,plan,*,unit_points=None):
    p=validate_plan(plan,domain,records)
    # Tool name changes selection, not the candidate pool's mathematical identity.
    salt=int(digest(dict(rule='V2_PLAN_POOL_128',seed=seed,iteration=iteration,
        plan={k:v for k,v in p.items() if k!='optimizer'}))[:8],16)
    if unit_points is None:
        points=qmc.Sobol(d=12,scramble=True,seed=salt).random_base2(7)
    else:
        # A score-independent representative point uses exactly the existing
        # bounded parameter mapper. The ordinary Sobol/GP path is unchanged.
        points=np.asarray(unit_points,dtype=float)
        if points.shape!=(1,12) or not np.array_equal(points,np.full((1,12),.5)):
            raise Blocked('ONLY_REGISTERED_JOINT_MIDPOINT_ALLOWED')
    anchor=next((r['candidate'] for r in records if r['status']=='VALID' and r['candidate_id']==p['search']['anchor_candidate_id']),None)
    seen={r['candidate_id'] for r in records};result={}
    def pick(z,items):return items[min(int(z*len(items)),len(items)-1)]
    for z in points:
        model=pick(z[0],p['models']);family=pick(z[1],p['pipeline_ids'])
        kind='NONE' if model in NO_PCA else pick(z[4],p['features']['kinds'])
        c=domain.decode(z,model,family,kind)
        c['sg']=dict(window=pick(z[2],p['sg']['window_choices']),polyorder=pick(z[3],p['sg']['polyorder_choices'])) if 'SG' in family else None
        c['feature']={'kind':'NONE'} if kind=='NONE' else dict(kind='PCA',n_components=pick(z[5],p['features']['pca_components']))
        params={}
        for j,name in enumerate(default_plan(domain)['parameter_bounds'][model]):
            bound=p['parameter_bounds'][model][name]
            u=float(z[6+j])
            if model=='GPR' and name=='kernel':params[name]=pick(u,bound);continue
            lo,hi=bound
            kind_param='int' if model=='PLSR' else EXTRA.get(model,{}).get(name,(None,None,'log'))[2]
            if kind_param in ('int','odd','linear'):
                if anchor is not None:
                    radius=(hi-lo)*p['search']['radius_fraction']
                    if kind_param in ('int','odd'):radius=max(1,int(math.ceil(radius)))
                    lo=max(lo,anchor['params'][name]-radius);hi=min(hi,anchor['params'][name]+radius)
                if kind_param=='odd':
                    choices=[v for v in range(int(math.ceil(lo)),int(math.floor(hi))+1) if v%2==1]
                    params[name]=pick(u,choices)
                elif kind_param=='int':params[name]=min(int(hi),int(math.ceil(lo))+int(u*(int(hi)-int(math.ceil(lo))+1)))
                else:params[name]=float(lo+u*(hi-lo))
            else:
                low,high=math.log10(lo),math.log10(hi)
                if anchor is not None:
                    a=math.log10(anchor['params'][name]);r=(high-low)*p['search']['radius_fraction']
                    low=max(low,a-r);high=min(high,a+r)
                params[name]=min(bound[1],max(bound[0],float(10**(low+u*(high-low)))))
        c=identified(dict(c,params=params));domain.validate(c)
        if not matches(c,p):raise Blocked('INTERNAL_PLAN_CANDIDATE_MISMATCH')
        if c['candidate_id'] not in seen:result[c['candidate_id']]=c
    return list(result.values())


def rule_plan(domain,records):
    p=default_plan(domain);valid=[r for r in records if r['status']=='VALID']
    if not valid:return p
    best=min(valid,key=lambda r:r['inner_metrics']['RMSE'])['candidate']
    p.update(models=[best['model']],pipeline_ids=[best['preprocessing']],
        parameter_bounds={best['model']:p['parameter_bounds'][best['model']]})
    p['features']=dict(kinds=[best['feature']['kind']],pca_components=[best['feature']['n_components']] if best['feature']['kind']=='PCA' else [])
    if best['sg']:p['sg']=dict(window_choices=[best['sg']['window']],polyorder_choices=[best['sg']['polyorder']])
    p['search'].update(mode='LOCAL',anchor_candidate_id=best['candidate_id'])
    return validate_plan(p,domain,records)
