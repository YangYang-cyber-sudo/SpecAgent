"""Versioned model extensions; old numerical implementations remain untouched."""
import importlib.util
import importlib.metadata
import math
import numpy as np
from .common import Blocked,clone,sha
from specagent_v4.space import identified,Domain,category

# (lower, upper, encoding). All bounds fixed before real development runs.
EXTRA={
 'INV_PLSR':{'n_components':(1,20,'int'),'domain_shrinkage':(0.,1.,'linear')},
 'HGBR':{'max_iter':(100,500,'int'),'max_leaf_nodes':(7,63,'int'),'learning_rate':(.02,.2,'log'),'l2_regularization':(.001,100.,'log')},
 'XGBOOST':{'n_estimators':(100,500,'int'),'max_depth':(2,8,'int'),'learning_rate':(.02,.2,'log'),'reg_lambda':(.001,100.,'log')},
 'CATBOOST':{'iterations':(100,500,'int'),'depth':(3,8,'int'),'learning_rate':(.02,.2,'log'),'l2_leaf_reg':(.01,100.,'log')},
 'CUBIST':{'n_committees':(1,20,'int'),'neighbors':(1,5,'int')},
 'CNN1D_V24':{'width':(8,32,'int'),'kernel':(3,11,'odd'),'learning_rate':(.0001,.003,'log'),'weight_decay':(.00001,.01,'log')},
 'CNN_MULTI_V24':{'width':(8,32,'int'),'kernel':(3,11,'odd'),'learning_rate':(.0001,.003,'log'),'weight_decay':(.00001,.01,'log')}}
NO_PCA=('PLSR','INV_PLSR','CNN1D_V24','CNN_MULTI_V24')
MODULES={'XGBOOST':'xgboost','CATBOOST':'catboost','CUBIST':'cubist','CNN1D_V24':'torch','CNN_MULTI_V24':'torch'}


def availability():
    result={}
    for model in EXTRA:
        module=MODULES.get(model)
        if module and not importlib.util.find_spec(module):result[model]='NOT_INSTALLED';continue
        try:
            if module:importlib.import_module(module)
            result[model]='AVAILABLE'
        except (ImportError,OSError,AttributeError) as exc:result[model]='UNAVAILABLE:'+type(exc).__name__
    return result


def dependency_identity(models):
    result={}
    for name in sorted({MODULES[m] for m in models if m in MODULES}):
        if not importlib.util.find_spec(name):raise Blocked('MODEL_DEPENDENCY_NOT_INSTALLED:'+name)
        module=importlib.import_module(name)
        result[name]=dict(version=getattr(module,'__version__',importlib.metadata.version(name)),
            origin=module.__file__,entry_sha256=sha(module.__file__))
    return result


def bounds(model,pls_max):
    return {k:[lo,min(hi,pls_max) if k=='n_components' else hi] for k,(lo,hi,t) in EXTRA[model].items()}


def decode(domain,z,model,family,feature):
    proxy=Domain(domain.channels,domain.min_training_rows).decode(z,'KRR_RBF',family,feature)
    params={}
    for j,(name,(lo,hi,kind)) in enumerate(EXTRA[model].items()):
        if name=='n_components':hi=min(hi,domain.pls_max)
        u=float(z[6+j])
        if kind=='log':value=float(10**(math.log10(lo)+u*(math.log10(hi)-math.log10(lo))))
        elif kind=='int':value=min(int(hi),int(lo)+int(u*(hi-lo+1)))
        elif kind=='odd':value=int(category(u,list(range(int(lo),int(hi)+1,2))))
        else:value=float(lo+u*(hi-lo))
        params[name]=min(hi,max(lo,value))
    return identified(dict(proxy,model=model,params=params))


def validate(domain,c):
    if set(c)!={'candidate_id','model','preprocessing','sg','feature','params'} or c!=identified(c):raise Blocked('V24_CANDIDATE_ID')
    model=c['model'];rules=EXTRA[model]
    if set(c['params'])!=set(rules):raise Blocked('V24_PARAMETER_NAMES')
    if model in NO_PCA and c['feature']!={'kind':'NONE'}:raise Blocked('V24_MODEL_PCA_UNSUPPORTED')
    for k,(lo,hi,kind) in rules.items():
        if k=='n_components':hi=min(hi,domain.pls_max)
        value=c['params'][k]
        if type(value) not in (float,int) or not math.isfinite(value) or not lo<=value<=hi:raise Blocked('V24_PARAMETER_BOUNDS')
        if kind in ('int','odd') and type(value) is not int:raise Blocked('V24_PARAMETER_INTEGER')
        if kind=='odd' and value%2!=1:raise Blocked('V24_KERNEL_ODD')
    proxy=identified(dict(c,model='KRR_RBF',params=dict(alpha=1.,gamma_factor=1.)))
    Domain(domain.channels,domain.min_training_rows).validate(proxy)


def encode(domain,c):
    validate(domain,c);z=[]
    for k,(lo,hi,kind) in EXTRA[c['model']].items():
        if k=='n_components':hi=min(hi,domain.pls_max)
        v=c['params'][k]
        z.append((math.log(v/lo)/math.log(hi/lo) if hi!=lo else 0.) if kind=='log' else (v-lo)/max(hi-lo,1.))
    z=(z+[0.]*4)[:4];sg=c['sg']
    return np.array(z+([(sg['window']-5)/16.,float(sg['polyorder']-2)] if sg else [0.,0.])+[float(c['feature']['kind']=='PCA'),c['feature'].get('n_components',0)/32.])
