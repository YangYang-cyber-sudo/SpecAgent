"""Minimal registry extension: original SVR/KRR/GPR/preprocessing plus existing PLSR."""
import numpy as np
from scipy.stats import qmc
from types import FunctionType,MethodType
from .common import Blocked,digest
from specagent_v4.space import Domain,FAMILIES,identified,category
from specagent_v4 import search

from .v24_registry import EXTRA,NO_PCA
MODELS_V2=('PLSR','SVR_RBF','KRR_RBF','GPR')+tuple(EXTRA)
CORE_MODELS=MODELS_V2[:4]
PIPELINES={'RAW':['RAW'],'SNV':['SNV'],'MSC_CENTERED_V1':['MSC_CENTERED_V1'],'SG0':['SG0'],
           'SG1_SNV':['SG1','SNV'],'SNV_SG1':['SNV','SG1']}


class ControlledDomain(Domain):
    def __init__(self,channels,min_training_rows,catalogue=CORE_MODELS):
        super().__init__(channels,min_training_rows)
        self.catalogue=tuple(catalogue)
        if not self.catalogue or len(set(self.catalogue))!=len(self.catalogue) or any(m not in MODELS_V2 for m in self.catalogue):raise Blocked('TASK_MODEL_CATALOGUE')
        self.pls_max=min(20,self.min_training_rows-1,self.channels-1)
    def decode(self,z,model=None,family=None,feature=None):
        model=model or category(z[0],self.catalogue)
        if model not in self.catalogue:raise Blocked('MODEL_OUTSIDE_TASK_CATALOGUE')
        if model in NO_PCA and feature not in (None,'NONE'):raise Blocked('EXPLICIT_PCA_NOT_SUPPORTED_BY_MODEL')
        if model in EXTRA:
            from .v24_registry import decode
            c=decode(self,z,model,family,'NONE' if model in NO_PCA else feature)
            self.validate(c);return c
        if model!='PLSR':return super().decode(z,model,family,feature)
        c=Domain(self.channels,self.min_training_rows).decode(z,'KRR_RBF',family,'NONE')
        c=identified(dict(c,model='PLSR',params={'n_components':min(self.pls_max,1+int(z[6]*self.pls_max))}))
        self.validate(c);return c
    def validate(self,c):
        if c.get('model') not in self.catalogue:raise Blocked('MODEL_OUTSIDE_TASK_CATALOGUE')
        if c.get('model') in EXTRA:
            from .v24_registry import validate
            return validate(self,c)
        if c.get('model')!='PLSR':return super().validate(c)
        if set(c)!={'candidate_id','model','preprocessing','sg','feature','params'} or c!=identified(c) or \
                c['feature']!={'kind':'NONE'} or set(c['params'])!={'n_components'} or \
                type(c['params']['n_components']) is not int or not 1<=c['params']['n_components']<=self.pls_max:
            raise Blocked('V2_PLSR_CANDIDATE_SCHEMA')
        proxy=identified(dict(c,model='KRR_RBF',params=dict(alpha=1.,gamma_factor=1.)))
        super().validate(proxy)
    def encode(self,c):
        if c['model'] in EXTRA:
            from .v24_registry import encode
            return encode(self,c)
        if c['model']!='PLSR':return super().encode(c)
        self.validate(c);proxy=identified(dict(c,model='KRR_RBF',params=dict(alpha=1.,gamma_factor=1.)))
        z=super().encode(proxy);z[:4]=[(c['params']['n_components']-1)/max(1,self.pls_max-1),0.,0.,0.]
        return z
    def initial(self,seed):
        # Score-independent default initialization; Agent may choose another legal
        # plan from n=0. Initialization policy is part of the compared method.
        points=qmc.Sobol(d=12,scramble=True,seed=int(seed)).random_base2(5)
        return [self.decode(points[MODELS_V2.index(model)],model,'RAW','NONE') for model in self.catalogue]


# Same function code and posterior/EI implementation, only an explicit model registry.
# No global monkeypatching, no copied covariance algebra, no change to frozen files.
MAKE_GP_V2=FunctionType(search.make_gp.__code__,dict(search.make_gp.__globals__,MODELS=MODELS_V2),
                       name='make_gp_with_v2_registry',argdefs=search.make_gp.__defaults__)


def coverage(engine):
    return dict(family_attempts=[sum(r['candidate']['preprocessing']==p for r in engine.records) for p in FAMILIES],
        model_attempts={m:sum(r['candidate']['model']==m for r in engine.records) for m in getattr(engine.domain,'catalogue',MODELS_V2)},
        valid_candidates=sum(r['status']=='VALID' for r in engine.records),attempted_candidates=len(engine.records))


def attach(state):
    if state.contract.get('profile')=='LIVE_CONTROLLED_V2':
        from .baselines import METHOD_FAMILY,attach as attach_baseline
        catalogue=CORE_MODELS if state.contract['method'] in METHOD_FAMILY else state.contract.get('model_catalogue',CORE_MODELS)
        state.engine.domain=ControlledDomain(state.engine.training.X.shape[1],min(len(f['train_ids']) for f in state.engine.inner),catalogue)
        state.engine.coverage=MethodType(coverage,state.engine)
        attach_baseline(state)
        state.engine.domain.max_batch_candidates=state.contract['max_batch_candidates']


def registry(domain):
    return dict(version='CONTROLLED_JOINT_SPACE_V24',models=list(domain.catalogue),pipelines=PIPELINES,
        sg_windows=domain.windows,sg_polyorders=[2,3],pca_components=domain.pcs,
        pls_n_components=[1,domain.pls_max],pls_feature='NONE_ONLY',
        solver='ORIGINAL_V4_CORE;V24_REGISTERED_EXTRAS;NO_VALIDATION_FITTING',
        categorical_kernel='ORIGINAL_MAKE_GP_FUNCTION_CODE_WITH_EXTENDED_MODEL_REGISTRY',
        default_initial='SOBOL32_SEED_TASK_SEED_REGISTRY_ROW_ONE_RAW_PER_MODEL',
        agent_initialization='DECISION_AT_ZERO;NO_FORCED_SHARED_PREFIX',
        implemented_optimizer_tools=['BO_GP_EI','SOBOL_QUASI_RANDOM'],unimplemented_optimizer_tools=['GRID','SWARM'],
        CNN='CNN1D_V24/CNN_MULTI_V24_ARE_EXPLICIT_TASK_MODELS_IF_REGISTERED;FIXED100_EPOCHS;ORIGINAL_CNN1D_K24_RETAINED',
        standalone_SG1='NOT_IMPLEMENTED_IN_FROZEN_PROCESSOR;NO_UNVALIDATED_PIPELINE_ADDED')
