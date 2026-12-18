"""Family-specific K24 comparators. No change to the joint BO Domain or engine."""
import time
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from scipy.stats import qmc
from .common import Blocked,digest,clone,event,ROOT
from specagent_v4.space import Domain,FAMILIES,identified
from specagent_v4.numerical import SpectralRegressor

METHOD_FAMILY={'PLSR_K24':'PLSR','SVR_K24':'SVR_RBF','KRR_K24':'KRR_RBF','GPR_K24':'GPR','CNN1D_K24':'CNN1D'}
CNN_SETTINGS=dict(learning_rate=.001,batch_size=16,max_epochs=100,patience=10,min_delta=.0001,gradient_clip_norm=5.)


def candidates(domain,method,seed):
    family=METHOD_FAMILY[method]
    points=qmc.Sobol(d=12,scramble=True,seed=seed).random_base2(2)
    result=[]
    for prep in FAMILIES:
        for i,z in enumerate(points):
            c=domain.decode(z,model=family if family in ('SVR_RBF','KRR_RBF','GPR') else 'KRR_RBF',family=prep,feature='NONE')
            if family=='PLSR':
                n=(2,4,8,12)[i]
                c=identified(dict(c,model=family,params=dict(n_components=min(n,domain.min_training_rows-1,domain.channels))))
            if family=='CNN1D':
                c=identified(dict(c,model=family,params=dict(width=(8,16)[i//2],kernel=(3,7)[i%2],weight_decay=.001,epochs=100)))
            result.append(c)
    if len({c['candidate_id'] for c in result})!=24:raise Blocked('BASELINE_CATALOGUE_NOT_24_DISTINCT')
    return result


class BaselineDomain:
    def __init__(self,base,method,seed):
        self.base=base;self.rows=candidates(base,method,seed)
        self.catalogue=(METHOD_FAMILY[method],)
    def validate(self,c):
        if c not in self.rows:raise Blocked('BASELINE_CANDIDATE_OUTSIDE_FROZEN_K24')


def attach(state):
    if state.contract['method'] in METHOD_FAMILY:
        state.engine.domain=BaselineDomain(state.engine.domain,state.contract['method'],state.seed)


def check_feasible(method,data,cell):
    if method not in METHOD_FAMILY:return
    if method=='GPR_K24' and (len(data.ids)>1000 or any(len(f['train_ids'])>1000 for f in cell['inner'])):
        raise Blocked('BASELINE_NOT_APPLICABLE_GPR_TRAIN_SIZE_NO_SUBSAMPLING')
    if method=='CNN1D_K24':
        try:import torch
        except ImportError as exc:raise Blocked('BASELINE_NOT_AVAILABLE_TORCH_NOT_INSTALLED') from exc


def run_fixed_catalogue(state,max_new):
    if type(max_new) is not int or not 1<=max_new<=24:raise Blocked('BASELINE_ADVANCE_LIMIT')
    if state.contract['method'] not in METHOD_FAMILY:raise Blocked('NOT_FIXED_BASELINE')
    rows=state.engine.domain.rows;start=len(state.engine.records)
    if len(rows)!=24 or [r['candidate_id'] for r in state.engine.records]!=[c['candidate_id'] for c in rows[:start]]:
        raise Blocked('BASELINE_PREFIX_DRIFT_NO_AUTOMATIC_RETRY')
    for c in rows[start:start+max_new]:
        state.evaluate(c,source='BASELINE_FIXED_CATALOGUE')
    if len(state.engine.records)==24:state.stop()
    return dict(new_candidates=len(state.engine.records)-start,counts=state.counts())


class RegisteredBaselineRegressor:
    """Reuse original coupled-axis/preprocessing code; all learned fits train-local."""
    def __init__(self,candidate,axis,channels,segments=None):
        self.candidate=clone(candidate);self.axis=axis;self.channel_ids=channels
        base=Domain(len(axis),16).decode(np.full(12,.5),model='KRR_RBF',family=candidate['preprocessing'],feature='NONE')
        base.update(sg=clone(candidate['sg']))
        self.prep=SpectralRegressor(base,axis,channels,segments)
    def fit(self,X,y,ids,budget,identity):
        self.training_ids=list(ids);self.transform_fits=[]
        def learned(name):budget.before_transform(name);self.transform_fits.append(name)
        if self.candidate['preprocessing']=='MSC_CENTERED_V1':learned('MSC_REFERENCE')
        A=self.prep._prep(X,fit=True)
        self.x_scaler=StandardScaler();learned('X_STANDARD_SCALER');A=self.x_scaler.fit_transform(A)
        self.y_scaler=StandardScaler();learned('Y_STANDARD_SCALER');Y=self.y_scaler.fit_transform(np.asarray(y)[:,None]).ravel()
        p=self.candidate['params']
        if self.candidate['model']=='PLSR':
            if p['n_components']>=min(A.shape):raise Blocked('PLSR_COMPONENTS_INFEASIBLE')
            self.model=PLSRegression(n_components=p['n_components'],scale=False,max_iter=500,tol=1e-6)
            budget.before_model(self);self.model.fit(A,Y);self.epochs=None
        else:
            import torch
            sys.path.insert(0,str(ROOT/'vendor/fair_reference'))
            from fair_models import CNN
            torch.set_num_threads(1)
            seed=int(digest(dict(candidate=self.candidate['candidate_id'],ids=ids,identity=identity))[:8],16)
            self.model=CNN(p,seed)
            budget.before_model(self)
            # Fixed 100 epochs: no validation labels, extra early-stop fits or hidden tuning.
            self.model.fit(A,Y,settings=CNN_SETTINGS,epochs=p['epochs'],boundary=budget.boundary)
            self.epochs=self.model.epochs
        return self
    def predict(self,X):
        A=self.x_scaler.transform(self.prep._prep(X))
        p=np.asarray(self.model.predict(A)).ravel()
        return self.y_scaler.inverse_transform(p[:,None]).ravel()
    def metadata(self):
        return dict(candidate=self.candidate,training_ids=self.training_ids,transform_fits=self.transform_fits,
            orientation=self.prep.orientation,epochs=self.epochs,early_stopping='NOT_USED_FIXED_100_EPOCHS',
            x_scaler_mean=self.x_scaler.mean_.tolist(),y_mean=float(self.y_scaler.mean_[0]))


def fit_registered(budget,candidate,training,ids,identity,phase,svr_max_iter):
    if candidate['model'] not in ('PLSR','CNN1D'):raise Blocked('NOT_A_REGISTERED_EXTRA_MODEL')
    budget.boundary()
    row=dict(identity=identity,status='STARTED',candidate_id=candidate['candidate_id'],training_ids=list(ids),
        estimator_fit_invoked=False,transform_fits=[],phase=phase,svr_max_iter=None)
    budget.current=row;budget.fits.append(row);event(budget.root/'fit_ledger.jsonl','FIT',**row)
    start=time.monotonic();pos={s:i for i,s in enumerate(training.ids)};ix=[pos[s] for s in ids]
    model=RegisteredBaselineRegressor(candidate,training.axis,training.channels,training.axis_segments)
    try:
        model.fit(training.X[ix],training.y[ix],ids,budget,identity)
        row.update(status='COMPLETED',wall_seconds=time.monotonic()-start,metadata=model.metadata())
        return model
    except Exception as exc:
        row.update(status='FAILED',wall_seconds=time.monotonic()-start,exception=type(exc).__name__,reason=str(exc));raise
    finally:
        event(budget.root/'fit_ledger.jsonl','FIT',**row);budget.current=None
