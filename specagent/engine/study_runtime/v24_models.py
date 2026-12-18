"""Registered train-fold estimators; native-unit prediction, no validation fitting."""
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from .common import Blocked,clone,digest,event,read,sha,safe
from .v24_registry import EXTRA
from specagent_v4.numerical import SpectralRegressor
from specagent_v4.space import Domain

CNN_EPOCHS=100


def projection_contract(training,inner):
    """Rank bound from frozen training-group membership, never X/y or query data.

    A centered matrix with g training-group means has rank at most g-1.
    Use the smallest such bound across the inner protocol at *every* fit.
    Numerical rank below that bound is unidentifiable and fails closed.
    """
    ids=list(training.ids);groups=list(training.groups);gm=dict(zip(ids,groups))
    if len(ids)!=len(groups) or len(gm)!=len(ids) or not inner:raise Blocked('INV_RANK_PROTOCOL_IDENTITIES')
    counts=[]
    for f in inner:
        train=f['train_ids'];valid=f['validation_ids']
        if not train or len(set(train))!=len(train) or not set(train+valid)<=set(ids) or set(train)&set(valid):
            raise Blocked('INV_RANK_PROTOCOL_IDENTITIES')
        tg={gm[s] for s in train};vg={gm[s] for s in valid}
        if len(tg)<2 or tg&vg:raise Blocked('INV_RANK_REQUIRES_GROUP_ISOLATED_INNER')
        counts.append(len(tg))
    return dict(policy='TRAIN_INNER_MIN_GROUP_RANK_V1',rank_cap=min(counts)-1,
        inner_sha256=digest(inner),training_ids_sha256=digest(ids),training_groups_sha256=digest(groups),
        inner_training_group_counts=counts,rank_tolerance=dict(absolute=1e-12,relative=1e-10),
        source='FROZEN_INNER_TRAIN_GROUP_MEMBERSHIP_ONLY;NOT_TUNED_ON_OUTER')


def validated_projection(state,candidate):
    """Require this candidate's complete current-policy inner evidence before refit."""
    e=state.engine;p=projection_contract(e.training,e.inner)
    r=next((r for r in e.records if r['candidate_id']==candidate['candidate_id'] and r['status']=='VALID'),None)
    if r is None or r['candidate']!=candidate:raise Blocked('INV_RANK_NO_VALID_INNER_CANDIDATE')
    folder=state.root/('candidate_%03d'%e.records.index(r));path=folder/'inner_fold_results.json'
    if sha(path)!=r['evidence']['inner_fold_results_sha256']:raise Blocked('INV_RANK_INNER_EVIDENCE_DRIFT')
    folds=read(path)
    if len(folds)!=len(e.inner):raise Blocked('INV_RANK_INCOMPLETE_INNER_EVIDENCE')
    for i,(f,row) in enumerate(zip(e.inner,folds)):
        fits=[v for v in e.budget.fits if v['identity']==candidate['candidate_id']+':inner'+str(i) and v['phase']=='INNER']
        control=row.get('fitted_state',{}).get('projection_rank_control')
        if row['train_ids']!=f['train_ids'] or row['validation_ids']!=f['validation_ids'] or not control or \
                control.get('policy_sha256')!=digest(p) or control.get('effective_rank')!=p['rank_cap'] or \
                len(fits)!=1 or fits[0]['status']!='COMPLETED' or fits[0]['training_ids']!=f['train_ids'] or \
                fits[0].get('metadata',{}).get('projection_rank_control')!=control:
            raise Blocked('INV_RANK_UNVALIDATED_OR_LEGACY_INNER_EVIDENCE')
    return p


def auxiliary(binding,data):
    if binding is None:return None
    def bound(b):
        if set(b)!={'path','sha256'}:raise Blocked('AUX_BINDING_SCHEMA')
        p=safe(b['path'])
        if any('holdout' in s.lower() or s.lower().startswith(('outer_truth','final_')) for s in p.parts):raise Blocked('AUX_RESERVED_INPUT')
        if sha(p)!=b['sha256']:raise Blocked('AUX_SHA')
        return p
    manifest=read(bound(binding))
    if set(manifest)!={'schema','packet','target_names','units','source_sha256','source_fields','sample_ids_sha'} or \
            manifest['schema']!='OSSL_AUX_TRAIN_V1' or manifest['target_names']!=['clay','silt','sand'] or \
            manifest['units']!=['percent','percent','percent'] or manifest['sample_ids_sha']!=digest(list(data.ids)):
        raise Blocked('AUX_NATIVE_LABEL_PROVENANCE')
    from .dataset_profiles import KNOWN_SOURCES
    if manifest['source_sha256']!=KNOWN_SOURCES['OSSL']['ossl_soillab_L1_v1.2.csv.gz'] or len(set(manifest['source_fields']))!=3:
        raise Blocked('AUX_OFFICIAL_SOURCE')
    with np.load(bound(manifest['packet']),allow_pickle=False) as a:
        if set(a.files)!={'sample_ids','targets','target_names'} or a['sample_ids'].tolist()!=list(data.ids) or a['target_names'].tolist()!=manifest['target_names']:
            raise Blocked('AUX_TRAIN_IDS_ONLY')
        Y=a['targets'].copy()
    if Y.shape!=(len(data.ids),3) or not np.isfinite(Y).all() or np.any((Y<0)|(Y>100)) or not np.array_equal(Y[:,0],data.y):raise Blocked('AUX_LABEL_VALUES_OR_CLAY_MISMATCH')
    return Y


class V24Regressor:
    def __init__(self,candidate,axis,channels,segments=None,device='cpu',*,projection_policy=None):
        self.candidate=clone(candidate);self.device=device if candidate['model'].startswith('CNN') else 'cpu'
        self.projection_policy=clone(projection_policy);self.projection_rank_control=None
        proxy=Domain(len(axis),16).decode(np.full(12,.5),'KRR_RBF',candidate['preprocessing'],'NONE')
        proxy['sg']=clone(candidate['sg']);self.prep=SpectralRegressor(proxy,axis,channels,segments)
    def fit(self,X,y,ids,budget,identity,groups=None,aux=None):
        self.training_ids=list(ids);self.transform_fits=[]
        if self.candidate['model']=='INV_PLSR' and (not isinstance(self.projection_policy,dict) or
                self.projection_policy.get('policy')!='TRAIN_INNER_MIN_GROUP_RANK_V1' or
                type(self.projection_policy.get('rank_cap')) is not int or self.projection_policy['rank_cap']<1):
            raise Blocked('INV_PLSR_EXPLICIT_INNER_RANK_POLICY_REQUIRED')
        def learned(name):budget.before_transform(name);self.transform_fits.append(name)
        if self.candidate['preprocessing']=='MSC_CENTERED_V1':learned('MSC_REFERENCE')
        A=self.prep._prep(X,fit=True);learned('X_STANDARD_SCALER');self.scaler=StandardScaler();A=self.scaler.fit_transform(A)
        self.pca=None;self.directions=None;p=self.candidate['params'];kind=self.candidate['model']
        if kind=='INV_PLSR':
            if groups is None or len(set(groups))<2 or not set(groups)<=set(('R562','R568','R861','R862')):raise Blocked('INV_PLSR_REQUIRES_TRAIN_RECIPES')
            learned('TRAIN_RECIPE_MEAN_NUISANCE_PROJECTION')
            means=np.array([A[np.array(groups)==g].mean(axis=0) for g in sorted(set(groups))]);means-=means.mean(axis=0)
            _,sv,v=np.linalg.svd(means,full_matrices=False);rank=int(np.sum(sv>max(1e-12,float(sv.max())*1e-10)))
            cap=self.projection_policy['rank_cap']
            if rank<cap:raise Blocked('INV_PLSR_NUMERICAL_RANK_BELOW_VALIDATED_PROTOCOL_CAP')
            self.projection_rank_control=dict(policy=clone(self.projection_policy),policy_sha256=digest(self.projection_policy),
                available_numerical_rank=rank,effective_rank=cap,training_group_count=len(set(groups)),
                singular_values=sv.tolist(),shrinkage=p['domain_shrinkage'])
            self.directions=v[:cap];A=A-p['domain_shrinkage']*(A@self.directions.T)@self.directions
        if self.candidate['feature']['kind']=='PCA':
            learned('PCA');self.pca=PCA(n_components=self.candidate['feature']['n_components'],svd_solver='full');A=self.pca.fit_transform(A)
        Y=np.asarray(aux if kind=='CNN_MULTI_V24' else y,dtype=float)
        if kind=='CNN_MULTI_V24' and (aux is None or Y.shape!=(len(ids),3)):raise Blocked('MULTITASK_AUXILIARY_REQUIRED')
        learned('Y_STANDARD_SCALER');self.y_scaler=StandardScaler();Y=self.y_scaler.fit_transform(Y.reshape(len(ids),-1))
        self.seed=int(digest(dict(candidate=self.candidate['candidate_id'],ids=ids,identity=identity))[:8],16)
        if kind=='INV_PLSR':self.model=PLSRegression(n_components=p['n_components'],scale=False,max_iter=500,tol=1e-6)
        elif kind=='HGBR':self.model=HistGradientBoostingRegressor(**p,early_stopping=False,random_state=self.seed)
        elif kind=='XGBOOST':
            from xgboost import XGBRegressor
            self.model=XGBRegressor(**p,objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=self.seed,verbosity=0)
        elif kind=='CATBOOST':
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor(**p,loss_function='RMSE',thread_count=1,random_seed=self.seed,verbose=False,allow_writing_files=False)
        elif kind=='CUBIST':
            from cubist import Cubist
            self.model=Cubist(**p,auto=False,random_state=self.seed,verbose=0)
        elif kind not in ('CNN1D_V24','CNN_MULTI_V24'):raise Blocked('V24_EXTRA_MODEL_UNKNOWN')
        budget.before_model(self)
        if kind.startswith('CNN'):
            self._fit_cnn(A,Y,p,budget)
        else:self.model.fit(A,Y.ravel())
        return self
    def _fit_cnn(self,A,Y,p,budget):
        import torch
        from torch import nn
        torch.set_num_threads(1);torch.manual_seed(self.seed)
        if self.device!='cpu':
            if not torch.cuda.is_available() or int(self.device[5:])>=torch.cuda.device_count():raise Blocked('REQUESTED_CUDA_NOT_AVAILABLE_NO_FALLBACK')
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        w=p['width'];k=p['kernel']
        self.model=nn.Sequential(nn.Conv1d(1,w,k,padding=k//2),nn.GELU(),nn.Conv1d(w,w,k,padding=k//2),nn.GELU(),
            nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(16*w,32),nn.GELU(),nn.Linear(32,Y.shape[1])).to(self.device)
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
        x=torch.as_tensor(A,dtype=torch.float32).unsqueeze(1).to(self.device);y=torch.as_tensor(Y,dtype=torch.float32).to(self.device)
        rng=np.random.RandomState(self.seed);self.model.train()
        for epoch in range(CNN_EPOCHS):
            budget.boundary();order=rng.permutation(len(A))
            for start in range(0,len(A),32):
                idx=torch.as_tensor(order[start:start+32],device=self.device);optimizer.zero_grad()
                loss=torch.mean((self.model(x[idx])-y[idx])**2)
                if not torch.isfinite(loss):raise Blocked('CNN_NONFINITE_LOSS')
                loss.backward();torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.);optimizer.step()
        self.epochs=CNN_EPOCHS;self.model.cpu().eval()
    def predict_all(self,X):
        A=self.scaler.transform(self.prep._prep(X))
        if self.directions is not None:A=A-self.candidate['params']['domain_shrinkage']*(A@self.directions.T)@self.directions
        if self.pca is not None:A=self.pca.transform(A)
        if self.candidate['model'].startswith('CNN'):
            import torch
            with torch.no_grad():P=self.model(torch.as_tensor(A,dtype=torch.float32).unsqueeze(1)).numpy()
        else:P=np.asarray(self.model.predict(A)).reshape(len(A),-1)
        result=self.y_scaler.inverse_transform(P)
        if not np.isfinite(result).all():raise Blocked('V24_NONFINITE_PREDICTION')
        return result
    def predict(self,X):return self.predict_all(X)[:,0]
    def metadata(self):
        return dict(candidate=self.candidate,training_ids=self.training_ids,transform_fits=self.transform_fits,
            orientation=self.prep.orientation,x_scaler_mean=self.scaler.mean_.tolist(),y_mean=self.y_scaler.mean_.tolist(),
            projection_sha256=digest(self.directions.tolist()) if self.directions is not None else None,
            projection_rank_control=getattr(self,'projection_rank_control',None),
            pca_sha256=digest(self.pca.components_.tolist()) if self.pca is not None else None,
            seed=self.seed,epochs=getattr(self,'epochs',None),device=self.device,early_stopping=False,
            model_semantics='TRAIN_MEAN_NUISANCE_PROJECTED_PLS_NOT_PUBLISHED_DIPALS' if self.candidate['model']=='INV_PLSR' else 'REGISTERED_V24_MODEL',
            multitask_objective='TRAIN_STANDARDIZED_EQUAL_MSE_3_TASKS_NO_SUM_CONSTRAINT' if self.candidate['model']=='CNN_MULTI_V24' else None)


def fit_extra(state,candidate,training,ids,identity,phase,svr_max_iter):
    budget=state.engine.budget;budget.boundary()
    projection=None
    if candidate['model']=='INV_PLSR':
        projection=validated_projection(state,candidate) if phase=='FINAL_REFIT' else projection_contract(training,state.engine.inner)
    row=dict(identity=identity,status='STARTED',candidate_id=candidate['candidate_id'],training_ids=list(ids),
        estimator_fit_invoked=False,transform_fits=[],phase=phase,svr_max_iter=None)
    budget.current=row;budget.fits.append(row);event(budget.root/'fit_ledger.jsonl','FIT',**row);start=time.monotonic()
    pos={s:i for i,s in enumerate(training.ids)};ix=[pos[s] for s in ids];opt=state.contract['v24_options']
    model=V24Regressor(candidate,training.axis,training.channels,training.axis_segments,opt['device'],projection_policy=projection)
    try:
        aux=auxiliary(opt['auxiliary'],training) if candidate['model']=='CNN_MULTI_V24' else None
        model.fit(training.X[ix],training.y[ix],ids,budget,identity,groups=[training.groups[i] for i in ix],aux=aux[ix] if aux is not None else None)
        row.update(status='COMPLETED',wall_seconds=time.monotonic()-start,metadata=model.metadata());return model
    except Exception as exc:row.update(status='FAILED',wall_seconds=time.monotonic()-start,exception=type(exc).__name__,reason=str(exc));raise
    finally:event(budget.root/'fit_ledger.jsonl','FIT',**row);budget.current=None
