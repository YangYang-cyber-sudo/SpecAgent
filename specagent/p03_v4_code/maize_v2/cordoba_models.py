"""Córdoba-only modeling: fixed outer split, inner-only selection, PLSR vs SVR-RBF.

Design (preregistered, see PREREGISTRATION.md §4):
    outer split : GroupShuffleSplit if a reliable batch column exists, else a single
                  stratified-by-y-bins split (seed 42, 30% test) -- frozen before fitting
    candidates  : {PLSR, SVR_RBF} x {A_SNV, A_SG, A_SG_SNV, A_MSC}
    selection   : inner 5-fold CV on the TRAIN part only; best mean RMSE wins
    test        : scored once, after selection, and reported regardless of outcome

Nothing in this module is allowed to look at y_test before `fit_select_evaluate`.
"""
from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, KFold, StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import preprocess as pp

SEED = 42
TEST_FRACTION = 0.30
PLS_COMPONENTS = (2, 3, 4, 5, 6, 8, 10)
SVR_GRID = ({"C": 1.0, "gamma": "scale", "epsilon": 0.05},
            {"C": 10.0, "gamma": "scale", "epsilon": 0.05},
            {"C": 100.0, "gamma": "scale", "epsilon": 0.05})
INNER_FOLDS = 5
MODELS = ("PLSR", "SVR_RBF")


def make_estimator(model: str, y_train: np.ndarray, n_components: int | None = None, svr_params: dict | None = None):
    """StandardScaler on X is the pipeline-level scaling; PLSR gets its own components."""
    if model == "PLSR":
        k = int(n_components) if n_components is not None else 4
        return Pipeline([("scale", StandardScaler(with_mean=True, with_std=True)),
                         ("pls", PLSRegression(n_components=k, scale=False))])
    if model == "SVR_RBF":
        p = dict(svr_params or SVR_GRID[0])
        return Pipeline([("scale", StandardScaler(with_mean=True, with_std=True)),
                         ("svr", SVR(kernel="rbf", C=p["C"], gamma=p["gamma"],
                                     epsilon=p["epsilon"], cache_size=500))])
    raise ValueError("UNKNOWN_MODEL")


def split(y: np.ndarray, groups: np.ndarray | None, seed: int = SEED, test_fraction: float = TEST_FRACTION):
    """One frozen split. Stratify on y bins (4 bins) when there are no usable groups."""
    y = np.asarray(y, float)
    n = y.size
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (n,) or len(set(groups.tolist())) < INNER_FOLDS:
            raise ValueError("UNRELIABLE_GROUPS")
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(np.zeros(n), y, groups))
        kind = "GROUP_SHUFFLE_SPLIT"
    else:
        bins = np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75]))
        tr, te = next(StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed).split(np.zeros(n), bins))
        kind = "STRATIFIED_SHUFFLE_SPLIT"
    if set(tr) & set(te) or len(tr)+len(te)!=n: raise ValueError("OUTER_SPLIT_INVALID")
    return {"kind":kind,"train":tr,"test":te}



def inner_cv(y_train: np.ndarray, groups_train: np.ndarray | None) -> list[tuple]:
    if groups_train is not None and len(set(np.asarray(groups_train).tolist())) >= INNER_FOLDS:
        return list(GroupKFold(n_splits=INNER_FOLDS).split(np.zeros(y_train.size), y_train, groups_train))
    return list(KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(y_train.size)))


def _reference_sha(ref):
    import hashlib
    return None if ref is None else hashlib.sha256(np.asarray(ref,dtype="<f8").tobytes()).hexdigest().upper()


def _est(best, y):
    return (make_estimator("PLSR",y,n_components=best["param"]) if best["model"]=="PLSR" else make_estimator("SVR_RBF",y,svr_params=best["param"]))


def select_and_fit(X_train_raw, y_train, representation, groups_train=None, train_indices=None, ledger=None):
    folds=inner_cv(y_train,groups_train);trials=[]
    idx=np.arange(len(y_train)) if train_indices is None else np.asarray(train_indices)
    ledger=[] if ledger is None else ledger
    for pre in pp.PREPROCESSINGS:
        for model in MODELS:
            for param in (PLS_COMPONENTS if model=="PLSR" else SVR_GRID):
                spec={"preprocessing":pre,"model":model,"param":param}; scores=[]
                for fold,(tr,va) in enumerate(folds):
                    train=pp.build(X_train_raw[tr],representation,pre);ref=train['msc_reference']
                    valid=pp.build(X_train_raw[va],representation,pre,msc_reference=None if ref is None else np.asarray(ref))
                    e=_est(spec,y_train[tr]);row={"phase":"INNER","fold":fold,"candidate":spec,"train_index":idx[tr].tolist(),"validation_index":idx[va].tolist(),"msc_reference_sha256":_reference_sha(ref),"scaler_fitted_on":"INNER_TRAIN","status":"STARTED"};ledger.append(row)
                    try:
                        e.fit(train['X'],y_train[tr]);pred=np.asarray(e.predict(valid['X']),float).reshape(-1)
                        scores.append(float(np.sqrt(mean_squared_error(y_train[va],pred))));row['status']='COMPLETE'
                    except Exception as exc:
                        row.update(status='FAILED',error_class=type(exc).__name__)
                        if hasattr(ledger,'finished'):ledger.finished(row)
                        raise
                    if hasattr(ledger,'finished'):ledger.finished(row)
                trials.append(dict(spec,inner_rmse_mean=float(np.mean(scores)),inner_rmse_sd=float(np.std(scores,ddof=1)),folds=len(folds)))
    trials.sort(key=lambda t:t['inner_rmse_mean']);best=trials[0]
    built=pp.build(X_train_raw,representation,best['preprocessing']);e=_est(best,y_train)
    row={"phase":"FINAL","candidate":best,"train_index":idx.tolist(),"validation_index":[],"msc_reference_sha256":_reference_sha(built['msc_reference']),"scaler_fitted_on":"OUTER_TRAIN","status":"STARTED"};ledger.append(row)
    try:e.fit(built['X'],y_train);row['status']='COMPLETE'
    except Exception as exc:
        row.update(status='FAILED',error_class=type(exc).__name__)
        if hasattr(ledger,'finished'):ledger.finished(row)
        raise
    if hasattr(ledger,'finished'):ledger.finished(row)
    return {'best':best,'model':e,'msc_reference':built['msc_reference'],'trials':trials,'n_trials':len(trials),'selection_scope':'INNER_CV_ON_TRAIN_ONLY'}


def _score(e,Xraw,y,representation,best,ref):
    built=pp.build(Xraw,representation,best['preprocessing'],None if ref is None else np.asarray(ref))
    pred=np.asarray(e.predict(built['X']),float).reshape(-1);d=pred-y
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(d*d))),'MAE':float(np.mean(np.abs(d))),'R2':float(r2_score(y,pred)) if len(y)>1 else None,'Bias':float(d.mean())},pred.tolist()


def fit_select_evaluate(X_raw,y,representation,groups=None,split_override=None,ledger=None):
    sp=split(y,groups) if split_override is None else split_override;tr,te=sp['train'],sp['test'];ledger=[] if ledger is None else ledger
    sel=select_and_fit(X_raw[tr],y[tr],representation,None if groups is None else np.asarray(groups)[tr],tr,ledger)
    m,pred=_score(sel['model'],X_raw[te],y[te],representation,sel['best'],sel['msc_reference'])
    return {'split':{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sp.items()},'selection':{k:sel[k] for k in ('best','n_trials','selection_scope','trials')},'test_metrics':m,'test_predictions':pred,'test_truth':y[te].tolist(),'test_index':te.tolist(),'note':'Outer test scored once after train-only selection'},sel


def fixed_sensitivity(X,y,representation,sp,best,ledger):
    tr,te=sp['train'],sp['test'];built=pp.build(X[tr],representation,best['preprocessing']);e=_est(best,y[tr]);row={'phase':'FINAL_SENSITIVITY','candidate':best,'train_index':tr.tolist(),'validation_index':[],'msc_reference_sha256':_reference_sha(built['msc_reference']),'scaler_fitted_on':'OUTER_TRAIN','status':'STARTED'};ledger.append(row)
    try:e.fit(built['X'],y[tr]);row['status']='COMPLETE'
    except Exception as exc:
        row.update(status='FAILED',error_class=type(exc).__name__)
        if hasattr(ledger,'finished'):ledger.finished(row)
        raise
    if hasattr(ledger,'finished'):ledger.finished(row)
    m,p=_score(e,X[te],y[te],representation,best,built['msc_reference']);return {'basis':'ASSUMED_AS_IS_TO_DRY_BASIS','test_metrics':m,'test_predictions':p,'test_truth':y[te].tolist(),'test_index':te.tolist()}, {'best':best,'model':e,'msc_reference':built['msc_reference']}
