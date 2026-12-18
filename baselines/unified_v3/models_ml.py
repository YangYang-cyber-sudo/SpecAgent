"""Five ML baselines per task (scikit-learn), all behind the fixed SNV + train-only StandardScaler.

Regression     : PLSR, SVR_RBF, RF, ExtraTrees, Ridge
Classification : SVM_RBF, KNN, RF, ExtraTrees, PLS_DA

Hyper-parameters are chosen ONLY by inner CV on the outer training set (mean inner RMSE for
regression, mean inner macro-F1 for classification; ties keep the earlier grid entry), then the
winning configuration is refitted on the complete outer training set and applied to the test rows.
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from preprocessing import PREPROCESSING_ID, make_ml_pipeline

ML_REG = ("PLSR", "SVR_RBF", "RF", "ExtraTrees", "Ridge")
ML_CLF = ("SVM_RBF", "KNN", "RF", "ExtraTrees", "PLS_DA")
PLS_COMPONENTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
N_TREES = 300


def ml_methods(task):
    return ML_REG if task == "regression" else ML_CLF


class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS-DA: PLS2 regression on a train-only one-hot coding, arg-max decision."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        k = int(max(1, min(self.n_components, X.shape[1], X.shape[0] - 1)))
        self.pls_ = PLSRegression(n_components=k, scale=False).fit(X, Y)
        return self

    def decision_function(self, X):
        return np.asarray(self.pls_.predict(X)).reshape(len(X), -1)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# --------------------------------------------------------------------------------------
# inner folds (train-only)
# --------------------------------------------------------------------------------------
def make_inner_folds(y_train, task, groups=None, n_splits=3, seed=0):
    """Train-only inner partitions as tuples of positions relative to the training set."""
    n = len(y_train)
    if n < 2 * n_splits:
        n_splits = max(2, min(n_splits, n // 2))
    if groups is not None and len(set(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits)
        it = splitter.split(np.zeros(n), y_train, groups=list(groups))
    elif task == "classification":
        _, counts = np.unique(np.asarray(y_train).astype(str), return_counts=True)
        if counts.min() >= n_splits:
            it = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(n), y_train)
        else:
            it = KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(n))
    else:
        it = KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(n))
    return tuple((tuple(int(i) for i in tr), tuple(int(i) for i in va)) for tr, va in it)


# --------------------------------------------------------------------------------------
# candidate grids
# --------------------------------------------------------------------------------------
def candidates(method, task, n_fit_min, n_features, seed, jobs=1):
    """Yield (params, estimator-pipeline). ``n_fit_min`` = smallest inner-training size."""
    max_comp = max(1, min(n_fit_min - 1, n_features))
    if task == "regression":
        if method == "PLSR":
            for k in PLS_COMPONENTS:
                if k <= max_comp:
                    yield dict(n_components=k), make_ml_pipeline(PLSRegression(n_components=k, scale=False))
        elif method == "SVR_RBF":
            for c in (1.0, 10.0, 100.0, 1000.0):
                for gamma in ("scale", 1e-3, 1e-2):
                    for eps in (0.05, 0.1):
                        est = TransformedTargetRegressor(regressor=SVR(kernel="rbf", C=c, gamma=gamma, epsilon=eps),
                                                         transformer=StandardScaler())
                        yield dict(C=c, gamma=gamma, epsilon=eps, target_scaling="train-only"), make_ml_pipeline(est)
        elif method in ("RF", "ExtraTrees"):
            cls = RandomForestRegressor if method == "RF" else ExtraTreesRegressor
            for feats in ("sqrt", 0.33, 1.0):
                for leaf in (1, 3):
                    p = dict(n_estimators=N_TREES, max_features=feats, min_samples_leaf=leaf)
                    yield p, make_ml_pipeline(cls(**p, random_state=seed, n_jobs=jobs))
        elif method == "Ridge":
            for a in np.logspace(-3, 3, 13):
                yield dict(alpha=float(a)), make_ml_pipeline(Ridge(alpha=float(a)))
        else:
            raise ValueError(f"Unknown regression ML method {method}")
    else:
        if method == "SVM_RBF":
            for c in (0.1, 1.0, 10.0, 100.0, 1000.0):
                for gamma in ("scale", 1e-3, 1e-2):
                    yield dict(C=c, gamma=gamma), make_ml_pipeline(SVC(kernel="rbf", C=c, gamma=gamma))
        elif method == "KNN":
            for k in (1, 3, 5, 7, 9, 15):
                if k <= n_fit_min:
                    for w in ("uniform", "distance"):
                        yield dict(n_neighbors=k, weights=w), make_ml_pipeline(KNeighborsClassifier(n_neighbors=k, weights=w))
        elif method in ("RF", "ExtraTrees"):
            cls = RandomForestClassifier if method == "RF" else ExtraTreesClassifier
            for feats in ("sqrt", 0.33, 1.0):
                for leaf in (1, 3):
                    p = dict(n_estimators=N_TREES, max_features=feats, min_samples_leaf=leaf)
                    yield p, make_ml_pipeline(cls(**p, random_state=seed, n_jobs=jobs))
        elif method == "PLS_DA":
            for k in PLS_COMPONENTS:
                if k <= max_comp:
                    yield dict(n_components=k), make_ml_pipeline(PLSDA(n_components=k))
        else:
            raise ValueError(f"Unknown classification ML method {method}")


def _score(task, y_true, y_pred):
    if task == "regression":
        err = np.asarray(y_pred, float).reshape(-1) - np.asarray(y_true, float)
        if not np.isfinite(err).all():
            return math.inf
        return float(np.sqrt(np.mean(err ** 2)))
    return float(f1_score(np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str),
                          average="macro", zero_division=0))


def fit_predict_ml(method, task, x_train, y_train, x_test, inner, seed, jobs=1):
    """Inner-CV selection on the training set, refit on the full training set, predict test."""
    t0 = time.time()
    x_train = np.asarray(x_train, float)
    x_test = np.asarray(x_test, float)
    y_train = np.asarray(y_train, float) if task == "regression" else np.asarray(y_train).astype(str)
    if not inner:
        raise ValueError("Inner folds are required for train-only hyper-parameter selection")
    n_fit_min = min(len(tr) for tr, _ in inner)
    higher_better = task != "regression"
    scored = []
    for order, (params, est) in enumerate(candidates(method, task, n_fit_min, x_train.shape[1], seed, jobs)):
        fold_scores, error = [], None
        for tr, va in inner:
            tr, va = list(tr), list(va)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = clone(est).fit(x_train[tr], y_train[tr])
                    pred = model.predict(x_train[va])
                fold_scores.append(_score(task, y_train[va], np.asarray(pred).reshape(-1)))
            except Exception as exc:  # noqa: BLE001 -- a failing candidate is recorded, never silently used
                error = f"{type(exc).__name__}: {exc}"
                break
        if error is None and all(math.isfinite(s) for s in fold_scores):
            mean = float(np.mean(fold_scores))
        else:
            mean = -math.inf if higher_better else math.inf
        scored.append(dict(order=order, params=params, est=est, fold=fold_scores, mean=mean, error=error))
    if not scored:
        raise ValueError(f"No feasible candidates for {method}")
    valid = [s for s in scored if math.isfinite(s["mean"])]
    if not valid:
        raise ValueError(f"All candidates failed for {method}: {scored[0]['error']}")
    # best inner score wins; ties keep the earlier grid entry (deterministic)
    best = sorted(valid, key=lambda s: ((-s["mean"]) if higher_better else s["mean"], s["order"]))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = clone(best["est"]).fit(x_train, y_train)
        pred = np.asarray(final.predict(x_test)).reshape(-1)
    if task == "regression":
        pred = pred.astype(float)
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite test predictions from {method}")
        out = [float(v) for v in pred]
    else:
        out = [str(v) for v in pred]
    details = dict(selected=best["params"], selection_metric="inner_rmse" if task == "regression" else "inner_macro_f1",
                   inner_scores=[dict(params=s["params"], fold=s["fold"], mean=s["mean"] if math.isfinite(s["mean"]) else None,
                                      error=s["error"]) for s in scored],
                   n_candidates=len(scored), preprocessing=PREPROCESSING_ID, seconds=round(time.time() - t0, 3))
    return out, details
