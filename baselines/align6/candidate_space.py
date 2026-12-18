"""Deterministic spectral preprocessing, candidate pools, and leak-free CV evaluator
for SpecAgent 6-task split-aligned verification (FULL_V2_DIVERSE protocol).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR


class SpectralPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free spectral preprocessor. MSC reference and StandardScaler are fit on train only."""

    def __init__(self, method: str = "SNV", scale: bool = True):
        self.method = method
        self.scale = scale
        self._msc_ref_: Optional[np.ndarray] = None
        self._scaler_: Optional[StandardScaler] = None

    @staticmethod
    def _snv(X: np.ndarray) -> np.ndarray:
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        return (X - mu) / sd

    @staticmethod
    def _savgol(X: np.ndarray, window: int, polyorder: int, deriv: int) -> np.ndarray:
        p = X.shape[1]
        w = min(window, p if p % 2 == 1 else p - 1)
        if w <= polyorder:
            w = polyorder + 1 if (polyorder + 1) % 2 == 1 else polyorder + 2
        return savgol_filter(X, window_length=w, polyorder=polyorder, deriv=deriv, axis=1)

    def _apply_spectral(self, X: np.ndarray, fit_msc: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        m = self.method
        if m == "RAW":
            return X.copy()
        if m == "SNV":
            return self._snv(X)
        if m == "MSC":
            if fit_msc:
                self._msc_ref_ = X.mean(axis=0)
            ref = self._msc_ref_
            assert ref is not None
            out = np.empty_like(X)
            for i in range(X.shape[0]):
                slope, intercept = np.polyfit(ref, X[i], 1)
                if abs(slope) < 1e-12:
                    slope = 1.0
                out[i] = (X[i] - intercept) / slope
            return out
        if m.startswith("SG"):
            # Format: SG{deriv}_W{win}_P{poly} or SNV_SG{deriv}_W{win}_P{poly}
            parts = m.split("_")
            deriv = int(parts[0][2:])
            win = int(parts[1][1:])
            poly = int(parts[2][1:])
            return self._savgol(X, window=win, polyorder=poly, deriv=deriv)
        if m.startswith("SNV_SG"):
            sub = m[len("SNV_"):]
            parts = sub.split("_")
            deriv = int(parts[0][2:])
            win = int(parts[1][1:])
            poly = int(parts[2][1:])
            return self._savgol(self._snv(X), window=win, polyorder=poly, deriv=deriv)
        raise ValueError(f"Unknown preprocessing method: {m}")

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SpectralPreprocessor":
        Xt = self._apply_spectral(X, fit_msc=True)
        if self.scale:
            self._scaler_ = StandardScaler()
            self._scaler_.fit(Xt)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xt = self._apply_spectral(X, fit_msc=False)
        if self.scale and self._scaler_ is not None:
            Xt = self._scaler_.transform(Xt)
        return Xt


@dataclass(frozen=True)
class Candidate:
    cid: str
    preprocessing: str
    family: str
    params: Dict[str, Any]

    def summary_str(self) -> str:
        pstr = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.cid}: {self.preprocessing} + {self.family}({pstr})"


def build_candidate_pool(task: str, allow_derivatives: bool = True) -> List[Candidate]:
    """Build deterministic candidate pool for regression or classification."""
    if allow_derivatives:
        preprocs = [
            "RAW", "SNV", "MSC",
            "SG0_W11_P2", "SG0_W15_P2",
            "SG1_W11_P2", "SG1_W15_P2",
            "SG2_W11_P2", "SG2_W15_P2",
            "SNV_SG1_W11_P2",
        ]
    else:
        # Guardrail for non-uniform wavenumber grids (e.g., Olives cultivar)
        preprocs = ["RAW", "SNV", "MSC"]

    cands: List[Candidate] = []
    idx = 1

    if task == "regression":
        model_specs: List[Tuple[str, Dict[str, Any]]] = [
            ("PLSR", {"n_components": 4}),
            ("PLSR", {"n_components": 6}),
            ("PLSR", {"n_components": 8}),
            ("PLSR", {"n_components": 12}),
            ("PLSR", {"n_components": 16}),
            ("Ridge", {"alpha": 0.01}),
            ("Ridge", {"alpha": 0.1}),
            ("Ridge", {"alpha": 1.0}),
            ("Ridge", {"alpha": 10.0}),
            ("Ridge", {"alpha": 100.0}),
            ("SVR_RBF", {"C": 1.0, "epsilon": 0.05}),
            ("SVR_RBF", {"C": 10.0, "epsilon": 0.05}),
            ("SVR_RBF", {"C": 100.0, "epsilon": 0.01}),
            ("ExtraTrees", {"n_estimators": 200, "max_features": "sqrt"}),
            ("ExtraTrees", {"n_estimators": 200, "max_features": 0.5}),
            ("RF", {"n_estimators": 200, "max_features": "sqrt"}),
        ]
    elif task == "classification":
        model_specs = [
            ("LDA", {"solver": "lsqr", "shrinkage": "auto"}),
            ("LDA", {"solver": "svd"}),
            ("Logistic", {"C": 0.1}),
            ("Logistic", {"C": 1.0}),
            ("Logistic", {"C": 10.0}),
            ("Logistic", {"C": 100.0}),
            ("SVM_RBF", {"C": 1.0}),
            ("SVM_RBF", {"C": 10.0}),
            ("SVM_RBF", {"C": 100.0}),
            ("PLS_DA", {"n_components": 4}),
            ("PLS_DA", {"n_components": 8}),
            ("PLS_DA", {"n_components": 12}),
            ("ExtraTrees", {"n_estimators": 200, "max_features": "sqrt"}),
            ("RF", {"n_estimators": 200, "max_features": "sqrt"}),
        ]
    else:
        raise ValueError(f"Unsupported task: {task}")

    for pre in preprocs:
        for fam, params in model_specs:
            cands.append(Candidate(cid=f"C{idx:03d}", preprocessing=pre, family=fam, params=dict(params)))
            idx += 1
    return cands


class _PLSDAWrapper:
    """Deterministic multi-class PLS-DA using one-hot PLSRegression + argmax."""

    def __init__(self, n_components: int = 8):
        self.n_components = n_components
        self._le = LabelEncoder()
        self._pls: Optional[PLSRegression] = None
        self._n_classes = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PLSDAWrapper":
        y_enc = self._le.fit_transform(y)
        self._n_classes = len(self._le.classes_)
        Y_oh = np.eye(self._n_classes, dtype=np.float64)[y_enc]
        max_nc = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self._pls = PLSRegression(n_components=max_nc)
        self._pls.fit(X, Y_oh)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._pls is not None
        scores = self._pls.predict(X)
        idx = np.argmax(scores, axis=1)
        return self._le.inverse_transform(idx)


def _make_estimator(cand: Candidate, task: str, n_train: int, n_features: int, seed: int = 42):
    fam = cand.family
    p = cand.params
    if task == "regression":
        if fam == "PLSR":
            nc = max(1, min(int(p["n_components"]), n_train - 2, n_features))
            return PLSRegression(n_components=nc)
        if fam == "Ridge":
            return Ridge(alpha=float(p["alpha"]))
        if fam == "SVR_RBF":
            return SVR(kernel="rbf", C=float(p["C"]), epsilon=float(p.get("epsilon", 0.05)))
        if fam == "ExtraTrees":
            return ExtraTreesRegressor(
                n_estimators=int(p["n_estimators"]),
                max_features=p["max_features"],
                random_state=seed,
                n_jobs=-1,
            )
        if fam == "RF":
            return RandomForestRegressor(
                n_estimators=int(p["n_estimators"]),
                max_features=p["max_features"],
                random_state=seed,
                n_jobs=-1,
            )
    else:
        if fam == "LDA":
            if p.get("solver") == "svd":
                return LinearDiscriminantAnalysis(solver="svd")
            return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p.get("shrinkage", "auto"))
        if fam == "Logistic":
            return LogisticRegression(C=float(p["C"]), max_iter=2000, random_state=seed)
        if fam == "SVM_RBF":
            return SVC(kernel="rbf", C=float(p["C"]))
        if fam == "PLS_DA":
            return _PLSDAWrapper(n_components=int(p["n_components"]))
        if fam == "ExtraTrees":
            return ExtraTreesClassifier(
                n_estimators=int(p["n_estimators"]),
                max_features=p["max_features"],
                random_state=seed,
                n_jobs=-1,
            )
        if fam == "RF":
            return RandomForestClassifier(
                n_estimators=int(p["n_estimators"]),
                max_features=p["max_features"],
                random_state=seed,
                n_jobs=-1,
            )
    raise ValueError(f"Unsupported estimator: {task} / {fam}")


def evaluate_candidate_inner_cv(
    cand: Candidate,
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    task: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate one candidate strictly inside train-only inner CV folds."""
    oof_pred = np.empty(len(y_train), dtype=object if task == "classification" else np.float64)
    seen = np.zeros(len(y_train), dtype=bool)
    fold_primary: List[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, va_idx in inner_splits:
            prep = SpectralPreprocessor(method=cand.preprocessing, scale=True)
            X_tr = prep.fit_transform(X_train[tr_idx])
            X_va = prep.transform(X_train[va_idx])
            est = _make_estimator(cand, task, len(tr_idx), X_tr.shape[1], seed=seed)
            est.fit(X_tr, y_train[tr_idx])
            pred = est.predict(X_va)
            if task == "regression":
                pred = np.asarray(pred, dtype=np.float64).ravel()
                oof_pred[va_idx] = pred
                fold_primary.append(float(np.sqrt(mean_squared_error(y_train[va_idx], pred))))
            else:
                oof_pred[va_idx] = pred
                fold_primary.append(float(f1_score(y_train[va_idx], pred, average="macro", zero_division=0)))
            seen[va_idx] = True

    if not np.all(seen):
        # Compute metrics on covered validation indices
        idx = np.where(seen)[0]
        yt = y_train[idx]
        yp = oof_pred[idx]
    else:
        yt = y_train
        yp = oof_pred

    if task == "regression":
        yp_f = np.asarray(yp, dtype=np.float64)
        yt_f = np.asarray(yt, dtype=np.float64)
        rmse = float(np.sqrt(mean_squared_error(yt_f, yp_f)))
        mae = float(mean_absolute_error(yt_f, yp_f))
        r2 = float(r2_score(yt_f, yp_f))
        return {
            "cid": cand.cid,
            "preprocessing": cand.preprocessing,
            "family": cand.family,
            "params": cand.params,
            "primary_metric": rmse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "fold_primary_mean": float(np.mean(fold_primary)),
            "fold_primary_sd": float(np.std(fold_primary, ddof=1)) if len(fold_primary) > 1 else 0.0,
        }
    else:
        acc = float(accuracy_score(yt, yp))
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        bacc = float(balanced_accuracy_score(yt, yp))
        return {
            "cid": cand.cid,
            "preprocessing": cand.preprocessing,
            "family": cand.family,
            "params": cand.params,
            "primary_metric": mf1,
            "accuracy": acc,
            "macro_f1": mf1,
            "balanced_accuracy": bacc,
            "fold_primary_mean": float(np.mean(fold_primary)),
            "fold_primary_sd": float(np.std(fold_primary, ddof=1)) if len(fold_primary) > 1 else 0.0,
        }


def fit_and_predict_outer(
    cand: Candidate,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    task: str,
    seed: int = 42,
) -> np.ndarray:
    """Fit selected winning candidate on full outer training split and predict frozen outer test split."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prep = SpectralPreprocessor(method=cand.preprocessing, scale=True)
        X_tr = prep.fit_transform(X_train)
        X_te = prep.transform(X_test)
        est = _make_estimator(cand, task, len(y_train), X_tr.shape[1], seed=seed)
        est.fit(X_tr, y_train)
        pred = est.predict(X_te)
        if task == "regression":
            return np.asarray(pred, dtype=np.float64).ravel()
        return np.asarray(pred)
