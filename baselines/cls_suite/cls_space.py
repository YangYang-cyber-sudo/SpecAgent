"""Deterministic spectral preprocessing, classification candidate pool,
and leak-free 5 ML classification baselines for Olives LC & Córdoba 468.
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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


class SpectralPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free spectral preprocessor. MSC reference and StandardScaler fit on train only."""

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
            parts = m.split("_")
            return self._savgol(X, window=int(parts[1][1:]), polyorder=int(parts[2][1:]), deriv=int(parts[0][2:]))
        if m.startswith("SNV_SG"):
            parts = m[len("SNV_"):].split("_")
            return self._savgol(self._snv(X), window=int(parts[1][1:]), polyorder=int(parts[2][1:]), deriv=int(parts[0][2:]))
        raise ValueError(f"Unknown preprocessing: {m}")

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


class PLSDAClassifier:
    """Deterministic multi-class PLS-DA via one-hot PLSRegression + argmax."""

    def __init__(self, n_components: int = 8):
        self.n_components = n_components
        self._le = LabelEncoder()
        self._pls: Optional[PLSRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDAClassifier":
        y_enc = self._le.fit_transform(y)
        Y_oh = np.eye(len(self._le.classes_), dtype=np.float64)[y_enc]
        nc = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self._pls = PLSRegression(n_components=nc)
        self._pls.fit(X, Y_oh)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._pls is not None
        idx = np.argmax(self._pls.predict(X), axis=1)
        return self._le.inverse_transform(idx)


@dataclass(frozen=True)
class Candidate:
    cid: str
    preprocessing: str
    family: str
    params: Dict[str, Any]

    def summary_str(self) -> str:
        pstr = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.cid}: {self.preprocessing} + {self.family}({pstr})"


def build_classification_pool(allow_derivatives: bool = True) -> List[Candidate]:
    preprocs = ["RAW", "SNV", "MSC", "SG0_W11_P2", "SG1_W11_P2", "SG2_W11_P2", "SNV_SG1_W11_P2"] if allow_derivatives else ["RAW", "SNV", "MSC"]
    specs: List[Tuple[str, Dict[str, Any]]] = [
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
    cands: List[Candidate] = []
    idx = 1
    for pre in preprocs:
        for fam, params in specs:
            cands.append(Candidate(cid=f"C{idx:03d}", preprocessing=pre, family=fam, params=dict(params)))
            idx += 1
    return cands


def _make_clf(family: str, params: Dict[str, Any], seed: int = 42):
    if family == "LDA":
        if params.get("solver") == "svd":
            return LinearDiscriminantAnalysis(solver="svd")
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=params.get("shrinkage", "auto"))
    if family == "Logistic":
        return LogisticRegression(C=float(params["C"]), max_iter=2000, random_state=seed)
    if family == "SVM_RBF":
        return SVC(kernel="rbf", C=float(params["C"]), gamma=params.get("gamma", "scale"))
    if family == "KNN":
        return KNeighborsClassifier(n_neighbors=int(params["n_neighbors"]), weights=params.get("weights", "distance"))
    if family == "PLS_DA":
        return PLSDAClassifier(n_components=int(params["n_components"]))
    if family == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=int(params["n_estimators"]), max_features=params.get("max_features", "sqrt"), random_state=seed, n_jobs=-1)
    if family == "RF":
        return RandomForestClassifier(n_estimators=int(params["n_estimators"]), max_features=params.get("max_features", "sqrt"), random_state=seed, n_jobs=-1)
    raise ValueError(f"Unknown classifier family: {family}")


def compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def make_inner_stratified_splits(y_train: np.ndarray, n_splits: int = 3, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    _, counts = np.unique(y_train, return_counts=True)
    k = max(2, min(n_splits, int(counts.min())))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in cv.split(np.zeros(len(y_train)), y_train)]


def evaluate_candidate_inner_cv(
    cand: Candidate,
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Dict[str, Any]:
    oof = np.empty(len(y_train), dtype=object)
    fold_f1: List[float] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, va_idx in inner_splits:
            prep = SpectralPreprocessor(method=cand.preprocessing, scale=True)
            X_tr = prep.fit_transform(X_train[tr_idx])
            X_va = prep.transform(X_train[va_idx])
            clf = _make_clf(cand.family, cand.params, seed=seed)
            clf.fit(X_tr, y_train[tr_idx])
            pred = clf.predict(X_va)
            oof[va_idx] = pred
            fold_f1.append(float(f1_score(y_train[va_idx], pred, average="macro", zero_division=0)))
    m = compute_cls_metrics(y_train, oof)
    return {
        "cid": cand.cid,
        "preprocessing": cand.preprocessing,
        "family": cand.family,
        "params": cand.params,
        "primary_metric": m["Macro_F1"],
        "accuracy": m["Accuracy"],
        "macro_f1": m["Macro_F1"],
        "balanced_accuracy": m["Balanced_Accuracy"],
        "fold_primary_mean": float(np.mean(fold_f1)),
        "fold_primary_sd": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
    }


def fit_and_predict_outer(
    cand: Candidate,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prep = SpectralPreprocessor(method=cand.preprocessing, scale=True)
        X_tr = prep.fit_transform(X_train)
        X_te = prep.transform(X_test)
        clf = _make_clf(cand.family, cand.params, seed=seed)
        clf.fit(X_tr, y_train)
        return np.asarray(clf.predict(X_te))


# --- 5 Unified ML Classification Baselines (Fixed SNV + train-only StandardScaler + 3-fold inner CV) ---
ML_BASELINE_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "SVM_RBF": [{"C": c, "gamma": g} for c in [0.1, 1.0, 10.0, 100.0] for g in ["scale", "auto"]],
    "KNN": [{"n_neighbors": k, "weights": w} for k in [1, 3, 5, 7, 9] for w in ["uniform", "distance"]],
    "RF": [{"n_estimators": 200, "max_features": mf} for mf in ["sqrt", 0.3, 0.5]],
    "ExtraTrees": [{"n_estimators": 200, "max_features": mf} for mf in ["sqrt", 0.3, 0.5]],
    "PLS_DA": [{"n_components": nc} for nc in [2, 4, 6, 8, 10, 12, 16]],
}


def run_ml_baseline_fold(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    grid = ML_BASELINE_GRIDS[method]
    best_score = -1.0
    best_params = grid[0]
    min_tr = min(len(tr) for tr, _ in inner_splits)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for params in grid:
            p_eff = dict(params)
            if method == "KNN":
                p_eff["n_neighbors"] = max(1, min(int(p_eff["n_neighbors"]), min_tr))
            oof = np.empty(len(y_train), dtype=object)
            for tr_idx, va_idx in inner_splits:
                prep = SpectralPreprocessor(method="SNV", scale=True)
                X_tr = prep.fit_transform(X_train[tr_idx])
                X_va = prep.transform(X_train[va_idx])
                clf = _make_clf(method, p_eff, seed=seed)
                clf.fit(X_tr, y_train[tr_idx])
                oof[va_idx] = clf.predict(X_va)
            score = float(f1_score(y_train, oof, average="macro", zero_division=0))
            if score > best_score:
                best_score = score
                best_params = p_eff

        prep = SpectralPreprocessor(method="SNV", scale=True)
        X_tr = prep.fit_transform(X_train)
        X_te = prep.transform(X_test)
        clf = _make_clf(method, best_params, seed=seed)
        clf.fit(X_tr, y_train)
        pred = np.asarray(clf.predict(X_te))
    return pred, best_params
