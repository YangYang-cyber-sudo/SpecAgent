"""Fixed, unified preprocessing for ALL ML and DL baselines: SNV + train-only StandardScaler.

Contract (enforced by construction):
  * SNV is a per-spectrum (row-wise) transform -> it has no fitted state and cannot leak.
  * StandardScaler is fitted ONLY on the training rows passed to ``fit`` (outer training set
    for the final model, inner-training subset during inner CV / early stopping).
  * Hyper-parameters are selected only by inner CV on the training set (see models_ml / models_dl).
  * Test spectra are only ever passed to ``transform``.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PREPROCESSING_ID = "SNV + StandardScaler (fit on training rows only)"


def snv(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"SNV expects a 2-D matrix, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("SNV requires finite spectra (NaN/Inf found)")
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)  # a constant spectrum maps to zeros instead of NaN
    return (x - mu) / sd


class SNV(BaseEstimator, TransformerMixin):
    """Stateless row-wise Standard Normal Variate (sklearn compatible)."""

    def fit(self, X, y=None):  # noqa: D401  (stateless)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return snv(X)


class FixedPreprocessor:
    """SNV followed by a StandardScaler that is fitted on the given training rows only."""

    def __init__(self):
        self.scaler = None
        self.n_fit = None

    def fit(self, x_train):
        z = snv(x_train)
        self.scaler = StandardScaler().fit(z)
        self.n_fit = len(z)
        return self

    def transform(self, x):
        if self.scaler is None:
            raise RuntimeError("FixedPreprocessor used before fit (train-only fit required)")
        return self.scaler.transform(snv(x))

    def fit_transform(self, x_train):
        return self.fit(x_train).transform(x_train)


def make_ml_pipeline(estimator):
    """Every ML candidate is wrapped so that the scaler is re-fitted inside each (inner) fold."""
    return Pipeline([("snv", SNV()), ("scaler", StandardScaler()), ("model", estimator)])


def assert_disjoint(train_ids, test_ids, what="train/test"):
    tr, te = set(map(str, train_ids)), set(map(str, test_ids))
    if len(te) != len(list(test_ids)):
        raise ValueError(f"Duplicate test IDs in {what}")
    overlap = tr & te
    if overlap:
        raise ValueError(f"Leakage: {len(overlap)} IDs shared by {what}, e.g. {sorted(overlap)[:3]}")
