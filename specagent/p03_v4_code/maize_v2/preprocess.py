"""Traceable spectral preprocessing for the Córdoba maize external set.

Every transform returns a NEW array plus a record; the raw array is never modified.
Two candidate representation pipelines are supported and must be chosen by a
preregistered, label-free rule (see PREREGISTRATION.md §2):

    REPR_AS_STORED   : stored values are already absorbance-like  -> A = stored
    REPR_FROM_R      : stored values are raw reflectance          -> A = log10(1/R)

No transform here is fitted on validation/test data: SG is a fixed convolution,
SNV is per-spectrum, MSC reference is fitted on the TRAIN matrix only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import savgol_filter

# Fixed, preregistered SG settings (never tuned on test data).
SG_WINDOW = 11
SG_POLY = 3
SG_DERIV = 0

REPRESENTATIONS = ("REPR_AS_STORED", "REPR_FROM_R")
PREPROCESSINGS = ("A_SNV", "A_SG", "A_SG_SNV", "A_MSC")


@dataclass(frozen=True)
class Step:
    """One auditable transformation step."""
    name: str
    params: dict
    fitted_on: str  # "NONE" (deterministic) or "TRAIN"

    def as_dict(self) -> dict:
        return asdict(self)


def _as_float(X: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("EXPECT_2D_MATRIX")
    if not np.isfinite(A).all():
        raise ValueError("NONFINITE_SPECTRA")
    return A


def to_absorbance_like(X: np.ndarray, representation: str) -> tuple[np.ndarray, list[Step]]:
    """Map stored values into the absorbance-like space used by the frozen models.

    REPR_AS_STORED keeps the values unchanged (no second log is applied).
    REPR_FROM_R applies log10(1/R) with a positivity guard.
    """
    A = _as_float(X)
    if representation not in REPRESENTATIONS:
        raise ValueError("UNKNOWN_REPRESENTATION")
    if representation == "REPR_AS_STORED":
        return A.copy(), [Step("IDENTITY_ASSUME_ABSORBANCE_LIKE", {}, "NONE")]
    if np.any(A <= 0):
        raise ValueError("LOG_UNSAFE_VALUES: reflectance must be strictly positive")
    if np.any(A > 1.5):
        raise ValueError("LOG_UNSAFE_RANGE: values look unlike reflectance")
    return np.log10(1.0 / A), [Step("LOG10_ONE_OVER_R", {}, "NONE")]


def sg(X: np.ndarray) -> tuple[np.ndarray, list[Step]]:
    A = _as_float(X)
    return savgol_filter(A, SG_WINDOW, SG_POLY, deriv=SG_DERIV, axis=1, mode="interp"), [
        Step("SAVGOL", {"window": SG_WINDOW, "polyorder": SG_POLY, "deriv": SG_DERIV}, "NONE")]


def snv(X: np.ndarray) -> tuple[np.ndarray, list[Step]]:
    A = _as_float(X)
    sd = A.std(axis=1, ddof=1, keepdims=True)
    if np.any(sd <= 0):
        raise ValueError("SNV_CONSTANT_SPECTRUM")
    return (A - A.mean(axis=1, keepdims=True)) / sd, [Step("SNV", {}, "NONE")]


def msc(X: np.ndarray, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[Step]]:
    """MSC with the reference fitted on TRAIN only; returns corrected X and the reference."""
    A = _as_float(X)
    ref = A.mean(axis=0) if reference is None else np.asarray(reference, float)
    if ref.shape != A.shape[1:]:
        raise ValueError("MSC_REFERENCE_SHAPE")
    out = np.empty_like(A)
    for i, row in enumerate(A):
        slope, offset = np.polyfit(ref, row, 1)
        if slope == 0:
            raise ValueError("MSC_DEGENERATE_SLOPE")
        out[i] = (row - offset) / slope
    return out, ref, [Step("MSC", {"reference": "TRAIN_MEAN"}, "TRAIN")]


def build(X: np.ndarray, representation: str, preprocessing: str,
          msc_reference: np.ndarray | None = None) -> dict:
    """Apply one preregistered pipeline and return data + full provenance."""
    if preprocessing not in PREPROCESSINGS:
        raise ValueError("UNKNOWN_PREPROCESSING")
    steps: list[Step] = []
    A, s = to_absorbance_like(X, representation)
    steps += s
    ref = msc_reference
    if preprocessing == "A_SNV":
        A, s = snv(A); steps += s
    elif preprocessing == "A_SG":
        A, s = sg(A); steps += s
    elif preprocessing == "A_SG_SNV":
        A, s = sg(A); steps += s
        A, s = snv(A); steps += s
    elif preprocessing == "A_MSC":
        A, ref, s = msc(A, ref); steps += s
    return {"X": A, "steps": [x.as_dict() for x in steps],
            "representation": representation, "preprocessing": preprocessing,
            "msc_reference": None if ref is None else np.asarray(ref).tolist(),
            "fitted_on_train_only": all(x.fitted_on != "TEST" for x in steps)}


def describe() -> dict:
    """Static description used by the plan and the run log."""
    return {"sg": {"window": SG_WINDOW, "polyorder": SG_POLY, "deriv": SG_DERIV},
            "representations": list(REPRESENTATIONS),
            "preprocessings": list(PREPROCESSINGS),
            "msc_reference": "TRAIN_MEAN_ONLY",
            "note": "deterministic transforms carry no fitted state; MSC reference is TRAIN-only"}
