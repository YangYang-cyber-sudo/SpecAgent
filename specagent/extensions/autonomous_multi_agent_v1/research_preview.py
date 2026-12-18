"""Restricted label-free preview: exact pinned training records only."""
import numpy as np
from .shadow_models import predict_shadow

def predict(target, X, axis, sample_id, target_archive, protein_archive, *, instrument=None, axis_unit=None):
    from webapp.corn_applicability import training_spectra
    from .shadow_models import _input
    try:
        if instrument != "M5" or axis_unit != "nm":
            raise ValueError("INSTRUMENT_OR_AXIS_UNIT_UNVERIFIED")
        X, axis = _input(X, axis)
        reference, ids = training_spectra()
        if sample_id not in ids or not np.array_equal(X[0], reference[ids.index(sample_id)]):
            return {"target":target, "status":"ABSTAIN", "scope":"RESEARCH_PREVIEW_UNVALIDATED", "reason":"INPUT_IDENTITY_OR_REPRESENTATION_UNVERIFIED", "model_predict_called":False, "modeler_allowed":False, "ood":{"status":"NOT_RUN"}}
        result = predict_shadow(target, X, axis, target_archive, protein_archive, allow_shadow=True, sample_id=sample_id)
        result["scope"]="RESEARCH_PREVIEW_UNVALIDATED"
        result["preview_limitation"]="Exact training replay only; unit, input representation and output range unverified; not formal quantitation or independent validation."
        return result
    except Exception as exc:
        return {"target":target, "status":"ABSTAIN", "scope":"RESEARCH_PREVIEW_UNVALIDATED", "reason":"PREVIEW_CHECK_FAILED", "error_class":type(exc).__name__, "model_predict_called":False, "modeler_allowed":False, "ood":{"status":"NOT_RUN"}}
