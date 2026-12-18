"""Sequential ML timing on the Córdoba 468 classification frozen splits.

Same code/grid as specagent_cls_suite (ML_BASELINE_GRIDS; RF/ExtraTrees = 200 trees),
ml_workers=1 / n_jobs=1, one method x fold at a time, timing the full inner-CV grid
search + refit + prediction. Predictions are checked against the archived run.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sqlite3
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score

PKG = pathlib.Path(r"C:\Yang\光谱\specagent_unified_baselines_v3")
CLS = PKG / "specagent_cls_suite"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(CLS))

import cls_space  # noqa: E402
import run_cls_suite as rcs  # noqa: E402

OUT = PKG / "cordoba468_ml_timing"
METHODS = ["PLS_DA", "SVM_RBF", "KNN", "RF", "ExtraTrees"]

# Force n_jobs=1 for the forest baselines (predictions are deterministic and identical).
_orig_make_clf = cls_space._make_clf


def _make_clf_njobs1(family, params, seed=42):
    clf = _orig_make_clf(family, params, seed)
    if family in ("RF", "ExtraTrees"):
        clf.set_params(n_jobs=1)
    return clf


cls_space._make_clf = _make_clf_njobs1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PKG / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    X, y, sids = rcs._load_dataset_via_v3(PKG, manifest, "cordoba_grain")
    cases = json.loads((PKG / "specagent_cls_suite_outputs" / "cordoba_468_5x3_frozen_splits.json").read_text(encoding="utf-8"))
    id_to_idx = {s: i for i, s in enumerate(sids)}
    # archived predictions and metrics
    con = sqlite3.connect((PKG / "specagent_cls_suite_outputs" / "cls_suite_state.sqlite").as_uri() + "?mode=ro", uri=True)
    archived = {}
    for method, preds_json in con.execute(
        "select method, preds_json from runs where exp='cordoba_468' and category='ML'"
    ):
        archived.setdefault(method, {})
        # one row per (case,method): need case key too
    con.close()
    con = sqlite3.connect((PKG / "specagent_cls_suite_outputs" / "cls_suite_state.sqlite").as_uri() + "?mode=ro", uri=True)
    for case_key, method, preds_json in con.execute(
        "select case_key, method, preds_json from runs where exp='cordoba_468' and category='ML'"
    ):
        archived.setdefault(method, {})[case_key] = json.loads(preds_json)
    con.close()
    per_fold_arch = {}
    with (PKG / "specagent_cls_suite_outputs" / "Cordoba468_PerFold.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["Category"] == "ML":
                per_fold_arch[(r["Method"], r["Case"])] = float(r["Accuracy"])
            elif r["Category"] == "Agent":
                pass

    rows = []
    for method in METHODS:
        for case in cases:
            ck = case["key"]
            tr = np.array([id_to_idx[s] for s in case["train"]], dtype=int)
            te = np.array([id_to_idx[s] for s in case["test"]], dtype=int)
            X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
            inner = cls_space.make_inner_stratified_splits(y_tr, n_splits=3, seed=int(case["seed"]))
            t0 = time.perf_counter()
            pred, params = cls_space.run_ml_baseline_fold(method, X_tr, y_tr, X_te, inner, seed=int(case["seed"]))
            sec = time.perf_counter() - t0
            acc = float(accuracy_score(y_te, pred))
            ref = archived.get(method, {}).get(ck)
            if ref is None:
                raise RuntimeError(f"missing archived predictions for {method}/{ck}")
            if [str(v) for v in pred] != [str(v) for v in ref]:
                bad = [(i, a, b) for i, (a, b) in enumerate(zip(pred, ref)) if str(a) != str(b)][:5]
                raise RuntimeError(f"PREDICTION MISMATCH {method}/{ck}: {bad}")
            ref_acc = per_fold_arch.get((method, ck))
            if ref_acc is None or abs(ref_acc - acc) > 1e-12:
                raise RuntimeError(f"ACCURACY MISMATCH {method}/{ck}: got {acc}, archived {ref_acc}")
            rows.append(dict(Method=method, Fold=ck, Seconds=round(sec, 6), Accuracy=acc,
                             N_train=int(len(y_tr)), N_test=int(len(y_te))))
            print(f"  {method:10s} {ck}: {sec:8.3f}s acc={acc:.4f} OK")

    with (OUT / "Cordoba468_ML_Sequential_Timing.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Method", "Fold", "Seconds", "Accuracy", "N_train", "N_test"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    summary = []
    for method in METHODS:
        rs = [r for r in rows if r["Method"] == method]
        summary.append(dict(Method=method, N_folds=len(rs),
                            Total_seconds=round(sum(r["Seconds"] for r in rs), 6),
                            Mean_seconds=round(sum(r["Seconds"] for r in rs) / len(rs), 6),
                            Mean_accuracy=round(float(np.mean([r["Accuracy"] for r in rs])), 8)))
    with (OUT / "Cordoba468_ML_Sequential_Timing_Summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Method", "N_folds", "Total_seconds", "Mean_seconds", "Mean_accuracy"])
        w.writeheader()
        for r in summary:
            w.writerow(r)
    print("summary")
    for r in summary:
        print(" ", r)
    print("ALL ARCHIVE PREDICTIONS/ACCURACIES MATCH")


if __name__ == "__main__":
    main()
