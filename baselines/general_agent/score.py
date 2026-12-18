"""Scoring for the general-agent baseline, matching unified v3 / ClsSuite conventions."""
from __future__ import annotations

import json
import pathlib
import re
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

ROOT = pathlib.Path(r"C:\Yang\光谱")
PKG = ROOT / "specagent_unified_baselines_v3"
BASE = ROOT / "GENERAL_AGENT_BASELINE_V1"


def reg_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    return dict(RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                MAE=float(mean_absolute_error(y_true, y_pred)),
                R2=float(r2_score(y_true, y_pred)))


def cls_metrics(y_true, y_pred):
    return dict(Accuracy=float(accuracy_score(y_true, y_pred)),
                Macro_F1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                Balanced_Acc=float(balanced_accuracy_score(y_true, y_pred)))


def self_check() -> None:
    # 1) unified baseline PLSR on Corn M5 == 0.15454
    man = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    import sys
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(PKG / "specagent_cls_suite"))
    import data_loaders as dl
    import dataset_registry as reg
    entry = man["blocks"]["A"]["corn_m5_moisture"]
    spec = next(dict(d) for d in reg.DATASETS if d["key"] == "corn_m5_moisture")
    spec["data_file"] = entry["data_file"]
    ds = dl.load_dataset(spec, entry["data_file"])
    idx = {s: i for i, s in enumerate(ds.ids)}
    by_rep = {}
    for p in sorted((ROOT / "baseline_outputs_v3_unified" / "checkpoints" / "A" / "corn_m5_moisture" / "PLSR").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        m = re.search(r"r(\d+)f", str(d.get("case", "")))
        rep = int(m.group(1)) if m else 0
        yt, yp = by_rep.setdefault(rep, ([], []))
        for sid, pred in zip(d["test_ids"], d["predictions"]):
            yt.append(float(ds.y[idx[sid]])); yp.append(float(pred))
    per_rep = [reg_metrics(yt, yp)["RMSE"] for yt, yp in by_rep.values()]
    rmse = float(np.mean(per_rep))
    print("self-check PLSR Corn M5 RMSE (mean over repeats)", rmse)
    if abs(rmse - 0.15454) > 1e-5:
        raise RuntimeError(f"scoring self-check failed: PLSR corn RMSE {rmse} != 0.15454")
    # 2) ClsSuite PLS-DA Cordoba == 100%
    con = sqlite3.connect((PKG / "specagent_cls_suite_outputs" / "cls_suite_state.sqlite").as_uri() + "?mode=ro", uri=True)
    cases = json.loads((PKG / "specagent_cls_suite_outputs" / "cordoba_468_5x3_frozen_splits.json").read_text(encoding="utf-8"))
    import run_cls_suite as rcs
    man2 = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    X, y, sids = rcs._load_dataset_via_v3(PKG, man2, "cordoba_grain")
    idx = {s: i for i, s in enumerate(sids)}
    accs = []
    for case in cases:
        row = con.execute("select preds_json from runs where exp='cordoba_468' and category='ML' and method='PLS_DA' and case_key=?", (case["key"],)).fetchone()
        yt, yp = [], []
        for sid, pred in zip(case["test"], json.loads(row[0])):
            yt.append(str(y[idx[sid]])); yp.append(str(pred))
        accs.append(cls_metrics(yt, yp)["Accuracy"])
    con.close()
    acc = float(np.mean(accs))
    print("self-check PLS_DA Cordoba accuracy", acc)
    if abs(acc - 1.0) > 1e-12:
        raise RuntimeError(f"scoring self-check failed: PLS_DA cordoba accuracy {acc} != 1.0")
    print("SELF-CHECK OK")


if __name__ == "__main__":
    self_check()
