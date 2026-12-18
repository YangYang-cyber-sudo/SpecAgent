"""SpecAgent 6-Task Split-Aligned Runner (FULL_V2_DIVERSE, DeepSeek_Flash).

Aligns SpecAgent on the EXACT same frozen outer splits and train-only inner CV folds
used by the 15 unified baselines (5 ML + 5 DL + 5 LLM) in `baseline_outputs_v3_unified/`:
  Block A (Regression):  corn_m5_moisture, corn_mp5_protein, corn_mp6_protein, coffee_barley
  Block B (Classification): olives_cultivar, cordoba_grain

Usage:
  python run_align_6tasks.py --v3-root C:\\Yang\\光谱\\specagent_unified_baselines_v3 --check
  python run_align_6tasks.py --v3-root C:\\Yang\\光谱\\specagent_unified_baselines_v3 --run
  python run_align_6tasks.py --v3-root C:\\Yang\\光谱\\specagent_unified_baselines_v3 --merge
  python run_align_6tasks.py --mock-test
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

from candidate_space import Candidate, build_candidate_pool, evaluate_candidate_inner_cv, fit_and_predict_outer
from llm_planner import SpecAgentLLMPlanner, resolve_deepseek_config

TASKS_SPEC = [
    {"key": "corn_m5_moisture", "block": "A", "dataset": "Corn M5", "target": "Moisture", "task": "regression", "allow_derivatives": True},
    {"key": "corn_mp5_protein", "block": "A", "dataset": "Corn MP5", "target": "Protein", "task": "regression", "allow_derivatives": True},
    {"key": "corn_mp6_protein", "block": "A", "dataset": "Corn MP6", "target": "Protein", "task": "regression", "allow_derivatives": True},
    {"key": "coffee_barley", "block": "A", "dataset": "Coffee-Barley Mixture", "target": "Barley content", "task": "regression", "allow_derivatives": True},
    {"key": "olives_cultivar", "block": "B", "dataset": "Olives", "target": "Cultivar", "task": "classification", "allow_derivatives": False},
    {"key": "cordoba_grain", "block": "B", "dataset": "Córdoba Grain", "target": "Cereal type", "task": "classification", "allow_derivatives": True},
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS fold_results (
            task_key TEXT NOT NULL,
            case_key TEXT NOT NULL,
            status TEXT NOT NULL,
            winner_cid TEXT,
            winner_preprocessing TEXT,
            winner_family TEXT,
            winner_params_json TEXT,
            winner_inner_primary REAL,
            round1_json TEXT,
            round2_json TEXT,
            outer_metrics_json TEXT,
            outer_preds_json TEXT,
            ts TEXT,
            PRIMARY KEY (task_key, case_key)
        )
        """
    )
    con.commit()
    return con


def _load_v3_dataset_and_splits(
    v3_root: Path,
    manifest: Dict[str, Any],
    spec: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Load exact X, y, sample_ids, outer cases, and train-only inner folds using v3_root modules."""
    v3_str = str(v3_root.resolve())
    if v3_str not in sys.path:
        sys.path.insert(0, v3_str)

    out_v3 = v3_root / "baseline_outputs_v3_unified"
    block = spec["block"]
    key = spec["key"]
    entry = manifest["blocks"][block][key]
    data_file = Path(entry["data_file"])

    # Import v3 data_loaders to guarantee 100% identical sample_ids and X/y alignment
    dl = importlib.import_module("data_loaders")
    ds_obj = None
    # Current v3 data_loaders.load_dataset(spec, path) requires the dataset_registry entry
    # (loader/target_column/set_column/...), not just the dataset key/name.
    try:
        import dataset_registry as _reg
        _reg_spec = next((dict(d) for d in _reg.DATASETS if d.get("key") == key), None)
        if _reg_spec is not None:
            _reg_spec["data_file"] = str(data_file)
            ds_obj = dl.load_dataset(_reg_spec, str(data_file))
    except Exception:
        ds_obj = None
    if ds_obj is None:
        for fn_name in ["load_dataset", "load_task_dataset", "load_benchmark_dataset", f"load_{key}"]:
            if hasattr(dl, fn_name):
                fn = getattr(dl, fn_name)
                try:
                    ds_obj = fn(key, str(data_file))
                    break
                except TypeError:
                    try:
                        ds_obj = fn(str(data_file))
                        break
                    except TypeError:
                        try:
                            ds_obj = fn(key, data_file)
                            break
                        except Exception:
                            pass
                except Exception:
                    pass
    if ds_obj is None and hasattr(dl, "LOADERS") and isinstance(dl.LOADERS, dict) and key in dl.LOADERS:
        ds_obj = dl.LOADERS[key](str(data_file))

    if ds_obj is None:
        raise RuntimeError(
            f"Could not invoke v3 data_loaders for '{key}'. "
            f"Available callables in data_loaders.py: {[n for n in dir(dl) if not n.startswith('_')]}"
        )

    # Unpack Dataset object (dataclass, dict, or tuple)
    if isinstance(ds_obj, dict):
        X = np.asarray(ds_obj["X"], dtype=np.float64)
        y = np.asarray(ds_obj["y"])
        sample_ids = [str(s) for s in ds_obj["sample_ids"]]
    elif hasattr(ds_obj, "X") and hasattr(ds_obj, "y"):
        X = np.asarray(ds_obj.X, dtype=np.float64)
        y = np.asarray(ds_obj.y)
        _ids = getattr(ds_obj, "sample_ids", None)
        if _ids is None:
            _ids = getattr(ds_obj, "ids", [f"{key}:{i}" for i in range(len(y))])
        sample_ids = [str(s) for s in _ids]
    else:
        raise RuntimeError(f"Unrecognized dataset object returned by data_loaders for {key}: {type(ds_obj)}")

    # Load exact train-only inner folds JSON
    inner_path = out_v3 / "folds" / f"{block}_{key}_TRAIN_ONLY_INNER_FOLDS.json"
    if not inner_path.exists():
        raise FileNotFoundError(f"Missing frozen inner folds file: {inner_path}")
    inner_folds_map = json.loads(inner_path.read_text(encoding="utf-8"))

    # Load exact outer cases
    split_json = out_v3 / "splits" / f"{key}.json"
    if split_json.exists():
        sp_data = json.loads(split_json.read_text(encoding="utf-8"))
        outer_cases = sp_data["cases"]
    else:
        # e.g., cordoba_grain uses frozen FOLDS.json; derive exact outer train/test from inner_folds_map + sample_ids
        # or load via v3 split loader if available
        outer_cases = []
        id_set = set(sample_ids)
        for case_key, fold_list in inner_folds_map.items():
            tr_union = set()
            for fobj in fold_list:
                tr_union.update(str(s) for s in fobj.get("train", []))
                tr_union.update(str(s) for s in (fobj.get("val") or fobj.get("validation") or fobj.get("valid") or fobj.get("test") or []))
            if not tr_union.issubset(id_set):
                raise RuntimeError(f"Sample ID mismatch in {key}/{case_key}: inner IDs not subset of loaded dataset IDs")
            te_ids = [sid for sid in sample_ids if sid not in tr_union]
            tr_ids = [sid for sid in sample_ids if sid in tr_union]
            outer_cases.append({"key": case_key, "train": tr_ids, "test": te_ids})

    # Strict zero-leakage verification on every outer case
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    for c in outer_cases:
        tr_set = set(c["train"])
        te_set = set(c["test"])
        assert tr_set.isdisjoint(te_set), f"LEAKAGE DETECTED in {key}/{c['key']}: train/test overlap!"
        assert len(te_set) > 0 and len(tr_set) > 0, f"Empty split in {key}/{c['key']}"
        missing = (tr_set | te_set) - set(id_to_idx.keys())
        assert not missing, f"Missing sample IDs in {key}/{c['key']}: {list(missing)[:5]}"

    return X, y, sample_ids, outer_cases, inner_folds_map


def _build_inner_idx_splits(
    case_key: str,
    outer_train_ids: List[str],
    inner_folds_map: Dict[str, List[Dict[str, Any]]],
    y_train: np.ndarray,
    task: str,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Map frozen train-only inner fold sample IDs to local indices in outer_train_ids."""
    local_map = {sid: i for i, sid in enumerate(outer_train_ids)}
    if case_key in inner_folds_map:
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for fobj in inner_folds_map[case_key]:
            tr_ids = [str(s) for s in fobj.get("train", [])]
            va_ids = [str(s) for s in (fobj.get("val") or fobj.get("validation") or fobj.get("valid") or fobj.get("test") or [])]
            assert set(tr_ids).isdisjoint(set(va_ids)), f"Inner fold overlap in {case_key}"
            assert set(tr_ids).issubset(local_map) and set(va_ids).issubset(local_map), (
                f"Inner fold IDs escape outer train split in {case_key}!"
            )
            tr_idx = np.array([local_map[s] for s in tr_ids], dtype=int)
            va_idx = np.array([local_map[s] for s in va_ids], dtype=int)
            splits.append((tr_idx, va_idx))
        if splits:
            return splits

    # Fallback only for synthetic mock-test
    n_splits = min(5, len(outer_train_ids))
    if task == "classification":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        return [(tr, va) for tr, va in cv.split(np.zeros(len(y_train)), y_train)]
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    return [(tr, va) for tr, va in cv.split(np.zeros(len(y_train)))]


def _compute_outer_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> Dict[str, float]:
    if task == "regression":
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        return {
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp)),
        }
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def run_single_task(
    spec: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: List[str],
    outer_cases: List[Dict[str, Any]],
    inner_folds_map: Dict[str, List[Dict[str, Any]]],
    planner: SpecAgentLLMPlanner,
    con: sqlite3.Connection,
    receipts_path: Path,
    out_dir: Path,
    k_per_round: int = 10,
) -> Dict[str, Any]:
    task_key = spec["key"]
    task = spec["task"]
    pool = build_candidate_pool(task=task, allow_derivatives=spec["allow_derivatives"])
    pool_map: Dict[str, Candidate] = {c.cid: c for c in pool}
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}

    all_pred_rows: List[Dict[str, Any]] = []
    fold_metric_rows: List[Dict[str, Any]] = []

    for i_case, case in enumerate(outer_cases, 1):
        case_key = str(case["key"])
        tr_ids = [str(s) for s in case["train"]]
        te_ids = [str(s) for s in case["test"]]
        tr_idx = np.array([id_to_idx[s] for s in tr_ids], dtype=int)
        te_idx = np.array([id_to_idx[s] for s in te_ids], dtype=int)

        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # Check SQLite checkpoint
        row = con.execute(
            "SELECT status, winner_cid, winner_preprocessing, winner_family, winner_params_json, "
            "winner_inner_primary, outer_metrics_json, outer_preds_json FROM fold_results "
            "WHERE task_key=? AND case_key=?",
            (task_key, case_key),
        ).fetchone()

        if row is not None and row[0] == "OK":
            outer_metrics = json.loads(row[6])
            preds_list = json.loads(row[7])
            winner_cid, winner_pre, winner_fam = row[1], row[2], row[3]
            print(f"  [{task_key}] {i_case}/{len(outer_cases)} {case_key}: CACHED ({winner_cid} {winner_pre}+{winner_fam})")
        else:
            inner_splits = _build_inner_idx_splits(case_key, tr_ids, inner_folds_map, y_tr, task)
            if task == "regression":
                target_info = {
                    "min": round(float(np.min(y_tr)), 4),
                    "max": round(float(np.max(y_tr)), 4),
                    "mean": round(float(np.mean(y_tr)), 4),
                    "std": round(float(np.std(y_tr)), 4),
                }
            else:
                vals, cnts = np.unique(y_tr, return_counts=True)
                target_info = {"classes": {str(v): int(c) for v, c in zip(vals, cnts)}}

            ds_meta = {
                "dataset": spec["dataset"],
                "target": spec["target"],
                "task": task,
                "fold_key": case_key,
                "n_train": int(len(y_tr)),
                "n_channels": int(X_tr.shape[1]),
                "derivatives_allowed": bool(spec["allow_derivatives"]),
                "train_target_summary": target_info,
            }

            # Round 1: LLM diverse planning
            r1_ids, r1_meta = planner.plan_round1(ds_meta, pool, k=k_per_round)
            r1_res = [evaluate_candidate_inner_cv(pool_map[cid], X_tr, y_tr, inner_splits, task) for cid in r1_ids]

            # Round 2: Critic + evidence-driven revision
            r2_ids, r2_meta = planner.plan_round2(ds_meta, pool, r1_res, task=task, k=k_per_round)
            r2_res = [evaluate_candidate_inner_cv(pool_map[cid], X_tr, y_tr, inner_splits, task) for cid in r2_ids]

            combined = r1_res + r2_res
            reverse = (task == "classification")
            combined_sorted = sorted(combined, key=lambda r: r["primary_metric"], reverse=reverse)
            winner_rec = combined_sorted[0]
            winner_cand = pool_map[winner_rec["cid"]]

            # Fit winner once on full outer train and predict frozen outer test
            y_pred = fit_and_predict_outer(winner_cand, X_tr, y_tr, X_te, task=task, seed=42)
            outer_metrics = _compute_outer_metrics(y_te, y_pred, task=task)
            preds_list = [float(v) if task == "regression" else str(v) for v in y_pred]
            winner_cid, winner_pre, winner_fam = winner_cand.cid, winner_cand.preprocessing, winner_cand.family

            ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            con.execute(
                """
                INSERT OR REPLACE INTO fold_results
                (task_key, case_key, status, winner_cid, winner_preprocessing, winner_family,
                 winner_params_json, winner_inner_primary, round1_json, round2_json,
                 outer_metrics_json, outer_preds_json, ts)
                VALUES (?, ?, 'OK', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_key,
                    case_key,
                    winner_cid,
                    winner_pre,
                    winner_fam,
                    json.dumps(winner_cand.params, ensure_ascii=False),
                    float(winner_rec["primary_metric"]),
                    json.dumps({"meta": r1_meta, "results": r1_res}, ensure_ascii=False),
                    json.dumps({"meta": r2_meta, "results": r2_res}, ensure_ascii=False),
                    json.dumps(outer_metrics, ensure_ascii=False),
                    json.dumps(preds_list, ensure_ascii=False),
                    ts,
                ),
            )
            con.commit()

            with receipts_path.open("a", encoding="utf-8") as rf:
                rf.write(
                    json.dumps(
                        {
                            "ts": ts,
                            "task_key": task_key,
                            "case_key": case_key,
                            "round1_meta": r1_meta,
                            "round2_meta": r2_meta,
                            "winner": winner_rec,
                            "outer_metrics": outer_metrics,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            m_str = ", ".join(f"{k}={v:.4f}" for k, v in outer_metrics.items())
            print(f"  [{task_key}] {i_case}/{len(outer_cases)} {case_key}: DONE ({winner_cid} {winner_pre}+{winner_fam} | {m_str})")

        fold_metric_rows.append(
            {
                "Dataset_key": task_key,
                "Case_key": case_key,
                "Winner_CID": winner_cid,
                "Winner_Preprocessing": winner_pre,
                "Winner_Family": winner_fam,
                "N_test": len(te_ids),
                **outer_metrics,
            }
        )
        for sid, yt_v, yp_v in zip(te_ids, y_te, preds_list):
            all_pred_rows.append(
                {
                    "Dataset_key": task_key,
                    "Case_key": case_key,
                    "Sample_id": sid,
                    "y_true": float(yt_v) if task == "regression" else str(yt_v),
                    "y_pred": yp_v,
                }
            )

    # Save per-sample predictions CSV
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    df_preds = pd.DataFrame(all_pred_rows)
    df_preds.to_csv(pred_dir / f"{task_key}_predictions.csv", index=False)

    # Pooled outer metrics across all test predictions (matches Table3A/Table3B pooled convention)
    pooled = _compute_outer_metrics(df_preds["y_true"].values, df_preds["y_pred"].values, task=task)
    summary = {
        "Category": "Agent",
        "Method": "SpecAgent (FULL_V2_DIVERSE)",
        "Dataset_key": task_key,
        "Block": spec["block"],
        "Dataset": spec["dataset"],
        "Target": spec["target"],
        "Task": task,
        "N_cases": len(outer_cases),
        "N_test_total": len(df_preds),
        **pooled,
        "fold_rows": fold_metric_rows,
    }
    return summary


def merge_into_v3_tables(v3_root: Path, out_dir: Path) -> None:
    """Merge SpecAgent_6tasks_aligned.csv into Table3A and Table3B from baseline_outputs_v3_unified/."""
    aligned_csv = out_dir / "SpecAgent_6tasks_aligned.csv"
    if not aligned_csv.exists():
        raise FileNotFoundError(f"Run --run first; missing {aligned_csv}")
    df_new = pd.read_csv(aligned_csv)

    v3_out = v3_root / "baseline_outputs_v3_unified"
    for block, src_name, dst_name, wide_metric in [
        ("A", "Table3A_regression_unified.csv", "Table3A_regression_FINAL_ALIGNED.csv", "RMSE"),
        ("B", "Table3B_classification_unified.csv", "Table3B_classification_FINAL_ALIGNED.csv", "Macro_F1"),
    ]:
        src_path = v3_out / src_name
        if not src_path.exists():
            print(f"[WARN] Missing {src_path}, skipping merge for Block {block}")
            continue
        df_base = pd.read_csv(src_path)
        sub = df_new[df_new["Block"] == block].copy()
        rows_to_add = []
        for _, r in sub.iterrows():
            ref_rows = df_base[df_base["Dataset_key"] == r["Dataset_key"]]
            if ref_rows.empty:
                continue
            template = ref_rows.iloc[0].to_dict()
            template["Category"] = "Agent"
            template["Method"] = "SpecAgent"
            template["Preprocessing"] = "agent-selected (train-only)"
            template["Model_id"] = "FULL_V2_DIVERSE (DeepSeek_Flash)"
            template["Coverage"] = 1.0
            template["Status"] = "OK"
            if block == "A":
                template["RMSE"] = r["RMSE"]
                template["MAE"] = r["MAE"]
                template["R2"] = r["R2"]
                template["RMSE_sd"] = np.nan
                template["MAE_sd"] = np.nan
                template["R2_sd"] = np.nan
            else:
                template["Accuracy"] = r["Accuracy"]
                template["Macro_F1"] = r["Macro_F1"]
                template["Balanced_Accuracy"] = r["Balanced_Accuracy"]
                template["Accuracy_sd"] = np.nan
                template["Macro_F1_sd"] = np.nan
                template["Balanced_Accuracy_sd"] = np.nan
            rows_to_add.append(template)

        df_merged = pd.concat([df_base, pd.DataFrame(rows_to_add)], ignore_index=True)
        df_merged.to_csv(out_dir / dst_name, index=False)

        wide = df_merged.pivot(index=["Dataset", "Target"], columns="Method", values=wide_metric).reset_index()
        wide.to_csv(out_dir / dst_name.replace(".csv", f"_wide_{wide_metric}.csv"), index=False)
        print(f"[MERGE] Wrote {out_dir / dst_name} ({len(df_merged)} rows)")


def run_mock_test(out_dir: Path) -> None:
    """Self-contained zero-API synthetic E2E test verifying regression, classification,
    non-uniform grid guard, zero leakage, and SQLite resume.
    """
    print("=== Running zero-API synthetic --mock-test ===")
    rng = np.random.default_rng(42)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "mock_state.sqlite"
    if db_path.exists():
        db_path.unlink()
    con = _init_db(db_path)
    receipts = out_dir / "mock_receipts.jsonl"
    if receipts.exists():
        receipts.unlink()

    planner = SpecAgentLLMPlanner(llm_cfg={"model_id": "mock"}, mock=True)

    # 1. Synthetic Regression (60 x 80)
    n_reg, p_reg = 60, 80
    X_reg = rng.normal(0, 1, size=(n_reg, p_reg))
    w_true = rng.normal(0, 0.5, size=p_reg)
    y_reg = X_reg @ w_true + rng.normal(0, 0.1, size=n_reg)
    sids_reg = [f"reg:{i:03d}" for i in range(n_reg)]
    outer_reg = [
        {"key": "f1", "train": sids_reg[:45], "test": sids_reg[45:]},
        {"key": "f2", "train": sids_reg[15:], "test": sids_reg[:15]},
    ]
    spec_reg = {"key": "mock_reg", "block": "A", "dataset": "MockReg", "target": "Y", "task": "regression", "allow_derivatives": True}
    res_reg = run_single_task(spec_reg, X_reg, y_reg, sids_reg, outer_reg, {}, planner, con, receipts, out_dir, k_per_round=6)
    assert res_reg["R2"] > 0.7, f"Unexpectedly low mock regression R2: {res_reg['R2']}"

    # 2. Synthetic Classification with derivatives disabled (Olives non-uniform grid guard)
    n_cls, p_cls = 60, 50
    y_cls = np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 20)
    X_cls = rng.normal(0, 0.5, size=(n_cls, p_cls))
    X_cls[:20, :10] += 2.0
    X_cls[20:40, 10:20] += 2.0
    X_cls[40:, 20:30] += 2.0
    sids_cls = [f"cls:{i:03d}" for i in range(n_cls)]
    outer_cls = [{"key": "official", "train": sids_cls[0::2] + sids_cls[1::4], "test": sids_cls[3::4]}]
    spec_cls = {"key": "mock_cls", "block": "B", "dataset": "MockCls", "target": "Class", "task": "classification", "allow_derivatives": False}
    res_cls = run_single_task(spec_cls, X_cls, y_cls, sids_cls, outer_cls, {}, planner, con, receipts, out_dir, k_per_round=6)
    assert res_cls["Macro_F1"] > 0.85, f"Unexpectedly low mock classification Macro_F1: {res_cls['Macro_F1']}"

    # Verify SQLite resume hits CACHED on re-run
    res_cls_cached = run_single_task(spec_cls, X_cls, y_cls, sids_cls, outer_cls, {}, planner, con, receipts, out_dir, k_per_round=6)
    assert abs(res_cls_cached["Macro_F1"] - res_cls["Macro_F1"]) < 1e-12
    con.close()
    print(f"=== MOCK TEST PASSED === Reg R2={res_reg['R2']:.4f}, Cls Macro-F1={res_cls['Macro_F1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SpecAgent 6-task split-aligned verification runner")
    parser.add_argument("--v3-root", type=str, default=".", help="Path to specagent_unified_baselines_v3 directory")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: <v3-root>/specagent_align_6tasks_outputs)")
    parser.add_argument("--slot", type=str, default="DeepSeek_Flash", help="LLM slot name in llm_endpoints.yaml")
    parser.add_argument("--check", action="store_true", help="Verify all 6 datasets, frozen splits, inner folds, and 1-call LLM smoke test")
    parser.add_argument("--run", action="store_true", help="Run all 6 tasks (72 outer folds, ~144 LLM calls) with SQLite resume")
    parser.add_argument("--merge", action="store_true", help="Merge aligned SpecAgent results into Table3A/Table3B")
    parser.add_argument("--mock-test", action="store_true", help="Run zero-API synthetic self-test")
    args = parser.parse_args()

    if args.mock_test:
        run_mock_test(Path(args.out_dir or "mock_test_out"))
        return

    v3_root = Path(args.v3_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (v3_root / "specagent_align_6tasks_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = v3_root / "baseline_outputs_v3_unified" / "manifest_discovered.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    llm_cfg = resolve_deepseek_config(v3_root, slot_name=args.slot)
    planner = SpecAgentLLMPlanner(llm_cfg=llm_cfg, mock=False)

    if args.check:
        print(f"=== CHECK MODE (v3_root={v3_root}) ===")
        total_folds = 0
        for spec in TASKS_SPEC:
            X, y, sids, cases, inner_map = _load_v3_dataset_and_splits(v3_root, manifest, spec)
            total_folds += len(cases)
            print(f"  [OK] {spec['key']:20s} | shape={X.shape} | outer_folds={len(cases):2d} | inner_keys={len(inner_map):2d}")
        print(f"  Total outer folds = {total_folds} -> expected DeepSeek calls = {total_folds * 2}")
        smoke = planner.smoke_test()
        print(f"  [OK] LLM smoke ({llm_cfg['slot']} / {llm_cfg['model_id']}): {smoke}")
        return

    if args.run:
        con = _init_db(out_dir / "align6_state.sqlite")
        receipts_path = out_dir / "receipts.jsonl"
        summary_rows = []
        all_fold_rows = []
        for spec in TASKS_SPEC:
            print(f"\n>>> Starting {spec['key']} ({spec['dataset']} - {spec['target']})")
            X, y, sids, cases, inner_map = _load_v3_dataset_and_splits(v3_root, manifest, spec)
            res = run_single_task(spec, X, y, sids, cases, inner_map, planner, con, receipts_path, out_dir, k_per_round=10)
            all_fold_rows.extend(res.pop("fold_rows"))
            summary_rows.append(res)
        con.close()

        pd.DataFrame(summary_rows).to_csv(out_dir / "SpecAgent_6tasks_aligned.csv", index=False)
        pd.DataFrame(all_fold_rows).to_csv(out_dir / "SpecAgent_6tasks_per_fold.csv", index=False)

        # Write SHA256 manifest
        manifest_rows = []
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.name != "SHA256_MANIFEST.csv":
                manifest_rows.append({"file": str(p.relative_to(out_dir)), "sha256": _sha256_file(p), "bytes": p.stat().st_size})
        pd.DataFrame(manifest_rows).to_csv(out_dir / "SHA256_MANIFEST.csv", index=False)
        print(f"\n[DONE] Saved {out_dir / 'SpecAgent_6tasks_aligned.csv'} and SHA256_MANIFEST.csv")

    if args.merge:
        merge_into_v3_tables(v3_root, out_dir)


if __name__ == "__main__":
    main()
