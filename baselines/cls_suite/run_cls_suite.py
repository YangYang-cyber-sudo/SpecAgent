"""SpecAgent Classification Extension Suite (No external 5-LLM API required):
  1. Olives Learning Curve (n = 20, 40, 80, 120 x 3 stratified subsets; official 46 test samples):
       SpecAgent (Full, Single-round, No-feedback) + 5 ML + 5 DL
  2. Córdoba Grain 468-Sample Classification (exact 468 samples, frozen 5-fold x 3 repeats = 15 folds):
       SpecAgent (Full) + 5 ML + 5 DL

Total LLM budget: ONLY ~90 DeepSeek_Flash calls (~0.2M tokens total; 0 calls to Kimi/MiMo/Hy4/Step5).

Usage:
  python run_cls_suite.py --v3-root C:\\Yang\\光谱\\specagent_unified_baselines_v3 --check
  python run_cls_suite.py --v3-root C:\\Yang\\光谱\\specagent_unified_baselines_v3 --run
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from cls_llm_planner import SpecAgentClsPlanner, resolve_deepseek_config
from cls_space import (
    ML_BASELINE_GRIDS,
    build_classification_pool,
    compute_cls_metrics,
    evaluate_candidate_inner_cv,
    fit_and_predict_outer,
    make_inner_stratified_splits,
    run_ml_baseline_fold,
)
from dl_baselines import DL_METHODS, run_dl_baseline_fold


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
        CREATE TABLE IF NOT EXISTS runs (
            exp TEXT NOT NULL,
            case_key TEXT NOT NULL,
            category TEXT NOT NULL,
            method TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            preds_json TEXT NOT NULL,
            meta_json TEXT,
            ts TEXT,
            PRIMARY KEY (exp, case_key, method)
        )
        """
    )
    con.commit()
    return con


def _load_dataset_via_v3(v3_root: Path, manifest: Dict[str, Any], key: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    v3_str = str(v3_root.resolve())
    if v3_str not in sys.path:
        sys.path.insert(0, v3_str)
    dl = importlib.import_module("data_loaders")
    data_file = manifest["blocks"]["B"][key]["data_file"]
    ds_obj = None
    # v3 data_loaders.load_dataset(spec, path) expects the dataset_registry entry.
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
                for args in [(key, str(data_file)), (str(data_file),)]:
                    try:
                        ds_obj = fn(*args)
                        break
                    except Exception:
                        pass
                if ds_obj is not None:
                    break
    if ds_obj is None and hasattr(dl, "LOADERS") and key in dl.LOADERS:
        ds_obj = dl.LOADERS[key](str(data_file))
    if ds_obj is None:
        raise RuntimeError(f"Could not load {key} via v3 data_loaders.py")

    if isinstance(ds_obj, dict):
        X, y, sids = np.asarray(ds_obj["X"], dtype=np.float64), np.asarray(ds_obj["y"]), [str(s) for s in ds_obj["sample_ids"]]
    else:
        _ids = getattr(ds_obj, "sample_ids", None)
        if _ids is None:
            _ids = getattr(ds_obj, "ids")
        X, y, sids = np.asarray(ds_obj.X, dtype=np.float64), np.asarray(ds_obj.y), [str(s) for s in _ids]
    return X, y, sids


def _build_or_load_olives_lc_splits(v3_root: Path, out_dir: Path, y: np.ndarray, sids: List[str]) -> List[Dict[str, Any]]:
    frozen_path = out_dir / "olives_lc_frozen_splits.json"
    if frozen_path.exists():
        return json.loads(frozen_path.read_text(encoding="utf-8"))

    sp_file = v3_root / "baseline_outputs_v3_unified" / "splits" / "olives_cultivar.json"
    sp = json.loads(sp_file.read_text(encoding="utf-8"))
    official = sp["cases"][0]
    train_ids = [str(s) for s in official["train"]]
    test_ids = [str(s) for s in official["test"]]
    assert set(train_ids).isdisjoint(set(test_ids)), "Olives official train/test overlap!"

    id_to_idx = {s: i for i, s in enumerate(sids)}
    y_train_all = np.array([y[id_to_idx[s]] for s in train_ids])

    cases: List[Dict[str, Any]] = []
    for n_size in [20, 40, 80, 120]:
        for rep, seed in [(1, 101), (2, 102), (3, 103)]:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_size, random_state=seed)
            sub_idx, _ = next(sss.split(np.zeros(len(y_train_all)), y_train_all))
            sub_ids = [train_ids[i] for i in sorted(sub_idx)]
            cases.append({
                "key": f"n{n_size}_r{rep}",
                "size": n_size,
                "rep": rep,
                "seed": seed,
                "train": sub_ids,
                "test": test_ids,
            })

    frozen_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


def _build_or_load_cordoba_468_splits(out_dir: Path, y: np.ndarray, sids: List[str]) -> List[Dict[str, Any]]:
    frozen_path = out_dir / "cordoba_468_5x3_frozen_splits.json"
    if frozen_path.exists():
        return json.loads(frozen_path.read_text(encoding="utf-8"))

    assert len(y) == 468, f"Expected exact 468 Córdoba samples, got {len(y)}"
    cases: List[Dict[str, Any]] = []
    for rep, seed in [(1, 42), (2, 43), (3, 44)]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for f_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y), 1):
            tr_ids = [sids[i] for i in tr_idx]
            te_ids = [sids[i] for i in te_idx]
            assert set(tr_ids).isdisjoint(set(te_ids))
            cases.append({
                "key": f"r{rep}f{f_i}",
                "rep": rep,
                "fold": f_i,
                "seed": seed,
                "train": tr_ids,
                "test": te_ids,
            })

    frozen_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


def _run_agent_variant(
    variant: str,
    meta: Dict[str, Any],
    pool: List[Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    planner: SpecAgentClsPlanner,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pmap = {c.cid: c for c in pool}
    if variant == "SpecAgent_SingleRound":
        ids, m1 = planner.plan_round1(meta, pool, k=20)
        res = [evaluate_candidate_inner_cv(pmap[cid], X_tr, y_tr, inner_splits, seed=seed) for cid in ids]
        win = sorted(res, key=lambda r: r["primary_metric"], reverse=True)[0]
        preds = fit_and_predict_outer(pmap[win["cid"]], X_tr, y_tr, X_te, seed=seed)
        return preds, {"winner": win, "round1": m1}

    # Two-round variants: Full or No-feedback
    r1_ids, m1 = planner.plan_round1(meta, pool, k=10)
    r1_res = [evaluate_candidate_inner_cv(pmap[cid], X_tr, y_tr, inner_splits, seed=seed) for cid in r1_ids]
    if variant == "SpecAgent_Full":
        r2_ids, m2 = planner.plan_round2_feedback(meta, pool, r1_res, k=10)
    elif variant == "SpecAgent_NoFeedback":
        r2_ids, m2 = planner.plan_round2_nofeedback(meta, pool, r1_ids, k=10)
    else:
        raise ValueError(variant)
    r2_res = [evaluate_candidate_inner_cv(pmap[cid], X_tr, y_tr, inner_splits, seed=seed) for cid in r2_ids]
    win = sorted(r1_res + r2_res, key=lambda r: r["primary_metric"], reverse=True)[0]
    preds = fit_and_predict_outer(pmap[win["cid"]], X_tr, y_tr, X_te, seed=seed)
    return preds, {"winner": win, "round1": m1, "round2": m2}


def _run_experiment(
    exp_name: str,
    dataset_label: str,
    X: np.ndarray,
    y: np.ndarray,
    sids: List[str],
    cases: List[Dict[str, Any]],
    allow_derivatives: bool,
    agent_variants: List[str],
    planner: SpecAgentClsPlanner,
    con: sqlite3.Connection,
    receipts_path: Path,
) -> pd.DataFrame:
    id_to_idx = {s: i for i, s in enumerate(sids)}
    pool = build_classification_pool(allow_derivatives=allow_derivatives)
    all_methods: List[Tuple[str, str]] = (
        [("Agent", v) for v in agent_variants]
        + [("ML", m) for m in ML_BASELINE_GRIDS.keys()]
        + [("DL", m) for m in DL_METHODS]
    )

    records: List[Dict[str, Any]] = []
    for i_c, case in enumerate(cases, 1):
        ckey = case["key"]
        tr_idx = np.array([id_to_idx[s] for s in case["train"]], dtype=int)
        te_idx = np.array([id_to_idx[s] for s in case["test"]], dtype=int)
        X_tr, y_tr, X_te, y_te = X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]
        inner_splits = make_inner_stratified_splits(y_tr, n_splits=3, seed=int(case["seed"]))

        vals, cnts = np.unique(y_tr, return_counts=True)
        meta = {
            "dataset": dataset_label,
            "case": ckey,
            "n_train": int(len(y_tr)),
            "n_channels": int(X_tr.shape[1]),
            "derivatives_allowed": allow_derivatives,
            "class_counts": {str(v): int(c) for v, c in zip(vals, cnts)},
        }

        for cat, method in all_methods:
            row = con.execute(
                "SELECT metrics_json, preds_json FROM runs WHERE exp=? AND case_key=? AND method=?",
                (exp_name, ckey, method),
            ).fetchone()
            if row is not None:
                metrics = json.loads(row[0])
                preds = json.loads(row[1])
            else:
                if cat == "Agent":
                    pred_arr, rmeta = _run_agent_variant(method, meta, pool, X_tr, y_tr, X_te, inner_splits, planner, seed=int(case["seed"]))
                elif cat == "ML":
                    pred_arr, best_p = run_ml_baseline_fold(method, X_tr, y_tr, X_te, inner_splits, seed=int(case["seed"]))
                    rmeta = {"best_params": best_p}
                else:
                    pred_arr = run_dl_baseline_fold(method, X_tr, y_tr, X_te, seed=int(case["seed"]))
                    rmeta = {"dl": True}
                metrics = compute_cls_metrics(y_te, pred_arr)
                preds = [str(v) for v in pred_arr]
                ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                con.execute(
                    "INSERT OR REPLACE INTO runs (exp, case_key, category, method, metrics_json, preds_json, meta_json, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (exp_name, ckey, cat, method, json.dumps(metrics), json.dumps(preds), json.dumps(rmeta, ensure_ascii=False), ts),
                )
                con.commit()
                if cat == "Agent":
                    with receipts_path.open("a", encoding="utf-8") as rf:
                        rf.write(json.dumps({"ts": ts, "exp": exp_name, "case": ckey, "method": method, "metrics": metrics, "meta": rmeta}, ensure_ascii=False) + "\n")

            rec = {"Exp": exp_name, "Case": ckey, "Category": cat, "Method": method, "N_test": len(y_te), **metrics}
            if "size" in case:
                rec["Size"] = case["size"]
                rec["Rep"] = case["rep"]
            records.append(rec)
        print(f"  [{exp_name}] {i_c}/{len(cases)} {ckey} complete (10 ML/DL + {len(agent_variants)} Agent)")
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="SpecAgent Classification Extension Suite (Olives LC + Córdoba 468)")
    parser.add_argument("--v3-root", type=str, default=".", help="Path to specagent_unified_baselines_v3")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--check", action="store_true", help="Verify datasets, frozen splits, CUDA, and DeepSeek_Flash smoke")
    parser.add_argument("--run", action="store_true", help="Run Olives LC + Córdoba 468 (SpecAgent + 5 ML + 5 DL, 0 external 5-LLM calls)")
    args = parser.parse_args()

    v3_root = Path(args.v3_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (v3_root / "specagent_cls_suite_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v3_root / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    X_ol, y_ol, sids_ol = _load_dataset_via_v3(v3_root, manifest, "olives_cultivar")
    X_cg, y_cg, sids_cg = _load_dataset_via_v3(v3_root, manifest, "cordoba_grain")

    ol_cases = _build_or_load_olives_lc_splits(v3_root, out_dir, y_ol, sids_ol)
    cg_cases = _build_or_load_cordoba_468_splits(out_dir, y_cg, sids_cg)

    llm_cfg = resolve_deepseek_config(v3_root, slot_name="DeepSeek_Flash")
    planner = SpecAgentClsPlanner(llm_cfg=llm_cfg)

    if args.check:
        import torch
        print(f"=== CHECK MODE (CUDA={torch.cuda.is_available()}) ===")
        print(f"  [OK] olives_cultivar : shape={X_ol.shape}, LC subsets={len(ol_cases)} (n=20/40/80/120 x 3; test=46)")
        print(f"  [OK] cordoba_grain   : shape={X_cg.shape}, exact 468 samples, 5x3 folds={len(cg_cases)}")
        print("  Expected DeepSeek_Flash calls: Olives LC (3 variants = 60) + Córdoba 468 (Full = 30) = 90 calls total")
        print(f"  [OK] LLM smoke: {planner.smoke_test()}")
        return

    if args.run:
        con = _init_db(out_dir / "cls_suite_state.sqlite")
        receipts_path = out_dir / "receipts.jsonl"

        print("\n>>> [1/2] Running Olives Classification Learning Curve (n=20/40/80/120 x 3)...")
        df_ol = _run_experiment(
            "olives_lc", "Olives cultivar", X_ol, y_ol, sids_ol, ol_cases,
            allow_derivatives=False,
            agent_variants=["SpecAgent_Full", "SpecAgent_SingleRound", "SpecAgent_NoFeedback"],
            planner=planner, con=con, receipts_path=receipts_path,
        )
        df_ol.to_csv(out_dir / "Olives_LC_PerSubset.csv", index=False)
        ol_sum = (
            df_ol.groupby(["Size", "Category", "Method"], as_index=False)
            .agg(
                Acc_mean=("Accuracy", "mean"), Acc_sd=("Accuracy", "std"),
                MacroF1_mean=("Macro_F1", "mean"), MacroF1_sd=("Macro_F1", "std"),
                BalAcc_mean=("Balanced_Accuracy", "mean"), BalAcc_sd=("Balanced_Accuracy", "std"),
            )
        )
        ol_sum.to_csv(out_dir / "Olives_LC_Summary.csv", index=False)
        ol_wide = ol_sum.pivot(index=["Category", "Method"], columns="Size", values="MacroF1_mean").reset_index()
        ol_wide.to_csv(out_dir / "Olives_LC_Wide_MacroF1.csv", index=False)

        print("\n>>> [2/2] Running Córdoba Grain 468-Sample Classification (5-fold x 3 repeats)...")
        df_cg = _run_experiment(
            "cordoba_468", "Córdoba Grain (468)", X_cg, y_cg, sids_cg, cg_cases,
            allow_derivatives=True,
            agent_variants=["SpecAgent_Full"],
            planner=planner, con=con, receipts_path=receipts_path,
        )
        df_cg.to_csv(out_dir / "Cordoba468_PerFold.csv", index=False)
        cg_sum = (
            df_cg.groupby(["Category", "Method"], as_index=False)
            .agg(
                Acc_mean=("Accuracy", "mean"), Acc_sd=("Accuracy", "std"),
                MacroF1_mean=("Macro_F1", "mean"), MacroF1_sd=("Macro_F1", "std"),
                BalAcc_mean=("Balanced_Accuracy", "mean"), BalAcc_sd=("Balanced_Accuracy", "std"),
                N_folds=("Case", "count"),
            )
            .sort_values("MacroF1_mean", ascending=False)
        )
        cg_sum.to_csv(out_dir / "Cordoba468_Summary.csv", index=False)
        con.close()

        mrows = [{"file": str(p.relative_to(out_dir)), "sha256": _sha256_file(p), "bytes": p.stat().st_size}
                 for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "SHA256_MANIFEST.csv"]
        pd.DataFrame(mrows).to_csv(out_dir / "SHA256_MANIFEST.csv", index=False)
        print("\n[DONE] Saved Olives_LC_Summary.csv, Cordoba468_Summary.csv, and SHA256_MANIFEST.csv")


if __name__ == "__main__":
    main()
