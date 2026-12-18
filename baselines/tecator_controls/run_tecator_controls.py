#!/usr/bin/env python3
"""
Run Optuna (no LLM) and Fixed PLSR controls on Tecator fat
using the exact 264-candidate library from Supplementary Table S1
(12 preprocessing pipelines x 22 model settings).

Usage example:
  python3 run_tecator_controls.py \
      --data tecator_fat.csv \
      --target-col fat \
      --n-splits 5 \
      --n-trials 20 \
      --fixed-prep snv \
      --fixed-lv 8 \
      --seed 42 \
      --out tecator_controls_results.json

If you already have the exact 5-fold split indices saved from your Table 5 run
(JSON format: [{"train": [...], "test": [...]}, ...]), pass --splits-json splits.json
to guarantee 100% identical splits.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError as exc:
    raise SystemExit("Please install optuna first: pip install optuna") from exc


# ---------------------------------------------------------------------------
# Preprocessing (fitted strictly on training fold to prevent data leakage)
# ---------------------------------------------------------------------------
def _snv(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (X - mean) / std


def _msc_fit_transform(X_train: np.ndarray, X_test: np.ndarray):
    ref = X_train.mean(axis=0)

    def _apply(X):
        out = np.empty_like(X, dtype=float)
        for i in range(X.shape[0]):
            slope, intercept = np.polyfit(ref, X[i], 1)
            if abs(slope) < 1e-12:
                slope = 1.0
            out[i] = (X[i] - intercept) / slope
        return out

    return _apply(X_train), _apply(X_test)


def _sg(X: np.ndarray, window: int, polyorder: int, deriv: int) -> np.ndarray:
    return savgol_filter(X, window_length=window, polyorder=polyorder, deriv=deriv, axis=1)


def apply_preprocessing(X_train: np.ndarray, X_test: np.ndarray, name: str):
    if name == "raw":
        X_tr, X_te = X_train.copy(), X_test.copy()
    elif name == "snv":
        X_tr, X_te = _snv(X_train), _snv(X_test)
    elif name == "msc":
        X_tr, X_te = _msc_fit_transform(X_train, X_test)
    elif name == "sg0_w11_o2":
        X_tr, X_te = _sg(X_train, 11, 2, 0), _sg(X_test, 11, 2, 0)
    elif name == "sg0_w21_o3":
        X_tr, X_te = _sg(X_train, 21, 3, 0), _sg(X_test, 21, 3, 0)
    elif name == "sg1_w11_o2":
        X_tr, X_te = _sg(X_train, 11, 2, 1), _sg(X_test, 11, 2, 1)
    elif name == "sg1_w21_o3":
        X_tr, X_te = _sg(X_train, 21, 3, 1), _sg(X_test, 21, 3, 1)
    elif name == "sg2_w11_o2":
        X_tr, X_te = _sg(X_train, 11, 2, 2), _sg(X_test, 11, 2, 2)
    elif name == "sg2_w21_o3":
        X_tr, X_te = _sg(X_train, 21, 3, 2), _sg(X_test, 21, 3, 2)
    elif name == "snv_sg1_w11_o2":
        X_tr, X_te = _sg(_snv(X_train), 11, 2, 1), _sg(_snv(X_test), 11, 2, 1)
    elif name == "msc_sg1_w21_o3":
        m_tr, m_te = _msc_fit_transform(X_train, X_test)
        X_tr, X_te = _sg(m_tr, 21, 3, 1), _sg(m_te, 21, 3, 1)
    elif name == "snv_sg2_w15_o2":
        X_tr, X_te = _sg(_snv(X_train), 15, 2, 2), _sg(_snv(X_test), 15, 2, 2)
    else:
        raise ValueError(f"Unknown preprocessing: {name}")

    scaler = StandardScaler()
    return scaler.fit_transform(X_tr), scaler.transform(X_te)


# ---------------------------------------------------------------------------
# Candidate library (Supplementary Table S1: 12 x 22 = 264 candidates)
# ---------------------------------------------------------------------------
PREPROCESSINGS = [
    "raw",
    "snv",
    "msc",
    "sg0_w11_o2",
    "sg0_w21_o3",
    "sg1_w11_o2",
    "sg1_w21_o3",
    "sg2_w11_o2",
    "sg2_w21_o3",
    "snv_sg1_w11_o2",
    "msc_sg1_w21_o3",
    "snv_sg2_w15_o2",
]


def build_model_settings():
    settings = []
    for lv in [4, 8, 12, 16, 20]:
        settings.append(("PLSR", {"n_components": lv}))
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        settings.append(("Ridge", {"alpha": alpha}))
    for C in [1.0, 10.0, 100.0]:
        for gamma in [0.001, 0.01]:
            settings.append(("SVR", {"C": C, "gamma": gamma, "epsilon": 0.05}))
    for alpha in [0.1, 1.0]:
        for gamma in [0.001, 0.01]:
            settings.append(("KRR", {"alpha": alpha, "gamma": gamma}))
    for max_depth in [8, None]:
        settings.append(("ExtraTrees", {"n_estimators": 500, "max_depth": max_depth}))
    return settings


def build_candidates():
    model_settings = build_model_settings()
    candidates = []
    for prep in PREPROCESSINGS:
        for model_name, params in model_settings:
            candidates.append({"prep": prep, "model": model_name, "params": params})
    assert len(candidates) == 264, f"Expected 264 candidates, got {len(candidates)}"
    return candidates


def fit_predict_model(X_tr, y_tr, X_te, model_name, params, seed=42):
    if model_name == "PLSR":
        n_comp = min(params["n_components"], X_tr.shape[0] - 1, X_tr.shape[1])
        model = PLSRegression(n_components=n_comp)
    elif model_name == "Ridge":
        model = Ridge(alpha=params["alpha"])
    elif model_name == "SVR":
        model = SVR(kernel="rbf", C=params["C"], gamma=params["gamma"], epsilon=params["epsilon"])
    elif model_name == "KRR":
        model = KernelRidge(kernel="rbf", alpha=params["alpha"], gamma=params["gamma"])
    elif model_name == "ExtraTrees":
        model = ExtraTreesRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.fit(X_tr, y_tr)
    return model.predict(X_te).ravel()


def eval_candidate_inner_cv(X_train, y_train, cand, inner_splits=3, seed=42):
    kf = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    rmses = []
    for tr_idx, va_idx in kf.split(X_train):
        X_tr, X_va = apply_preprocessing(X_train[tr_idx], X_train[va_idx], cand["prep"])
        pred = fit_predict_model(X_tr, y_train[tr_idx], X_va, cand["model"], cand["params"], seed=seed)
        rmses.append(root_mean_squared_error(y_train[va_idx], pred))
    return float(np.mean(rmses))


# ---------------------------------------------------------------------------
# Data loading & deduplication (215 -> 193 unique spectra for Tecator)
# ---------------------------------------------------------------------------
def load_dataset(data_path: str, target_col: str, deduplicate: bool):
    p = Path(data_path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if target_col not in df.columns:
            raise ValueError(f"target_col '{target_col}' not in columns: {list(df.columns)[:10]} ...")
        y = df[target_col].to_numpy(dtype=float)
        # Drop non-spectral metadata columns if present
        drop_cols = [c for c in df.columns if c.lower() in {target_col.lower(), "fat", "water", "protein", "sample_id", "id", "index"}]
        X = df.drop(columns=drop_cols).to_numpy(dtype=float)
    elif p.suffix.lower() == ".npz":
        npz = np.load(p)
        X = npz["X"].astype(float)
        y = npz["y"].astype(float).ravel()
    else:
        raise ValueError("Unsupported data format. Use .csv or .npz (with keys 'X' and 'y').")

    if deduplicate:
        _, unique_idx = np.unique(np.round(X, 8), axis=0, return_index=True)
        unique_idx = np.sort(unique_idx)
        X, y = X[unique_idx], y[unique_idx]
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Run Optuna (no LLM) and Fixed PLSR on Tecator fat.")
    parser.add_argument("--data", required=True, help="Path to Tecator dataset (.csv or .npz)")
    parser.add_argument("--target-col", default="fat", help="Target column name for CSV (default: fat)")
    parser.add_argument("--no-dedup", action="store_true", help="Disable duplicate spectrum removal")
    parser.add_argument("--splits-json", default=None, help="Optional JSON file with exact train/test fold indices")
    parser.add_argument("--n-splits", type=int, default=5, help="Outer CV folds (default: 5)")
    parser.add_argument("--n-trials", type=int, default=20, help="Optuna candidate trials per fold (default: 20 -> 61 fits with 3-fold CV + refit)")
    parser.add_argument("--fixed-prep", default="snv", choices=PREPROCESSINGS, help="Preprocessing for Fixed PLSR (default: snv)")
    parser.add_argument("--fixed-lv", type=int, default=8, help="Latent variables for Fixed PLSR (default: 8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out", default="tecator_controls_results.json", help="Output JSON path")
    args = parser.parse_args()

    X, y = load_dataset(args.data, args.target_col, deduplicate=not args.no_dedup)
    print(f"Loaded Tecator data: X={X.shape}, y={y.shape}")

    if args.splits_json:
        with open(args.splits_json, "r", encoding="utf-8") as f:
            splits = [(np.array(s["train"]), np.array(s["test"])) for s in json.load(f)]
    else:
        kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        splits = list(kf.split(X))

    candidates = build_candidates()

    # 1. Fixed PLSR
    t0 = time.time()
    fixed_folds = []
    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te = apply_preprocessing(X[tr_idx], X[te_idx], args.fixed_prep)
        pred = fit_predict_model(X_tr, y[tr_idx], X_te, "PLSR", {"n_components": args.fixed_lv}, seed=args.seed)
        fixed_folds.append({
            "fold": fold_i,
            "rmse": float(root_mean_squared_error(y[te_idx], pred)),
            "r2": float(r2_score(y[te_idx], pred)),
        })
    fixed_time = time.time() - t0

    # 2. Optuna (no LLM)
    t1 = time.time()
    optuna_folds = []
    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        sampler = optuna.samplers.TPESampler(seed=args.seed + fold_i)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        cache = {}

        def objective(trial):
            idx = trial.suggest_int("cand_idx", 0, len(candidates) - 1)
            if idx not in cache:
                cache[idx] = eval_candidate_inner_cv(X[tr_idx], y[tr_idx], candidates[idx], inner_splits=3, seed=args.seed)
            return cache[idx]

        study.optimize(objective, n_trials=args.n_trials)
        best_cand = candidates[study.best_params["cand_idx"]]
        X_tr, X_te = apply_preprocessing(X[tr_idx], X[te_idx], best_cand["prep"])
        pred = fit_predict_model(X_tr, y[tr_idx], X_te, best_cand["model"], best_cand["params"], seed=args.seed)
        optuna_folds.append({
            "fold": fold_i,
            "best_candidate": best_cand,
            "inner_cv_rmse": float(study.best_value),
            "rmse": float(root_mean_squared_error(y[te_idx], pred)),
            "r2": float(r2_score(y[te_idx], pred)),
        })
        print(f"  [Optuna Fold {fold_i}] RMSE={optuna_folds[-1]['rmse']:.3f}, R2={optuna_folds[-1]['r2']:.3f}, best={best_cand}")
    optuna_time = time.time() - t1

    results = {
        "data_shape": list(X.shape),
        "n_splits": len(splits),
        "n_trials_per_fold": args.n_trials,
        "fixed_plsr": {
            "prep": args.fixed_prep,
            "n_components": args.fixed_lv,
            "mean_rmse": float(np.mean([f["rmse"] for f in fixed_folds])),
            "std_rmse": float(np.std([f["rmse"] for f in fixed_folds], ddof=1)),
            "mean_r2": float(np.mean([f["r2"] for f in fixed_folds])),
            "runtime_sec": round(fixed_time, 2),
            "folds": fixed_folds,
        },
        "optuna_no_llm": {
            "mean_rmse": float(np.mean([f["rmse"] for f in optuna_folds])),
            "std_rmse": float(np.std([f["rmse"] for f in optuna_folds], ddof=1)),
            "mean_r2": float(np.mean([f["r2"] for f in optuna_folds])),
            "runtime_sec": round(optuna_time, 2),
            "folds": optuna_folds,
        },
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ===")
    print(f"Fixed PLSR     : RMSE = {results['fixed_plsr']['mean_rmse']:.3f} ± {results['fixed_plsr']['std_rmse']:.3f}, R2 = {results['fixed_plsr']['mean_r2']:.3f} ({results['fixed_plsr']['runtime_sec']}s)")
    print(f"Optuna (no LLM): RMSE = {results['optuna_no_llm']['mean_rmse']:.3f} ± {results['optuna_no_llm']['std_rmse']:.3f}, R2 = {results['optuna_no_llm']['mean_r2']:.3f} ({results['optuna_no_llm']['runtime_sec']}s)")
    print(f"Saved detailed results to: {args.out}")


if __name__ == "__main__":
    main()
