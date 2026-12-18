"""Tecator fat controls (Optuna no-LLM, Fixed PLSR) using the exact Table-5 splits.

Original Table-5 ablations (FULL 1.6106 / SINGLE 1.9292 / NO_FEEDBACK 2.0839) were
computed on 14 outer folds of the frozen Tecator 3x5 protocol (r1f1 missing),
pooled over 540 test predictions.  We use the same 14 folds and pooled metric.

Gasoline-ablation settings copied verbatim:
  * FIXED : PLSR, preprocess SG0_W11_P2, n_components = 10
  * OPTUNA: TPESampler(seed=42, n_startup_trials=10), 20 unique candidates/fold,
            max 30 proposals/fold, duplicates consume no fit.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tc", HERE / "run_tecator_controls.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

DATA = pathlib.Path(r"C:\Yang\光谱\specagent_v3_inputs\tecator_fat.npz")
SPLITS = HERE / "tecator_table5_14fold_splits.json"
OUT = HERE / "tecator_controls_results.json"
SEED = 42
N_UNIQUE = 20
MAX_PROPOSALS = 30
INNER = 3


def main() -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    npz = np.load(DATA, allow_pickle=True)
    X = np.asarray(npz["X"], float)
    y = np.asarray(npz["y"], float).ravel()
    print(f"Loaded {DATA.name}: X={X.shape}")
    splits_json = json.loads(SPLITS.read_text(encoding="utf-8"))
    splits = [(np.array(s["train"], int), np.array(s["test"], int)) for s in splits_json]
    n_test_total = sum(len(te) for _, te in splits)
    print(f"folds={len(splits)}, test_total={n_test_total}")

    candidates = tc.build_candidates()

    # ---- Fixed PLSR: SG0_W11_P2 + 10 LVs ----
    t0 = time.time()
    fixed_folds = []
    y_true_all, y_pred_all = [], []
    for fold_i, (tr, te) in enumerate(splits, 1):
        X_tr, X_te = tc.apply_preprocessing(X[tr], X[te], "sg0_w11_o2")
        pred = tc.fit_predict_model(X_tr, y[tr], X_te, "PLSR", {"n_components": 10}, seed=SEED)
        fixed_folds.append(dict(fold=fold_i, rmse=float(root_mean_squared_error(y[te], pred)),
                                r2=float(r2_score(y[te], pred)), n_test=int(len(te))))
        y_true_all.extend(np.asarray(y[te], float)); y_pred_all.extend(np.asarray(pred, float))
    fixed_pooled_rmse = float(root_mean_squared_error(y_true_all, y_pred_all))
    fixed_pooled_r2 = float(r2_score(y_true_all, y_pred_all))
    fixed_time = time.time() - t0

    # ---- Optuna TPE (same protocol as Gasoline ablation) ----
    t1 = time.time()
    optuna_folds = []
    y_true_all, y_pred_all = [], []
    for fold_i, (tr, te) in enumerate(splits, 1):
        sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        seen = set(); cache = {}; asked = 0
        while len(seen) < N_UNIQUE and asked < MAX_PROPOSALS:
            trial = study.ask()
            asked += 1
            idx = trial.suggest_int("cand_idx", 0, len(candidates) - 1)
            if idx in seen:
                study.tell(trial, 1e9)  # duplicate: constant large value, no fit
                continue
            score = tc.eval_candidate_inner_cv(X[tr], y[tr], candidates[idx], inner_splits=INNER, seed=SEED)
            seen.add(idx); cache[idx] = score
            study.tell(trial, score)
        best_idx = min(cache, key=cache.get)
        best = candidates[best_idx]
        X_tr, X_te = tc.apply_preprocessing(X[tr], X[te], best["prep"])
        pred = tc.fit_predict_model(X_tr, y[tr], X_te, best["model"], best["params"], seed=SEED)
        optuna_folds.append(dict(fold=fold_i, best_candidate=best, best_idx=best_idx,
                                 inner_cv_rmse=float(cache[best_idx]),
                                 rmse=float(root_mean_squared_error(y[te], pred)),
                                 r2=float(r2_score(y[te], pred)), n_test=int(len(te)),
                                 proposals=int(asked), unique_evaluated=len(seen)))
        y_true_all.extend(np.asarray(y[te], float)); y_pred_all.extend(np.asarray(pred, float))
        print(f"  [Optuna fold {fold_i}] RMSE={optuna_folds[-1]['rmse']:.3f} best={best['prep']}/{best['model']}/{best['params']}")
    optuna_pooled_rmse = float(root_mean_squared_error(y_true_all, y_pred_all))
    optuna_pooled_r2 = float(r2_score(y_true_all, y_pred_all))
    optuna_time = time.time() - t1

    results = dict(
        data=str(DATA), data_shape=list(X.shape), split_file=str(SPLITS),
        n_splits=len(splits), n_test_total=n_test_total,
        table5_reference=dict(FULL=1.610591, SINGLE_ROUND=1.929180, NO_FEEDBACK=2.083872),
        settings=dict(
            fixed=dict(model="PLSR", prep="SG0_W11_P2", n_components=10, source="Gasoline FIXED arm"),
            optuna=dict(sampler="TPESampler", seed=42, n_startup_trials=10,
                        unique_per_fold=20, max_proposals=30, candidate_library=len(candidates),
                        inner_splits=3),
        ),
        fixed_plsr=dict(prep="SG0_W11_P2", n_components=10,
                        pooled_rmse=fixed_pooled_rmse, pooled_r2=fixed_pooled_r2,
                        mean_fold_rmse=float(np.mean([f["rmse"] for f in fixed_folds])),
                        std_fold_rmse=float(np.std([f["rmse"] for f in fixed_folds], ddof=1)),
                        runtime_sec=round(fixed_time, 2), folds=fixed_folds),
        optuna_no_llm=dict(pooled_rmse=optuna_pooled_rmse, pooled_r2=optuna_pooled_r2,
                           mean_fold_rmse=float(np.mean([f["rmse"] for f in optuna_folds])),
                           std_fold_rmse=float(np.std([f["rmse"] for f in optuna_folds], ddof=1)),
                           runtime_sec=round(optuna_time, 2), folds=optuna_folds),
    )
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY (pooled over 540 predictions, Table-5 convention) ===")
    print(f"Fixed PLSR     : RMSE={fixed_pooled_rmse:.4f}, R2={fixed_pooled_r2:.4f} ({fixed_time:.1f}s)")
    print(f"Optuna (no LLM): RMSE={optuna_pooled_rmse:.4f}, R2={optuna_pooled_r2:.4f} ({optuna_time:.1f}s)")
    print("saved", OUT)


if __name__ == "__main__":
    main()
