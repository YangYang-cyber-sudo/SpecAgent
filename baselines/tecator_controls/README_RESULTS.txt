# Tecator fat controls (Table 5)

Run: 2026-12-12, CPU, optuna 5.0.0.

Important: Table 5 does NOT use a 5-fold split. The original FULL/SINGLE/NO_FEEDBACK
values (1.6106/1.9292/2.0839, n=540) use 14 of the 15 frozen Tecator folds
(3 repeats x 5 folds; r1f1 is absent from the archived OOF). We reconstructed the
exact 14 folds from SPECAGENT_FULL_V2_FINAL_RESULTS/OOF_PREDICTIONS.csv; the split file
and row indices are included.

Settings taken from the Gasoline five-arm ablation:
- Fixed PLSR: PLSR, preprocess SG0_W11_P2, n_components=10 (Gasoline code uses PLSR scale=False;
  the supplied package applies StandardScaler; both give ~2.87/2.88 pooled RMSE).
- Optuna: TPESampler(seed=42, n_startup_trials=10), 20 unique candidates/fold,
  max 30 proposals/fold, duplicate proposals consume no fit, 3 inner folds.

Candidate library: 12 preprocessings x 22 model settings = 264 (Supplementary Table S1).

Results (pooled over 540 test predictions, same convention as Table 5):
- Fixed PLSR     : RMSE 2.8748, R2 0.9495
- Optuna (no LLM): RMSE 0.6710, R2 0.9973

Reference Table-5 values: FULL 1.6106, SINGLE_ROUND 1.9292, NO_FEEDBACK 2.0839.
