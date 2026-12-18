# Results index

| Result | Code | Table / file |
|---|---|---|
| Table 3A (regression baselines + LLMs) | `baselines/unified_v3/run_all_benchmarks.py` | `results/Table3A_regression_unified.csv` |
| Table 3B (classification baselines + LLMs) | same | `results/Table3B_classification_unified.csv` |
| Table 6 (Tecator learning curve + paired bootstrap) | same | `results/Table6_tecator_unified.csv`, `results/table6_unified_paired_rmse.csv` |
| Table 7 (Unseen Sorghum + paired bootstrap) | same | `results/Table7_sorghum_unified.csv`, `results/table7_unified_paired_bootstrap.csv` |
| SpecAgent split-aligned 6 tasks | `baselines/align6/` | `results/align6/` |
| Olives learning curve + Córdoba 468 (SpecAgent / ML / DL) | `baselines/cls_suite/` | `results/cls_suite/` |
| Direct-LLM 5-model baseline (Córdoba + Olives) | `baselines/unified_v3/run_direct_llm_cls.py`, `finalize_direct_llm_cls.py` | `results/direct_llm/` |
| General LLM code-agent baseline (117 folds) | `baselines/general_agent/` | `results/general_agent/` |
| Table 5 Tecator controls (Optuna, Fixed PLSR) | `baselines/tecator_controls/` | `results/tecator_controls/tecator_controls_results.json` |
| Timing supplements (Córdoba ML, ML/DL sequential, 5-fold comparison) | `baselines/unified_v3/time_cordoba468_ml.py`, `package_ml_dl_timing.py`; `baselines/general_agent/` | `results/timing/` |
| Figure 11 CORN_P10 vector cards | `figures/figure11/make_figure11.py` | `figures/figure11/outputs/` |
