# SpecAgent Classification Extension Suite (`specagent_cls_suite`)

Runs two rigorous, zero-leakage classification experiments **without calling any external 5-LLM baselines** (only `DeepSeek_Flash` for SpecAgent itself + free local `5 ML + 5 DL` on RTX 4090):
1. **Olives Classification Learning Curve (`n = 20 / 40 / 80 / 120`, 3 stratified subsets each, fixed official 46 test samples)**:
   - SpecAgent 3 variants (`Full`, `Single-round`, `No-feedback`) + `5 ML` + `5 DL`
   - SG derivatives automatically disabled for Olives' non-uniform wavenumber grid
2. **Córdoba Grain 468-Sample Classification (exact 468 samples, frozen stratified `5-fold × 3 repeats` = 15 folds)**:
   - SpecAgent (`Full`) + `5 ML` + `5 DL` on the exact same frozen splits (`(sample_id, fold)` 1-to-1 aligned)

**Total API cost**: Only **`90` `DeepSeek_Flash` calls** (~0.2M tokens total; zero calls to Kimi/MiMo/Hy4/Step5).

## Run on Server (PowerShell)
1. Unzip into `C:\Yang\光谱\specagent_unified_baselines_v3\specagent_cls_suite\`
2. Run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_cls_suite.ps1 -Check
   powershell -ExecutionPolicy Bypass -File .\run_cls_suite.ps1 -Run
   powershell -ExecutionPolicy Bypass -File .\run_cls_suite.ps1 -Pack
   ```
