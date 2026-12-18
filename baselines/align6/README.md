# SpecAgent 6-Task Split-Aligned Verification (`specagent_align_6tasks`)

Aligns **SpecAgent (`FULL_V2_DIVERSE`, `DeepSeek_Flash`)** on the exact same frozen outer splits and train-only inner CV folds used by the 15 unified baselines in `baseline_outputs_v3_unified/`:
- **Block A (Regression)**: `corn_m5_moisture` (15 folds), `corn_mp5_protein` (15 folds), `corn_mp6_protein` (15 folds), `coffee_barley` (1 official split)
- **Block B (Classification)**: `olives_cultivar` (1 official split; SG derivatives automatically disabled for non-uniform wavenumber grid), `cordoba_grain` (25 folds from `FOLDS.json`)

**Total budget**: `72` outer folds × `2` rounds = **`144` DeepSeek_Flash API calls** (reuses existing `llm_keys.env` / `llm_endpoints.yaml` / `llm_endpoints_resolved.json`; zero changes to `baseline_outputs_v3_unified/`).

## Quick Run (Windows PowerShell on Server)
1. Unzip into `C:\Yang\光谱\specagent_unified_baselines_v3\specagent_align_6tasks\`
2. Pre-flight check (datasets + frozen splits + inner folds + 1-call LLM smoke test):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_align_6tasks.ps1 -Check
   ```
3. Run all 6 tasks (with SQLite resume) and auto-merge into final Table 3A / Table 3B:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_align_6tasks.ps1 -Run
   ```
4. Pack lightweight results for return:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_align_6tasks.ps1 -Pack
   ```
