# SpecAgent single-agent runtime (core)

This directory is the runnable single-agent spectral research runtime used for the
CORN_P10 end-to-end run. It contains:

- `engine/`   – agent orchestration, evidence, tools, study runtime, research preview
- `webapp/`   – loopback workbench API + static frontend
- `extensions/autonomous_multi_agent_v1/` – candidate model assets and adapters
- `corn_science/`, `p03_v4_code/`, `static/`, `streamlit_app.py` – M5 preview UI and
  reference implementation used for Figure 11.

Model weights in `extensions/.../m5_moisture_assets/moisture_candidate.joblib` are
included for reproducibility (small, 0.4 MB). Raw spectra and archived run outputs
are not included; see `../data/README.md`.
