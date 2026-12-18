# SpecAgent: A Tool-Verified Closed-Loop LLM Agent for Autonomous Infrared Spectral Analysis

![Graphical Abstract](assets/Graphical_Abstract.png)

This repository is the curated core-code package for the SpecAgent paper. It contains
the single-agent spectral research runtime, the unified baselines, the split-aligned
SpecAgent runs, the LLM baselines / general-agent controls, the timing scripts, the frozen
splits used by the paper, the final result tables, and the Figure 11 vector-card generator.

## Repository map

| Path | Contents |
|---|---|
| `specagent/` | SpecAgent single-agent runtime (`engine/`, `webapp/`, tools, evidence, M5 preview) |
| `baselines/unified_v3/` | Unified 5×3 baselines: 5 ML, 5 DL, 5 LLM slots + report/pack pipeline |
| `baselines/cls_suite/` | Olives learning-curve + Córdoba 468 classification suite |
| `baselines/align6/` | Split-aligned SpecAgent on 6 tasks (Corn M5/MP5/MP6, Coffee–Barley, Olives, Córdoba Grain) |
| `baselines/general_agent/` | General LLM code-agent baseline (writes/runs Python; runs the 117 folds) |
| `baselines/tecator_controls/` | Table 5 Tecator fat controls: Optuna and Fixed PLSR |
| `data/` | Frozen splits, train-only inner folds, dataset manifest (no raw spectra) |
| `results/` | Final result tables (Table 3A/3B/6/7, paired bootstrap, alignment, LLM baselines, general-agent, timing) |
| `figures/figure11/` | Real CORN_P10 run evidence + vector-card generator (SVG/300-dpi PNG) |
| `docs/` | Reproducibility notes and results index |
| `assets/` | Graphical abstract figure for the manuscript |

## What is *not* included

- Raw spectra and third-party datasets (see `data/README.md` and `docs/REPRODUCIBILITY.md`)
- API keys, credentials, `llm_keys.env`, local model configs
- Large archived run directories, checkpoints, SQLite query stores, logs, ZIP archives
- Intermediate experimental snapshots (the repository is the final core-code set)

## Quick start

```bash
python -m venv .venv
pip install -r requirements.txt

# 1) Unified baselines (after placing data and setting llm keys via env)
cd baselines/unified_v3
python run_all_benchmarks.py --stage ml_dl --repo-root <REPO_ROOT> --out <OUT>
python run_all_benchmarks.py --stage llm  --repo-root <REPO_ROOT> --out <OUT>

# 2) Split-aligned SpecAgent on 6 tasks
cd ../align6
python run_align_6tasks.py --v3-root <V3_ROOT> --out-dir <OUT> --run

# 3) General LLM code-agent baseline (117 folds; sequential)
cd ../general_agent
python agent_runner.py --all

# 4) Figure 11 cards from the archived real CORN_P10 run
cd ../../figures/figure11
python make_figure11.py
```

The server paths used in the paper are documented in `docs/REPRODUCIBILITY.md`;
scripts accept `--repo-root`/`--v3-root`/`--out` where applicable. A few one-off
timing/control scripts contain the original server paths as defaults.

## Reproducibility & evidence

- Environment: Python 3.10.20, numpy 2.1.3, scipy 1.14.1, scikit-learn 1.7.2,
  pandas 2.3.3, torch 2.7.1+cu118, CUDA 11.8, NVIDIA RTX 4090, optuna 5.0.0.
- All results are tied to frozen splits with SHA256 verification; see `data/` and
  `docs/RESULTS_INDEX.md`.
- LLM slots use OpenAI-compatible endpoints configured in
  `baselines/unified_v3/llm_endpoints.yaml`; credentials are supplied only through
  environment variables (`TOKENHUB_*_API_KEY`, `LLM_*`) and are never committed.
- `llm_endpoints.yaml` contains endpoint/model metadata only.

## Figure 11

`figures/figure11/` includes the real CORN_P10 run records (parent run
`FIG7_20261116T182752_dcd5c7ea`, preview `m5_0ae4d25fedaf4f118b2030173bfadeae`,
agent `single_6d6335cd377a44e7a1eb7358e750cf7f`) and the generator for the four
publication cards (Steps 1–4). The SVGs are true vector graphics (text + paths, no
embedded raster), and the PNGs are 3960×2580 at 300 dpi.

## Citation

If you find this work useful, please cite:

```bibtex
@article{specagent2026,
  title   = {SpecAgent: A Tool-Verified Closed-Loop LLM Agent for Autonomous Infrared Spectral Analysis},
  author  = {Honghao Cai and Co-authors},
  journal = {Expert Systems with Applications},
  year    = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
