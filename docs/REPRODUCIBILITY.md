# Reproducibility notes

## Environment

| Component | Version |
|---|---|
| Python | 3.10.20 |
| numpy / scipy / scikit-learn | 2.1.3 / 1.14.1 / 1.7.2 |
| pandas / PyYAML / openpyxl | 2.3.3 / 6.0.3 / 3.1.5 |
| torch / CUDA | 2.7.1+cu118 / 11.8 |
| GPU | NVIDIA GeForce RTX 4090 |
| optuna | 5.0.0 |

## Server layout used in the paper

```
<REPO_ROOT>/                         # C:\Yang\光谱 on the paper server
├── specagent_unified_baselines_v3/  # baselines + LLM configs
├── baseline_outputs_v3_unified/     # unified v3 outputs/tables
├── SpecAgent/                       # single-agent engine repository
├── SPECAGENT_M5_DIAG_RUN/           # agent deployment for Figure 11
├── GENERAL_AGENT_BASELINE_V1/       # general code-agent baseline
├── TECATOR_FAT_PROTEIN_WATER_CAMPAIGN/
├── SPECAGENT_FULL_V2/               # FULL_V2 confirmatory results
└── ...
```

## Data assets

The raw spectra remain in their original locations (public datasets and author-owned
Cargill/Córdoba assets). Verify each file against `data/dataset_manifest.csv` and each
split against `data/splits/` before running. The ClsSuite Córdoba 468 experiment uses
`data/splits/cordoba_468_5x3_frozen_splits.json`; the 419-sample `cordoba_grain`
25-fold split is intentionally not used for that table.

## LLM configuration

`baselines/unified_v3/llm_endpoints.yaml` defines the five slots
(DeepSeek_Flash, Hy4_Flash, MiMo_V2_6_Flash, Kimi_K2_6, Step_5_Preview) and their
model IDs/endpoints. Provide credentials only through environment variables named in
`api_key_env` (e.g. `TOKENHUB_DEEPSEEK_API_KEY`) or `LLM_<SLOT>_API_KEY`. No keys are
stored in this repository.

The paper runs used:
- DeepSeek_Flash (TokenHub `deepseek/deepseek-flash`, plus official `deepseek-flash`
  fallback when the TokenHub key was unavailable)
- Hy4_Flash, MiMo_V2_6_Flash, Kimi_K2_6, Step_5_Preview via TokenHub
- General-agent baseline: official DeepSeek `deepseek-flash`, temperature 0, 20-step /
  15-minute limits, 120-s code timeout, strict `predictions.csv` validation.

## Determinism

- All splits are frozen JSON files; seeds are recorded per fold.
- ML/DL fit times and metrics are reproducible given the fixed environments; GPU
  non-determinism can affect exact DL weights but the paper reports the original runs.
- LLM outputs are stochastic; the archived run IDs, responses and usage receipts are
  the record of the reported values. Query-level stores are not included to keep the
  repository lightweight; they can be regenerated or requested from the authors.

## Known caveats

- `baseline_outputs_v3_unified` Córdoba Wheat regression rows used a mismatched maize
  fold file and were removed from the paper; this repository uses Córdoba Grain 468
  for classification and does not include that invalid regression comparison.
- Table 5 Tecator values use 14 of the 15 frozen folds (r1f1 absent in the archived OOF);
  the controls script includes the exact reconstructed 14-fold splits.
- Many scripts keep the original server paths as defaults; override via CLI arguments
  or adapt the `ROOT`/`V3_ROOT` constants for a new machine.
