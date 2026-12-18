# Data and splits

Raw spectra are **not redistributed** in this repository. The code expects them under
the server layout documented in `../docs/REPRODUCIBILITY.md`. This directory contains:

- `splits/` : the frozen outer splits used by all tables and figures
- `folds/`  : train-only inner folds for the 11 main datasets
- `dataset_manifest.csv` : dataset keys, targets, source data file names and SHA256

Datasets used in the paper:
- Corn M5 / MP5 / MP6 (Cargill; public benchmark, `corn.mat`)
- Tecator (public; 193 deduplicated spectra, 100 channels)
- Coffee–Barley mixture, NIR Shootout 2002, Olives cultivar, Córdoba (wheat/maize/grain), Gasoline octane
- Córdoba 468 classification uses the ClsSuite frozen `cordoba_468_5x3_frozen_splits.json`
  (barley 178 / maize 141 / wheat 149); the 419-sample `cordoba_grain` 25-fold split is not used for that table.

Please obtain datasets from their original sources/owners and verify the SHA256 values
against `dataset_manifest.csv` before running.
