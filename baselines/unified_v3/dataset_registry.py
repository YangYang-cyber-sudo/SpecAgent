"""Registry of the Block A/B datasets and the Block C/D frozen assets.

Edit this file (not the code) if a source lives under a different name on the server.
``file_patterns`` are matched case-insensitively against the FILE NAME (or against the
repo-relative POSIX path when the pattern contains '/'). The first candidate that loads and
validates wins; ``discover_assets.py`` records every candidate and every failure.

Escape hatch for any dataset: drop ``<repo-root>/specagent_v3_inputs/<key>.npz`` with arrays
X (n,p), y (n,), optional sample_ids, groups, axis, train_mask/test_mask -- it takes priority.
Frozen outer splits are picked up from ``<repo-root>/**/frozen_splits/<key>.json`` (or the
patterns in ``split_patterns``); formats accepted are documented in data_loaders.parse_split_file.
"""
from __future__ import annotations

KFOLD_DEFAULT = {"type": "kfold", "folds": 5, "repeats": 3, "seed": 42}
OFFICIAL = {"type": "official", "folds": 5, "repeats": 3, "seed": 42}  # kfold settings = fallback only

_TECATOR_FULL = ["tecator*.csv", "tecator*.arff", "tecator*.xlsx", "tecator.txt", "tecator", "tecator_*.npz",
                 "tecator.npz", "meatspec*.csv"]
_CORN = ["corn.mat", "corn*.mat", "*corn*.zip"]
_CORDOBA = ["wheat_sensaifood_univcordoba*.csv", "*sensaifood*univcordoba*.zip", "*cordoba*dataset*.zip"]
_CORDOBA_ALL = ["*sensaifood*univcordoba*.zip", "*cordoba*dataset*.zip", "wheat_sensaifood_univcordoba*.csv",
                "maize_sensaifood_univcordoba*.csv"]

DATASETS = [
    # ---------------------------------------------------------------- Block A: regression
    dict(key="corn_m5_moisture", block="A", task="regression", dataset="Corn M5", target="Moisture",
         unit="%", domain="Agri-food (cereal grain)", loader="corn_mat", instrument="m5spec",
         file_patterns=_CORN, split_patterns=["CORN_M5_M5ONLY_5x3_V1_FINAL_RUNNER/protocol/M5ONLY_5x3_frozen.json", "CORN_M5_MOISTURE_PLSR_LITERATURE_V1_FINAL/folds/DS01_5x3_frozen.json"], protocol=KFOLD_DEFAULT),
    dict(key="corn_mp5_protein", block="A", task="regression", dataset="Corn MP5", target="Protein",
         unit="%", domain="Agri-food (cereal grain)", loader="corn_mat", instrument="mp5spec",
         file_patterns=_CORN, split_patterns=["SPECAGENT_MP5_HISTORICAL_RESULT_RECOVERY_V1/OUTER_EVAL/predictions"], protocol=KFOLD_DEFAULT),
    dict(key="corn_mp6_protein", block="A", task="regression", dataset="Corn MP6", target="Protein",
         unit="%", domain="Agri-food (cereal grain)", loader="corn_mat", instrument="mp6spec",
         file_patterns=_CORN, split_patterns=["*mp6*protein*/folds", "MP6_OIL_SVR_BO_V2/folds"], protocol=KFOLD_DEFAULT),
    dict(key="tecator_fat", block="A", task="regression", dataset="Tecator", target="Fat", unit="%",
         domain="Food (meat)", loader="tecator", file_patterns=_TECATOR_FULL, split_patterns=["SPECAGENT_FULL_V2/TECATOR_15FOLD_OUTER_MEMBERS.json", "SPECAGENT_EGTS_V1_3_2_TECATOR_FINAL/SPLITS/TECATOR_15FOLD_OUTER_MEMBERS.json"], protocol=OFFICIAL),
    dict(key="tecator_water", block="A", task="regression", dataset="Tecator", target="Water", unit="%",
         domain="Food (meat)", loader="tecator", file_patterns=_TECATOR_FULL, split_patterns=["SPECAGENT_FULL_V2/TECATOR_15FOLD_OUTER_MEMBERS.json", "SPECAGENT_EGTS_V1_3_2_TECATOR_FINAL/SPLITS/TECATOR_15FOLD_OUTER_MEMBERS.json"], protocol=OFFICIAL),
    dict(key="tecator_protein", block="A", task="regression", dataset="Tecator", target="Protein", unit="%",
         domain="Food (meat)", loader="tecator", file_patterns=_TECATOR_FULL, split_patterns=["SPECAGENT_FULL_V2/TECATOR_15FOLD_OUTER_MEMBERS.json", "SPECAGENT_EGTS_V1_3_2_TECATOR_FINAL/SPLITS/TECATOR_15FOLD_OUTER_MEMBERS.json"], protocol=OFFICIAL),
    dict(key="coffee_barley", block="A", task="regression", dataset="Coffee-Barley Mixture",
         target="Barley content", unit="% w/w", domain="Food (adulteration)", loader="table",
         file_patterns=["coffee_barley_nir.csv", "*coffee*barley*.csv"], target_column="% (w/w) of Barley",
         target_regex=r"barley", set_column="set", train_values=["training"],
         test_values=["internal_test", "external_test"], protocol=OFFICIAL),
    dict(key="shootout_assay", block="A", task="regression", dataset="NIR Shootout 2002", target="Assay",
         unit="mg", domain="Pharmaceutical (tablets)", loader="shootout_mat", instrument=1,
         train_parts=["calibrate", "validate"], test_parts=["test"],
         file_patterns=["nir_shootout_2002.mat", "*shootout*2002*.zip", "*shootout*.mat"], protocol=OFFICIAL),
    dict(key="cordoba_wheat_moisture", block="A", task="regression", dataset="Córdoba Wheat", target="Moisture",
         unit="%", domain="Agri-food (cereal grain)", loader="cordoba", cereals=["wheat"],
         file_patterns=_CORDOBA, split_patterns=["SPECAGENT_CORDOBA_REG_V11/formal_Moisture/FOLDS.json"], protocol=KFOLD_DEFAULT),
    dict(key="cordoba_wheat_protein", block="A", task="regression", dataset="Córdoba Wheat", target="Protein",
         unit="%", domain="Agri-food (cereal grain)", loader="cordoba", cereals=["wheat"],
         file_patterns=_CORDOBA, split_patterns=["SPECAGENT_CORDOBA_REG_V11/formal_Protein/FOLDS.json"], protocol=KFOLD_DEFAULT),
    dict(key="gasoline_octane", block="A", task="regression", dataset="Gasoline", target="Octane", unit="RON",
         domain="Petrochemical (fuel)", loader="table", target_column="octane", target_regex=r"octane",
         file_patterns=["gasoline*.csv", "gasoline*.xlsx", "*octane*.csv"], split_patterns=["SPECAGENT_GASOLINE_FIVE_ARM_FINAL/SPLITS/OUTER_SPLIT_FROZEN.json"], protocol=KFOLD_DEFAULT),
    # ---------------------------------------------------------------- Block B: classification
    dict(key="olives_cultivar", block="B", task="classification", dataset="Olives", target="Cultivar",
         unit=None, domain="Food (olive cultivar)", loader="table", file_patterns=["olives_nir.csv", "*olive*nir*.csv"],
         target_column="Class", id_column="Sample-id", set_column="set", train_values=["training"],
         test_values=["internal_test", "external_test"],
         label_map={"1": "Taggiasca", "2": "Leccino", "3": "Coquillo"}, protocol=OFFICIAL),
    dict(key="cordoba_grain", block="B", task="classification", dataset="Córdoba Grain", target="Cereal type",
         unit=None, domain="Agri-food (cereal type)", loader="cordoba", cereals=["maize", "barley", "wheat"],
         file_patterns=_CORDOBA_ALL, split_patterns=["SPECAGENT_CORDOBA_1998/classification_1998_sensitivity/FOLDS.json", "SPECAGENT_CORDOBA_1998/*/FOLDS.json"], protocol=KFOLD_DEFAULT),
]

SPLIT_PATTERNS = ["frozen_splits/{key}.json", "splits_v3/{key}.json", "{key}_frozen_split*.json",
                  "{key}_split*.json", "{key}_folds.json"]

# ------------------------------------------------------------------ Block C / D frozen assets
# Environment variables of the v2 suite (run_both.sh) are honoured first.
BLOCK_C_ASSETS = dict(
    v2_dir=dict(env="BASELINE_OUT", sub="table8", dir_name="table8", must_contain=["TRAIN_ONLY_FOLDS.json"],
                parent_hint="baseline_outputs_v2"),
    npz=dict(env="T8_NPZ", patterns=["DS02_Tecator_canonical193_fat_development.npz"]),
    plan=dict(env="T8_PLAN", patterns=["LC_FROZEN_SAMPLING_PLAN.json"]),
    archive=dict(env="T8_ARCHIVE", patterns=["TECATOR_LC240_FINAL_RESULTS.zip"]),
)
BLOCK_D_ASSETS = dict(
    v2_dir=dict(env="BASELINE_OUT", sub="table11", dir_name="table11", must_contain=["TRAIN_ONLY_FOLDS.json"],
                parent_hint="baseline_outputs_v2"),
    xlsx=dict(env="T11_XLSX", patterns=["USDA_61815136.xlsx"]),
    splits=dict(env="T11_SPLITS", dir_with=["seed_42.json", "seed_51.json"]),
    archive=dict(env="T11_ARCHIVE", patterns=["SPECAGENT_UNSEEN_SCHEME_A_FINAL_RESULTS.zip"]),
)


def by_key():
    return {d["key"]: d for d in DATASETS}
