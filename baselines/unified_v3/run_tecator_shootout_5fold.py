"""SpecAgent FULL_V2_DIVERSE on Tecator (fat/water/protein) and Shootout, 5 folds each.

Reuses the split-aligned SpecAgent implementation from `specagent_align_6tasks`
(candidate space + 2-round DeepSeek planner + train-only inner CV), restricted to
the first 5 frozen outer folds of each dataset to measure per-fold run time.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import time

import numpy as np

PKG = pathlib.Path(r"C:\Yang\光谱\specagent_unified_baselines_v3")
ALIGN = PKG / "specagent_align_6tasks"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ALIGN))

import run_align_6tasks as a6  # noqa: E402

OUT = PKG / "specagent_tecator_shootout_5fold_outputs"
TASKS = [
    {"key": "tecator_fat", "block": "A", "dataset": "Tecator", "target": "Fat", "task": "regression", "allow_derivatives": True},
    {"key": "tecator_water", "block": "A", "dataset": "Tecator", "target": "Water", "task": "regression", "allow_derivatives": True},
    {"key": "tecator_protein", "block": "A", "dataset": "Tecator", "target": "Protein", "task": "regression", "allow_derivatives": True},
    {"key": "shootout_assay", "block": "A", "dataset": "NIR Shootout 2002", "target": "Assay", "task": "regression", "allow_derivatives": True},
]
N_FOLDS = 5


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PKG / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    llm_cfg = a6.resolve_deepseek_config(PKG, slot_name="DeepSeek_Flash")
    planner = a6.SpecAgentLLMPlanner(llm_cfg=llm_cfg, mock=False)
    print("planner:", llm_cfg.get("slot"), llm_cfg.get("model_id"), llm_cfg.get("base_url"))
    con = a6._init_db(OUT / "tecator_shootout_state.sqlite")
    receipts = OUT / "receipts.jsonl"
    timing_rows = []
    summary_rows = []
    for spec in TASKS:
        X, y, sids, cases, inner_map = a6._load_v3_dataset_and_splits(PKG, manifest, spec)
        cases = cases[:N_FOLDS]
        print(f"\n>>> {spec['key']}: X={X.shape}, folds={len(cases)}")
        for i, case in enumerate(cases, 1):
            t0 = time.perf_counter()
            res = a6.run_single_task(spec, X, y, sids, [case], inner_map, planner, con, receipts, OUT, k_per_round=10)
            wall = time.perf_counter() - t0
            m = res
            timing_rows.append(dict(Dataset=spec["key"], Fold=case["key"], Wall_seconds=round(wall, 3),
                                    N_train=len(case["train"]), N_test=len(case["test"]),
                                    RMSE=m.get("RMSE"), MAE=m.get("MAE"), R2=m.get("R2")))
            summary_rows.append(dict(Dataset=spec["key"], Fold=case["key"],
                                     RMSE=m.get("RMSE"), MAE=m.get("MAE"), R2=m.get("R2"),
                                     Wall_seconds=round(wall, 3)))
            print(f"  {spec['key']} {i}/{len(cases)} {case['key']}: wall={wall:.1f}s RMSE={m.get('RMSE')}")
    con.close()
    with (OUT / "SpecAgent_Tecator_Shootout_5fold_timing.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys())); w.writeheader()
        for r in timing_rows: w.writerow(r)
    # dataset summary
    ds = {}
    for r in timing_rows:
        ds.setdefault(r["Dataset"], []).append(r)
    with (OUT / "SpecAgent_Tecator_Shootout_5fold_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dataset", "N_folds", "Wall_total_s", "Wall_mean_s", "RMSE_mean", "MAE_mean", "R2_mean"])
        for k, rs in ds.items():
            w.writerow([k, len(rs), round(sum(r["Wall_seconds"] for r in rs), 3),
                        round(sum(r["Wall_seconds"] for r in rs) / len(rs), 3),
                        round(float(np.mean([r["RMSE"] for r in rs])), 6),
                        round(float(np.mean([r["MAE"] for r in rs])), 6),
                        round(float(np.mean([r["R2"] for r in rs])), 6)])
    print("done")


if __name__ == "__main__":
    main()
