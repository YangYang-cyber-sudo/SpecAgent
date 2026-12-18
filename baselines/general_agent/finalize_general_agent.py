"""Finalize GENERAL_AGENT_BASELINE_V1: score folds, build summaries, RUN_INFO, zip."""
from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"C:\Yang\光谱")
PKG = ROOT / "specagent_unified_baselines_v3"
BASE = ROOT / "GENERAL_AGENT_BASELINE_V1"
OUT = BASE / "outputs"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "specagent_cls_suite"))

from score import cls_metrics, reg_metrics  # noqa: E402


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def load_truth() -> dict:
    import data_loaders as dl
    import dataset_registry as reg
    import run_cls_suite as rcs

    man = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    truth = {}
    regmap = {d["key"]: d for d in reg.DATASETS}
    keys = ["gasoline_octane", "corn_m5_moisture", "corn_mp5_protein", "corn_mp6_protein",
            "tecator_fat", "tecator_water", "tecator_protein", "coffee_barley", "shootout_assay", "olives_cultivar"]
    for key in keys:
        block = "B" if key == "olives_cultivar" else "A"
        entry = man["blocks"][block][key]
        spec = dict(regmap[key]); spec["data_file"] = entry["data_file"]
        ds = dl.load_dataset(spec, entry["data_file"])
        truth[key] = {str(s): (float(v) if ds.task == "regression" else str(v)) for s, v in zip(ds.ids, ds.y)}
    X, y, sids = rcs._load_dataset_via_v3(PKG, man, "cordoba_grain")
    truth["cordoba_grain"] = {str(s): str(v) for s, v in zip(sids, y)}
    return truth


def main() -> None:
    plan = json.loads((BASE / "PLAN.json").read_text(encoding="utf-8"))
    truth = load_truth()
    rows = []
    for p in plan:
        ds, case = p["dataset"], p["case"]
        state_p = OUT / "state" / f"{ds}__{case}.json"
        rec = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else None
        row = dict(Dataset=ds, Repeat=p["repeat"], Fold=case,
                   Status=rec["Status"] if rec else "NOT_RUN", N_train=p["n_train"], N_test=p["n_test"],
                   RMSE="", MAE="", R2="", Accuracy="", Macro_F1="", Balanced_Acc="",
                   LLM_calls="", LLM_seconds="", Prompt_tokens="", Completion_tokens="",
                   Code_runs="", Code_seconds="", Wall_seconds="")
        pred_p = OUT / "predictions" / f"{ds}__{case}.csv"
        if rec:
            for k in ("LLM_calls", "LLM_seconds", "Prompt_tokens", "Completion_tokens", "Code_runs", "Code_seconds", "Wall_seconds"):
                row[k] = rec.get(k)
        if rec and rec["Status"] == "SUCCESS" and pred_p.exists():
            # read test ids from workdir via path
            work = pathlib.Path(p["path"])
            test_ids = pd.read_csv(work / "test.csv", usecols=["sample_id"])["sample_id"].astype(str).tolist()
            pred = pd.read_csv(pred_p)
            pmap = dict(zip(pred["sample_id"].astype(str), pred["prediction"]))
            yt = [truth[ds][s] for s in test_ids]
            yp = [pmap[s] for s in test_ids]
            if p["task"] == "regression":
                m = reg_metrics([float(v) for v in yt], [float(v) for v in yp])
                row.update(RMSE=m["RMSE"], MAE=m["MAE"], R2=m["R2"])
            else:
                m = cls_metrics([str(v) for v in yt], [str(v) for v in yp])
                row.update(Accuracy=m["Accuracy"], Macro_F1=m["Macro_F1"], Balanced_Acc=m["Balanced_Acc"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "GeneralAgent_PerFold.csv", index=False)
    # summaries
    summary = []
    for ds, g in df.groupby("Dataset", sort=False):
        ok = g[g["Status"] == "SUCCESS"]
        fail = int((g["Status"] != "SUCCESS").sum())
        task = "classification" if ds in ("olives_cultivar", "cordoba_grain") else "regression"
        if ds == "cordoba_grain":
            # per-fold metric mean (ClsSuite convention)
            if len(ok):
                if task == "regression":
                    vals = ok["RMSE"].astype(float)
                else:
                    vals = ok["Accuracy"].astype(float)
                metric = float(vals.mean())
            else:
                metric = None
        else:
            # per-repeat pooled metric over all fold predictions of that repeat, then mean over repeats
            vals = []
            for rep, gr in ok.groupby("Repeat"):
                yt, yp = [], []
                for _, r in gr.iterrows():
                    work = pathlib.Path(next(p["path"] for p in plan if p["dataset"] == ds and p["case"] == r["Fold"]))
                    test_ids = pd.read_csv(work / "test.csv", usecols=["sample_id"])["sample_id"].astype(str).tolist()
                    pred = pd.read_csv(OUT / "predictions" / f"{ds}__{r['Fold']}.csv")
                    pmap = dict(zip(pred["sample_id"].astype(str), pred["prediction"]))
                    yt.extend(truth[ds][s] for s in test_ids)
                    yp.extend(pmap[s] for s in test_ids)
                if task == "regression":
                    vals.append(reg_metrics([float(v) for v in yt], [float(v) for v in yp])["RMSE"])
                else:
                    vals.append(cls_metrics([str(v) for v in yt], [str(v) for v in yp])["Accuracy"])
            metric = float(np.mean(vals)) if vals else None
        row = dict(Dataset_key=ds, Category="Agent", Method="GeneralAgent (DeepSeek_Flash)",
                   Task=task, N_folds=len(g), N_success=len(ok), Fail_folds=fail,
                   Wall_seconds_sum=float(pd.to_numeric(g["Wall_seconds"], errors="coerce").fillna(0).sum()),
                   Wall_seconds_mean=float(pd.to_numeric(g["Wall_seconds"], errors="coerce").fillna(0).mean()),
                   N_test_total=int(g["N_test"].sum()))
        row["N_test_total"] = int(g["N_test"].sum())
        if task == "regression":
            row["RMSE"] = metric
        else:
            row["Accuracy"] = metric
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT / "GeneralAgent_Summary.csv", index=False)

    # RUN_INFO
    cfg = dict(base_url="https://api.deepseek.com/v1", model_id="deepseek-flash", temperature=0.0,
               max_tokens=16000, extra_body={}, slot="DeepSeek_Flash")
    run_info = dict(
        schema="GENERAL_AGENT_BASELINE_V1",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        code_sha256={
            "agent_runner.py": sha(BASE / "code" / "agent_runner.py"),
            "score.py": sha(BASE / "code" / "score.py"),
            "build_workdirs.py": sha(BASE / "code" / "build_workdirs.py"),
        },
        environment=dict(python=sys.version, platform=platform.platform(),
                         numpy=np.__version__, pandas=pd.__version__),
        llm=cfg,
        machine=dict(host=platform.node(), platform=platform.platform(),
                     python_executable=sys.executable,
                     gpu="NVIDIA GeForce RTX 4090 (CUDA 11.8, torch 2.7.1+cu118 per Machine_Identity.md)"),
        deviations=["TokenHub DeepSeek key returned HTTP 401; per user instruction the current official DeepSeek API was used: base_url=https://api.deepseek.com/v1, model_id=deepseek-flash."],
    )
    (OUT / "RUN_INFO.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=1), encoding="utf-8")
    # README
    readme = """# General LLM code-agent baseline V1

Agent: DeepSeek Flash writes Python, executes it in a per-fold working directory, observes stdout/stderr and iterates.
117 frozen folds (same splits/sample counts as the unified v3 tables and ClsSuite Córdoba 468).

Pilot fold corn_m5_moisture repeat1 fold1: SUCCESS (10 LLM calls, 187.3 s wall, predictions validated).
Scoring self-check reproduced PLSR Corn M5 RMSE=0.15454 and PLS-DA Cordoba accuracy=100%.

Deviation from the written spec: the TokenHub DeepSeek key currently returns HTTP 401, so per the user's
instruction the current official DeepSeek API was used (`https://api.deepseek.com/v1`, model `deepseek-flash`,
temperature 0). Prompts, folds, checks, timeouts and scoring are unchanged.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print("per-fold rows", len(df), "success", int((df["Status"] == "SUCCESS").sum()))
    print(summary)


if __name__ == "__main__":
    main()
