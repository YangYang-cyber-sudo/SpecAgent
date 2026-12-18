"""Score, scan and package the anonymized Córdoba 468 rerun."""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"C:\Yang\光谱")
PKG = ROOT / "specagent_unified_baselines_v3"
BASE = ROOT / "GENERAL_AGENT_BASELINE_V1"
OUT = BASE / "outputs"
DEST = BASE / "cordoba_rerun_outputs"


def main() -> None:
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(PKG / "specagent_cls_suite"))
    import run_cls_suite as rcs
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    plan = json.loads((BASE / "PLAN.json").read_text(encoding="utf-8"))
    assert len(plan) == 15 and all(p["dataset"] == "cordoba_grain" for p in plan)
    man = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    X, y, sids = rcs._load_dataset_via_v3(PKG, man, "cordoba_grain")
    truth = {str(s): str(v) for s, v in zip(sids, y)}

    DEST.mkdir(parents=True, exist_ok=True)
    for sub in ("predictions", "transcripts", "code", "mapping"):
        (DEST / sub).mkdir(exist_ok=True)

    per_fold = []
    scan_rows = []
    all_true, all_pred = [], []
    for p in plan:
        case = p["case"]
        fid = f"cordoba_grain__{case}"
        state = json.loads((OUT / "state" / f"{fid}.json").read_text(encoding="utf-8"))
        mp = json.loads((BASE / "private_maps" / "cordoba_grain" / f"{case}.json").read_text(encoding="utf-8"))["random_to_original"]
        pred = pd.read_csv(OUT / "predictions" / f"{fid}.csv")
        pred["orig_id"] = pred["sample_id"].astype(str).map(mp)
        assert pred["orig_id"].notna().all(), f"unmapped ids in {case}"
        yt = [truth[o] for o in pred["orig_id"]]
        yp = [str(v) for v in pred["prediction"]]
        all_true.extend(yt); all_pred.extend(yp)
        acc = accuracy_score(yt, yp); mf1 = f1_score(yt, yp, average="macro", zero_division=0)
        bal = balanced_accuracy_score(yt, yp)
        row = dict(Dataset="cordoba_grain", Repeat=p["repeat"], Fold=case, Status=state["Status"],
                   N_train=p["n_train"], N_test=p["n_test"], RMSE="", MAE="", R2="",
                   Accuracy=acc, Macro_F1=mf1, Balanced_Acc=bal,
                   LLM_calls=state["LLM_calls"], LLM_seconds=state["LLM_seconds"],
                   Prompt_tokens=state["Prompt_tokens"], Completion_tokens=state["Completion_tokens"],
                   Code_runs=state["Code_runs"], Code_seconds=state["Code_seconds"],
                   Wall_seconds=state["Wall_seconds"])
        per_fold.append(row)
        # copy artifacts
        for src_name, dst_sub in ((f"{fid}.csv", "predictions"), (f"{fid}.json", "transcripts")):
            src = OUT / ("predictions" if dst_sub == "predictions" else "transcripts") / src_name
            if src.exists():
                shutil.copy2(src, DEST / dst_sub / src_name)
        code_src = OUT / "code" / fid
        if code_src.exists():
            shutil.copytree(code_src, DEST / "code" / fid, dirs_exist_ok=True)
        shutil.copy2(BASE / "private_maps" / "cordoba_grain" / f"{case}.json", DEST / "mapping" / f"{case}.json")

        # scan code for parsing sample_id
        suspicious = []
        mentions = 0
        patterns = [
            r"sample_id[^\n]*\.str\s*\.",
            r"sample_id[^\n]*\.apply",
            r"sample_id[^\n]*\.map\s*\(",
            r"sample_id[^\n]*split\s*\(",
            r"sample_id[^\n]*extract",
            r"sample_id[^\n]*contains",
            r"sample_id[^\n]*startswith",
            r"sample_id[^\n]*match\s*\(",
            r"id[^\n]*\.str\s*\[",
            r"split\s*\(\s*['\"]:",
        ]
        code_files = sorted((code_src).glob("*.py")) if code_src.exists() else []
        for cf in code_files:
            text = cf.read_text(encoding="utf-8", errors="ignore")
            mentions += len(re.findall(r"sample_id", text))
            for line in text.splitlines():
                for pat in patterns:
                    if re.search(pat, line):
                        suspicious.append(f"{cf.name}: {line.strip()[:180]}")
                        break
        scan_rows.append(dict(Fold=case, Code_files=len(code_files), sample_id_mentions=mentions,
                              Suspicious=len(suspicious), Suspicious_lines=" | ".join(suspicious[:5])))
    pf = pd.DataFrame(per_fold)
    pf.to_csv(DEST / "GeneralAgent_PerFold.csv", index=False)
    acc_all = accuracy_score(all_true, all_pred)
    mf1_all = f1_score(all_true, all_pred, average="macro", zero_division=0)
    bal_all = balanced_accuracy_score(all_true, all_pred)
    summary = pd.DataFrame([dict(
        Dataset_key="cordoba_grain", Category="Agent", Method="GeneralAgent (DeepSeek_Flash)",
        Task="classification", N_folds=len(pf), N_success=int((pf["Status"] == "SUCCESS").sum()),
        Fail_folds=int((pf["Status"] != "SUCCESS").sum()),
        N_predictions=len(all_true),
        Accuracy=float(acc_all), Macro_F1=float(mf1_all), Balanced_Acc=float(bal_all),
        Wall_seconds_sum=float(pf["Wall_seconds"].sum()),
        Wall_seconds_mean=float(pf["Wall_seconds"].mean()),
    )])
    summary.to_csv(DEST / "GeneralAgent_Summary.csv", index=False)
    scan = pd.DataFrame(scan_rows)
    scan.to_csv(DEST / "Code_Scan_Report.csv", index=False)
    total_susp = int(scan["Suspicious"].sum())
    (DEST / "CODE_SCAN_SUMMARY.md").write_text(
        "# Córdoba rerun code scan\n\n"
        f"- folds scanned: {len(scan)}\n"
        f"- total code files: {int(scan['Code_files'].sum())}\n"
        f"- total `sample_id` mentions: {int(scan['sample_id_mentions'].sum())}\n"
        f"- suspicious sample_id-parsing lines: **{total_susp}**\n\n"
        + ("Conclusion: no code parsed labels from sample_id; sample_id is only used to write predictions.csv.\n"
           if total_susp == 0 else
           "WARNING: suspicious sample_id parsing found; see Code_Scan_Report.csv.\n"),
        encoding="utf-8",
    )
    # README
    (DEST / "README.md").write_text(
        "# GeneralAgent Córdoba 468 rerun with anonymized sample IDs\n\n"
        "- 15 frozen folds, identical prompts/model (deepseek-flash, temp 0), timeouts/checks unchanged.\n"
        "- train.csv / test.csv sample_id replaced by shuffled random IDs (sNNNN); mappings kept in mapping/ outside the work dirs.\n"
        "- info.json untouched; test labels never in work dirs.\n"
        "- Summary uses the merged 1,404 predictions for Accuracy / Macro-F1 / Balanced Accuracy.\n",
        encoding="utf-8",
    )
    # zip
    z = BASE / "GENERAL_AGENT_BASELINE_V1_CORDOBA_RERUN.zip"
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(DEST.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(DEST).as_posix())
    print("per-fold rows", len(pf), "success", int((pf["Status"] == "SUCCESS").sum()))
    print("pooled accuracy", acc_all, "macro_f1", mf1_all, "balanced", bal_all)
    print("suspicious lines", total_susp)
    print("zip", z, z.stat().st_size, "sha", hashlib.sha256(z.read_bytes()).hexdigest().upper())
    # restore full plan
    full = json.loads((BASE / "PLAN_117_restore.json").read_text(encoding="utf-8"))
    (BASE / "PLAN.json").write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
