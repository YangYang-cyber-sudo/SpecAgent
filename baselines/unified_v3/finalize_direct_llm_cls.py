"""Finalize Direct-LLM classification baseline: metrics, CSV, receipts and zip."""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sqlite3
import sys
import zipfile
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PKG = pathlib.Path(__file__).resolve().parent
OUT = PKG / "specagent_cls_direct_llm_outputs"
SLOTS = ["DeepSeek_Flash", "Hy4_Flash", "Step_5_Preview", "MiMo_V2_6_Flash", "Kimi_K2_6"]
EXPECTED = {"olives_lc": 552, "cordoba_468": 1404}


def main() -> None:
    sys.path.insert(0, str(PKG))
    import run_direct_llm_cls as d

    olive_X, olive_y, olive_ids = d.load_dataset("olives_cultivar")
    cord_X, cord_y, cord_ids = d.load_dataset("cordoba_grain")
    olive_split = json.loads((PKG / "specagent_cls_suite_outputs" / "olives_lc_frozen_splits.json").read_text(encoding="utf-8"))
    cord_split = json.loads((PKG / "specagent_cls_suite_outputs" / "cordoba_468_5x3_frozen_splits.json").read_text(encoding="utf-8"))
    olive_true = {s: str(v) for s, v in zip(olive_ids, olive_y)}
    cord_true = {s: str(v) for s, v in zip(cord_ids, cord_y)}
    cases_meta = {c["key"]: c for c in olive_split + cord_split}

    percase, summary_ol, summary_co, model_summary, receipts = [], [], [], [], []
    for slot in SLOTS:
        con = sqlite3.connect((OUT / "llm" / f"{slot}.sqlite").as_uri() + "?mode=ro", uri=True)
        rows = con.execute("select qkey,case_key,sample_id,status,prediction,usage,model_id,error from queries").fetchall()
        con.close()
        by_case = defaultdict(list)
        tokens = defaultdict(int)
        valid_by_exp = defaultdict(int)
        model_ids = set()
        for qkey, case_key, sid, status, pred, usage, model_id, error in rows:
            model_ids.add(model_id)
            exp = "olives_lc" if qkey.startswith("olives_lc|") else "cordoba_468"
            try:
                tokens[exp] += int((json.loads(usage) or {}).get("total_tokens") or 0)
            except Exception:
                pass
            if status != "OK":
                continue
            valid_by_exp[exp] += 1
            label = pred
            if isinstance(label, str):
                try:
                    label = json.loads(label)
                except Exception:
                    label = label.strip().strip('"')
            truth = (olive_true if exp == "olives_lc" else cord_true)[sid]
            by_case[(exp, case_key)].append((truth, str(label)))
        for (exp, case_key), pairs in by_case.items():
            yt = [p[0] for p in pairs]
            yp = [p[1] for p in pairs]
            meta = cases_meta[case_key]
            percase.append(dict(
                Slot=slot, Experiment=exp, Case=case_key, Size=meta.get("size", ""),
                Rep=meta.get("rep", ""), Fold=meta.get("fold", ""), Valid=len(pairs),
                Accuracy=accuracy_score(yt, yp),
                Macro_F1=f1_score(yt, yp, average="macro", zero_division=0),
                Balanced_Accuracy=balanced_accuracy_score(yt, yp),
            ))
        for size in (20, 40, 80, 120):
            rs = [r for r in percase if r["Slot"] == slot and r["Experiment"] == "olives_lc" and r["Size"] == size]
            if not rs:
                continue
            summary_ol.append(dict(
                Slot=slot, Size=str(size), Category="LLM", Method=slot,
                Acc_mean=float(np.mean([r["Accuracy"] for r in rs])),
                Acc_sd=float(np.std([r["Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                MacroF1_mean=float(np.mean([r["Macro_F1"] for r in rs])),
                MacroF1_sd=float(np.std([r["Macro_F1"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                BalAcc_mean=float(np.mean([r["Balanced_Accuracy"] for r in rs])),
                BalAcc_sd=float(np.std([r["Balanced_Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                N_cases=len(rs), Valid=int(sum(r["Valid"] for r in rs)),
                Expected=len(rs) * 46, Coverage=float(sum(r["Valid"] for r in rs) / (len(rs) * 46)),
            ))
        rs = [r for r in percase if r["Slot"] == slot and r["Experiment"] == "cordoba_468"]
        if rs:
            summary_co.append(dict(
                Slot=slot, Category="LLM", Method=slot,
                Acc_mean=float(np.mean([r["Accuracy"] for r in rs])),
                Acc_sd=float(np.std([r["Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                MacroF1_mean=float(np.mean([r["Macro_F1"] for r in rs])),
                MacroF1_sd=float(np.std([r["Macro_F1"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                BalAcc_mean=float(np.mean([r["Balanced_Accuracy"] for r in rs])),
                BalAcc_sd=float(np.std([r["Balanced_Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                N_folds=len(rs), Valid=int(sum(r["Valid"] for r in rs)),
                Expected=1404, Coverage=float(sum(r["Valid"] for r in rs) / 1404),
            ))
        model_summary.append(dict(
            Slot=slot, Category="LLM", Method=slot, model_id=", ".join(sorted(m for m in model_ids if m)),
            Olives_Valid=valid_by_exp["olives_lc"], Olives_Expected=552,
            Olives_Coverage=valid_by_exp["olives_lc"] / 552,
            Cordoba_Valid=valid_by_exp["cordoba_468"], Cordoba_Expected=1404,
            Cordoba_Coverage=valid_by_exp["cordoba_468"] / 1404,
            Total_tokens=sum(tokens.values()),
        ))
        for exp in ("olives_lc", "cordoba_468"):
            receipts.append(dict(
                Slot=slot, model_id=", ".join(sorted(m for m in model_ids if m)),
                Experiment=exp, Calls=EXPECTED[exp], Valid=valid_by_exp[exp], Expected=EXPECTED[exp],
                Coverage=valid_by_exp[exp] / EXPECTED[exp], Total_tokens=tokens[exp],
            ))

    def write_csv(path, rows, fields):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    write_csv(OUT / "DirectLLM_Olives_LC_Summary.csv", summary_ol,
              ["Slot", "Size", "Category", "Method", "Acc_mean", "Acc_sd", "MacroF1_mean", "MacroF1_sd",
               "BalAcc_mean", "BalAcc_sd", "N_cases", "Valid", "Expected", "Coverage"])
    write_csv(OUT / "DirectLLM_Cordoba468_Summary.csv", summary_co,
              ["Slot", "Category", "Method", "Acc_mean", "Acc_sd", "MacroF1_mean", "MacroF1_sd",
               "BalAcc_mean", "BalAcc_sd", "N_folds", "Valid", "Expected", "Coverage"])
    write_csv(OUT / "DirectLLM_Model_Summary.csv", model_summary,
              ["Slot", "Category", "Method", "model_id", "Olives_Valid", "Olives_Expected", "Olives_Coverage",
               "Cordoba_Valid", "Cordoba_Expected", "Cordoba_Coverage", "Total_tokens"])
    write_csv(OUT / "DirectLLM_PerCase.csv", percase,
              ["Slot", "Experiment", "Case", "Size", "Rep", "Fold", "Valid", "Accuracy", "Macro_F1", "Balanced_Accuracy"])
    with (OUT / "receipts.jsonl").open("w", encoding="utf-8") as f:
        for r in receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # package
    z = PKG / "SpecAgent_ClsSuite_DirectLLM_5Models_RESULTS.zip"
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as fh:
        for slot in SLOTS:
            for p in sorted((OUT / "llm").glob(f"{slot}.*")):
                if p.is_file():
                    fh.write(p, f"per_model/{slot}/{p.name}")
        for p in sorted(OUT.glob("DirectLLM_*.csv")):
            fh.write(p, f"combined/{p.name}")
        for p in [OUT / "receipts.jsonl"]:
            fh.write(p, f"combined/{p.name}")
        readme = [
            "SpecAgent classification suite - Direct LLM baseline (v3 models_llm.py protocol)",
            "slots: " + ", ".join(SLOTS),
            "queries: Córdoba 1,404 + Olives 552 = 1,956 per model; 9,780 total",
            "protocol: cosine top-5 training spectra, 32 equally spaced channels, temperature 0 (Kimi endpoint default),",
            "strict JSON {'prediction': '<label>'}, no tools, one query per test sample",
            "per_model/<slot>/: <slot>.sqlite + <slot>.jsonl (per-query audit)",
            "combined/: summaries, per-case metrics, model summary with coverage, receipts with model_id and token usage",
        ]
        fh.writestr("README.txt", "\n".join(readme) + "\n")
        manifest = []
        for p in sorted(OUT.glob("DirectLLM_*.csv")):
            manifest.append((f"combined/{p.name}", hashlib.sha256(p.read_bytes()).hexdigest()))
        fh.writestr("SHA256_MANIFEST.csv", "path,sha256\n" + "\n".join(f"{p},{h}" for p, h in manifest) + "\n")
    print("zip", z, z.stat().st_size)
    print("sha", hashlib.sha256(z.read_bytes()).hexdigest().upper())
    print("model summary:")
    for r in model_summary:
        print(r)
    print("olives summary:")
    for r in summary_ol:
        print(f"  {r['Slot']:18s} n={r['Size']:>3s} MacroF1={r['MacroF1_mean']:.4f} Valid={r['Valid']}/{r['Expected']}")
    print("cordoba summary:")
    for r in summary_co:
        print(f"  {r['Slot']:18s} MacroF1={r['MacroF1_mean']:.4f} Valid={r['Valid']}/{r['Expected']}")


if __name__ == "__main__":
    main()
