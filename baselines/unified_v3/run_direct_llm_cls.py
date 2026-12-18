"""Direct-LLM baseline (v3 models_llm.py protocol) for the classification suite.

One query per test spectrum: cosine top-5 training spectra (full spectra), 32 equally
spaced channels, strict JSON class label, temperature 0 (Kimi: endpoint default).

Experiments / frozen splits:
  * Olives classification learning curve: 12 subsets x 46 fixed test samples = 552 queries
  * Cordoba Grain 468: 15 frozen folds (5x3) -> 1,404 queries
  5 slots -> 9,780 queries.
"""
from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import sqlite3
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PKG = pathlib.Path(__file__).resolve().parent
OUT = PKG / "specagent_cls_direct_llm_outputs"
SLOTS = ["DeepSeek_Flash", "Hy4_Flash", "Step_5_Preview", "MiMo_V2_6_Flash", "Kimi_K2_6"]


def load_keys() -> None:
    p = PKG / "llm_keys.env"
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_dataset(key: str):
    import data_loaders as dl
    import dataset_registry as reg

    manifest = json.loads((PKG / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    entry = manifest["blocks"]["B"][key]
    spec = next(dict(d) for d in reg.DATASETS if d.get("key") == key)
    spec["data_file"] = entry["data_file"]
    ds = dl.load_dataset(spec, entry["data_file"])
    X = np.asarray(ds.X, dtype=float)
    y = np.asarray(ds.y)
    sids = [str(s) for s in ds.ids]
    return X, y, sids


def main() -> None:
    load_keys()
    sys.path.insert(0, str(PKG))
    import models_llm as m

    OUT.mkdir(parents=True, exist_ok=True)
    endpoints = m.load_endpoints(
        PKG / "llm_endpoints.yaml",
        resolved_path=PKG / "baseline_outputs_v3_unified" / "llm_endpoints_resolved.json",
        slots=SLOTS,
    )
    print("endpoints:")
    for s in SLOTS:
        ep = endpoints[s]
        print(f"  {s:18s} configured={ep.configured} model={ep.model_id} base={ep.base_url} max_tokens={ep.max_tokens} temp={ep.temperature}")

    # ---------------- build jobs ----------------
    olive_X, olive_y, olive_ids = load_dataset("olives_cultivar")
    cord_X, cord_y, cord_ids = load_dataset("cordoba_grain")
    olive_split = json.loads((PKG / "specagent_cls_suite_outputs" / "olives_lc_frozen_splits.json").read_text(encoding="utf-8"))
    cord_split = json.loads((PKG / "specagent_cls_suite_outputs" / "cordoba_468_5x3_frozen_splits.json").read_text(encoding="utf-8"))

    def make_jobs(X, y, sids, cases, exp, allowed):
        idx = {s: i for i, s in enumerate(sids)}
        jobs = []
        expected = 0
        for case in cases:
            tr_ids = [str(s) for s in case["train"]]
            te_ids = [str(s) for s in case["test"]]
            xtr = X[[idx[s] for s in tr_ids]]
            ytr = y[[idx[s] for s in tr_ids]]
            xte = X[[idx[s] for s in te_ids]]
            expected += len(te_ids)
            gen = m.build_messages("classification", exp, xtr, ytr, xte, allowed=allowed)
            for sid, (msgs, _near) in zip(te_ids, gen):
                jobs.append(m.LLMJob(
                    qkey=f"{exp}|{case['key']}|{sid}",
                    block="B", dataset=exp, case_key=str(case["key"]), sample_id=sid,
                    messages=msgs, task="classification", allowed=tuple(allowed),
                ))
        return jobs, expected

    olive_allowed = sorted({str(v) for v in olive_y})
    cord_allowed = sorted({str(v) for v in cord_y})
    olive_jobs, olive_expected = make_jobs(olive_X, olive_y, olive_ids, olive_split, "olives_lc", olive_allowed)
    cord_jobs, cord_expected = make_jobs(cord_X, cord_y, cord_ids, cord_split, "cordoba_468", cord_allowed)
    print(f"jobs: olives={len(olive_jobs)} (expected {olive_expected}), cordoba={len(cord_jobs)} (expected {cord_expected})")
    assert olive_expected == 552, olive_expected
    assert cord_expected == 1404, cord_expected

    jobs_by_slot = {s: olive_jobs + cord_jobs for s in SLOTS}
    counters = m.run_llm_jobs(jobs_by_slot, endpoints, OUT, retry_invalid=True)
    print("run counters:", {s: {k: counters[s][k] for k in ("ok", "invalid", "failed", "cached") if k in counters[s]} for s in SLOTS})

    # ---------------- evaluate ----------------
    def read_rows(slot):
        con = sqlite3.connect((OUT / "llm" / f"{slot}.sqlite").as_uri() + "?mode=ro", uri=True)
        rows = con.execute(
            "select qkey,case_key,sample_id,status,prediction,usage,model_id from queries"
        ).fetchall()
        con.close()
        return rows

    olive_true = {s: str(v) for s, v in zip(olive_ids, olive_y)}
    cord_true = {s: str(v) for s, v in zip(cord_ids, cord_y)}
    cases_meta = {c["key"]: c for c in olive_split + cord_split}

    summary_ol, summary_co, percase, receipts = [], [], [], []
    for slot in SLOTS:
        rows = read_rows(slot)
        by_case = defaultdict(list)
        total_tokens, model_ids, valid = 0, set(), 0
        for qkey, case_key, sid, status, pred, usage, model_id in rows:
            model_ids.add(model_id)
            try:
                total_tokens += int((json.loads(usage) or {}).get("total_tokens") or 0)
            except Exception:
                pass
            if status == "OK":
                valid += 1
                exp = "olives_lc" if qkey.startswith("olives_lc|") else "cordoba_468"
                truth = (olive_true if exp == "olives_lc" else cord_true)[sid]
                label = pred
                if isinstance(label, str):
                    try:
                        label = json.loads(label)
                    except Exception:
                        label = label.strip().strip('"')
                by_case[(exp, case_key)].append((truth, str(label)))
        exp_counts = defaultdict(lambda: [0, 0])
        for (exp, case_key), pairs in by_case.items():
            yt = [p[0] for p in pairs]
            yp = [p[1] for p in pairs]
            acc = accuracy_score(yt, yp)
            mf1 = f1_score(yt, yp, average="macro", zero_division=0)
            bal = balanced_accuracy_score(yt, yp)
            meta = cases_meta[case_key]
            percase.append(dict(Slot=slot, Experiment=exp, Case=case_key, Size=meta.get("size", ""),
                                Rep=meta.get("rep", ""), Fold=meta.get("fold", ""),
                                Valid=len(pairs), Accuracy=acc, Macro_F1=mf1, Balanced_Accuracy=bal))
            exp_counts[exp][0] += len(pairs)
        exp_counts["olives_lc"][1] = 552
        exp_counts["cordoba_468"][1] = 1404
        for exp in ("olives_lc", "cordoba_468"):
            summary_metrics = dict(Valid=exp_counts[exp][0], Expected=exp_counts[exp][1],
                                   Coverage=exp_counts[exp][0] / exp_counts[exp][1])
            receipts.append(dict(Slot=slot, model_id=", ".join(sorted(model_ids)), Experiment=exp,
                                 Calls=len(jobs_by_slot[slot]), Valid=summary_metrics["Valid"],
                                 Expected=summary_metrics["Expected"], Coverage=summary_metrics["Coverage"],
                                 Total_tokens=total_tokens))
        # aggregate: olives by size over 3 reps; cordoba over 15 folds
        for size in (20, 40, 80, 120):
            rs = [r for r in percase if r["Slot"] == slot and r["Experiment"] == "olives_lc" and r["Size"] == size]
            if not rs:
                continue
            summary_ol.append(dict(
                Slot=slot, Size=str(size), Category="LLM", Method=slot,
                Acc_mean=float(np.mean([r["Accuracy"] for r in rs])), Acc_sd=float(np.std([r["Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                MacroF1_mean=float(np.mean([r["Macro_F1"] for r in rs])), MacroF1_sd=float(np.std([r["Macro_F1"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                BalAcc_mean=float(np.mean([r["Balanced_Accuracy"] for r in rs])), BalAcc_sd=float(np.std([r["Balanced_Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                N_cases=len(rs), Valid=552, Coverage=552 / 552,
            ))
        rs = [r for r in percase if r["Slot"] == slot and r["Experiment"] == "cordoba_468"]
        if rs:
            summary_co.append(dict(
                Slot=slot, Category="LLM", Method=slot,
                Acc_mean=float(np.mean([r["Accuracy"] for r in rs])), Acc_sd=float(np.std([r["Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                MacroF1_mean=float(np.mean([r["Macro_F1"] for r in rs])), MacroF1_sd=float(np.std([r["Macro_F1"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                BalAcc_mean=float(np.mean([r["Balanced_Accuracy"] for r in rs])), BalAcc_sd=float(np.std([r["Balanced_Accuracy"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                N_folds=len(rs), Valid=1404, Coverage=1404 / 1404,
            ))

    def write_csv(path, rows, fields):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    write_csv(OUT / "DirectLLM_Olives_LC_Summary.csv", summary_ol,
              ["Slot", "Size", "Category", "Method", "Acc_mean", "Acc_sd", "MacroF1_mean", "MacroF1_sd",
               "BalAcc_mean", "BalAcc_sd", "N_cases", "Valid", "Coverage"])
    write_csv(OUT / "DirectLLM_Cordoba468_Summary.csv", summary_co,
              ["Slot", "Category", "Method", "Acc_mean", "Acc_sd", "MacroF1_mean", "MacroF1_sd",
               "BalAcc_mean", "BalAcc_sd", "N_folds", "Valid", "Coverage"])
    write_csv(OUT / "DirectLLM_PerCase.csv", percase,
              ["Slot", "Experiment", "Case", "Size", "Rep", "Fold", "Valid", "Accuracy", "Macro_F1", "Balanced_Accuracy"])
    with (OUT / "receipts.jsonl").open("w", encoding="utf-8") as f:
        for r in receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Olives summary:")
    for r in summary_ol:
        print(f"  {r['Slot']:18s} n={r['Size']:>3s} MacroF1={r['MacroF1_mean']:.4f} Acc={r['Acc_mean']:.4f}")
    print("Cordoba summary:")
    for r in summary_co:
        print(f"  {r['Slot']:18s} MacroF1={r['MacroF1_mean']:.4f} Acc={r['Acc_mean']:.4f} Coverage={r['Coverage']:.4f}")
    print("receipts:")
    for r in receipts:
        print("  ", r)


if __name__ == "__main__":
    main()
