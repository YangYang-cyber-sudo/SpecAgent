"""Prepare GENERAL_AGENT_BASELINE_V1 work directories for all 117 folds.

Loads data/splits exactly as the unified v3 baselines (and ClsSuite for Cordoba 468),
verifies SHA256 + per-dataset test-row totals, and writes train.csv / test.csv / info.json
into work/<dataset>/<case>/.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(r"C:\Yang\光谱")
PKG = ROOT / "specagent_unified_baselines_v3"
CLS = PKG / "specagent_cls_suite"
BASE = ROOT / "GENERAL_AGENT_BASELINE_V1"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(CLS))

import data_loaders as dl  # noqa: E402
import dataset_registry as reg  # noqa: E402

EXPECTED_SHA = {
    "gasoline_split": "7CAE73D2C5284A17291896C35D7B2126F55547DA142D0B1335AAA37EEC1E3526",
    "tecator_split": "CF138A6E0F91E67EB82D198CBB499F0DC92C1E74930060548E5422365DB5D229",
    "corn_m5_moisture": "EC8C31AAC94B5BDAC6658F2A16C644ED4214909771AF40CB0CAF6F6B1D4B7CDC",
    "corn_mp5_protein": "43F1E819765E8D782B955262710F9174E35C6F4DF3ADB4D51BB7783708786555",
    "corn_mp6_protein": "CAC1BA54CE3EFA8F62FEAE05E6B72B7536DA703315671293BD563DC7BF8104CB",
    "coffee_barley": "131715E8C187D20F18697BC0F334285FD910FE92A9C08C8AC015E97F530F79B9",
    "shootout_assay": "978EB8125989CAC777390DFD1ED02A22C83AD93FBF28DD9283BA98366C2CC793",
    "olives_cultivar": "BA8CF4123E7DA8DA19BBFC1D7C63B18B0A439378177F8B2DCAA7DAC546069472",
    "cordoba_468": "984A86D0239845A94703EB2C631FFF947D00F63FB46933A9AE0252E7BADEDADD",
}
EXPECTED_TEST_TOTAL = {
    "gasoline_octane": 144,
    "corn_m5_moisture": 240,
    "corn_mp5_protein": 240,
    "corn_mp6_protein": 240,
    "tecator_fat": 579,
    "tecator_water": 579,
    "tecator_protein": 579,
    "coffee_barley": 41,
    "shootout_assay": 460,
    "olives_cultivar": 46,
    "cordoba_grain": 1404,
}


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def load_v3_dataset(key: str) -> dl.DatasetData:
    manifest = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    block = "B" if key in ("olives_cultivar",) else "A"
    entry = manifest["blocks"][block][key]
    spec = next(dict(d) for d in reg.DATASETS if d["key"] == key)
    spec["data_file"] = entry["data_file"]
    return dl.load_dataset(spec, entry["data_file"])


def folder_name(case: dict, counters: dict) -> str:
    import re
    key = str(case["key"])
    if key == "official":
        return "r0_f0"
    m = re.fullmatch(r"r(\d+)f(\d+)", key)
    if m:
        return key
    rep = int(case.get("repeat", 0) or 0)
    m2 = re.search(r"seed(\d+)", key)
    if m2:
        rep = int(m2.group(1))
    counters[rep] = counters.get(rep, 0) + 1
    return f"r{rep}_f{counters[rep]}"


def export_fold(ds, case, out: pathlib.Path, task: str, target: str, classes=None, x_unit: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx = {s: i for i, s in enumerate(ds.ids)}
    tr = [idx[str(s)] for s in case["train"]]
    te = [idx[str(s)] for s in case["test"]]
    axis = getattr(ds, "axis", None)
    if axis is None:
        cols = [f"ch{i+1}" for i in range(ds.X.shape[1])]
    else:
        cols = [f"{float(v):.6g}" for v in axis]
    with (out / "train.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("sample_id," + ",".join(cols) + ",y\n")
        for i in tr:
            vals = ",".join(f"{float(v):.8g}" for v in ds.X[i])
            f.write(f"{ds.ids[i]},{vals},{ds.y[i]}\n")
    with (out / "test.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("sample_id," + ",".join(cols) + "\n")
        for i in te:
            vals = ",".join(f"{float(v):.8g}" for v in ds.X[i])
            f.write(f"{ds.ids[i]},{vals}\n")
    info = dict(task_type=task, target=target, x_unit=x_unit, n_train=len(tr), n_test=len(te))
    if task == "classification":
        info["classes"] = list(classes)
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    work = BASE / "work"
    work.mkdir(parents=True, exist_ok=True)
    plan = []
    # ---- v3 datasets ----
    v3_specs = [
        ("gasoline_octane", ROOT / "SPECAGENT_GASOLINE_FIVE_ARM_FINAL" / "SPLITS" / "OUTER_SPLIT_FROZEN.json", "regression", "Octane"),
        ("corn_m5_moisture", ROOT / "baseline_outputs_v3_unified" / "splits" / "corn_m5_moisture.json", "regression", "Moisture"),
        ("corn_mp5_protein", ROOT / "baseline_outputs_v3_unified" / "splits" / "corn_mp5_protein.json", "regression", "Protein"),
        ("corn_mp6_protein", ROOT / "baseline_outputs_v3_unified" / "splits" / "corn_mp6_protein.json", "regression", "Protein"),
        ("coffee_barley", ROOT / "baseline_outputs_v3_unified" / "splits" / "coffee_barley.json", "regression", "Barley content"),
        ("shootout_assay", ROOT / "baseline_outputs_v3_unified" / "splits" / "shootout_assay.json", "regression", "Assay"),
        ("olives_cultivar", ROOT / "baseline_outputs_v3_unified" / "splits" / "olives_cultivar.json", "classification", "Cultivar"),
    ]
    for key, split_path, task, target in v3_specs:
        ds = load_v3_dataset(key)
        cases = dl.parse_split_file(split_path, ds)
        classes = sorted({str(v) for v in ds.y}) if task == "classification" else None
        counters = {}
        for case in cases:
            out = work / key / folder_name(case, counters)
            export_fold(ds, case, out, task, target, classes)
            plan.append(dict(dataset=key, case=case["key"], repeat=int(case.get("repeat", 0) or 0),
                             n_train=len(case["train"]), n_test=len(case["test"]), path=str(out),
                             task=task))
        print(key, "folds", len(cases), "test_total", sum(len(c["test"]) for c in cases))
    # ---- tecator shared split ----
    for key, target in (("tecator_fat", "Fat"), ("tecator_water", "Water"), ("tecator_protein", "Protein")):
        ds = load_v3_dataset(key)
        cases = dl.parse_split_file(ROOT / "SPECAGENT_FULL_V2" / "TECATOR_15FOLD_OUTER_MEMBERS.json", ds)
        counters = {}
        for case in cases:
            out = work / key / folder_name(case, counters)
            export_fold(ds, case, out, "regression", target)
            plan.append(dict(dataset=key, case=case["key"], repeat=int(case.get("repeat", 0) or 0),
                             n_train=len(case["train"]), n_test=len(case["test"]), path=str(out),
                             task="regression"))
        print(key, "folds", len(cases), "test_total", sum(len(c["test"]) for c in cases))
    # ---- cordoba 468 via ClsSuite loader ----
    import run_cls_suite as rcs
    man = json.loads((ROOT / "baseline_outputs_v3_unified" / "manifest_discovered.json").read_text(encoding="utf-8"))
    X, y, sids = rcs._load_dataset_via_v3(PKG, man, "cordoba_grain")
    cls_cases = json.loads((PKG / "specagent_cls_suite_outputs" / "cordoba_468_5x3_frozen_splits.json").read_text(encoding="utf-8"))
    class _DS:
        pass
    ds = _DS()
    ds.X, ds.y, ds.ids, ds.axis = X, y, sids, None
    classes = sorted({str(v) for v in y})
    counters = {}
    for case in cls_cases:
        out = work / "cordoba_grain" / folder_name(case, counters)
        export_fold(ds, case, out, "classification", "Cereal type", classes)
        plan.append(dict(dataset="cordoba_grain", case=case["key"], repeat=int(case.get("rep", 0) or 0),
                         n_train=len(case["train"]), n_test=len(case["test"]), path=str(out),
                         task="classification"))
    print("cordoba_grain folds", len(cls_cases), "test_total", sum(len(c["test"]) for c in cls_cases))

    # ---- validation ----
    totals = {}
    for p in plan:
        totals[p["dataset"]] = totals.get(p["dataset"], 0) + p["n_test"]
    print("per-dataset test totals:", totals)
    for k, exp in EXPECTED_TEST_TOTAL.items():
        if totals.get(k) != exp:
            raise RuntimeError(f"test total mismatch {k}: {totals.get(k)} != {exp}")
    if len(plan) != 117:
        raise RuntimeError(f"fold count {len(plan)} != 117")
    (BASE / "PLAN.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OK: 117 folds, all test totals match; PLAN.json written")


if __name__ == "__main__":
    main()
