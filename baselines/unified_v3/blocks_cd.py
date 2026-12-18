"""Blocks C (Tecator learning curve, Table 6) and D (unseen sorghum, Table 7).

Both blocks re-use the frozen v2 partitions *exactly*:
  * C: 4 sizes x 3 seeds x 14 outer folds = 168 cases from LC_FROZEN_SAMPLING_PLAN.json (or, if the
       plan is not on the server, from baseline_outputs_v2/table8/TRAIN_ONLY_FOLDS.json + predictions);
  * D: seeds 42..51, 76 development groups (train+validation) vs 20 blind groups, 3-fold GroupKFold
       inner folds (cross-checked against baseline_outputs_v2/table11/TRAIN_ONLY_FOLDS.json).
The already-computed v2 baselines (PLSR_SNV, SVR_RBF, EXTRA_TREES, CNN1D, SPECTRAL_MLP, DIRECT_LLM) and
the archived FULL_V2_DIVERSE predictions are merged; the statistics replicate the v2 code
(same weights, same bootstrap seeds and draw order) so the v2 intervals reproduce bit-for-bit.
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np

from common import (FULL, mean_sd, read_csv_rows, read_json, regression_metrics, require, sha256_bytes,
                    sha256_file, log)

# ---- v2 pins (from SpecAgent_Frozen_Baselines) -------------------------------------------
PINS = dict(t8_archive="381e44bd0b64d8ae25608348dd6fcfae4fc34286e0c9f991421c279ef3119b9f",
            t8_plan="6ef68aed3c04b89536fb4985cbb0c0e14fff0108effec82750a676ff304534b5",
            t8_npz="e4d83a62334416e8d958c1faec66a1c1ff0567af7789e35244916a1c76077d86",
            t11_archive="c40e39b4a36c1cb2580184a51c89a194fc96aba66f85ffef5a811db0dd070543",
            t11_xlsx="c93cc7b229be094bc8efe26c607c44fdb11d98291e4d92faf2341d0ff02d71ae")

SIZES = (20, 40, 80, 120)
C_SEEDS = (2026112901, 2026112902, 2026112903)
C_FOLDS = {f"r{r}f{f}" for r in (1, 2, 3) for f in range(1, 6)} - {"r1f1"}
D_SEEDS = tuple(range(42, 52))
D_PARTS = ("train", "validation", "blind_test")
C_TARGET = "fat content (%)"                      # v2 prompt target strings (do not change)
D_TARGET = "single-kernel protein content (%)"

V2_METHODS = ("PLSR_SNV", "SVR_RBF", "EXTRA_TREES", "CNN1D", "SPECTRAL_MLP", "DIRECT_LLM")
V2_TO_V3 = {"PLSR_SNV": "PLSR", "SVR_RBF": "SVR_RBF", "EXTRA_TREES": "ExtraTrees", "CNN1D": "CNN1D",
            "SPECTRAL_MLP": "Spectral_MLP", "DIRECT_LLM": "DIRECT_LLM"}
V2_FAMILY = {"PLSR_SNV": "ML", "SVR_RBF": "ML", "EXTRA_TREES": "ML", "CNN1D": "DL", "SPECTRAL_MLP": "DL",
             "DIRECT_LLM": "LLM"}
V2_PREPROC = {"PLSR_SNV": "v2: SNV only", "SVR_RBF": "v2: SNV + StandardScaler (train-only)",
              "EXTRA_TREES": "v2: raw spectra", "CNN1D": "v2: StandardScaler (train-only)",
              "SPECTRAL_MLP": "v2: StandardScaler (train-only)", "DIRECT_LLM": "v2: raw spectra, 32 channels"}
NEW_ML = ("RF", "Ridge")
NEW_DL = ("Transformer1D", "ResNet1D", "BiGRU")


@dataclass(frozen=True)
class Case:
    key: str
    seed: int
    train_ids: tuple
    test_ids: tuple
    inner: tuple
    audit: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass
class Bundle:
    block: str
    cases: list
    ids: dict
    x: np.ndarray
    y: np.ndarray
    groups: dict = None
    full: dict = None                   # case key -> list of FULL predictions (None if archive missing)
    v2: dict = field(default_factory=dict)   # v2 method -> {case key: list}
    v2_llm_model: str = None
    v2_dir: str = None
    v2_reference: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def check_pin(path, pin_key, strict=True, notes=None):
    h = sha256_file(path)
    if h != PINS[pin_key]:
        msg = f"SHA256 of {Path(path).name} differs from the v2 pin ({h[:12]}... != {PINS[pin_key][:12]}...)"
        if strict:
            raise ValueError(msg + " -- pass --no-pin-check only if you are sure the content is equivalent")
        if notes is not None:
            notes.append("WARNING " + msg)
    return h


def indexed_inner(train_ids, partitions, groups=None):
    index = {item: i for i, item in enumerate(train_ids)}
    full = set(train_ids)
    require(len(full) == len(train_ids), "Duplicate training ID")
    folds, held = [], Counter()
    for tr, va in partitions:
        t, v = set(tr), set(va)
        require(t and v and t.isdisjoint(v) and t | v == full, "Invalid train-only inner partition")
        if groups is not None:
            require({groups[i] for i in t}.isdisjoint(groups[i] for i in v), "Group leakage in inner folds")
        held.update(va)
        folds.append((tuple(index[i] for i in tr), tuple(index[i] for i in va)))
    require(held == Counter(train_ids), "Inner validation folds must partition the training set")
    return tuple(folds)


def materialize(case, bundle):
    require(set(case.train_ids).isdisjoint(case.test_ids), f"Train/test overlap in {case.key}")
    tr = [bundle.ids[i] for i in case.train_ids]
    te = [bundle.ids[i] for i in case.test_ids]
    return bundle.x[tr].copy(), bundle.y[tr].copy(), bundle.x[te].copy()


def _v2_folds(v2_dir):
    p = Path(v2_dir) / "TRAIN_ONLY_FOLDS.json" if v2_dir else None
    return read_json(p) if p and p.exists() else None


def _v2_llm_model(v2_dir):
    if not v2_dir:
        return None
    p = Path(v2_dir) / "LLM_IDENTITY.json"
    if p.exists():
        try:
            return read_json(p).get("model")
        except ValueError:
            return None
    return None


def _cross_check_folds(cases, v2_folds, notes):
    if not v2_folds:
        return
    bad = 0
    for c in cases:
        ref = v2_folds.get(c.key)
        if ref is None:
            bad += 1
            continue
        mine = [(set(c.train_ids[i] for i in tr), set(c.train_ids[i] for i in va)) for tr, va in c.inner]
        theirs = [(set(f["train"]), set(f["validation"])) for f in ref]
        if mine != theirs:
            bad += 1
    require(bad == 0, f"{bad} cases differ from baseline_outputs_v2 TRAIN_ONLY_FOLDS.json -- refusing to mix splits")
    notes.append(f"inner folds of all {len(cases)} cases identical to v2 TRAIN_ONLY_FOLDS.json")


def _read_jsonl_llm(path, test_ids):
    """Final v2 DIRECT_LLM prediction per sample from llm_jsonl (status OK -> prediction)."""
    hist = {i: None for i in test_ids}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("sample_id") in hist and r.get("status") != "STARTED":
            hist[r["sample_id"]] = r.get("prediction") if r.get("status") == "OK" else None
    return [hist[i] for i in test_ids]


# ======================================================================================
# Block C
# ======================================================================================
def load_block_c(assets, pin_check=True):
    notes, sources = [], {}
    npz, plan_p, archive, v2_dir = (assets.get(k) for k in ("npz", "plan", "archive", "v2_dir"))
    require(npz, "Block C needs DS02_Tecator_canonical193_fat_development.npz (not found)")
    sources["npz"] = dict(path=str(npz), sha256=check_pin(npz, "t8_npz", pin_check, notes))
    with np.load(npz, allow_pickle=True) as d:
        ids = {str(s): i for i, s in enumerate(d["sample_ids"])}
        x = np.asarray(d["X"], float)
        y = np.asarray(d["y"], float).reshape(-1)
    require(len(ids) == 193 and x.shape == (193, 100) and np.isfinite(x).all(), "Invalid canonical Tecator data")
    v2_folds = _v2_folds(v2_dir)
    cases = []
    if plan_p:
        sources["plan"] = dict(path=str(plan_p), sha256=check_pin(plan_p, "t8_plan", pin_check, notes))
        plan = read_json(plan_p)
        require(set(plan["folds"]) == C_FOLDS and tuple(plan["sizes"]) == SIZES and tuple(plan["seeds"]) == C_SEEDS,
                "Unexpected LC240 plan scope")
        for n in SIZES:
            for seed in C_SEEDS:
                for fid, fold in sorted(plan["folds"].items()):
                    seqs = [s for s in fold["sequences"] if s["seed"] == seed]
                    require(len(seqs) == 1, "Expected one frozen subsequence per seed")
                    s = seqs[0]["sizes"][str(n)]
                    tr, te = tuple(s["train_ids"]), tuple(fold["outer_test_ids"])
                    require(len(tr) == n and set(tr).isdisjoint(te) and set(tr) | set(te) <= ids.keys(),
                            f"Frozen membership error {n}/{seed}/{fid}")
                    parts = [(v["train_ids"], v["validation_ids"]) for v in s["inner"]]
                    cases.append(Case(f"n{n}_{seed}_{fid}", seed, tr, te, indexed_inner(tr, parts),
                                      dict(size=n, fold=fid)))
        _cross_check_folds(cases, v2_folds, notes)
    else:
        require(v2_folds is not None, "Block C needs LC_FROZEN_SAMPLING_PLAN.json or baseline_outputs_v2/table8")
        notes.append("cases rebuilt from baseline_outputs_v2/table8 (plan not found); train order = inner-fold order")
        test_lists = _v2_test_lists_c(v2_dir)
        for key, folds in v2_folds.items():
            m = re.fullmatch(r"n(\d+)_(\d+)_(r\d+f\d+)", key)
            require(m is not None, f"Unexpected v2 case key {key}")
            tr = tuple(dict.fromkeys(i for f in folds for i in f["validation"]))
            parts = [(f["train"], f["validation"]) for f in folds]
            require(key in test_lists, f"No v2 test list for {key}")
            cases.append(Case(key, int(m.group(2)), tr, tuple(test_lists[key]), indexed_inner(tr, parts),
                              dict(size=int(m.group(1)), fold=m.group(3))))
        order = {(n, s, f): k for k, (n, s, f) in enumerate((n, s, f) for n in SIZES for s in C_SEEDS for f in sorted(C_FOLDS))}
        cases.sort(key=lambda c: order[(c.audit["size"], c.seed, c.audit["fold"])])
    require(len(cases) == 168, f"Block C expects 168 cases, got {len(cases)}")
    for n in SIZES:
        sub = [c for c in cases if c.audit["size"] == n]
        require(len(sub) == 42 and sum(len(c.test_ids) for c in sub) == 1620, "Unexpected Table 8 row count")
    b = Bundle("C", cases, ids, x, y, v2_dir=str(v2_dir) if v2_dir else None, sources=sources, notes=notes)
    b.full = _full_c(archive, cases, ids, y, pin_check, notes, sources) if archive else None
    if b.full is None:
        notes.append("FULL_V2_DIVERSE archive not found -> FULL rows taken from v2 table8_pooled.csv if present; "
                     "paired intervals vs FULL cannot be computed")
    if v2_dir:
        b.v2 = _v2_preds_c(v2_dir, cases, notes)
        b.v2_llm_model = _v2_llm_model(v2_dir)
        for name in ("table8_pooled.csv", "table8_paired_rmse.csv"):
            p = Path(v2_dir) / name
            if p.exists():
                b.v2_reference[name] = read_csv_rows(p)
    return b


def _v2_test_lists_c(v2_dir):
    out = {}
    for p in sorted((Path(v2_dir) / "predictions").glob("*.csv")):
        rows = read_csv_rows(p)
        tmp = defaultdict(list)
        for r in rows:
            tmp[f"n{r['size']}_{r['seed']}_{r['fold']}"].append(r["sample_id"])
        if tmp:
            return dict(tmp)
    for p in sorted((Path(v2_dir) / "checkpoints").glob("*/*.json")):
        obj = read_json(p)
        out[obj["case"]] = obj["test_ids"]
    return out


def _full_c(archive, cases, ids, y, pin_check, notes, sources):
    sources["archive"] = dict(path=str(archive), sha256=check_pin(archive, "t8_archive", pin_check, notes))
    with zipfile.ZipFile(archive) as z:
        rows = read_csv_rows(z.read("tables/OUTER_PREDICTIONS.csv"))
    idx = defaultdict(list)
    for r in rows:
        if r["method"] == FULL:
            idx[f"n{r['size']}_{r['seed']}_{r['fold']}"].append(r)
    full = {}
    for c in cases:
        got = idx.get(c.key, [])
        require([r["sample_id"] for r in got] == list(c.test_ids), f"Archived FULL order mismatch for {c.key}")
        require(all(float(r["observed"]) == y[ids[r["sample_id"]]] for r in got), "Archived labels differ")
        full[c.key] = [float(r["predicted"]) for r in got]
    notes.append("FULL_V2_DIVERSE predictions loaded from TECATOR_LC240_FINAL_RESULTS.zip (168 cases)")
    return full


def _v2_preds_c(v2_dir, cases, notes):
    out = {}
    v2_dir = Path(v2_dir)
    for m in V2_METHODS:
        p = v2_dir / "predictions" / f"{m}.csv"
        data = {}
        if p.exists():
            tmp = defaultdict(list)
            for r in read_csv_rows(p):
                tmp[f"n{r['size']}_{r['seed']}_{r['fold']}"].append(r)
            for c in cases:
                rows = tmp.get(c.key)
                if not rows:
                    continue
                require([r["sample_id"] for r in rows] == list(c.test_ids), f"v2 {m} order mismatch in {c.key}")
                data[c.key] = [float(r["predicted"]) if r["predicted"] not in ("", None) else None for r in rows]
        else:
            for c in cases:
                if m == "DIRECT_LLM":
                    lp = v2_dir / "llm_jsonl" / f"{c.key}.jsonl"
                    if lp.exists():
                        data[c.key] = _read_jsonl_llm(lp, c.test_ids)
                else:
                    cp = v2_dir / "checkpoints" / m / f"{c.key}.json"
                    if cp.exists():
                        obj = read_json(cp)
                        require(obj["test_ids"] == list(c.test_ids), f"v2 checkpoint order mismatch {cp}")
                        data[c.key] = [float(v) for v in obj["predictions"]]
        if data:
            out[m] = data
            notes.append(f"v2 {m}: {len(data)}/168 cases found")
    return out


def _c_vectors(cases, bundle, pred):
    members = [s for c in cases for s in c.test_ids]
    target = bundle.y[[bundle.ids[i] for i in members]]
    prediction = np.concatenate([np.asarray(pred[c.key], dtype=object) for c in cases])
    labels = {s: i for i, s in enumerate(sorted(set(members)))}
    cluster = np.array([labels[s] for s in members])
    counts = np.bincount(cluster)
    return target, prediction, cluster, 1 / counts[cluster]


def report_c(bundle, results, meta):
    """results: method -> {case key: list(pred|None)}; meta: method -> dict(Category, Source, Preprocessing)."""
    summary, paired, coverage = [], [], []
    rng = np.random.default_rng(2026112999)
    pooled_ref = {(int(r["size"]), r["method"]): r for r in bundle.v2_reference.get("table8_pooled.csv", [])}
    for n in SIZES:
        group = [c for c in bundle.cases if c.audit["size"] == n]
        members = [s for c in group for s in c.test_ids]
        labels = {s: i for i, s in enumerate(sorted(set(members)))}
        cluster = np.array([labels[s] for s in members])
        weight = 1 / np.bincount(cluster)[cluster]
        obs = bundle.y[[bundle.ids[i] for i in members]]
        u, size = len(labels), len(obs)
        draws = rng.multinomial(u, np.full(u, 1 / u), size=50000)   # same draw sequence as v2
        reference = None
        if bundle.full is not None:
            ref = np.concatenate([bundle.full[c.key] for c in group]).astype(float)
            m = regression_metrics(obs, ref, weight)
            summary.append(dict(Size=n, Method=FULL, Category="Agent", Source="v2 archive",
                                Preprocessing="agent-selected", Unique_samples=u, Prediction_rows=size,
                                Valid_rows=size, Coverage=1.0, Complete=True, RMSE=m["rmse"], MAE=m["mae"], R2=m["r2"]))
            reference = np.bincount(cluster, weights=(ref - obs) ** 2 * weight)
            ref_draw = np.sqrt(draws @ reference / u)
        elif (n, FULL) in pooled_ref:
            r = pooled_ref[(n, FULL)]
            summary.append(dict(Size=n, Method=FULL, Category="Agent", Source="v2 table8_pooled.csv",
                                Preprocessing="agent-selected", Unique_samples=u, Prediction_rows=size,
                                Valid_rows=size, Coverage=1.0, Complete=True, RMSE=float(r["rmse"]),
                                MAE=float(r["mae"]), R2=float(r["r2"]) if r.get("r2") else None))
        for method, data in results.items():
            pred = [v for c in group for v in (data.get(c.key) or [None] * len(c.test_ids))]
            ok = np.array([v is not None for v in pred])
            valid = int(ok.sum())
            md = meta.get(method, {})
            coverage.append(dict(Size=n, Method=method, Expected=size, Valid=valid, Complete=valid == size))
            row = dict(Size=n, Method=method, Category=md.get("Category"), Source=md.get("Source"),
                       Preprocessing=md.get("Preprocessing"), Unique_samples=u, Prediction_rows=size,
                       Valid_rows=valid, Coverage=round(valid / size, 6), Complete=valid == size)
            if valid:
                p = np.array([v if v is not None else np.nan for v in pred], float)
                m = regression_metrics(obs[ok], p[ok], weight[ok])
                row.update(RMSE=m["rmse"], MAE=m["mae"], R2=m["r2"])
            summary.append(row)
            if valid != size or reference is None:
                continue
            p = np.asarray(pred, float)
            target = np.bincount(cluster, weights=(p - obs) ** 2 * weight)
            diff = ref_draw - np.sqrt(draws @ target / u)
            lo, hi = np.quantile(diff, (.025, .975))
            paired.append(dict(size=n, comparison=f"{FULL} vs {method}", unique_samples=u,
                               delta_rmse=float(np.sqrt(reference.mean()) - np.sqrt(target.mean())),
                               ci95_low=float(lo), ci95_high=float(hi), Category=md.get("Category"),
                               Source=md.get("Source")))
    name_map = {m: md["v2_name"] for m, md in meta.items() if md.get("v2_name")}
    consistency = _consistency_c(paired, bundle.v2_reference.get("table8_paired_rmse.csv", []), name_map)
    return summary, paired, coverage, consistency


def _consistency_c(paired, ref_rows, name_map):
    """Recomputed intervals of reused v2 methods vs the v2 CSV (identical draws -> ~1e-12)."""
    out = []
    if not ref_rows:
        return out
    ref = {(int(r["size"]), r["comparison"]): r for r in ref_rows}
    for r in paired:
        method = r["comparison"].split(" vs ", 1)[1]
        v2name = name_map.get(method)
        if v2name is None:
            continue
        r2 = ref.get((int(r["size"]), f"{FULL} vs {v2name}"))
        if r2 is None:
            continue
        diffs = [abs(float(r[f]) - float(r2[f])) for f in ("delta_rmse", "ci95_low", "ci95_high")]
        out.append(dict(key=f"n{r['size']} {method}", v2_key=f"n{r['size']} {v2name}", max_abs_diff=max(diffs),
                        reproduced=max(diffs) < 1e-9))
    return out


# ======================================================================================
# Block D
# ======================================================================================
def read_usda(xlsx):
    from data_loaders import read_xlsx
    rows = read_xlsx(xlsx, "RawData")
    header, body = rows[0], rows[1:]
    require(tuple(header[:3]) == ("Sample", "Percent_protein", "Set")
            and [int(h) for h in header[3:]] == list(range(940, 1641)) and len(body) == 473, "USDA RawData layout changed")
    ids = {str(r[0]): i for i, r in enumerate(body)}
    groups = {sid: re.fullmatch(r"(.+)-SK[0-9]+", sid).group(1) for sid in ids}
    x = np.array([[float(v) for v in r[3:704]] for r in body], float)
    y = np.array([float(r[1]) for r in body], float)
    require(x.shape == (473, 701) and np.isfinite(x).all() and np.isfinite(y).all()
            and len(set(groups.values())) == 96, "USDA data or group identity")
    return ids, groups, x, y


def load_block_d(assets, pin_check=True):
    from sklearn.model_selection import GroupKFold
    notes, sources = [], {}
    xlsx, split_dir, archive, v2_dir = (assets.get(k) for k in ("xlsx", "splits", "archive", "v2_dir"))
    require(xlsx and split_dir, "Block D needs USDA_61815136.xlsx and the seed_42..51 split directory")
    sources["xlsx"] = dict(path=str(xlsx), sha256=check_pin(xlsx, "t11_xlsx", pin_check, notes))
    ids, groups, x, y = read_usda(xlsx)
    v2_folds = _v2_folds(v2_dir)
    v2_split_pins = {}
    if v2_dir and (Path(v2_dir) / "RUN_IDENTITY.json").exists():
        v2_split_pins = (read_json(Path(v2_dir) / "RUN_IDENTITY.json").get("inputs") or {}).get("splits") or {}
    cases = []
    for seed in D_SEEDS:
        sp = Path(split_dir) / f"seed_{seed}.json"
        require(sp.exists(), f"Missing frozen split {sp}")
        h = sha256_file(sp)
        if v2_split_pins:
            require(v2_split_pins.get(str(seed)) == h, f"seed_{seed}.json differs from the split used by v2")
        split = read_json(sp)
        require(split["seed"] == seed, "Frozen split identity")
        parsed, cats = {}, {}
        for part in D_PARTS:
            rows = split["members"][part]
            roster = tuple(str(r["kernel_id"]) for r in rows)
            require(all(ids[s] == r["row"] and groups[s] == r["group"] for s, r in zip(roster, rows)),
                    f"Frozen split row/group mismatch: {part}")
            parsed[part], cats[part] = roster, {groups[s] for s in roster}
        require([len(cats[p]) for p in D_PARTS] == [57, 19, 20], "Unexpected group budget")
        dev = parsed["train"] + parsed["validation"]
        te = parsed["blind_test"]
        dev_groups = cats["train"] | cats["validation"]
        require(dev_groups.isdisjoint(cats["blind_test"]), "Group leakage between development and blind test")
        parts = [(tuple(dev[i] for i in t), tuple(dev[i] for i in v))
                 for t, v in GroupKFold(n_splits=3).split(np.zeros(len(dev)), groups=[groups[i] for i in dev])]
        base_dev = {g[:-2] if g.endswith("-B") else g for g in dev_groups}
        keep89 = [(groups[i][:-2] if groups[i].endswith("-B") else groups[i]) not in base_dev for i in te]
        cases.append(Case(f"seed_{seed}", seed, dev, te, indexed_inner(dev, parts, groups),
                          dict(split_sha256=h, keep89=keep89)))
    require(sum(len(c.test_ids) for c in cases) == 984, "Official evaluation cohort changed")
    _cross_check_folds(cases, v2_folds, notes)
    b = Bundle("D", cases, ids, x, y, groups=groups, v2_dir=str(v2_dir) if v2_dir else None, sources=sources,
               notes=notes)
    b.full = _full_d(archive, cases, pin_check, notes, sources) if archive else None
    if b.full is None:
        notes.append("Unseen archive not found -> FULL rows from v2 table11_mean_sd.csv if present; no paired bootstrap")
    if v2_dir:
        b.v2 = _v2_preds_d(v2_dir, cases, notes)
        b.v2_llm_model = _v2_llm_model(v2_dir)
        for name in ("table11_mean_sd.csv", "table11_paired_bootstrap.csv", "table11_per_seed.csv"):
            p = Path(v2_dir) / name
            if p.exists():
                b.v2_reference[name] = read_csv_rows(p)
    return b


def _full_d(archive, cases, pin_check, notes, sources):
    sources["archive"] = dict(path=str(archive), sha256=check_pin(archive, "t11_archive", pin_check, notes))
    full = {}
    with zipfile.ZipFile(archive) as z:
        for c in cases:
            packet = json.loads(z.read(f"RESULT/predictions/{c.seed}_{FULL}.json"))
            require([r["kernel_id"] for r in packet["predictions"]] == list(c.test_ids),
                    f"Archived FULL test order mismatch {c.seed}")
            full[c.key] = [float(r["prediction"]) for r in packet["predictions"]]
    notes.append("FULL_V2_DIVERSE predictions loaded from SPECAGENT_UNSEEN_SCHEME_A_FINAL_RESULTS.zip (10 seeds)")
    return full


def _v2_preds_d(v2_dir, cases, notes):
    out = {}
    v2_dir = Path(v2_dir)
    for m in V2_METHODS:
        data = {}
        for c in cases:
            p = v2_dir / "predictions" / f"{c.seed}_{m}.json"
            if p.exists():
                packet = read_json(p)
                require([r["kernel_id"] for r in packet["predictions"]] == list(c.test_ids), f"v2 order mismatch {p}")
                data[c.key] = [None if r["prediction"] is None else float(r["prediction"]) for r in packet["predictions"]]
            elif m == "DIRECT_LLM" and (v2_dir / "llm_jsonl" / f"{c.key}.jsonl").exists():
                data[c.key] = _read_jsonl_llm(v2_dir / "llm_jsonl" / f"{c.key}.jsonl", c.test_ids)
            elif (v2_dir / "checkpoints" / m / f"{c.key}.json").exists():
                obj = read_json(v2_dir / "checkpoints" / m / f"{c.key}.json")
                data[c.key] = [float(v) for v in obj["predictions"]]
        if data:
            out[m] = data
            notes.append(f"v2 {m}: {len(data)}/10 seeds found")
    return out


D_METRICS = ("rmse", "mae", "r2")


def _per_seed(bundle, data, mask_key=None):
    rows = []
    for c in bundle.cases:
        if c.key not in data:
            continue
        values = data[c.key]
        yt = bundle.y[[bundle.ids[s] for s in c.test_ids]]
        mask = c.audit["keep89"] if mask_key else [True] * len(values)
        pred = [v for v, k in zip(values, mask) if k]
        if all(v is not None for v in pred):
            obs = yt[np.asarray(mask)]
            rows.append(dict(seed=c.seed, n_rows=len(obs), **regression_metrics(obs, np.asarray(pred, float))))
    return rows


def _parent_bootstrap(bundle, complete):
    """Replicates v2 parent_bootstrap (20,000 source-group draws, rng 20261130)."""
    if FULL not in complete or len(complete) == 1:
        return []
    cases, groups, ids, y = bundle.cases, bundle.groups, bundle.ids, bundle.y
    labels = {g: i for i, g in enumerate(sorted({groups[s] for c in cases for s in c.test_ids}))}
    u = len(labels)
    counts = np.zeros((u, len(cases)))
    for j, c in enumerate(cases):
        for s in c.test_ids:
            counts[labels[groups[s]], j] += 1
    draws = np.random.default_rng(20261130).multinomial(u, np.full(u, 1 / u), size=20000)
    n = draws @ counts
    keep = np.all(n > 0, axis=1)
    draws, n = draws[keep], n[keep]

    def boot(data):
        sums = np.zeros((u, len(cases), 4))
        for j, c in enumerate(cases):
            for s, pred in zip(c.test_ids, data[c.key]):
                obs = y[ids[s]]
                err = pred - obs
                sums[labels[groups[s]], j] += [err ** 2, abs(err), obs, obs ** 2]
        se, ae, ys, y2 = [draws @ sums[:, :, k] for k in range(4)]
        sst = y2 - ys ** 2 / n
        return dict(rmse=np.sqrt(se / n), mae=ae / n, r2=1 - se / np.where(sst > 0, sst, np.nan))

    ref = boot(complete[FULL])
    ref_main = _per_seed(bundle, complete[FULL])
    rows = []
    for method, data in complete.items():
        if method == FULL:
            continue
        arm = boot(data)
        main = _per_seed(bundle, data)
        for m in D_METRICS:
            dist = (ref[m] - arm[m]).mean(axis=1)
            v = dist[np.isfinite(dist)]
            point = float(np.mean([a[m] - b[m] for a, b in zip(ref_main, main)]))
            lo, hi = np.quantile(v, (.025, .975))
            rows.append(dict(full=FULL, comparator=method, metric=m, n_seeds=len(cases), mean_difference=point,
                             ci95_lower=float(lo), ci95_upper=float(hi), source_groups=u, bootstrap_valid=len(v)))
    return rows


def report_d(bundle, results, meta):
    table, table89, per_seed_rows, coverage = [], [], [], []
    complete = {}
    all_methods = {}
    v2_means = {}
    for r in bundle.v2_reference.get("table11_mean_sd.csv", []):
        v2_means.setdefault(r["arm"], {})[r["metric"]] = (float(r["mean"]), float(r["sd"]) if r["sd"] else None)
    if bundle.full is not None:
        all_methods[FULL] = bundle.full
    for m, d in results.items():
        all_methods[m] = d
    expected = sum(len(c.test_ids) for c in bundle.cases)
    if bundle.full is None and FULL in v2_means:
        mm = v2_means[FULL]
        table.append(dict(Method=FULL, Category="Agent", Source="v2 table11_mean_sd.csv", Preprocessing="agent-selected",
                          n_seeds=10, Valid=expected, Expected=expected, Coverage=1.0, Complete=True,
                          RMSE_mean=mm.get("rmse", (None,))[0], RMSE_sd=mm.get("rmse", (None, None))[1],
                          MAE_mean=mm.get("mae", (None,))[0], MAE_sd=mm.get("mae", (None, None))[1],
                          R2_mean=mm.get("r2", (None,))[0], R2_sd=mm.get("r2", (None, None))[1]))
    for method, data in all_methods.items():
        md = meta.get(method, dict(Category="Agent", Source="v2 archive", Preprocessing="agent-selected"))
        valid = sum(v is not None for c in bundle.cases for v in (data.get(c.key) or []))
        is_complete = valid == expected and all(c.key in data for c in bundle.cases)
        coverage.append(dict(Method=method, Expected=expected, Valid=valid, Complete=is_complete))
        if is_complete:
            complete[method] = data
        for dst, mask in ((table, None), (table89, "keep89")):
            rows = _per_seed(bundle, data, mask)
            if mask is None:
                per_seed_rows += [dict(Method=method, **r) for r in rows]
            row = dict(Method=method, Category=md.get("Category"), Source=md.get("Source"),
                       Preprocessing=md.get("Preprocessing"), n_seeds=len(rows), Valid=valid, Expected=expected,
                       Coverage=round(valid / expected, 6), Complete=is_complete)
            for m in D_METRICS:
                mu, sd = mean_sd([r[m] for r in rows]) if len(rows) == len(bundle.cases) else (None, None)
                row[f"{m.upper() if m != 'r2' else 'R2'}_mean"] = mu
                row[f"{m.upper() if m != 'r2' else 'R2'}_sd"] = sd
            dst.append(row)
    paired = _parent_bootstrap(bundle, complete)
    for r in paired:
        md = meta.get(r["comparator"], {})
        r.update(Category=md.get("Category"), Source=md.get("Source"))
    name_map = {m: md["v2_name"] for m, md in meta.items() if md.get("v2_name")}
    consistency = _consistency_d(paired, bundle.v2_reference.get("table11_paired_bootstrap.csv", []), name_map)
    return table, table89, per_seed_rows, paired, coverage, consistency


def _consistency_d(paired, ref_rows, name_map):
    out = []
    if not ref_rows:
        return out
    ref = {(r["comparator"], r["metric"]): r for r in ref_rows}
    for r in paired:
        v2name = name_map.get(r["comparator"])
        if v2name is None:
            continue
        r2 = ref.get((v2name, r["metric"]))
        if r2 is None:
            continue
        diffs = [abs(float(r[f]) - float(r2[f])) for f in ("mean_difference", "ci95_lower", "ci95_upper")]
        out.append(dict(key=f"{r['comparator']}/{r['metric']}", v2_key=f"{v2name}/{r['metric']}",
                        max_abs_diff=max(diffs), reproduced=max(diffs) < 1e-9))
    return out
