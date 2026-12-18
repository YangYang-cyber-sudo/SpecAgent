#!/usr/bin/env python
"""SpecAgent unified 5 ML + 5 DL + 5 LLM baseline suite (v3) -- orchestrator.

Stages
  --stage ml_dl      Blocks A-D, all ML (process pool) + DL (GPU, overlapped)        [run_on_server --stage1]
  --stage llm        Blocks A-D, all LLM slots concurrently, STATUS.txt live          [run_on_server --stage2]
  --stage report     (re)build the four unified tables from checkpoints only
  --stage llm_smoke  one tiny request per LLM slot                                    [run_on_server --check]
  --stage all        ml_dl -> llm -> report

Outputs (default <repo-root>/baseline_outputs_v3_unified/)
  Table3A_regression_unified.csv, Table3B_classification_unified.csv,
  Table6_tecator_unified.csv + table6_unified_paired_rmse.csv,
  Table7_sorghum_unified.csv + table7_unified_paired_bootstrap.csv,
  LLM_IDENTITY.json, llm_quality.csv, MISSING_ITEMS.csv, STATUS.txt, checkpoints/, llm/, splits/, folds/
Every stage is resumable: finished (block, dataset, case, method) checkpoints and finished LLM queries
are never recomputed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import (DEFAULT_OUT_NAME, FULL, SUITE_VERSION, classification_metrics, code_identity,  # noqa: E402
                    environment_identity, exclusive_lock, log, mean_sd, now_iso, read_json, regression_metrics,
                    require, seed_for, write_csv, write_json, write_status)
from dataset_registry import DATASETS, by_key  # noqa: E402
from models_ml import fit_predict_ml, make_inner_folds, ml_methods  # noqa: E402
from preprocessing import PREPROCESSING_ID  # noqa: E402

DL_METHODS = ("CNN1D", "Transformer1D", "Spectral_MLP", "ResNet1D", "BiGRU")   # mirrors models_dl (no torch import)
LLM_SLOTS = ("DeepSeek_Flash", "Hy4_Flash", "MiMo_V2_6_Flash", "Kimi_K2_6", "Step_5_Preview")
C_KEY, D_KEY = "tecator_lc", "sorghum_unseen"
CAT_ORDER = {"Agent": 0, "ML": 1, "DL": 2, "LLM": 3}


# ======================================================================================
# units of work
# ======================================================================================
@dataclass
class Unit:
    block: str
    dataset: str
    case: str
    task: str
    train_ids: list
    test_ids: list
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    inner: tuple
    target_label: str
    repeat: int = 0
    seed: int = 0
    audit: dict = field(default_factory=dict)


@dataclass
class Planned:
    name: str          # name used in the tables
    family: str        # ML / DL / LLM
    impl: str          # implementation name in models_ml / models_dl / slot
    source: str = "v3 new"


class Context:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.repo_root).resolve()
        self.out = Path(args.out).resolve() if args.out else self.root / DEFAULT_OUT_NAME
        self.out.mkdir(parents=True, exist_ok=True)
        mpath = Path(args.manifest) if args.manifest else self.out / "manifest_discovered.json"
        if not mpath.exists():
            log(f"No manifest at {mpath}; running discover_assets first")
            import discover_assets
            discover_assets.main(["--repo-root", str(self.root), "--out", str(mpath)])
        self.manifest = read_json(mpath)
        self.manifest_path = mpath
        self.missing = []
        self._ab = {}
        self._cd = {}
        self.blocks = [b.strip().upper() for b in args.blocks.split(",") if b.strip()]
        self.only = set(args.datasets.split(",")) if args.datasets else None

    # ----------------------------------------------------------------- block A/B datasets
    def ab_datasets(self, block):
        from data_loaders import load_dataset, resolve_cases
        out = []
        for spec in DATASETS:
            if spec["block"] != block or (self.only and spec["key"] not in self.only):
                continue
            if spec["key"] in self._ab:
                out.append(self._ab[spec["key"]])
                continue
            info = self.manifest["blocks"].get(block, {}).get(spec["key"]) or {}
            entry = dict(spec=spec, ds=None, cases=None, info=info, error=None)
            if not info.get("data_file"):
                entry["error"] = f"DATA_NOT_FOUND ({info.get('status', 'not in manifest')})"
            else:
                try:
                    ds = load_dataset(spec, info["data_file"])
                    cases, label, origin = resolve_cases(ds, spec, info.get("split_file"), self.out / "splits")
                    if self.args.limit_cases:
                        cases = cases[:self.args.limit_cases]
                    entry.update(ds=ds, cases=cases, protocol=label, origin=origin)
                except Exception as exc:  # noqa: BLE001
                    entry["error"] = f"LOAD_FAILED: {type(exc).__name__}: {exc}"[:400]
            if entry["error"]:
                self.missing.append(dict(block=block, item=spec["key"], reason=entry["error"]))
            self._ab[spec["key"]] = entry
            out.append(entry)
        return out

    def ab_units(self, entry):
        if entry.get("units") is not None:
            return entry["units"]
        ds, spec = entry["ds"], entry["spec"]
        pos = {i: k for k, i in enumerate(ds.ids)}
        units, fold_dump = [], {}
        target_label = f"{spec['target']} ({spec['unit']})" if spec.get("unit") else spec["target"]
        for c in entry["cases"]:
            tr = [pos[i] for i in c["train"]]
            te = [pos[i] for i in c["test"]]
            require(set(tr).isdisjoint(te), f"{spec['key']}/{c['key']}: train/test overlap")
            ytr = np.asarray(ds.y)[tr]
            groups = [ds.groups[i] for i in tr] if ds.groups is not None else None
            inner = make_inner_folds(ytr, spec["task"], groups, 3, seed_for(spec["key"], c["key"], "inner"))
            fold_dump[c["key"]] = [dict(train=[c["train"][i] for i in a], validation=[c["train"][i] for i in b])
                                   for a, b in inner]
            units.append(Unit(spec["block"], spec["key"], c["key"], spec["task"], list(c["train"]), list(c["test"]),
                              ds.X[tr], ytr, ds.X[te], inner, target_label, int(c.get("repeat", 0)),
                              seed_for(spec["key"], c["key"])))
        fp = self.out / "folds" / f"{spec['block']}_{spec['key']}_TRAIN_ONLY_INNER_FOLDS.json"
        if not fp.exists():
            write_json(fp, fold_dump, indent=None)
        entry["units"] = units
        return units

    # ----------------------------------------------------------------- block C/D bundles
    def cd_bundle(self, block):
        if block in self._cd:
            return self._cd[block]
        from blocks_cd import load_block_c, load_block_d
        assets = (self.manifest["blocks"].get(block) or {}).get("assets") or {}
        try:
            b = (load_block_c if block == "C" else load_block_d)(assets, pin_check=not self.args.no_pin_check)
        except Exception as exc:  # noqa: BLE001
            self.missing.append(dict(block=block, item=C_KEY if block == "C" else D_KEY,
                                     reason=f"LOAD_FAILED: {type(exc).__name__}: {exc}"[:400]))
            b = None
        self._cd[block] = b
        return b

    def cd_units(self, block):
        from blocks_cd import C_TARGET, D_TARGET, materialize
        b = self.cd_bundle(block)
        if b is None:
            return []
        cases = b.cases[:self.args.limit_cases] if self.args.limit_cases else b.cases
        units = []
        for c in cases:
            xtr, ytr, xte = materialize(c, b)
            units.append(Unit(block, C_KEY if block == "C" else D_KEY, c.key, "regression", list(c.train_ids),
                              list(c.test_ids), xtr, ytr, xte, c.inner, C_TARGET if block == "C" else D_TARGET,
                              seed=c.seed, audit=dict(c.audit)))
        return units

    def v2_slot(self, block):
        if self.args.v2_llm_slot:
            return None if self.args.v2_llm_slot.lower() == "none" else self.args.v2_llm_slot
        return (self.manifest.get("v2_llm_slot") or {}).get(block)

    # ----------------------------------------------------------------- method plans
    def plan(self, block, task, bundle=None):
        """Methods to report for a block. For C/D: reuse complete v2 results, run the rest."""
        if block in ("A", "B"):
            ml = [Planned(m, "ML", m) for m in ml_methods(task)]
            dl = [Planned(m, "DL", m) for m in DL_METHODS]
            llm = [Planned(s, "LLM", s) for s in LLM_SLOTS]
            return ml + dl + llm
        from blocks_cd import V2_TO_V3
        n_cases = len(bundle.cases) if bundle else 0
        v2 = bundle.v2 if bundle else {}
        plans = []
        # reuse a v2 baseline only if it is complete AND every prediction is valid (e.g. a v2 DIRECT_LLM run that
        # lost answers to the old max_tokens=128 budget is NOT reused: its slot is re-queried, v2 is shown separately)
        v2_ok = {m for m, d in v2.items()
                 if len(d) == n_cases and all(v is not None for vals in d.values() for v in vals)}
        for v2name, fam, impl in (("PLSR_SNV", "ML", "PLSR"), ("SVR_RBF", "ML", "SVR_RBF"), ("RF", "ML", "RF"),
                                  ("EXTRA_TREES", "ML", "ExtraTrees"), ("Ridge", "ML", "Ridge"),
                                  ("CNN1D", "DL", "CNN1D"), ("Transformer1D", "DL", "Transformer1D"),
                                  ("SPECTRAL_MLP", "DL", "Spectral_MLP"), ("ResNet1D", "DL", "ResNet1D"),
                                  ("BiGRU", "DL", "BiGRU")):
            if v2name in V2_TO_V3 and v2name in v2_ok:
                plans.append(Planned(V2_TO_V3[v2name], fam, None, source=f"v2 reused ({v2name})"))
                if self.args.cd_full_v3:
                    plans.append(Planned(f"{impl}[v3]", fam, impl))
            else:
                plans.append(Planned(impl, fam, impl))
        v2slot = self.v2_slot(block)
        for s in LLM_SLOTS:
            if s == v2slot and "DIRECT_LLM" in v2_ok and not self.args.cd_rerun_v2_llm:
                plans.append(Planned(s, "LLM", None, source=f"v2 reused (DIRECT_LLM, {bundle.v2_llm_model})"))
            else:
                plans.append(Planned(s, "LLM", s))
        if "DIRECT_LLM" in v2 and (v2slot is None or self.args.cd_rerun_v2_llm or "DIRECT_LLM" not in v2_ok):
            plans.append(Planned("DIRECT_LLM_v2", "LLM", None, source=f"v2 reused (DIRECT_LLM, {bundle.v2_llm_model})"))
        return plans

    def all_units(self):
        """[(block, task, [units], plans, bundle_or_entry)]"""
        out = []
        for block in self.blocks:
            if block in ("A", "B"):
                for e in self.ab_datasets(block):
                    if e["ds"] is None:
                        continue
                    us = self.ab_units(e)
                    out.append((block, e["spec"]["task"], us, self.plan(block, e["spec"]["task"]), e))
            elif block in ("C", "D"):
                b = self.cd_bundle(block)
                if b is None:
                    continue
                out.append((block, "regression", self.cd_units(block), self.plan(block, "regression", b), b))
        return out

    def ckpt(self, u, name):
        safe = name.replace("[", "_").replace("]", "")
        return self.out / "checkpoints" / u.block / u.dataset / safe / f"{u.case}.json"


def load_ckpt(path, u):
    if not path.exists():
        return None
    try:
        obj = read_json(path)
    except ValueError:
        return None
    if obj.get("test_ids") != list(u.test_ids) or len(obj.get("predictions") or []) != len(u.test_ids):
        raise RuntimeError(f"Checkpoint {path} does not match the current split; use a fresh output directory")
    return obj


def _ml_worker(method, task, xtr, ytr, xte, inner, seed, jobs):
    try:
        pred, det = fit_predict_ml(method, task, xtr, ytr, xte, inner, seed, jobs)
        return "ok", pred, det
    except Exception:  # noqa: BLE001
        return "error", None, traceback.format_exc()[-3000:]


# ======================================================================================
# stage 1: ML + DL
# ======================================================================================
def stage_ml_dl(ctx):
    args = ctx.args
    fams = set(args.families.split(","))
    with exclusive_lock(ctx.out / ".lock_stage1.sqlite"):
        groups = ctx.all_units()
        ml_tasks, dl_tasks = [], []
        prog = {}
        for block, task, units, plans, _ in groups:
            for p in plans:
                if p.impl is None or p.family not in ("ML", "DL") or p.family.lower() not in fams:
                    continue
                if args.methods and p.impl not in args.methods.split(",") and p.name not in args.methods.split(","):
                    continue
                for u in units:
                    key = (block, p.family)
                    prog.setdefault(key, dict(total=0, done=0, cached=0, failed=0))
                    prog[key]["total"] += 1
                    if load_ckpt(ctx.ckpt(u, p.name), u) is not None:
                        prog[key]["cached"] += 1
                        continue
                    (ml_tasks if p.family == "ML" else dl_tasks).append((u, p))
        lock = threading.Lock()
        last = [0.0]

        def status(force=False):
            if not force and time.time() - last[0] < 10:
                return
            last[0] = time.time()
            lines = [f"[stage1 ML+DL] {now_iso()}  device={args.device} ml_workers={args.ml_workers}"]
            for (b, f), c in sorted(prog.items()):
                lines.append(f"  Block {b} {f}: {c['done'] + c['cached']}/{c['total']} done "
                             f"(new {c['done']}, cached {c['cached']}, failed {c['failed']})")
            write_status(ctx.out, "stage1", lines)

        def record(u, p, result, err=None):
            with lock:
                key = (u.block, p.family)
                if err is None:
                    pred, det = result
                    write_json(ctx.ckpt(u, p.name), dict(block=u.block, dataset=u.dataset, case=u.case, method=p.name,
                                                         impl=p.impl, family=p.family, test_ids=list(u.test_ids),
                                                         predictions=pred, details=det, suite_version=SUITE_VERSION,
                                                         saved_at=now_iso()), indent=None)
                    prog[key]["done"] += 1
                else:
                    prog[key]["failed"] += 1
                    ep = ctx.out / "errors" / "stage1_errors.jsonl"
                    ep.parent.mkdir(parents=True, exist_ok=True)
                    with open(ep, "a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(ts=now_iso(), block=u.block, dataset=u.dataset, case=u.case,
                                                method=p.name, error=err)) + "\n")
                    log(f"FAILED {u.block}/{u.dataset}/{u.case}/{p.name}: {err.strip().splitlines()[-1][:200]}")
                status()

        log(f"Stage 1: {len(ml_tasks)} ML fits + {len(dl_tasks)} DL fits to run "
            f"({sum(c['cached'] for c in prog.values())} cached)")
        status(force=True)
        workers = max(0, int(args.ml_workers))
        jobs_inner = 1 if workers > 1 else max(1, int(args.jobs))
        # 'spawn' keeps ML workers independent of the CUDA context created for DL in this process
        pool = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
                if workers > 1 and ml_tasks else None)
        futures = []
        if pool is not None:
            for u, p in ml_tasks:
                fut = pool.submit(_ml_worker, p.impl, u.task, u.x_train, u.y_train, u.x_test, u.inner,
                                  _method_seed(u, p), jobs_inner)

                def done(f, u=u, p=p):
                    try:
                        st, pred, det = f.result()
                    except Exception:  # noqa: BLE001
                        st, pred, det = "error", None, traceback.format_exc()[-3000:]
                    if st == "ok":
                        record(u, p, (pred, det))
                    else:
                        record(u, p, None, det)
                fut.add_done_callback(done)
                futures.append(fut)
        # DL runs in the main process (GPU) while the ML pool works
        if dl_tasks:
            try:
                from models_dl import fit_predict_dl, get_runtime
                runtime = get_runtime(args.device, args.threads)
                write_json(ctx.out / "TORCH_IDENTITY.json", runtime[2])
                log(f"DL runtime: {runtime[2]}")
            except Exception as exc:  # noqa: BLE001
                runtime = None
                msg = f"PyTorch unavailable: {type(exc).__name__}: {exc}"
                log(msg)
                ctx.missing.append(dict(block="*", item="DL", reason=msg))
            for u, p in dl_tasks:
                if runtime is None:
                    record(u, p, None, "PyTorch unavailable")
                    continue
                try:
                    res = fit_predict_dl(p.impl, u.task, u.x_train, u.y_train, u.x_test, u.inner, _method_seed(u, p),
                                         runtime, max_epochs=args.max_epochs, patience=args.patience)
                    record(u, p, res)
                except Exception:  # noqa: BLE001
                    record(u, p, None, traceback.format_exc()[-3000:])
        if pool is None:
            for u, p in ml_tasks:
                st, pred, det = _ml_worker(p.impl, u.task, u.x_train, u.y_train, u.x_test, u.inner,
                                           _method_seed(u, p), jobs_inner)
                if st == "ok":
                    record(u, p, (pred, det))
                else:
                    record(u, p, None, det)
        else:
            wait(futures)
            pool.shutdown(wait=True)
        status(force=True)
        log("Stage 1 finished")


def _method_seed(u, p):
    if u.block in ("C", "D"):
        return seed_for(u.case, p.impl)            # v2 recipe: seed_for(case.key, method)
    return seed_for(u.dataset, u.case, p.impl)


# ======================================================================================
# stage 2: LLM
# ======================================================================================
def build_llm_jobs(ctx, slots):
    from models_llm import LLMJob, build_messages
    jobs = {s: [] for s in slots}
    expected = {}
    max_rep = ctx.args.llm_max_repeats
    for block, task, units, plans, _ in ctx.all_units():
        run_slots = [p.impl for p in plans if p.family == "LLM" and p.impl in slots]
        if not run_slots:
            continue
        for u in units:
            if max_rep and u.repeat and u.repeat > max_rep:
                continue
            allowed = tuple(sorted(set(map(str, u.y_train)))) if task == "classification" else None
            msgs = list(build_messages(task, u.target_label, u.x_train, u.y_train, u.x_test, allowed,
                                       value_format=".4f" if block in ("C", "D") else ".6g"))
            for slot in run_slots:
                for sid, (m, _) in zip(u.test_ids, msgs):
                    jobs[slot].append(LLMJob(f"{block}|{u.dataset}|{u.case}|{sid}", block, u.dataset, u.case, sid,
                                             m, task, allowed))
                k = (block, u.dataset, slot)
                expected[k] = expected.get(k, 0) + len(u.test_ids)
    return jobs, expected


def stage_llm(ctx):
    from models_llm import llm_identity, load_endpoints, quality_rows, run_llm_jobs, status_lines
    args = ctx.args
    eps = load_endpoints(args.llm_config, resolved_path=ctx.out / "llm_endpoints_resolved.json")
    slots = [s for s in (args.llm_slots.split(",") if args.llm_slots else LLM_SLOTS)]
    usable = [s for s in slots if eps[s].configured]
    for s in slots:
        if s not in usable:
            ctx.missing.append(dict(block="*", item=f"LLM {s}", reason="slot not configured (base_url/model_id/api_key)"))
            log(f"LLM slot {s} not configured -> skipped (listed in MISSING_ITEMS.csv)")
    with exclusive_lock(ctx.out / ".lock_stage2.sqlite"):
        jobs, expected = build_llm_jobs(ctx, usable)
        write_json(ctx.out / "llm" / "EXPECTED_QUERIES.json", {"|".join(k): v for k, v in expected.items()})
        log("Stage 2 queries per slot: " + ", ".join(f"{s}={len(j)}" for s, j in jobs.items()))

        def progress(counters):
            write_status(ctx.out, "stage2", [f"[stage2 LLM] {now_iso()}"] + status_lines(counters))

        counters = run_llm_jobs({s: j for s, j in jobs.items() if s in usable}, eps, ctx.out, progress=progress,
                                retry_invalid=args.llm_retry_invalid, allow_prompt_change=args.llm_allow_prompt_change)
        write_json(ctx.out / "LLM_IDENTITY.json", llm_identity(eps, ctx.out, slots, extra=dict(
            suite_version=SUITE_VERSION, v2_llm_slot={b: ctx.v2_slot(b) for b in ("C", "D")},
            v2_llm_model=ctx.manifest.get("v2_llm_model"))))
        write_csv(ctx.out / "llm_quality.csv", quality_rows(ctx.out, eps, expected))
        log("Stage 2 finished: " + json.dumps({s: {k: c[k] for k in ("ok", "invalid", "failed", "cached")}
                                                for s, c in counters.items()}))


def stage_llm_smoke(ctx):
    from models_llm import load_endpoints, smoke_test
    eps = load_endpoints(ctx.args.llm_config, resolved_path=ctx.out / "llm_endpoints_resolved.json")
    slots = ctx.args.llm_slots.split(",") if ctx.args.llm_slots else list(LLM_SLOTS)
    rows = smoke_test(eps, slots, ctx.out / "LLM_SMOKE.json", auto_probe=True, resolved_path=ctx.out / "llm_endpoints_resolved.json")
    print("\nLLM smoke test (1 synthetic request per slot):")
    for r in rows:
        print(f"  {r['slot']:<16} {r.get('status'):<15} pred={r.get('prediction')} finish={r.get('finish_reason')} "
              f"esc={r.get('escalations')} max_tokens_final={r.get('max_tokens_final')} model={r.get('response_model')} "
              f"{r.get('latency_s', '')}s {('ERR ' + r['error']) if r.get('error') else ''}")
    return 0 if all(r.get("status") == "OK" for r in rows) else 3


# ======================================================================================
# report
# ======================================================================================
class LLMResults:
    def __init__(self, out):
        self.out = out
        self.cache = {}

    def get(self, slot):
        if slot not in self.cache:
            from models_llm import LLMStore
            p = self.out / "llm" / f"{slot}.sqlite"
            if p.exists():
                st = LLMStore(p)
                self.cache[slot] = {r["qkey"]: r for r in st.all()}
                st.close()
            else:
                self.cache[slot] = {}
        return self.cache[slot]

    def preds(self, slot, u):
        recs = self.get(slot)
        out = []
        for sid in u.test_ids:
            r = recs.get(f"{u.block}|{u.dataset}|{u.case}|{sid}")
            out.append(r["prediction"] if r is not None and r["status"] == "OK" else None)
        return out


def _method_preds(ctx, llm, u, p, bundle=None):
    """Predictions (list with None for missing) of one planned method on one unit, or None if absent."""
    if p.impl is None:  # v2 reused
        key = {"PLSR": "PLSR_SNV", "SVR_RBF": "SVR_RBF", "ExtraTrees": "EXTRA_TREES", "CNN1D": "CNN1D",
               "Spectral_MLP": "SPECTRAL_MLP"}.get(p.name, "DIRECT_LLM")
        return (bundle.v2.get(key) or {}).get(u.case)
    if p.family == "LLM":
        vals = llm.preds(p.impl, u)
        return vals if any(v is not None for v in vals) or llm.get(p.impl) else None
    obj = load_ckpt(ctx.ckpt(u, p.name), u)
    return obj["predictions"] if obj else None


def _model_ids(ctx):
    try:
        from models_llm import load_endpoints
        return {s: e.model_id for s, e in load_endpoints(ctx.args.llm_config, resolved_path=ctx.out / "llm_endpoints_resolved.json").items()}
    except Exception:  # noqa: BLE001
        return {}


def report_ab(ctx, llm, block):
    rows, per_rep = [], []
    model_ids = _model_ids(ctx)
    for e in ctx.ab_datasets(block):
        spec = e["spec"]
        task = spec["task"]
        plans = ctx.plan(block, task)
        base = dict(Domain=spec["domain"], Dataset=spec["dataset"], Target=spec["target"], Unit=spec.get("unit"),
                    Task=task, Dataset_key=spec["key"])
        if e["ds"] is None:
            for p in plans:
                rows.append(dict(base, Category=p.family, Method=p.name, Status=e["error"]))
            continue
        ds = e["ds"]
        pos = {i: k for k, i in enumerate(ds.ids)}
        units = ctx.ab_units(e)
        max_rep = ctx.args.llm_max_repeats
        for p in plans:
            obs_by_rep, pred_by_rep = {}, {}
            expected = valid = 0
            missing_cases = 0
            for u in units:
                if p.family == "LLM" and max_rep and u.repeat and u.repeat > max_rep:
                    continue
                vals = _method_preds(ctx, llm, u, p)
                y = [ds.y[pos[i]] for i in u.test_ids]
                expected += len(y)
                if vals is None:
                    missing_cases += 1
                    vals = [None] * len(y)
                valid += sum(v is not None for v in vals)
                obs_by_rep.setdefault(u.repeat, []).extend(y)
                pred_by_rep.setdefault(u.repeat, []).extend(vals)
            row = dict(base, Category=p.family, Method=p.name, Protocol=e["protocol"], Split_origin=e["origin"],
                       N_total=len(ds.ids), N_train_mean=round(float(np.mean([len(u.train_ids) for u in units])), 1),
                       N_test_total=sum(len(u.test_ids) for u in units if u.repeat <= 1),
                       Repeats=len(obs_by_rep), Valid=valid, Expected=expected,
                       Coverage=round(valid / expected, 6) if expected else None,
                       Preprocessing=PREPROCESSING_ID if p.family in ("ML", "DL") else "raw spectra, 32 channels (LLM prompt)",
                       Model_id=model_ids.get(p.name) if p.family == "LLM" else None)
            mets = []
            for r in sorted(obs_by_rep):
                o, pr = obs_by_rep[r], pred_by_rep[r]
                ok = [i for i, v in enumerate(pr) if v is not None]
                if not ok:
                    continue
                if task == "regression":
                    m = regression_metrics(np.asarray(o, float)[ok], np.asarray([pr[i] for i in ok], float))
                else:
                    m = classification_metrics([o[i] for i in ok], [pr[i] for i in ok])
                m["repeat"] = r
                m["valid"] = len(ok)
                m["n"] = len(o)
                mets.append(m)
                per_rep.append(dict(Dataset_key=spec["key"], Method=p.name, Category=p.family, Repeat=r, Valid=len(ok),
                                    N=len(o), **{k: v for k, v in m.items() if k not in ("repeat", "valid", "n")}))
            keys = ("rmse", "mae", "r2") if task == "regression" else ("accuracy", "macro_f1", "balanced_accuracy")
            names = dict(rmse="RMSE", mae="MAE", r2="R2", accuracy="Accuracy", macro_f1="Macro_F1",
                         balanced_accuracy="Balanced_Accuracy")
            for k in keys:
                mu, sd = mean_sd([m[k] for m in mets]) if mets else (None, None)
                row[names[k]] = mu
                row[names[k] + "_sd"] = sd
            if valid == 0:
                row["Status"] = "NOT_RUN" if missing_cases else "NO_VALID_PREDICTIONS"
            elif valid < expected:
                row["Status"] = f"PARTIAL ({valid}/{expected}; metrics on valid rows only)"
            else:
                row["Status"] = "COMPLETE"
            rows.append(row)
    return rows, per_rep


def report_cd(ctx, llm, block):
    from blocks_cd import V2_FAMILY, V2_PREPROC, report_c, report_d
    b = ctx.cd_bundle(block)
    if b is None:
        return None
    units = {u.case: u for u in ctx.cd_units(block)}
    plans = ctx.plan(block, "regression", b)
    results, meta = {}, {}
    model_ids = _model_ids(ctx)
    inv = {"PLSR": "PLSR_SNV", "SVR_RBF": "SVR_RBF", "ExtraTrees": "EXTRA_TREES", "CNN1D": "CNN1D",
           "Spectral_MLP": "SPECTRAL_MLP"}
    for p in plans:
        data = {}
        if p.impl is None:      # reused v2 baseline: complete by construction, independent of --limit-cases
            data = dict(b.v2.get(inv.get(p.name, "DIRECT_LLM")) or {})
        else:
            for c in b.cases:
                u = units.get(c.key)
                if u is None:
                    continue
                vals = _method_preds(ctx, llm, u, p, b)
                if vals is not None:
                    data[c.key] = vals
        results[p.name] = data
        if p.impl is None:
            v2name = inv.get(p.name, "DIRECT_LLM")
            meta[p.name] = dict(Category=p.family, Source=p.source, Preprocessing=V2_PREPROC[v2name], v2_name=v2name)
        else:
            meta[p.name] = dict(Category=p.family, Source="v3 new" + (f" ({model_ids.get(p.impl)})" if p.family == "LLM" else ""),
                                Preprocessing=PREPROCESSING_ID if p.family != "LLM" else "raw spectra, 32 channels (v2 prompt)")
    if block == "C":
        summary, paired, coverage, consistency = report_c(b, results, meta)
        summary.sort(key=lambda r: (r["Size"], CAT_ORDER.get(r.get("Category"), 9)))
        return dict(summary=summary, paired=paired, coverage=coverage, consistency=consistency, notes=b.notes)
    table, table89, per_seed, paired, coverage, consistency = report_d(b, results, meta)
    table.sort(key=lambda r: CAT_ORDER.get(r.get("Category"), 9))
    table89.sort(key=lambda r: CAT_ORDER.get(r.get("Category"), 9))
    return dict(summary=table, summary89=table89, per_seed=per_seed, paired=paired, coverage=coverage,
                consistency=consistency, notes=b.notes)


def stage_report(ctx):
    llm = LLMResults(ctx.out)
    written = []
    for block in ctx.blocks:
        if block in ("A", "B"):
            rows, per_rep = report_ab(ctx, llm, block)
            name = "Table3A_regression_unified.csv" if block == "A" else "Table3B_classification_unified.csv"
            lead = ["Category", "Method", "Domain", "Dataset", "Target", "Unit", "Task", "Protocol", "Split_origin",
                    "N_total", "N_train_mean", "N_test_total", "Repeats"]
            mets = (["RMSE", "RMSE_sd", "MAE", "MAE_sd", "R2", "R2_sd"] if block == "A" else
                    ["Accuracy", "Accuracy_sd", "Macro_F1", "Macro_F1_sd", "Balanced_Accuracy", "Balanced_Accuracy_sd"])
            tail = ["Valid", "Expected", "Coverage", "Status", "Preprocessing", "Model_id", "Dataset_key"]
            write_csv(ctx.out / name, rows, lead + mets + tail)
            write_csv(ctx.out / "details" / name.replace(".csv", "_per_repeat.csv"), per_rep)
            key_metric = "RMSE" if block == "A" else "Macro_F1"
            wide = {}
            for r in rows:
                k = (r["Dataset"], r["Target"])
                wide.setdefault(k, {"Dataset": r["Dataset"], "Target": r["Target"]})[r["Method"]] = r.get(key_metric)
            write_csv(ctx.out / name.replace(".csv", f"_wide_{key_metric}.csv"), list(wide.values()))
            written.append(name)
        elif block in ("C", "D"):
            res = report_cd(ctx, llm, block)
            if res is None:
                continue
            if block == "C":
                write_csv(ctx.out / "Table6_tecator_unified.csv", res["summary"],
                          ["Size", "Category", "Method", "Source", "Preprocessing", "Unique_samples", "Prediction_rows",
                           "Valid_rows", "Coverage", "Complete", "RMSE", "MAE", "R2"])
                write_csv(ctx.out / "table6_unified_paired_rmse.csv", res["paired"],
                          ["size", "comparison", "Category", "Source", "unique_samples", "delta_rmse", "ci95_low", "ci95_high"])
                write_csv(ctx.out / "details" / "table6_coverage.csv", res["coverage"])
                write_csv(ctx.out / "details" / "table6_v2_reproduction_check.csv", res["consistency"])
                written += ["Table6_tecator_unified.csv", "table6_unified_paired_rmse.csv"]
            else:
                cols = ["Category", "Method", "Source", "Preprocessing", "n_seeds", "RMSE_mean", "RMSE_sd", "MAE_mean",
                        "MAE_sd", "R2_mean", "R2_sd", "Valid", "Expected", "Coverage", "Complete"]
                write_csv(ctx.out / "Table7_sorghum_unified.csv", res["summary"], cols)
                write_csv(ctx.out / "details" / "Table7_sorghum_unified_prefix89.csv", res["summary89"], cols)
                write_csv(ctx.out / "details" / "table7_per_seed.csv", res["per_seed"])
                write_csv(ctx.out / "table7_unified_paired_bootstrap.csv", res["paired"],
                          ["full", "comparator", "Category", "Source", "metric", "n_seeds", "mean_difference",
                           "ci95_lower", "ci95_upper", "source_groups", "bootstrap_valid"])
                write_csv(ctx.out / "details" / "table7_coverage.csv", res["coverage"])
                write_csv(ctx.out / "details" / "table7_v2_reproduction_check.csv", res["consistency"])
                written += ["Table7_sorghum_unified.csv", "table7_unified_paired_bootstrap.csv"]
            write_json(ctx.out / "details" / f"block{block}_notes.json", res["notes"])
            bad = [c for c in res["consistency"] if not c["reproduced"]]
            if bad:
                ctx.missing.append(dict(block=block, item="v2 reproduction", reason=f"{len(bad)} reused v2 intervals do not "
                                        f"reproduce (see details/table{'6' if block == 'C' else '7'}_v2_reproduction_check.csv)"))
    # missing items: data gaps + methods without any result
    for m in ctx.manifest.get("missing", []):
        ctx.missing.append(dict(block="manifest", item="", reason=m))
    uniq, seen = [], set()
    for m in ctx.missing:
        k = (m["block"], m["item"], m["reason"])
        if k not in seen:
            seen.add(k)
            uniq.append(m)
    write_csv(ctx.out / "MISSING_ITEMS.csv", uniq, ["block", "item", "reason"])
    log(f"Report written: {', '.join(written)}; {len(uniq)} missing item(s) listed in MISSING_ITEMS.csv")


# ======================================================================================
# CLI
# ======================================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("ml_dl", "llm", "report", "llm_smoke", "all"))
    ap.add_argument("--repo-root", default=str(HERE.parent))
    ap.add_argument("--manifest", default=None, help="default: <out>/manifest_discovered.json (auto-created)")
    ap.add_argument("--out", default=None, help="default: <repo-root>/" + DEFAULT_OUT_NAME)
    ap.add_argument("--blocks", default="A,B,C,D")
    ap.add_argument("--datasets", default=None, help="comma list of Block A/B dataset keys to restrict to")
    ap.add_argument("--families", default="ml,dl", help="stage ml_dl: subset of ml,dl")
    ap.add_argument("--methods", default=None, help="comma list of method names to restrict to")
    ap.add_argument("--device", default=os.environ.get("BASELINE_DEVICE", "auto"), help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--ml-workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--jobs", type=int, default=1, help="n_jobs inside RF/ExtraTrees when --ml-workers <= 1")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--max-epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--limit-cases", type=int, default=None, help="debug: first N outer cases per dataset/block")
    ap.add_argument("--no-pin-check", action="store_true", help="accept Block C/D files whose SHA256 differs from v2 pins")
    ap.add_argument("--cd-full-v3", action="store_true",
                    help="also re-run the 5 v2-covered ML/DL baselines of Blocks C/D under v3 preprocessing ('[v3]')")
    ap.add_argument("--cd-rerun-v2-llm", action="store_true", help="re-query the slot already covered by v2 DIRECT_LLM")
    ap.add_argument("--v2-llm-slot", default=None, help="slot name the v2 DIRECT_LLM corresponds to, or 'none'")
    ap.add_argument("--llm-config", default=None, help="default: llm_endpoints.yaml next to this script")
    ap.add_argument("--llm-slots", default=None, help="comma list (default: all five)")
    ap.add_argument("--llm-max-repeats", type=int, default=None,
                    help="Block A/B CV protocols: only query LLMs on repeats <= N (default: all)")
    ap.add_argument("--llm-retry-invalid", action="store_true", help="re-query items that ended INVALID")
    ap.add_argument("--llm-allow-prompt-change", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    ctx = Context(args)
    write_json(ctx.out / f"RUN_CONFIG_{args.stage}.json", dict(
        started_at=now_iso(), suite_version=SUITE_VERSION, argv=sys.argv, args=vars(args),
        environment=environment_identity(), code_sha256=code_identity(), manifest=str(ctx.manifest_path)))
    rc = 0
    if args.stage == "llm_smoke":
        return stage_llm_smoke(ctx)
    if args.stage in ("ml_dl", "all"):
        stage_ml_dl(ctx)
    if args.stage in ("llm", "all"):
        stage_llm(ctx)
    stage_report(ctx)
    return rc


if __name__ == "__main__":
    sys.exit(main())
