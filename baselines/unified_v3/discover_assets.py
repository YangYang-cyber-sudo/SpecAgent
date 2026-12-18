#!/usr/bin/env python
"""Step 1 on the server: locate every input of the v3 suite and write manifest_discovered.json.

    python discover_assets.py --repo-root /path/to/repo [--out manifest_discovered.json] [--strict]

* Block A/B: tries every candidate source file of each dataset (see dataset_registry.py) until one
  loads and validates; records shape, SHA256, official split, frozen split file (if any).
* Block C/D: finds baseline_outputs_v2/table8|table11, the frozen plan / splits / data / archives
  (environment variables of the v2 runner are honoured first), checks the v2 SHA256 pins and
  rebuilds the 168 / 10 frozen cases as a dry run.
* LLM: reports which of the 5 slots are configured (never prints keys) and which slot the v2
  DIRECT_LLM model corresponds to.
Every missing item is listed explicitly under "missing" -- nothing is silently skipped.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import DEFAULT_OUT_NAME, environment_identity, now_iso, sha256_file, write_json  # noqa: E402
from dataset_registry import BLOCK_C_ASSETS, BLOCK_D_ASSETS, DATASETS, SPLIT_PATTERNS  # noqa: E402

PRUNE = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages", ".ipynb_checkpoints",
         "$recycle.bin", ".cache", ".conda", "conda-meta", "dist-packages", ".tox", ".mypy_cache"}


def walk(roots, max_depth, skip_dirs):
    files, dirs = [], []
    for root in roots:
        root = Path(root).resolve()
        base_depth = len(root.parts)
        for cur, dnames, fnames in os.walk(root, followlinks=False):
            depth = len(Path(cur).parts) - base_depth
            keep = []
            for d in dnames:
                full = Path(cur) / d
                if d.lower() in PRUNE or full.resolve() in skip_dirs or depth + 1 > max_depth:
                    continue
                keep.append(d)
                dirs.append(full)
            dnames[:] = keep
            files += [Path(cur) / f for f in fnames]
    return files, dirs


def match(paths, patterns, root):
    out = []
    for order, pat in enumerate(patterns):
        pat = pat.lower()
        for p in paths:
            name = p.name.lower()
            if "/" in pat:
                try:
                    rel = p.resolve().relative_to(root).as_posix().lower()
                except ValueError:
                    rel = p.as_posix().lower()
                ok = fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, "*/" + pat)
            else:
                ok = fnmatch.fnmatch(name, pat)
            if ok and p not in [q for _, q in out]:
                out.append((order, p))
    out.sort(key=lambda t: (t[0], len(t[1].parts), str(t[1])))
    return [p for _, p in out]


def discover_dataset(spec, files, dirs, root, validate=True, max_tries=8):
    from data_loaders import load_dataset, parse_split_file
    info = dict(key=spec["key"], block=spec["block"], dataset=spec["dataset"], target=spec["target"],
                task=spec["task"], status="MISSING", data_file=None, candidates=[], errors=[])
    override = [p for p in files if p.parent.name == "specagent_v3_inputs" and p.name.lower() == f"{spec['key']}.npz"]
    cands = override + [p for p in match(files, spec["file_patterns"], root) if p not in override]
    info["candidates"] = [str(p) for p in cands[:20]]
    loaded_ds = None
    for p in cands[:max_tries]:
        if not validate:
            info.update(status="FOUND_UNVALIDATED", data_file=str(p))
            break
        try:
            ds = load_dataset(spec, p)
        except Exception as exc:  # noqa: BLE001
            info["errors"].append(f"{p.name}: {type(exc).__name__}: {exc}"[:400])
            continue
        loaded_ds = ds
        info.update(status="FOUND", data_file=str(p), sha256=sha256_file(p), summary=ds.summary())
        break
    if info["status"] == "MISSING" and cands:
        info["status"] = "INVALID"
    sp_pats = [s.format(key=spec["key"]) for s in (list(spec.get("split_patterns") or []) + list(SPLIT_PATTERNS))]
    splits = match(files + dirs, sp_pats, root)
    chosen_split = None
    for sp in splits:
        if loaded_ds is not None:
            try:
                cases = parse_split_file(sp, loaded_ds)
                if cases:
                    chosen_split = sp
                    break
            except Exception as exc:  # noqa: BLE001
                info["errors"].append(f"split {sp.name}: {type(exc).__name__}: {exc}"[:300])
                continue
        else:
            chosen_split = sp
            break
    info["split_file"] = str(chosen_split) if chosen_split else None
    if chosen_split:
        info["split_status"] = "FROZEN_FILE"
    elif info.get("summary", {}).get("has_official_split") and spec["protocol"]["type"] in ("official", "index_ranges"):
        info["split_status"] = "OFFICIAL_PARTITION"
    else:
        p = spec["protocol"]
        info["split_status"] = f"WILL_GENERATE ({p.get('folds', 5)}-fold x{p.get('repeats', 3)}, seed {p.get('seed', 42)})"
    return info


def _pick_pinned(cands, pin):
    for p in cands:
        try:
            if pin and sha256_file(p) == pin:
                return p, True
        except OSError:
            continue
    return (cands[0], False) if cands else (None, False)


def discover_cd(block, spec, files, dirs, root):
    from blocks_cd import PINS
    pin_names = {"C": dict(npz="t8_npz", plan="t8_plan", archive="t8_archive"),
                 "D": dict(xlsx="t11_xlsx", archive="t11_archive")}[block]
    assets, report = {}, {}
    for name, s in spec.items():
        env = os.environ.get(s.get("env", ""), "") if s.get("env") else ""
        chosen, how = None, None
        if name == "v2_dir":
            cands = []
            if env and (Path(env) / s["sub"]).is_dir():
                cands.append(Path(env) / s["sub"])
            cands += [d for d in dirs if d.name.lower() == s["dir_name"]
                      and all((d / m).exists() for m in s["must_contain"])]
            cands.sort(key=lambda d: (s["parent_hint"] not in d.parent.name.lower(), len(d.parts)))
            chosen = cands[0] if cands else None
            how = f"env {s['env']}" if env and chosen == Path(env) / s["sub"] else "search"
            report[name] = dict(path=str(chosen) if chosen else None, how=how,
                                alternatives=[str(c) for c in cands[1:5]])
        elif name == "splits":
            cands = [Path(env)] if env and Path(env).is_dir() else []
            cands += [d for d in dirs if all((d / f).exists() for f in s["dir_with"])]
            chosen = cands[0] if cands else None
            report[name] = dict(path=str(chosen) if chosen else None, how="env" if env and cands and chosen == Path(env) else "search",
                                alternatives=[str(c) for c in cands[1:5]])
        else:
            cands = [Path(env)] if env and Path(env).is_file() else []
            cands += [p for p in match(files, s["patterns"], root) if p not in cands]
            pin = PINS.get(pin_names.get(name, ""), None)
            chosen, pinned = _pick_pinned(cands, pin)
            report[name] = dict(path=str(chosen) if chosen else None, sha256_matches_v2_pin=pinned if chosen else None,
                                n_candidates=len(cands), alternatives=[str(c) for c in cands[1:5]])
        assets[name] = str(chosen) if chosen else None
    # dry-run reconstruction of the frozen cases
    if block == "D" and assets.get("splits") and assets.get("v2_dir"):
        # prefer the split directory whose hashes match the v2 run identity
        from common import read_json
        ident = Path(assets["v2_dir"]) / "RUN_IDENTITY.json"
        if ident.exists():
            pins = (read_json(ident).get("inputs") or {}).get("splits") or {}
            cands = [d for d in dirs if all((d / f).exists() for f in spec["splits"]["dir_with"])]
            for d in cands:
                if pins and all((d / f"seed_{s}.json").exists() and sha256_file(d / f"seed_{s}.json") == pins.get(str(s))
                                for s in range(42, 52)):
                    assets["splits"] = str(d)
                    report["splits"]["path"] = str(d)
                    report["splits"]["how"] = "search (hash-matched to v2 RUN_IDENTITY)"
                    break
    try:
        from blocks_cd import load_block_c, load_block_d
        b = (load_block_c if block == "C" else load_block_d)(assets, pin_check=False)
        report["dry_run"] = dict(status="OK", cases=len(b.cases), test_rows=sum(len(c.test_ids) for c in b.cases),
                                 full_available=b.full is not None, v2_methods=sorted(b.v2),
                                 v2_llm_model=b.v2_llm_model, notes=b.notes)
    except Exception as exc:  # noqa: BLE001
        report["dry_run"] = dict(status="FAILED", error=f"{type(exc).__name__}: {exc}"[:600])
    return assets, report


def match_v2_slot(v2_model, endpoints):
    if not v2_model:
        return None
    norm = lambda s: str(s).lower().split("/")[-1].replace("_", "-").replace(".", "-")  # noqa: E731
    for slot, ep in endpoints.items():
        if ep.model_id and norm(ep.model_id) == norm(v2_model):
            return slot
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=str(HERE.parent))
    ap.add_argument("--extra-root", action="append", default=[], help="additional directories to scan")
    ap.add_argument("--out", default=None, help="manifest path (default: <repo-root>/" + DEFAULT_OUT_NAME + "/manifest_discovered.json)")
    ap.add_argument("--max-depth", type=int, default=9)
    ap.add_argument("--no-validate", action="store_true", help="do not load candidate files")
    ap.add_argument("--strict", action="store_true", help="exit 1 when anything is missing")
    ap.add_argument("--llm-config", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    root = Path(args.repo_root).resolve()
    out_dir = root / DEFAULT_OUT_NAME
    out = Path(args.out) if args.out else out_dir / "manifest_discovered.json"
    files, dirs = walk([root] + args.extra_root, args.max_depth, skip_dirs={out_dir.resolve()})
    print(f"Scanned {len(files)} files / {len(dirs)} dirs under {root} in {time.time() - t0:.1f}s", flush=True)
    manifest = dict(generated_at=now_iso(), repo_root=str(root), suite_dir=str(HERE), environment=environment_identity(),
                    blocks=dict(A={}, B={}, C={}, D={}), missing=[], warnings=[])
    for spec in DATASETS:
        info = discover_dataset(spec, files, dirs, root, validate=not args.no_validate)
        manifest["blocks"][spec["block"]][spec["key"]] = info
        tag = info["status"]
        print(f"  [{spec['block']}] {spec['key']:<24} {tag:<8} {info.get('data_file') or ''}  split: {info['split_status']}")
        if tag not in ("FOUND", "FOUND_UNVALIDATED"):
            manifest["missing"].append(f"Block {spec['block']}: {spec['dataset']} ({spec['target']}) -- {tag}; "
                                       f"patterns {spec['file_patterns']}" + (f"; errors: {info['errors'][:2]}" if info["errors"] else ""))
        elif info["split_status"].startswith("WILL_GENERATE"):
            manifest["warnings"].append(f"{spec['key']}: no frozen split file found -> {info['split_status']} "
                                        f"(saved under {DEFAULT_OUT_NAME}/splits/ on first run)")
    for block, spec in (("C", BLOCK_C_ASSETS), ("D", BLOCK_D_ASSETS)):
        try:
            assets, rep = discover_cd(block, spec, files, dirs, root)
        except Exception as exc:  # noqa: BLE001
            assets, rep = {}, dict(error=traceback.format_exc()[-800:])
        manifest["blocks"][block] = dict(assets=assets, report=rep)
        dr = rep.get("dry_run", {})
        print(f"  [{block}] frozen cases: {dr.get('status')} {dr.get('cases', '')} cases; v2 methods {dr.get('v2_methods')}; "
              f"FULL available: {dr.get('full_available')}")
        for k, v in assets.items():
            if not v:
                manifest["missing"].append(f"Block {block}: {k} not found ({spec[k]})")
        if dr.get("status") != "OK":
            manifest["missing"].append(f"Block {block}: frozen case reconstruction failed: {dr.get('error')}")
        for k, r in rep.items():
            if isinstance(r, dict) and r.get("sha256_matches_v2_pin") is False:
                manifest["warnings"].append(f"Block {block}: {k} found but SHA256 differs from the v2 pin: {r['path']}")
    try:
        from models_llm import load_endpoints
        eps = load_endpoints(args.llm_config)
        manifest["llm"] = {s: e.public() for s, e in eps.items()}
        for s, e in eps.items():
            print(f"  [LLM] {s:<16} configured={e.configured} model={e.model_id or '-'} key={e.key_source}")
            if not e.configured:
                manifest["missing"].append(f"LLM slot {s}: not configured (base_url/model_id/api_key)")
        v2m = {b: manifest["blocks"][b].get("report", {}).get("dry_run", {}).get("v2_llm_model") for b in ("C", "D")}
        manifest["v2_llm_model"] = v2m
        manifest["v2_llm_slot"] = {b: match_v2_slot(m, eps) for b, m in v2m.items()}
    except Exception as exc:  # noqa: BLE001
        manifest["llm"] = dict(error=f"{type(exc).__name__}: {exc}")
        manifest["missing"].append(f"LLM configuration error: {exc}")
    write_json(out, manifest)
    print(f"\nManifest written to {out}")
    if manifest["warnings"]:
        print("\nWARNINGS:")
        for w in manifest["warnings"]:
            print("  - " + w)
    if manifest["missing"]:
        print(f"\nMISSING ({len(manifest['missing'])}):")
        for m in manifest["missing"]:
            print("  - " + m)
    else:
        print("\nNothing missing.")
    return 1 if (args.strict and manifest["missing"]) else 0


if __name__ == "__main__":
    sys.exit(main())
