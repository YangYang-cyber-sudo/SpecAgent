#!/usr/bin/env python
"""Pack the unified tables into SpecAgent_Unified_5x3_Baselines_v3.zip (+ SHA256_MANIFEST.csv).

    python pack_results.py [--out <baseline_outputs_v3_unified>] [--include-raw-llm]

The archive never contains API keys: every packed file is scanned for the values of the key
environment variables configured in llm_endpoints.yaml and packing aborts if one is found.
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import DEFAULT_OUT_NAME, now_iso, sha256_file, write_csv, write_json  # noqa: E402

ZIP_NAME = "SpecAgent_Unified_5x3_Baselines_v3.zip"
CORE = ["Table3A_regression_unified.csv", "Table3B_classification_unified.csv", "Table6_tecator_unified.csv",
        "table6_unified_paired_rmse.csv", "Table7_sorghum_unified.csv", "table7_unified_paired_bootstrap.csv",
        "LLM_IDENTITY.json", "llm_quality.csv"]
OPTIONAL = ["MISSING_ITEMS.csv", "manifest_discovered.json", "STATUS.txt", "TORCH_IDENTITY.json", "LLM_SMOKE.json",
            "Table3A_regression_unified_wide_RMSE.csv", "Table3B_classification_unified_wide_Macro_F1.csv"]
OPTIONAL_GLOBS = ["RUN_CONFIG_*.json", "details/*.csv", "details/*.json", "splits/*.json", "folds/*.json",
                  "llm/EXPECTED_QUERIES.json", "errors/*.jsonl"]


def secret_values():
    vals = set()
    try:
        from models_llm import load_endpoints
        for ep in load_endpoints().values():
            if ep.api_key and len(ep.api_key) >= 8:
                vals.add(ep.api_key)
    except Exception:  # noqa: BLE001
        pass
    for k, v in os.environ.items():
        if ("API_KEY" in k or "TOKEN" in k) and v and len(v) >= 8:
            vals.add(v)
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(HERE.parent))
    ap.add_argument("--out", default=None)
    ap.add_argument("--zip", default=None, help=f"default: <out>/{ZIP_NAME}")
    ap.add_argument("--include-raw-llm", action="store_true", help="also pack llm/*.jsonl (responses, no keys)")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.repo_root) / DEFAULT_OUT_NAME
    zpath = Path(args.zip) if args.zip else out / ZIP_NAME
    files, missing = [], []
    for name in CORE:
        (files if (out / name).exists() else missing).append(name)
    files += [n for n in OPTIONAL if (out / n).exists()]
    globs = OPTIONAL_GLOBS + (["llm/*.jsonl"] if args.include_raw_llm else [])
    for g in globs:
        files += sorted(p.relative_to(out).as_posix() for p in out.glob(g) if p.is_file())
    files = list(dict.fromkeys(files))
    secrets = secret_values()
    for rel in files:
        raw = (out / rel).read_bytes()
        for s in secrets:
            if s.encode() in raw:
                print(f"ABORT: a secret value was found in {rel}; nothing packed")
                return 4
    write_json(out / "PACK_REPORT.json", dict(packed_at=now_iso(), core_present=[f for f in CORE if f not in missing],
                                              core_missing=missing, n_files=len(files) + 2))
    files.append("PACK_REPORT.json")
    rows = [dict(path=rel, bytes=(out / rel).stat().st_size, sha256=sha256_file(out / rel)) for rel in files]
    write_csv(out / "SHA256_MANIFEST.csv", rows, ["path", "bytes", "sha256"])
    tmp = zpath.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in files + ["SHA256_MANIFEST.csv"]:
            z.write(out / rel, arcname=f"SpecAgent_Unified_5x3_Baselines_v3/{rel}")
    os.replace(tmp, zpath)
    print(f"Packed {len(files) + 1} files -> {zpath}  (sha256 {sha256_file(zpath)})")
    if missing:
        print("WARNING: core outputs missing (not yet produced): " + ", ".join(missing))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
