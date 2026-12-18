"""Aggregate ML/DL per-fit timings from the sequential (ml_workers=1) rerun."""
from __future__ import annotations

import csv
import json
import pathlib
import statistics
import zipfile

ROOT = pathlib.Path(r"C:\Yang\光谱")
OUT = ROOT / "baseline_outputs_v3_timing_seq"
PKG = ROOT / "specagent_unified_baselines_v3"


def main() -> None:
    rows = []
    for p in sorted((OUT / "checkpoints").rglob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        det = d.get("details") or {}
        sec = det.get("seconds")
        if sec is None:
            continue
        rows.append(dict(
            Block=d.get("block"), Dataset=d.get("dataset"), Method=d.get("method"),
            Family=d.get("family"), Case=d.get("case"), Seconds=float(sec),
            Dataset_label=d.get("dataset"),
        ))
    by = {}
    for r in rows:
        by.setdefault((r["Block"], r["Dataset"], r["Method"], r["Family"]), []).append(r["Seconds"])
    summary = []
    for (block, ds, method, fam), vals in sorted(by.items()):
        summary.append(dict(
            Block=block, Dataset=ds, Method=method, Family=fam, N_fits=len(vals),
            Total_seconds=round(sum(vals), 3), Mean_seconds=round(statistics.mean(vals), 4),
            Median_seconds=round(statistics.median(vals), 4),
            SD_seconds=round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            Min_seconds=round(min(vals), 4), Max_seconds=round(max(vals), 4),
        ))
    ds_summary = []
    for (block, ds), group in sorted({(r["Block"], r["Dataset"]): r for r in rows}.items()):
        pass
    # per-dataset totals across methods
    dby = {}
    for r in rows:
        dby.setdefault((r["Block"], r["Dataset"]), []).append(r)
    for (block, ds), rs in sorted(dby.items()):
        family_tot = {}
        for r in rs:
            family_tot[r["Family"]] = family_tot.get(r["Family"], 0.0) + r["Seconds"]
        ds_summary.append(dict(
            Block=block, Dataset=ds, N_fits=len(rs),
            Total_seconds=round(sum(r["Seconds"] for r in rs), 3),
            ML_seconds=round(family_tot.get("ML", 0.0), 3),
            DL_seconds=round(family_tot.get("DL", 0.0), 3),
            Methods=len({r["Method"] for r in rs}),
        ))
    OUT.mkdir(parents=True, exist_ok=True)
    def write(name, rs, fields):
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for r in rs: w.writerow(r)
    write("ML_DL_Timing_by_Method.csv", summary,
          ["Block", "Dataset", "Method", "Family", "N_fits", "Total_seconds", "Mean_seconds",
           "Median_seconds", "SD_seconds", "Min_seconds", "Max_seconds"])
    write("ML_DL_Timing_by_Dataset.csv", ds_summary,
          ["Block", "Dataset", "N_fits", "Total_seconds", "ML_seconds", "DL_seconds", "Methods"])
    # package
    z = ROOT / "ML_DL_Sequential_Timing_RESULTS.zip"
    if z.exists(): z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(OUT.glob("ML_DL_Timing_*.csv")):
            f.write(p, p.name)
        readme = """ML/DL sequential timing (ml_workers=1, jobs=1), Blocks A+B.

Per-fit wall time is models_ml/models_dl details.seconds, recorded on the RTX 4090 server.
Córdoba classification uses the frozen Córdoba Grain 468-sample 5x3 folds.
Córdoba Wheat regression rows (invalid split alignment, see previous note) are kept only
if present in the run and must not be used for the paper table.
"""
        f.writestr("README.txt", readme)
    print("zip", z, z.stat().st_size)
    print("methods rows", len(summary), "dataset rows", len(ds_summary))
    for r in ds_summary:
        print(r)


if __name__ == "__main__":
    main()
