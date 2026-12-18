"""Freeze explicit already-prepared cell configurations; no task discovery or training."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from study_runtime.common import safe,read,write,sha,within,Blocked
from study_runtime.runner import verify_config


def main():
    p=argparse.ArgumentParser();p.add_argument('--configs',nargs='+',required=True);p.add_argument('--out',required=True)
    p.add_argument('--transport');p.add_argument('--query-bindings',nargs='*');a=p.parse_args()
    paths=[safe(v) for v in a.configs];queries=a.query_bindings or [None]*len(paths)
    if len(queries)!=len(paths) or len(set(paths))!=len(paths):raise Blocked('EXPLICIT_UNIQUE_CELL_CONFIGS_REQUIRED')
    for path in paths:verify_config(read(path))
    out=safe(a.out)
    if not (within(out,ROOT/'configs') or within(out,ROOT/'runs')):raise Blocked('BATCH_OUTPUT_NOT_RELEASE_LOCAL')
    value=dict(schema='V22_AUTO_CELL_BATCH_V1',cells=[dict(config=str(path),query_binding=str(safe(q)) if q else None) for path,q in zip(paths,queries)],
        transport_binding=dict(path=str(safe(a.transport)),sha256=sha(safe(a.transport))) if a.transport else None)
    write(out,value);print(json.dumps(dict(manifest=str(out),cells=len(paths),fits=0,LLM_calls=0),ensure_ascii=True))


if __name__=='__main__':main()
