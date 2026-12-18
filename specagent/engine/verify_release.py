"""Standard-library source check only; no environment scan or scientific reads."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    checked=0
    for rel,entry in manifest['files'].items():
        p=(ROOT/rel).resolve()
        try:p.relative_to(ROOT)
        except ValueError:raise SystemExit('MANIFEST_PATH_ESCAPE')
        if not p.is_file() or p.is_symlink():raise SystemExit('MISSING_SOURCE:'+rel)
        raw=p.read_bytes()
        if len(raw)!=entry['size'] or hashlib.sha256(raw).hexdigest().upper()!=entry['sha256']:
            raise SystemExit('SOURCE_DRIFT:'+rel)
        checked+=1
    print(json.dumps(dict(status='SOURCE_HASH_PASS',checked=checked,training=False,llm=False)))


if __name__=='__main__':main()
