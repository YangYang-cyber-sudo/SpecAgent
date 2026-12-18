import json
import os
from pathlib import Path
import hashlib
from .frozen import ROOT, REUSED
from specagent_v4.common import Blocked, digest, sha, read, write, event, metrics


def clone(value):
    return json.loads(json.dumps(value, allow_nan=False))


def safe(path):
    p = Path(path)
    if not p.is_absolute():
        raise Blocked('ABSOLUTE_PATH_REQUIRED')
    for q in (p,) + tuple(p.parents):
        if q.exists() and (q.is_symlink() or getattr(q.lstat(), 'st_file_attributes', 0) & 0x400):
            raise Blocked('REPARSE_DENIED')
    return p.resolve()


def within(path, root):
    try:
        safe(path).relative_to(safe(root))
        return True
    except ValueError:
        return False


def new_output(path):
    p = safe(path)
    if not within(p, ROOT) or p == ROOT or p.exists() or not p.parent.is_dir():
        raise Blocked('EXCLUSIVE_EXTENSION_LOCAL_OUTPUT_REQUIRED')
    if p.relative_to(ROOT).parts[0] in ('study_runtime', 'vendor', 'tools', 'tests', 'schemas', 'configs', 'fixtures', 'evidence'):
        raise Blocked('SOURCE_OUTPUT_DENIED')
    p.mkdir()
    return p


def atomic_new(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.pending')
    write(temporary, value)
    if path.exists():
        raise Blocked('IMMUTABLE_TARGET_EXISTS')
    os.rename(str(temporary), str(path))


def parse_bytes(raw):
    if not isinstance(raw, bytes):
        raise Blocked('RAW_BYTES_REQUIRED')
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise Blocked('DUPLICATE_JSON_KEY')
            d[k] = v
        return d
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(Blocked('NONFINITE_JSON')))
    except (ValueError, UnicodeError, TypeError) as exc:
        raise Blocked('INVALID_JSON') from exc


def bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest().upper()
