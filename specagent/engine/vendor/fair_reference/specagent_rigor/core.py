import hashlib
import json
from pathlib import Path


class RigorBlocked(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest().upper()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest().upper()


def write_new(path, value):
    """Never overwrite prior audit evidence; exclusive-create, no shell/ACL changes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n")


def require_hash(value, field):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise RigorBlocked("MISSING_OR_INVALID_BINDING:" + field)


DATASETS = frozenset(("DS02_Tecator", "DS06_Tobacco", "DS05_Mango_DMC", "DS09_Flowing_Powders", "Melamine"))
DEVELOPMENT_LEVELS = frozenset(("development_CV", "development_CV_within_environment", "development_cross_environment"))
