"""Shared utilities for the SpecAgent unified 5 ML + 5 DL + 5 LLM baseline suite (v3).

Everything here is dependency-light (numpy + stdlib; scikit-learn only for metrics) so that
``discover_assets.py`` can run before the heavy stacks are verified on the server.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from io import StringIO
from pathlib import Path

import numpy as np

SUITE_VERSION = "3.0.0"
FULL = "FULL_V2_DIVERSE"
HERE = Path(__file__).resolve().parent
DEFAULT_OUT_NAME = "baseline_outputs_v3_unified"


class SuiteError(ValueError):
    """Raised when a data, split or identity contract is violated (fail closed)."""


def require(ok, message):
    if not ok:
        raise SuiteError(message)


# --------------------------------------------------------------------------------------
# hashing / serialisation
# --------------------------------------------------------------------------------------
def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def _clean_nan(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_nan(v) for v in obj]
    return obj


def encode(obj) -> bytes:
    """Canonical compact JSON (sorted keys, ASCII, no NaN) -- identical to the v2 suite."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":"), default=_json_default).encode()


def atomic_write(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, obj, indent=2):
    text = json.dumps(_clean_nan(obj), indent=indent, ensure_ascii=False, default=_json_default,
                      allow_nan=False)
    atomic_write(path, text + "\n")


def read_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def _fmt_cell(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            return ""
        return repr(v)
    if isinstance(v, (np.integer,)):
        return str(int(v))
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False, default=_json_default)
    return v


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    out = StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(fields), lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: _fmt_cell(r.get(k)) for k in fields})
    atomic_write(path, out.getvalue().encode("utf-8"))


def read_csv_rows(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        text = path_or_bytes.decode("utf-8-sig")
    else:
        with open(path_or_bytes, "r", encoding="utf-8-sig", newline="") as f:
            text = f.read()
    return list(csv.DictReader(StringIO(text)))


def seed_for(*parts) -> int:
    """Deterministic 31-bit seed from arbitrary JSON-able parts (same recipe as v2)."""
    return int(sha256_bytes(encode(list(parts)))[:8], 16) & 0x7FFFFFFF


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(*msg):
    print(f"[{time.strftime('%H:%M:%S')}]", *msg, flush=True)


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def regression_metrics(y, pred, weights=None):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    err = pred - y
    mse = float(np.average(err ** 2, weights=weights))
    sst = float(np.average((y - np.average(y, weights=weights)) ** 2, weights=weights))
    return dict(rmse=float(np.sqrt(mse)), mae=float(np.average(np.abs(err), weights=weights)),
                r2=float(1 - mse / sst) if sst > 0 else None)


def classification_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    yt = np.asarray([str(v) for v in y_true], dtype=object)
    yp = np.asarray([str(v) for v in y_pred], dtype=object)
    return dict(accuracy=float(accuracy_score(yt, yp)),
                macro_f1=float(f1_score(yt, yp, average="macro", zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(yt, yp)))


def mean_sd(values):
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None
    if len(v) == 1:
        return v[0], None
    return float(np.mean(v)), float(np.std(v, ddof=1))


# --------------------------------------------------------------------------------------
# locking / status
# --------------------------------------------------------------------------------------
@contextmanager
def exclusive_lock(path):
    """Cross-platform single-writer lock (sqlite BEGIN IMMEDIATE, like the v2 suite)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path), timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise SuiteError(f"Another process holds the lock {path}; refusing to run concurrently") from exc
        yield


def write_status(out_dir, section, lines):
    """Each stage writes its own section; STATUS.txt is the concatenation of all sections."""
    out_dir = Path(out_dir)
    sec = out_dir / f".status_{section}.txt"
    atomic_write(sec, "\n".join(lines) + "\n")
    parts = [f"SpecAgent unified baselines v{SUITE_VERSION} -- STATUS (updated {now_iso()})", ""]
    for p in sorted(out_dir.glob(".status_*.txt")):
        try:
            parts.append(p.read_text(encoding="utf-8").rstrip())
            parts.append("")
        except OSError:
            pass
    atomic_write(out_dir / "STATUS.txt", "\n".join(parts) + "\n")


def environment_identity():
    info = dict(python=sys.version.split()[0], platform=sys.platform, numpy=np.__version__)
    for mod in ("scipy", "sklearn", "pandas", "torch", "yaml", "openpyxl"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "present")
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch  # noqa: F401
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        info["cuda_available"] = False
    return info


def code_identity():
    return {p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}
