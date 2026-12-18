"""Source-format adapters for the Block A/B datasets plus outer-split construction.

Every loader returns a ``DatasetData`` with spectra X (n, p), target y, stable string sample IDs,
optional groups and -- when the source carries one -- the official train/test partition.
Nothing here fits anything; test labels are only carried along for scoring.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common import read_json, require, sha256_bytes, encode, write_json

_NUM_HEADER = re.compile(r"^[A-Za-z_. \-]*?([-+]?\d+(?:\.\d+)?)\s*(?:nm|cm-1|cm\^-1|um|µm)?\s*$", re.I)
_DEFAULT_EXCLUDE = re.compile(r"principal|component|^pc\d|endpoint|^id$|sample|^year$|^set$|^class$|^group", re.I)


@dataclass
class DatasetData:
    key: str
    X: np.ndarray
    y: np.ndarray
    ids: list
    task: str
    groups: list = None
    official: dict = None            # {"train": [ids], "test": [ids]}
    axis: np.ndarray = None
    source: str = ""
    notes: list = field(default_factory=list)
    classes: list = None

    def validate(self):
        X = np.asarray(self.X, float)
        require(X.ndim == 2 and X.shape[0] == len(self.y) == len(self.ids), f"{self.key}: X/y/id size mismatch")
        require(np.isfinite(X).all(), f"{self.key}: non-finite spectra")
        require(len(set(self.ids)) == len(self.ids), f"{self.key}: duplicate sample IDs")
        if self.task == "regression":
            require(np.isfinite(np.asarray(self.y, float)).all(), f"{self.key}: non-finite targets")
        if self.groups is not None:
            require(len(self.groups) == len(self.ids), f"{self.key}: group vector size mismatch")
        if self.official:
            tr, te = set(self.official["train"]), set(self.official["test"])
            require(tr.isdisjoint(te) and tr | te <= set(self.ids), f"{self.key}: invalid official split")
        self.X = X
        return self

    def summary(self):
        d = dict(n=len(self.ids), p=int(self.X.shape[1]), task=self.task, source=self.source,
                 has_official_split=bool(self.official), has_groups=self.groups is not None, notes=self.notes)
        if self.official:
            d.update(n_train=len(self.official["train"]), n_test=len(self.official["test"]))
        if self.task == "classification":
            vals, cnt = np.unique(np.asarray(self.y).astype(str), return_counts=True)
            d["classes"] = {str(v): int(c) for v, c in zip(vals, cnt)}
        else:
            y = np.asarray(self.y, float)
            d["y_range"] = [float(y.min()), float(y.max())]
        return d


# --------------------------------------------------------------------------------------
# generic readers
# --------------------------------------------------------------------------------------
def read_xlsx(source, sheet=None):
    """Dependency-free .xlsx reader -> list of row tuples (numbers as float, strings as str)."""
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    z = zipfile.ZipFile(source if not isinstance(source, (bytes, bytearray)) else io.BytesIO(source))
    with z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(si.itertext()) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(ns + "si")]
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        sheets = [(s.attrib["name"], rmap[s.attrib[rns + "id"]]) for s in wb.find(ns + "sheets")]
        name, target = sheets[0] if sheet is None else next((s for s in sheets if s[0] == sheet), (None, None))
        require(target is not None, f"Sheet {sheet!r} not found; available: {[s[0] for s in sheets]}")
        target = target.lstrip("/")
        path = target if target.startswith("xl/") else "xl/" + target
        rows = []
        with z.open(path) as f:
            for _, el in ET.iterparse(f, events=("end",)):
                if el.tag != ns + "row":
                    continue
                cells = {}
                for c in el.findall(ns + "c"):
                    ref = re.match(r"([A-Z]+)", c.attrib["r"]).group(1)
                    col = 0
                    for ch in ref:
                        col = 26 * col + ord(ch) - 64
                    t = c.attrib.get("t", "n")
                    v = c.find(ns + "v")
                    if t == "inlineStr":
                        is_ = c.find(ns + "is")
                        val = "".join(is_.itertext()) if is_ is not None else None
                    elif v is None:
                        val = None
                    elif t == "s":
                        val = strings[int(v.text)]
                    elif t in ("str", "e"):
                        val = v.text
                    elif t == "b":
                        val = bool(int(v.text))
                    else:
                        val = float(v.text)
                    cells[col - 1] = val
                if cells:
                    rows.append(tuple(cells.get(i) for i in range(max(cells) + 1)))
                el.clear()
    return rows


def read_table(path, sheet=None):
    import pandas as pd
    path = Path(path)
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xlsm"):
        rows = read_xlsx(path, sheet)
        header = [str(h) if not isinstance(h, float) or not h.is_integer() else str(int(h)) for h in rows[0]]
        body = [list(r) + [None] * (len(header) - len(r)) for r in rows[1:]]
        return pd.DataFrame(body, columns=header)
    if suf in (".xls",):
        return pd.read_excel(path, sheet_name=sheet or 0)
    if suf in (".parquet",):
        return pd.read_parquet(path)
    return pd.read_csv(path, sep=None, engine="python")


def numeric_columns(df, exclude=(), exclude_regex=None):
    rx = re.compile(exclude_regex, re.I) if exclude_regex else _DEFAULT_EXCLUDE
    cols, axis = [], []
    for c in df.columns:
        name = str(c).strip()
        if name in exclude or rx.search(name):
            continue
        m = _NUM_HEADER.match(name)
        if m:
            cols.append(c)
            axis.append(float(m.group(1)))
    return cols, np.asarray(axis, float)


def _find_column(df, name=None, regex=None):
    if name is not None and name in df.columns:
        return name
    if name is not None:
        low = {str(c).strip().lower(): c for c in df.columns}
        if str(name).strip().lower() in low:
            return low[str(name).strip().lower()]
    if regex:
        hits = [c for c in df.columns if re.search(regex, str(c), re.I)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous column regex {regex!r}: {hits}")
    raise ValueError(f"Column not found (name={name!r}, regex={regex!r}); columns start with {list(df.columns[:8])}")


def _ids(prefix, n):
    return [f"{prefix}:row{i + 1:04d}" for i in range(n)]


# --------------------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------------------
def load_table(spec, path):
    df = read_table(path, spec.get("sheet"))
    for col, allowed in (spec.get("filter") or {}).items():
        c = _find_column(df, col)
        df = df[df[c].astype(str).str.strip().str.lower().isin([str(a).lower() for a in allowed])]
    df = df.reset_index(drop=True)
    tcol = _find_column(df, spec.get("target_column"), spec.get("target_regex"))
    meta = [tcol] + [spec[k] for k in ("id_column", "set_column", "group_column") if spec.get(k)]
    meta += list(spec.get("exclude_columns") or [])
    cols, axis = numeric_columns(df, exclude=set(map(str, meta)), exclude_regex=spec.get("exclude_regex"))
    require(len(cols) >= 8, f"{spec['key']}: only {len(cols)} spectral columns detected in {path}")
    X = df[cols].apply(lambda s: s.astype(float)).to_numpy(float)
    task = spec["task"]
    if task == "regression":
        y = df[tcol].astype(float).to_numpy()
    else:
        raw = df[tcol]
        lab = [str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v).strip() for v in raw]
        lm = {str(k): str(v) for k, v in (spec.get("label_map") or {}).items()}
        y = np.asarray([lm.get(v, v) for v in lab], dtype=object)
    if spec.get("id_column"):
        icol = _find_column(df, spec["id_column"])
        ids = [f"{spec['key']}:{str(v).strip()}" for v in df[icol]]
    else:
        ids = _ids(spec["key"], len(df))
    groups = None
    if spec.get("group_column"):
        groups = [str(v) for v in df[_find_column(df, spec["group_column"])]]
    official = None
    if spec.get("set_column"):
        scol = _find_column(df, spec["set_column"])
        sv = df[scol].astype(str).str.strip().str.lower().tolist()
        trv = [v.lower() for v in spec.get("train_values", [])]
        tev = [v.lower() for v in spec.get("test_values", [])]
        official = dict(train=[i for i, s in zip(ids, sv) if s in trv], test=[i for i, s in zip(ids, sv) if s in tev])
        require(official["train"] and official["test"], f"{spec['key']}: empty official partition from {scol}")
    ds = DatasetData(spec["key"], X, y, ids, task, groups, official, axis, str(path))
    if spec.get("index_ranges"):
        a, b = spec["index_ranges"]["train"]
        c, d = spec["index_ranges"]["test"]
        if len(ids) >= d:
            ds.official = dict(train=ids[a:b], test=ids[c:d])
            ds.notes.append(f"official index split train[{a}:{b}] test[{c}:{d}]")
    return ds


def _mat_load(path, member=None):
    from scipy.io import loadmat
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".mat")]
            if member:
                names = [n for n in names if Path(n).name.lower() == member.lower()] or names
            require(names, f"No .mat member inside {path}")
            raw = z.read(names[0])
        return loadmat(io.BytesIO(raw), struct_as_record=False, squeeze_me=True)
    return loadmat(str(path), struct_as_record=False, squeeze_me=True)


def _mat_array(obj):
    if hasattr(obj, "data"):
        return np.asarray(obj.data, float)
    if isinstance(obj, np.ndarray) and obj.dtype.names and "data" in obj.dtype.names:
        return np.asarray(obj["data"].item() if obj.size == 1 else obj["data"], float)
    return np.asarray(obj, float)


CORN_TARGETS = {"moisture": 0, "oil": 1, "protein": 2, "starch": 3}


def load_corn_mat(spec, path):
    d = _mat_load(path, "corn.mat")
    inst = spec["instrument"]
    keys = [k for k in d if not k.startswith("__")]
    key = next((k for k in keys if k.lower() == inst.lower()), None)
    require(key is not None, f"corn.mat lacks {inst}; has {keys}")
    X = _mat_array(d[key])
    pk = next((k for k in keys if k.lower() == "propvals"), None)
    require(pk is not None, f"corn.mat lacks propvals; has {keys}")
    Y = _mat_array(d[pk])
    require(Y.ndim == 2 and Y.shape[0] == X.shape[0], "corn propvals shape mismatch")
    y = Y[:, CORN_TARGETS[spec["target"].lower()]]
    ids = [f"corn:{i + 1:03d}" for i in range(len(y))]  # the same 80 physical samples on every instrument
    return DatasetData(spec["key"], X, y, ids, "regression", None, None, None, str(path),
                       notes=[f"instrument={key}", "corn samples shared across m5/mp5/mp6 instruments"])


SHOOTOUT_TARGETS = {"weight": 0, "hardness": 1, "assay": 2}


def load_shootout_mat(spec, path):
    d = _mat_load(path, "nir_shootout_2002.mat")
    inst = str(spec.get("instrument", 1))
    tix = SHOOTOUT_TARGETS[spec["target"].lower()]
    Xs, ys, ids, parts = [], [], [], {}
    for part in list(spec.get("train_parts", ["calibrate", "validate"])) + list(spec.get("test_parts", ["test"])):
        X = _mat_array(d[f"{part}_{inst}"])
        Y = _mat_array(d[f"{part}_Y"])
        require(Y.ndim == 2 and Y.shape[0] == X.shape[0], f"shootout {part} shape mismatch")
        pid = [f"shootout:{part}:{i + 1:03d}" for i in range(len(X))]
        Xs.append(X)
        ys.append(Y[:, tix])
        ids += pid
        parts[part] = pid
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    official = dict(train=sum((parts[p] for p in spec.get("train_parts", ["calibrate", "validate"])), []),
                    test=sum((parts[p] for p in spec.get("test_parts", ["test"])), []))
    return DatasetData(spec["key"], X, y, ids, "regression", None, official, None, str(path),
                       notes=[f"instrument_{inst}", f"train={spec.get('train_parts')}", f"test={spec.get('test_parts')}"])


TECATOR_ALIASES = {"fat": ("fat",), "water": ("water", "moisture"), "protein": ("protein",)}


def load_tecator(spec, path):
    path = Path(path)
    target = spec["target"].lower()
    suf = path.suffix.lower()
    notes = []
    if suf == ".npz":
        with np.load(path, allow_pickle=True) as z:
            files = set(z.files)
            X = np.asarray(z["X"], float)
            y = None
            for alias in TECATOR_ALIASES[target]:
                if alias in files:
                    y = np.asarray(z[alias], float).reshape(-1)
            if y is None and "y" in files:
                names = [str(t).lower() for t in (z["targets"] if "targets" in files else [])]
                yy = np.asarray(z["y"], float)
                if yy.ndim == 2 and names:
                    hit = [i for i, n in enumerate(names) if n in TECATOR_ALIASES[target]]
                    require(hit, f"tecator npz has targets {names}, not {target}")
                    y = yy[:, hit[0]]
                elif yy.ndim == 1:
                    # single-target npz (e.g. DS02_Tecator_canonical193_fat_development.npz)
                    tname = str(z["target"]).lower() if "target" in files else path.name.lower()
                    if any(a in tname for a in TECATOR_ALIASES[target]):
                        y = yy
            require(y is not None, f"{path.name} does not contain the Tecator {target} target")
            ids = [f"tecator:{s}" for s in z["sample_ids"]] if "sample_ids" in files else _ids("tecator", len(y))
        notes.append("npz source")
    elif suf in (".csv", ".tsv", ".arff", ".xlsx") or (suf == ".txt" and _looks_tabular(path)):
        if suf == ".arff":
            df = _read_arff(path)
        else:
            df = read_table(path)
        tcol = None
        for alias in TECATOR_ALIASES[target]:
            try:
                tcol = _find_column(df, alias)
                break
            except ValueError:
                continue
        if tcol is None:
            ends = [c for c in df.columns if re.match(r"endpoints?[._ ]?\d", str(c), re.I)]
            if len(ends) == 3:  # R tecator: endpoints = water, fat, protein
                tcol = ends[{"water": 0, "fat": 1, "protein": 2}[target]]
        require(tcol is not None, f"{path.name}: no {target} column")
        cols, axis = numeric_columns(df, exclude={str(tcol)})
        cols = [c for c in cols if not re.match(r"endpoints?", str(c), re.I)]
        require(len(cols) == 100, f"{path.name}: expected 100 absorbance channels, found {len(cols)}")
        X = df[cols].astype(float).to_numpy()
        y = df[tcol].astype(float).to_numpy()
        ids = _ids("tecator", len(y))
        notes.append("tabular source")
    else:  # StatLib raw text: 125 numbers per sample (100 absorbances, 22 PCs, moisture, fat, protein)
        nums = []
        for line in path.read_text(errors="replace").splitlines():
            toks = line.split()
            if toks and all(re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", t) for t in toks):
                nums += [float(t) for t in toks]
        require(len(nums) % 125 == 0 and len(nums) >= 125 * 172, f"{path.name}: not a StatLib tecator file")
        M = np.asarray(nums).reshape(-1, 125)
        X = M[:, :100]
        y = M[:, 122 + {"water": 0, "fat": 1, "protein": 2}[target]]
        ids = _ids("tecator", len(y))
        notes.append("StatLib text source")
    ds = DatasetData(spec["key"], X, y, ids, "regression", None, None, None, str(path), notes=notes)
    if len(ids) in (215, 240) and spec.get("tecator_official", True):
        ds.official = dict(train=ids[:172], test=ids[172:215])
        ds.notes.append("official Tecator partition: rows 1-172 train (C+M), 173-215 test (T)")
    return ds


def _looks_tabular(path):
    head = Path(path).read_text(errors="replace")[:4000]
    return "," in head.splitlines()[0] if head else False


def _read_arff(path):
    import pandas as pd
    from scipy.io import arff
    data, meta = arff.loadarff(str(path))
    return pd.DataFrame(data)


CORDOBA_PREFIX = {"maize": "Maize", "barley": "Barely", "wheat": "Wheat"}


def _read_csv_flexible(source, **kwargs):
    import pandas as pd
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    last_exc = None
    for enc in ("utf-8-sig", "utf-8", "latin1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_exc = exc
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8", encoding_errors="replace", **kwargs)


def _cordoba_frames(path, cereals):
    path = Path(path)
    frames = {}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            for c in cereals:
                hits = [n for n in z.namelist() if Path(n).name.lower().startswith(CORDOBA_PREFIX[c].lower() + "_sensaifood")
                        or Path(n).name.lower().startswith(c + "_sensaifood")]
                require(hits, f"{path.name}: no {c} CSV inside")
                frames[c] = _read_csv_flexible(z.read(sorted(hits)[0]), dtype={"ID": str})
    else:
        folder = path.parent
        for c in cereals:
            hits = [p for p in folder.iterdir() if p.name.lower().startswith((CORDOBA_PREFIX[c].lower() + "_sensaifood",
                                                                                  c + "_sensaifood"))]
            require(hits, f"{folder}: no {c} sensAIfood CSV next to {path.name}")
            frames[c] = _read_csv_flexible(sorted(hits)[0], dtype={"ID": str})
    return frames


def load_cordoba(spec, path):
    import pandas as pd
    cereals = spec.get("cereals") or (["maize", "barley", "wheat"] if spec["task"] == "classification" else ["wheat"])
    frames = _cordoba_frames(path, cereals)
    df = []
    for c, f in frames.items():
        require(f["Cereal"].astype(str).str.lower().eq(c).all(), f"Córdoba {c} file has mixed Cereal values")
        f = f.copy()
        f["__src"] = c
        df.append(f)
    df = pd.concat(df, ignore_index=True)
    cols, axis = numeric_columns(df, exclude={"ID", "Year", "Moisture", "Protein"})
    X = df[cols].astype(float).to_numpy()
    ids = [f"cordoba:{s}:{i}" for s, i in zip(df["__src"], df["ID"].astype(str))]
    if len(set(ids)) != len(ids):  # disambiguate repeated IDs deterministically
        seen = {}
        new = []
        for i in ids:
            seen[i] = seen.get(i, 0) + 1
            new.append(i if seen[i] == 1 else f"{i}#{seen[i]}")
        ids = new
    if spec["task"] == "classification":
        y = df["Cereal"].astype(str).str.lower().to_numpy(dtype=object)
    else:
        y = df[spec["target"]].astype(float).to_numpy()
    return DatasetData(spec["key"], X, y, ids, spec["task"], None, None, axis, str(path),
                       notes=[f"cereals={cereals}"])


def load_npz_generic(spec, path):
    with np.load(path, allow_pickle=True) as z:
        f = set(z.files)
        X = np.asarray(z["X"], float)
        y = np.asarray(z["y"])
        y = y.astype(float) if spec["task"] == "regression" else y.astype(str).astype(object)
        ids = [str(s) for s in z["sample_ids"]] if "sample_ids" in f else _ids(spec["key"], len(y))
        groups = [str(g) for g in z["groups"]] if "groups" in f else None
        official = None
        if "train_mask" in f and "test_mask" in f:
            tm, sm = np.asarray(z["train_mask"], bool), np.asarray(z["test_mask"], bool)
            official = dict(train=[i for i, m in zip(ids, tm) if m], test=[i for i, m in zip(ids, sm) if m])
        axis = np.asarray(z["axis"], float) if "axis" in f else None
    return DatasetData(spec["key"], X, y, ids, spec["task"], groups, official, axis, str(path), notes=["generic npz"])


LOADERS = dict(table=load_table, corn_mat=load_corn_mat, shootout_mat=load_shootout_mat, tecator=load_tecator,
               cordoba=load_cordoba, npz=load_npz_generic)


def load_dataset(spec, path):
    p = Path(path)
    if p.suffix.lower() == ".npz" and p.parent.name == "specagent_v3_inputs":
        ds = load_npz_generic(spec, p)
    else:
        ds = LOADERS[spec["loader"]](spec, p)
    return ds.validate()


# --------------------------------------------------------------------------------------
# outer splits
# --------------------------------------------------------------------------------------
def parse_split_file(path, ds):
    """Accept frozen-split JSON files or fold directories. Integer lists are row indices, strings are sample IDs."""
    path = Path(path)
    raw_ids = [i.split(":", 1)[-1] for i in ds.ids]
    by_full = {i: i for i in ds.ids}
    by_raw = {}
    for full, raw in zip(ds.ids, raw_ids):
        by_raw.setdefault(raw, full)
        # also map trailing digits (e.g. '001' or '1' -> 'corn:001')
        if raw.isdigit():
            by_raw.setdefault(str(int(raw)), full)

    def resolve(seq):
        out = []
        seen = set()
        for v in seq:
            if isinstance(v, dict):
                v = v.get("sample_id") or v.get("id") or v.get("kernel_id") or v.get("row") or v.get("index")
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                idx = int(v)
                require(0 <= idx < len(ds.ids), f"Split file {path}: index {idx} out of range [0, {len(ds.ids)})")
                hit = ds.ids[idx]
            else:
                s = str(v).strip()
                if s.isdigit() and int(s) < len(ds.ids) and s not in by_full and s not in by_raw:
                    hit = ds.ids[int(s)]
                else:
                    hit = by_full.get(s) or by_raw.get(s) or by_raw.get(s.split(":", 1)[-1])
                    require(hit is not None, f"Split file {path}: unknown sample id {s!r}")
            if hit not in seen:
                seen.add(hit)
                out.append(hit)
        return out

    def pick(d, *names):
        if not isinstance(d, dict):
            return None
        for n in names:
            if n in d and d[n] is not None:
                return d[n]
        return None

    TR_KEYS = ("train_ids", "train_idx", "train_indices", "train", "train_index", "calibration_ids", "cal_ids", "dev_ids")
    TE_KEYS = ("test_ids", "test_idx", "test_indices", "test", "test_index", "outer_test_ids", "validation_ids", "val_ids", "eval_ids")

    if path.is_dir():
        jfiles = sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".json"
                         and "seal" not in p.name.lower()])
        require(jfiles, f"Split directory {path}: no JSON fold files")
        cases = []
        seen_keys = set()
        for p in jfiles:
            sub = read_json(p)
            tr = pick(sub, *TR_KEYS)
            te = pick(sub, *TE_KEYS)
            if tr is None or te is None:
                continue
            k = str(sub.get("fold_id") or sub.get("case_id") or p.stem)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            cases.append(dict(key=k, train=resolve(tr), test=resolve(te), repeat=int(sub.get("repeat", 0) or 0)))
        require(cases, f"Split directory {path}: no valid fold JSONs found")
        for c in cases:
            require(set(c["train"]).isdisjoint(c["test"]), f"Split dir {path}: train/test overlap in {c['key']}")
        return cases

    obj = read_json(path)
    folds = None
    if isinstance(obj, dict):
        folds = pick(obj, "folds", "outer_folds", "splits", "cases", "members")
        if folds is None and any(isinstance(v, dict) and pick(v, *TR_KEYS) is not None for v in obj.values()):
            folds = obj
    else:
        folds = obj
    cases = []
    if isinstance(folds, dict):
        folds = [dict(v, fold_id=k) if isinstance(v, dict) else v for k, v in sorted(folds.items())]
    if isinstance(folds, list):
        for k, f in enumerate(folds):
            if not isinstance(f, dict):
                continue
            tr = pick(f, *TR_KEYS)
            te = pick(f, *TE_KEYS)
            if tr is None and te is not None and len(te) < len(ds.ids):
                te_res = resolve(te)
                te_set = set(te_res)
                tr_res = [i for i in ds.ids if i not in te_set]
            else:
                require(tr is not None and te is not None, f"Split file {path}: fold {k} lacks train/test lists")
                tr_res, te_res = resolve(tr), resolve(te)
            cases.append(dict(key=str(f.get("fold_id", f.get("id", f"fold{k + 1}"))), train=tr_res, test=te_res,
                              repeat=int(f.get("repeat", 0) or 0)))
    else:
        tr = pick(obj, *TR_KEYS)
        te = pick(obj, *TE_KEYS)
        require(tr is not None and te is not None, f"Split file {path}: no recognised train/test keys")
        cases.append(dict(key="frozen", train=resolve(tr), test=resolve(te), repeat=0))
    require(cases, f"Split file {path}: parsed 0 cases")
    for c in cases:
        require(set(c["train"]).isdisjoint(c["test"]), f"Split file {path}: train/test overlap in {c['key']}")
    return cases


def generate_cases(ds, protocol):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
    ptype = protocol.get("type", "kfold")
    if ptype in ("official", "index_ranges") and ds.official:
        return [dict(key="official", train=list(ds.official["train"]), test=list(ds.official["test"]), repeat=0)], "official"
    folds, repeats, seed = int(protocol.get("folds", 5)), int(protocol.get("repeats", 3)), int(protocol.get("seed", 42))
    ids = np.asarray(ds.ids, dtype=object)
    cases = []
    for r in range(repeats):
        if ds.groups is not None:
            # group-aware: shuffle the group order deterministically per repeat
            groups = np.asarray(ds.groups, dtype=object)
            uniq = np.unique(groups)
            rng = np.random.default_rng(seed + r)
            perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
            gnum = np.asarray([perm[g] for g in groups])
            it = GroupKFold(folds).split(np.zeros(len(ids)), groups=gnum)
        elif ds.task == "classification":
            _, cnt = np.unique(np.asarray(ds.y).astype(str), return_counts=True)
            if cnt.min() >= folds:
                it = StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(ids)), np.asarray(ds.y).astype(str))
            else:
                it = KFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(ids)))
        else:
            it = KFold(folds, shuffle=True, random_state=seed + r).split(np.zeros(len(ids)))
        for f, (tr, te) in enumerate(it):
            cases.append(dict(key=f"r{r + 1}f{f + 1}", train=ids[tr].tolist(), test=ids[te].tolist(), repeat=r + 1))
    label = f"{'group-' if ds.groups is not None else ''}{'stratified-' if ds.task == 'classification' else ''}" \
            f"{folds}fold x{repeats} (seed {seed})"
    return cases, label


def resolve_cases(ds, spec, frozen_split=None, cache_dir=None):
    """Frozen split file > official partition > generated (and then frozen in cache_dir)."""
    if frozen_split:
        cases = parse_split_file(frozen_split, ds)
        return cases, f"frozen split file ({Path(frozen_split).name})", "FROZEN_FILE"
    protocol = spec.get("protocol", {"type": "kfold"})
    cache = Path(cache_dir) / f"{spec['key']}.json" if cache_dir else None
    if cache is not None and cache.exists():
        obj = read_json(cache)
        require(obj.get("dataset_sha256") == dataset_fingerprint(ds),
                f"{cache} was generated for different data; delete it or use a new output dir")
        return obj["cases"], obj["protocol_label"], obj["origin"]
    cases, label = generate_cases(ds, protocol)
    origin = "OFFICIAL" if label == "official" else "GENERATED_V3"
    if label == "official":
        label = "official train/test partition"
    if cache is not None:
        write_json(cache, dict(dataset=spec["key"], dataset_sha256=dataset_fingerprint(ds), protocol=protocol,
                               protocol_label=label, origin=origin, cases=cases))
    return cases, label, origin


def dataset_fingerprint(ds):
    h = sha256_bytes(np.ascontiguousarray(ds.X, dtype="<f8").tobytes())
    yb = encode([str(v) for v in ds.y])
    return sha256_bytes(encode([h, sha256_bytes(yb), list(ds.ids)]))
