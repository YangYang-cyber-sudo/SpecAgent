"""Explicit identities and exported folds; never regenerate a missing split."""
import hashlib
import json
import os
import math
from pathlib import Path


class Blocked(RuntimeError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest().upper()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def safe(path):
    p = Path(path)
    if not p.is_absolute():
        raise Blocked("ABSOLUTE_PATH_REQUIRED")
    for n in (p, *p.parents):
        if n.exists() and (n.is_symlink() or getattr(n.lstat(), "st_file_attributes", 0) & 0x400):
            raise Blocked("REPARSE_PATH_DENIED")
    return p.resolve()


def within(path, root):
    try:
        safe(path).relative_to(safe(root))
        return True
    except (ValueError, OSError):
        return False


def read(path):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise Blocked("DUPLICATE_JSON_KEY:" + k)
            d[k] = v
        return d
    def invalid(x):
        raise Blocked("NONFINITE_JSON:" + x)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=pairs,
                      parse_constant=invalid)


def write(path, value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def bound(binding):
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise Blocked("FILE_BINDING_REQUIRED")
    p = safe(binding["path"])
    if not p.is_file() or sha(p) != binding["sha256"]:
        raise Blocked("FILE_IDENTITY_DRIFT:" + str(p))
    return p


def tree(path):
    p = safe(path)
    if not p.is_dir():
        raise Blocked("SOURCE_PACKAGE_MISSING:" + str(p))
    return {f.relative_to(p).as_posix(): sha(safe(f)) for f in sorted(p.rglob("*.py"))}


def verify_plan(plan):
    if plan.get("schema") != "matched_independent_agent_v1":
        raise Blocked("PLAN_SCHEMA")
    if plan.get("plan_sha256") != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise Blocked("PLAN_DIGEST_DRIFT")
    if str(safe(plan["python_path"])) != str(Path(os.sys.executable).resolve()) or sha(plan["python_path"]) != plan["python_sha256"]:
        raise Blocked("FROZEN_INTERPRETER_MISMATCH")
    for name, b in plan["files"].items():
        bound(b)
    if set(plan["packages"]) != {"specagent_live", "specbench", "specagent_fair", "specagent_rigor", "specagent_tecator"}:
        raise Blocked("REUSED_PACKAGE_SET_REQUIRED")
    for name, b in plan["packages"].items():
        if Path(b["path"]).name != name or tree(b["path"]) != b["files"]:
            raise Blocked("SOURCE_IDENTITY_DRIFT:" + name)
    if tree(Path(__file__).parent) != plan["patch_sources"]:
        raise Blocked("PATCH_SOURCE_IDENTITY_DRIFT")
    if plan["target"] != "Fat" or plan["unit"] != "percent":
        raise Blocked("THIS_PATCH_IS_FAT_ONLY")
    limits = plan["limits"]
    if limits != {"max_candidates": 48, "max_fits_per_cell": 145, "max_llm_calls": 48,
        "max_tokens": 150000, "max_cell_seconds": 7200, "max_worker_seconds": 345600,
        "max_output_bytes": 4294967296}:
        raise Blocked("FROZEN_LIMITS_DRIFT")
    if plan["worker_count"] not in (1, 2, 3, 4) or len(plan["gpu_ids"]) != plan["worker_count"] or len(set(plan["gpu_ids"])) != plan["worker_count"]:
        raise Blocked("GPU_ASSIGNMENT_INVALID")
    if any(type(g) is not int or g < 0 for g in plan["gpu_ids"]):
        raise Blocked("GPU_ID_INVALID")
    root = safe(plan["output_parent"])
    if not root.is_dir():
        raise Blocked("APPROVED_OUTPUT_PARENT_MUST_EXIST")
    protected = [Path(v["path"]) for v in plan["packages"].values()]
    protected += [Path(v["path"]).parent for v in plan["files"].values()]
    if any(within(root, p) or within(p, root) for p in protected):
        raise Blocked("OUTPUT_EVIDENCE_OR_SOURCE_OVERLAP")
    return plan


def validate_catalogue(catalogue):
    # Reuse the ACTUAL baseline candidate bytes, not contract.candidates() on this PC.
    if not isinstance(catalogue, list) or len(catalogue) != 48:
        raise Blocked("EXACT_48_SVR_CANDIDATES_REQUIRED")
    seen = set()
    for c in catalogue:
        if set(c) != {"candidate_id", "family", "preprocessing", "params"} or c["family"] != "SVR_RBF":
            raise Blocked("BASELINE_CANDIDATE_SCHEMA")
        if c["candidate_id"] in seen:
            raise Blocked("DUPLICATE_CANDIDATE")
        seen.add(c["candidate_id"])
        if c["preprocessing"] not in {"RAW", "SNV", "MSC_CENTERED_V1", "SG0", "SG1_SNV", "SNV_SG1"}:
            raise Blocked("UNSUPPORTED_ACTUAL_BASELINE_RECIPE;DO_NOT_SUBSTITUTE")
        p = c["params"]
        if set(p) != {"C", "gamma", "epsilon"} or any(type(v) not in (int, float) or not math.isfinite(v) for v in p.values()):
            raise Blocked("ACTUAL_SVR_PARAMETER_SCHEMA")
        if p["C"] <= 0 or p["gamma"] <= 0 or p["epsilon"] < 0:
            raise Blocked("ACTUAL_SVR_PARAMETER_RANGE")
    return catalogue


def validate_splits(split, ids, groups):
    if split.get("protocol") != "INDEPENDENT_TECATOR_CV_V1" or split.get("population") != "tecator_canonical_193" or split.get("target") != "Fat":
        raise Blocked("INDEPENDENT_PROTOCOL_BINDING_REQUIRED")
    if split.get("sample_ids") != list(ids) or split.get("physical_group_ids") != list(groups):
        raise Blocked("SAMPLE_ORDER_OR_PHYSICAL_GROUP_DRIFT")
    if len(ids) != len(set(ids)) or len(ids) != len(groups) or any(not isinstance(g, str) or not g for g in groups):
        raise Blocked("IDENTITY_INVALID")
    gm, universe = dict(zip(ids, groups)), set(ids)
    def partition(train, valid, population):
        if (len(train) != len(set(train)) or len(valid) != len(set(valid)) or
            min(len(train), len(valid)) < 2 or set(train) & set(valid) or set(train) | set(valid) != population):
            raise Blocked("PARTITION_NOT_EXACT")
        if {gm[i] for i in train} & {gm[i] for i in valid}:
            raise Blocked("PHYSICAL_GROUP_CROSSING")
    cells = split["cells"]
    if len(cells) != 15 or {(c["seed"], c["fold"]) for c in cells} != {(s, f) for s in (42, 43, 44) for f in range(1, 6)}:
        raise Blocked("EXACT_15_CELLS_REQUIRED")
    for s in (42, 43, 44):
        outer_seen = []
        for c in [x for x in cells if x["seed"] == s]:
            partition(c["train_ids"], c["validation_ids"], universe)
            outer_seen += c["validation_ids"]
            if len(c["inner"]) != 3:
                raise Blocked("EXACT_3_INNER_FOLDS_REQUIRED")
            inner_seen = []
            for inner in c["inner"]:
                partition(inner["train_ids"], inner["validation_ids"], set(c["train_ids"]))
                inner_seen += inner["validation_ids"]
            if len(inner_seen) != len(c["train_ids"]) or set(inner_seen) != set(c["train_ids"]):
                raise Blocked("INNER_OOF_COVERAGE")
        if len(outer_seen) != len(ids) or set(outer_seen) != universe:
            raise Blocked("OUTER_OOF_COVERAGE")
    return sorted(cells, key=lambda c: (c["seed"], c["fold"]))
