"""General LLM code-agent baseline (DeepSeek Flash) for the unified v3 folds.

The model only sees train.csv / test.csv / info.json in a per-fold working directory,
writes Python, observes stdout/stderr, and iterates until predictions.csv passes checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Yang\光谱")
PKG = ROOT / "specagent_unified_baselines_v3"
BASE = ROOT / "GENERAL_AGENT_BASELINE_V1"
PY = Path(sys.executable)
WORK = BASE / "work"
OUT = BASE / "outputs"
PRED_DIR = OUT / "predictions"
TRANS_DIR = OUT / "transcripts"
CODE_DIR = OUT / "code"

SYSTEM_PROMPT = (
    "You are a data scientist working in a Python environment. You solve the task by writing Python code. "
    "In each reply, give one ```python code block; it will be executed in the working directory and you will "
    "see its output. Available packages are those already installed (e.g. numpy, scipy, pandas, scikit-learn); "
    "do not install packages and do not access the network. Use only the training data for model selection. "
    "When predictions.csv has been written and checked, reply with a line starting with FINAL."
)
BANNED = ["socket", "requests", "urllib", "http.client", "subprocess", "os.system", "shutil.rmtree", ".."]
MAX_STEPS = 20
MAX_SECONDS = 900.0
CODE_TIMEOUT = 120
OUTPUT_LIMIT = 4000
MAX_TOKENS = 16000


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def load_llm_config() -> dict:
    import yaml

    cfg = yaml.safe_load((PKG / "llm_endpoints.yaml").read_text(encoding="utf-8"))
    slot = dict(cfg["slots"]["DeepSeek_Flash"])
    env = {}
    for raw in (PKG / "llm_keys.env").read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in raw and not raw.strip().startswith("#"):
            k, v = raw.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    key = env.get(slot["api_key_env"], "")
    cfg = dict(
        slot="DeepSeek_Flash",
        base_url=str(os.environ.get("GENERAL_AGENT_LLM_BASE_URL") or slot["base_url"]).rstrip("/"),
        model_id=str(os.environ.get("GENERAL_AGENT_LLM_MODEL_ID") or slot["model_id"]),
        api_key=str(os.environ.get("GENERAL_AGENT_LLM_API_KEY") or key),
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
    )
    if os.environ.get("GENERAL_AGENT_LLM_EXTRA_BODY_JSON"):
        cfg["extra_body"] = json.loads(os.environ["GENERAL_AGENT_LLM_EXTRA_BODY_JSON"])
    local = BASE / "llm_config.local.json"
    if local.exists():
        lc = json.loads(local.read_text(encoding="utf-8"))
        cfg.update({k: lc[k] for k in ("base_url", "model_id", "api_key", "temperature", "max_tokens", "extra_body") if k in lc})
    return cfg


def call_llm(cfg: dict, messages: list, timeout=240) -> tuple[str, dict]:
    body = dict(
        model=cfg["model_id"],
        messages=messages,
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        stream=False,
    )
    body.update(cfg.get("extra_body") or {})
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        cfg["base_url"] + "/chat/completions", data=payload, method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + cfg["api_key"]},
    )
    last = None
    for attempt in range(2):  # one retry
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            ch = raw["choices"][0]
            content = (ch["message"].get("content") or "").strip()
            usage = raw.get("usage") or {}
            return content, dict(latency=time.perf_counter() - t0, usage=usage,
                                 response_model=raw.get("model"), finish=ch.get("finish_reason"), attempt=attempt + 1)
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read()[:300]!r}"
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.0)
    raise RuntimeError(f"LLM call failed after retry: {last}")


def code_block(text: str) -> str | None:
    m = re.search(r"```python\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip("\n")
    m = re.search(r"```\s*(.*?)```", text, re.S)
    return m.group(1).strip("\n") if m else None


def validate_predictions(work: Path, info: dict) -> tuple[bool, str, pd.DataFrame | None]:
    p = work / "predictions.csv"
    if not p.exists():
        return False, "predictions.csv does not exist", None
    try:
        df = pd.read_csv(p)
    except Exception as exc:  # noqa: BLE001
        return False, f"cannot read predictions.csv: {exc}", None
    if list(df.columns[:2]) != ["sample_id", "prediction"]:
        return False, "predictions.csv must have columns sample_id,prediction", None
    test = pd.read_csv(work / "test.csv", usecols=["sample_id"])
    if len(df) != info["n_test"]:
        return False, f"row count {len(df)} != n_test {info['n_test']}", None
    if set(df["sample_id"].astype(str)) != set(test["sample_id"].astype(str)):
        return False, "sample_id set does not match test.csv", None
    if info["task_type"] == "regression":
        vals = pd.to_numeric(df["prediction"], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(float)).all():
            return False, "regression predictions must be finite numbers", None
    else:
        allowed = set(info["classes"])
        if not set(df["prediction"].astype(str)).issubset(allowed):
            return False, "classification predictions contain labels outside info.json classes", None
    return True, "ok", df


def safety_ok(code: str) -> tuple[bool, str]:
    low = code.lower()
    for b in BANNED:
        if b.lower() in low:
            return False, f"blocked pattern {b!r}"
    return True, "ok"


def fold_id(dataset: str, case: str) -> str:
    return f"{dataset}__{case}"


def run_fold(cfg: dict, dataset: str, case: str, work: Path, info: dict, max_steps=MAX_STEPS, max_seconds=MAX_SECONDS) -> dict:
    rec = dict(Dataset=dataset, Case=case, Status=None, LLM_calls=0, LLM_seconds=0.0,
               Prompt_tokens=0, Completion_tokens=0, Code_runs=0, Code_seconds=0.0, Wall_seconds=None)
    transcript = []
    codes = []
    user_prompt = (
        f"Task: build a {'regression' if info['task_type'] == 'regression' else 'classification'} model "
        f"that predicts {info['target']} from the infrared spectra.\n"
        "Files in the working directory: train.csv (spectra and the target column \"y\"), "
        "test.csv (spectra, no target), info.json (task description).\n"
        "Write predictions.csv with two columns: sample_id and prediction, one row for every sample in test.csv. "
        + ("predictions must be one of the class labels in info.json. " if info["task_type"] == "classification" else "")
        + "\nReply with FINAL when predictions.csv is complete."
    )
    messages = [dict(role="system", content=SYSTEM_PROMPT), dict(role="user", content=user_prompt)]
    transcript.append(dict(role="system", content=SYSTEM_PROMPT))
    transcript.append(dict(role="user", content=user_prompt))
    t_wall = time.perf_counter()
    invalid_streak = 0
    while True:
        if rec["LLM_calls"] >= max_steps:
            rec["Status"] = "FAIL_STEPS"
            break
        if time.perf_counter() - t_wall >= max_seconds:
            rec["Status"] = "FAIL_TIME"
            break
        content, meta = call_llm(cfg, messages)
        rec["LLM_calls"] += 1
        rec["LLM_seconds"] += meta["latency"]
        u = meta.get("usage") or {}
        rec["Prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        rec["Completion_tokens"] += int(u.get("completion_tokens") or 0)
        transcript.append(dict(role="assistant", content=content,
                               usage=u, latency=meta["latency"], finish=meta.get("finish"),
                               response_model=meta.get("response_model")))
        has_final = bool(re.search(r"^\s*FINAL\b", content, re.M | re.I))
        code = code_block(content)
        if has_final:
            ok, reason, _df = validate_predictions(work, info)
            if ok:
                rec["Status"] = "SUCCESS"
                rec["Wall_seconds"] = time.perf_counter() - t_wall
                break
            messages.append(dict(role="user", content=f"predictions.csv check failed: {reason}. Fix it and reply FINAL again."))
            transcript.append(dict(role="user", content=f"predictions.csv check failed: {reason}. Fix it and reply FINAL again."))
            continue
        if code is None:
            invalid_streak += 1
            msg = "No ```python code block found. Reply with one code block, or FINAL if predictions.csv is ready."
            messages.append(dict(role="user", content=msg))
            transcript.append(dict(role="user", content=msg))
            if invalid_streak >= 3:
                rec["Status"] = "FAIL_INVALID"
                break
            continue
        invalid_streak = 0
        codes.append(code)
        safe, why = safety_ok(code)
        if not safe:
            msg = f"Code not executed: {why}. Remove it and continue."
            messages.append(dict(role="user", content=msg))
            transcript.append(dict(role="user", content=msg))
            continue
        code_path = work / "_agent_code.py"
        code_path.write_text(code, encoding="utf-8")
        t0 = time.perf_counter()
        # Redirect to files instead of pipes: a timed-out child that spawned
        # grandchildren (joblib/loky) cannot keep our reader hanging on EOF.
        out_path = work / "_agent_stdout.txt"
        err_path = work / "_agent_stderr.txt"
        timed_out = False
        try:
            with out_path.open("w", encoding="utf-8", errors="replace") as fo, \
                 err_path.open("w", encoding="utf-8", errors="replace") as fe:
                proc = subprocess.Popen([str(PY), "_agent_code.py"], cwd=str(work), stdout=fo, stderr=fe,
                                        stdin=subprocess.DEVNULL)
                try:
                    proc.wait(timeout=CODE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                    try:
                        proc.wait(timeout=10)
                    except Exception:  # noqa: BLE001
                        pass
            out = (out_path.read_text(encoding="utf-8", errors="replace") if out_path.exists() else "") + \
                  (err_path.read_text(encoding="utf-8", errors="replace") if err_path.exists() else "")
            if not out.strip():
                out = "(no output)"
            if timed_out:
                out = "TIMEOUT: code exceeded 120 s\n" + out
        except Exception as exc:  # noqa: BLE001
            out = f"EXECUTION ERROR: {type(exc).__name__}: {exc}"
        code_sec = time.perf_counter() - t0
        rec["Code_runs"] += 1
        rec["Code_seconds"] += code_sec
        out = out[-OUTPUT_LIMIT:] if len(out) > OUTPUT_LIMIT else out
        messages.append(dict(role="user", content=f"Execution output (stdout+stderr):\n{out}"))
        transcript.append(dict(role="user", content=f"Execution output (stdout+stderr):\n{out}", code_seconds=code_sec))
    rec["Wall_seconds"] = time.perf_counter() - t_wall if rec["Wall_seconds"] is None else rec["Wall_seconds"]
    rec["transcript"] = transcript
    rec["codes"] = codes
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    for d in (PRED_DIR, TRANS_DIR, CODE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    plan = json.loads((BASE / "PLAN.json").read_text(encoding="utf-8"))
    cfg = load_llm_config()
    if not cfg["api_key"]:
        raise RuntimeError("DeepSeek_Flash key missing in llm_keys.env")
    if args.pilot:
        plan = [p for p in plan if p["dataset"] == "corn_m5_moisture" and p["path"].endswith("r1_f1")]
        if not plan:
            raise RuntimeError("pilot fold not found")
    # resume: skip folds with a SUCCESS record
    done = set()
    for p in plan:
        state = OUT / "state" / f"{fold_id(p['dataset'], p['case'])}.json"
        if state.exists():
            try:
                if json.loads(state.read_text(encoding="utf-8")).get("Status") == "SUCCESS":
                    done.add((p["dataset"], p["case"]))
            except Exception:  # noqa: BLE001
                pass
    for p in plan:
        key = (p["dataset"], p["case"])
        if key in done:
            print("skip", key)
            continue
        work = Path(p["path"])
        info = json.loads((work / "info.json").read_text(encoding="utf-8"))
        print("RUN", key)
        rec = run_fold(cfg, p["dataset"], p["case"], work, info)
        rec.update(N_train=p["n_train"], N_test=p["n_test"], Task=p["task"])
        # persist artifacts
        fid = fold_id(p["dataset"], p["case"])
        (OUT / "state").mkdir(parents=True, exist_ok=True)
        (OUT / "state" / f"{fid}.json").write_text(json.dumps({k: v for k, v in rec.items() if k not in ("transcript", "codes")}, ensure_ascii=False, indent=1), encoding="utf-8")
        (TRANS_DIR / f"{fid}.json").write_text(json.dumps(rec["transcript"], ensure_ascii=False, indent=1), encoding="utf-8")
        code_dir = CODE_DIR / fid
        code_dir.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(rec["codes"], 1):
            (code_dir / f"step_{i:02d}.py").write_text(c, encoding="utf-8")
        if (work / "predictions.csv").exists():
            shutil.copy2(work / "predictions.csv", PRED_DIR / f"{fid}.csv")
        print(" ", rec["Status"], "LLM", rec["LLM_calls"], "wall", round(rec["Wall_seconds"], 1))
    print("done")


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException:
        with open(BASE / "crash.log", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc() + "\n")
        raise
