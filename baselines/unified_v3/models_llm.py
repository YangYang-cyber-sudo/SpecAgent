"""Five Direct-LLM baselines (no tools, no feedback loop) over OpenAI-compatible Chat Completions.

Slots: DeepSeek_Flash, Hy4_Flash, MiMo_V2_6_Flash, Kimi_K2_6, Step_5_Preview.
Endpoints come from ``llm_endpoints.yaml`` (same folder) and/or environment variables:
    LLM_<SLOT>_BASE_URL, LLM_<SLOT>_API_KEY, LLM_<SLOT>_MODEL_ID   (SLOT upper-case, e.g. KIMI_K2_6)
    or the variable named by ``api_key_env`` in the YAML;  LLM_BASE_URL / LLM_API_KEY as global fallbacks.

Protocol (identical to the v2 DIRECT_LLM baseline, apart from the model and token budget):
  * cosine top-5 retrieval of labelled TRAINING spectra on the full spectra;
  * prompt shows 32 uniformly sampled channels; temperature 0; one request per test spectrum;
  * strict JSON answer {"prediction": ...} (bare JSON or one Markdown fence; a leading <think> block
    is stripped and counted).

Anti-pitfall guards:
  * ``max_tokens`` defaults to 1024 and values < 512 are refused (reasoning models spend the budget
    on ``reasoning_content`` and return an empty ``content``);
  * if a response is cut (finish_reason == "length") with empty content the request is re-sent with
    a doubled budget up to ``max_tokens_cap`` (default 8192) -- recorded as an escalation;
  * multi-vendor concurrency (one thread pool per slot), exponential back-off with jitter and
    Retry-After for 408/409/425/429/5xx and transport errors; 401/403 stop that slot only;
  * per-query SQLite + JSONL checkpoints -> every restart resumes exactly where it stopped.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from common import HERE, encode, now_iso, sha256_bytes, write_json
from mini_yaml import load_yaml

SLOTS = ("DeepSeek_Flash", "Hy4_Flash", "MiMo_V2_6_Flash", "Kimi_K2_6", "Step_5_Preview")
DEFAULTS = dict(temperature=0, max_tokens=1024, max_tokens_cap=8192, timeout=180, concurrency=4,
                http_retries=6, parse_retries=2, backoff_base=2.0, backoff_max=90.0, min_interval=0.0,
                allow_small_max_tokens=False, proxy="env")
MIN_SAFE_MAX_TOKENS = 512
RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
TERMINAL_OK = ("OK", "INVALID")
N_NEIGHBORS, N_CHANNELS = 5, 32

V2_SYSTEM_REGRESSION = (
    "Predict the target from five labeled spectra and one unlabeled spectrum. "
    "Each spectrum gives the same 32 ordered, equally spaced channels as decimal strings. "
    'Return only one JSON object: {"prediction": <finite number>}. Use no tools.')
SYSTEM_CLASSIFICATION = (
    "Classify one unlabeled spectrum using five labeled reference spectra. "
    "Each spectrum gives the same 32 ordered, equally spaced channels as decimal strings. "
    'Return only one JSON object: {"prediction": "<label>"} where <label> is exactly one of '
    "allowed_labels. Use no tools.")
NO_THINK_SUFFIX = (
    " Do NOT output step-by-step reasoning or chain-of-thought. "
    "Output ONLY the single-line JSON object immediately.")


# ======================================================================================
# endpoint configuration
# ======================================================================================
@dataclass
class Endpoint:
    slot: str
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    model_id: str = ""
    temperature: object = 0
    max_tokens: int = 1024
    max_tokens_cap: int = 8192
    timeout: float = 180
    concurrency: int = 4
    http_retries: int = 6
    parse_retries: int = 2
    backoff_base: float = 2.0
    backoff_max: float = 90.0
    min_interval: float = 0.0
    extra_body: dict = field(default_factory=dict)
    extra_headers: dict = field(default_factory=dict)
    enabled: bool = True
    key_source: str = "missing"
    notes: str = ""
    proxy: str = "env"            # env (HTTP(S)_PROXY), none, or an explicit http://host:port
    prompt_suffix: str = ""

    @property
    def url(self):
        b = self.base_url.rstrip("/")
        return b if b.endswith("/chat/completions") else b + "/chat/completions"

    @property
    def configured(self):
        return bool(self.enabled and self.base_url and self.model_id and self.api_key)

    def public(self):
        return dict(slot=self.slot, base_url=self.base_url, url=self.url if self.base_url else None,
                    model_id=self.model_id, temperature=self.temperature, max_tokens=self.max_tokens,
                    max_tokens_cap=self.max_tokens_cap, timeout=self.timeout, concurrency=self.concurrency,
                    http_retries=self.http_retries, parse_retries=self.parse_retries,
                    extra_body=self.extra_body, prompt_suffix=self.prompt_suffix, enabled=self.enabled, api_key_present=bool(self.api_key),
                    api_key_source=self.key_source, proxy=self.proxy if self.proxy in ("env", "none") else "explicit",
                    notes=self.notes)


def _env_slot(slot):
    return re.sub(r"[^A-Z0-9]", "_", slot.upper())


def load_endpoints(path=None, env=None, slots=SLOTS, resolved_path=None):
    env = os.environ if env is None else env
    path = Path(path) if path else HERE / "llm_endpoints.yaml"
    cfg = {}
    if path.exists():
        cfg = load_yaml(path.read_text(encoding="utf-8")) or {}
    defaults = dict(DEFAULTS)
    defaults.update(cfg.get("defaults") or {})
    out = {}
    for slot in slots:
        sc = dict(defaults)
        sc.update((cfg.get("slots") or {}).get(slot) or {})
        e = _env_slot(slot)
        base = env.get(f"LLM_{e}_BASE_URL") or sc.get("base_url") or env.get("LLM_BASE_URL") or ""
        model = env.get(f"LLM_{e}_MODEL_ID") or sc.get("model_id") or ""
        key, src = "", "missing"
        if env.get(f"LLM_{e}_API_KEY"):
            key, src = env[f"LLM_{e}_API_KEY"], f"env:LLM_{e}_API_KEY"
        elif sc.get("api_key_env") and env.get(sc["api_key_env"]):
            key, src = env[sc["api_key_env"]], f"env:{sc['api_key_env']}"
        elif sc.get("api_key"):
            key, src = str(sc["api_key"]), "yaml"
        elif env.get("LLM_API_KEY"):
            key, src = env["LLM_API_KEY"], "env:LLM_API_KEY"
        temp = sc.get("temperature", 0)
        ep = Endpoint(slot=slot, base_url=str(base or ""), api_key=key, model_id=str(model or ""),
                      temperature=temp, max_tokens=int(sc["max_tokens"]), max_tokens_cap=int(sc["max_tokens_cap"]),
                      timeout=float(sc["timeout"]), concurrency=max(1, int(sc["concurrency"])),
                      http_retries=int(sc["http_retries"]), parse_retries=int(sc["parse_retries"]),
                      backoff_base=float(sc["backoff_base"]), backoff_max=float(sc["backoff_max"]),
                      min_interval=float(sc.get("min_interval") or 0.0),
                      extra_body=dict(sc.get("extra_body") or {}), extra_headers=dict(sc.get("extra_headers") or {}),
                      enabled=bool(sc.get("enabled", True)), key_source=src, notes=str(sc.get("notes") or ""),
                      proxy=str(env.get(f"LLM_{e}_PROXY") or sc.get("proxy") or "env"),
                      prompt_suffix=str(sc.get("prompt_suffix") or ""))
        if resolved_path and Path(resolved_path).exists():
            try:
                res_all = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
                ov = (res_all.get("slots") or {}).get(slot)
                if isinstance(ov, dict):
                    if "extra_body" in ov:
                        ep.extra_body = dict(ov["extra_body"] or {})
                    if "max_tokens" in ov:
                        ep.max_tokens = int(ov["max_tokens"])
                    if "max_tokens_cap" in ov:
                        ep.max_tokens_cap = int(ov["max_tokens_cap"])
                    if "temperature" in ov:
                        ep.temperature = ov["temperature"]
                    if "prompt_suffix" in ov:
                        ep.prompt_suffix = str(ov["prompt_suffix"] or "")
            except Exception:
                pass
        if ep.max_tokens < MIN_SAFE_MAX_TOKENS and not sc.get("allow_small_max_tokens"):
            raise ValueError(f"{slot}: max_tokens={ep.max_tokens} is unsafe for reasoning models "
                             f"(content can come back empty); use >= {MIN_SAFE_MAX_TOKENS} (default 1024)")
        ep.max_tokens_cap = max(ep.max_tokens_cap, ep.max_tokens)
        for forbidden in ("tools", "tool_choice", "functions"):
            if forbidden in ep.extra_body:
                raise ValueError(f"{slot}: extra_body may not define '{forbidden}' (Direct LLM is tool-free)")
        out[slot] = ep
    return out


# ======================================================================================
# prompts (v2-compatible)
# ======================================================================================
def retrieval_neighbors(x_train, x_test, k=N_NEIGHBORS):
    x_train = np.asarray(x_train, float)
    x_test = np.asarray(x_test, float)
    ntr, nte = np.linalg.norm(x_train, axis=1), np.linalg.norm(x_test, axis=1)
    if len(ntr) < k or np.any(ntr <= 0) or np.any(nte <= 0):
        raise ValueError("Undefined cosine top-k retrieval (too few rows or zero-norm spectra)")
    sim = (x_test / nte[:, None]) @ (x_train / ntr[:, None]).T
    return np.argsort(-sim, axis=1, kind="stable")[:, :k]


def channel_indices(p, n=N_CHANNELS):
    return np.rint(np.linspace(0, p - 1, min(n, p))).astype(int)


def build_messages(task, target, x_train, y_train, x_test, allowed=None, value_format=".4f", prompt_suffix=""):
    """Yield (messages, neighbor_positions) per test row. Regression with '.4f' == v2 prompt bytes."""
    x_train = np.asarray(x_train, float)
    x_test = np.asarray(x_test, float)
    nn_idx = retrieval_neighbors(x_train, x_test)
    ch = channel_indices(x_train.shape[1])
    ctx, qry = x_train[:, ch], x_test[:, ch]
    for q, near in zip(qry, nn_idx):
        spec = [format(v, value_format) for v in q]
        if task == "regression":
            prompt = dict(target=target, examples=[dict(spectrum=[format(v, value_format) for v in ctx[i]],
                                                        value=float(y_train[i])) for i in near], spectrum=spec)
            system = V2_SYSTEM_REGRESSION + (prompt_suffix or "")
        else:
            prompt = dict(target=target, allowed_labels=list(allowed),
                          examples=[dict(spectrum=[format(v, value_format) for v in ctx[i]], label=str(y_train[i]))
                                    for i in near], spectrum=spec)
            system = SYSTEM_CLASSIFICATION + (prompt_suffix or "")
        yield [dict(role="system", content=system), dict(role="user", content=encode(prompt).decode())], near.tolist()


# ======================================================================================
# strict answer parsing
# ======================================================================================
class Unparseable(ValueError):
    pass


_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S | re.I)
_FENCE = re.compile(r"```(?:json\b)?\s*(.*?)\s*```", re.S | re.I)


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise Unparseable("duplicate_key")
    return obj


def _reject_constant(v):
    raise Unparseable("nonfinite")


def parse_prediction(content, task, allowed=None):
    """Return (prediction, flags). Raises Unparseable(reason)."""
    flags = []
    if content is None or not str(content).strip():
        raise Unparseable("empty_content")
    s = str(content).strip()
    s2 = _THINK.sub("", s, count=1)
    if s2 != s:
        flags.append("think_stripped")
        s = s2.strip()
    m = _FENCE.fullmatch(s)
    if m:
        s = m.group(1)
    try:
        obj = json.loads(s, object_pairs_hook=_unique, parse_constant=_reject_constant)
    except Unparseable:
        raise
    except (TypeError, ValueError) as exc:
        # Thinking models may prepend reasoning prose and end with the requested JSON object.
        candidates = re.findall(r'\{[^{}]*"prediction"[^{}]*\}', s, flags=re.S)
        obj = None
        for cand in reversed(candidates):
            try:
                trial = json.loads(cand, object_pairs_hook=_unique, parse_constant=_reject_constant)
            except (Unparseable, TypeError, ValueError):
                continue
            if type(trial) is dict and set(trial) == {"prediction"}:
                obj = trial
                flags.append("extracted_from_prose")
                break
        if obj is None:
            raise Unparseable("invalid_json") from exc
    if type(obj) is not dict or set(obj) != {"prediction"}:
        raise Unparseable("invalid_schema")
    v = obj["prediction"]
    if task == "regression":
        if type(v) not in (int, float):
            raise Unparseable("invalid_schema")
        x = float(v)
        if not math.isfinite(x):
            raise Unparseable("nonfinite")
        return x, flags
    if type(v) in (int, float) and float(v).is_integer():
        v = str(int(v))
    if not isinstance(v, str):
        raise Unparseable("invalid_schema")
    allowed = [str(a) for a in (allowed or [])]
    if v in allowed:
        return v, flags
    folded = [a for a in allowed if a.strip().lower() == v.strip().lower()]
    if len(folded) == 1:
        flags.append("label_case_normalised")
        return folded[0], flags
    raise Unparseable("invalid_label")


# ======================================================================================
# transport
# ======================================================================================
class ChatClient:
    def __init__(self, ep: Endpoint):
        if not ep.configured:
            raise ValueError(f"LLM slot {ep.slot} is not configured (base_url/model_id/api_key)")
        self.ep = ep
        if ep.proxy == "none":
            self._opener = build_opener(ProxyHandler({}))
        elif ep.proxy and ep.proxy != "env":
            self._opener = build_opener(ProxyHandler({"http": ep.proxy, "https": ep.proxy}))
        else:
            self._opener = build_opener()
        self._lock = threading.Lock()
        self._last = 0.0
        self.stop = threading.Event()

    def identity_payload(self, messages):
        """What defines the query (max_tokens excluded because it may be escalated)."""
        return dict(model=self.ep.model_id, messages=messages, temperature=self.ep.temperature,
                    extra_body=self.ep.extra_body)

    def payload(self, messages, max_tokens):
        body = dict(model=self.ep.model_id, messages=messages, max_tokens=int(max_tokens), stream=False)
        if self.ep.temperature is not None:
            body["temperature"] = self.ep.temperature
        body.update(self.ep.extra_body)
        return body

    def _throttle(self):
        if self.ep.min_interval <= 0:
            return
        with self._lock:
            wait = self._last + self.ep.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def _redact(self, text):
        return text.replace(self.ep.api_key, "[REDACTED]") if self.ep.api_key and text else text

    def _post(self, body):
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.ep.api_key}
        headers.update(self.ep.extra_headers)
        req = Request(self.ep.url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers,
                      method="POST")
        try:
            with self._opener.open(req, timeout=self.ep.timeout) as r:
                return r.status, r.read().decode("utf-8", errors="replace"), dict(r.headers)
        except HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                text = ""
            hdrs = dict(exc.headers or {})
            exc.close()
            return exc.code, text, hdrs

    def _sleep_backoff(self, attempt, retry_after=None):
        if retry_after:
            try:
                delay = min(float(retry_after), self.ep.backoff_max)
            except ValueError:
                delay = None
            if delay is not None and delay >= 0:
                time.sleep(delay)
                return
        delay = min(self.ep.backoff_max, self.ep.backoff_base ** attempt) * (0.5 + random.random() / 2)
        time.sleep(delay)

    def call(self, messages):
        """One logical completion with HTTP retries + max_tokens escalation."""
        max_tokens = self.ep.max_tokens
        http_attempts, escalations = 0, 0
        t0 = time.monotonic()
        last_err = None
        while True:
            if self.stop.is_set():
                return dict(status="ABORTED", error="slot stopped", http_attempts=http_attempts,
                            escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
            self._throttle()
            http_attempts += 1
            try:
                status, text, hdrs = self._post(self.payload(messages, max_tokens))
            except (URLError, OSError, ValueError) as exc:  # timeouts, resets, DNS ...
                last_err = f"{type(exc).__name__}: {exc}"
                if http_attempts > self.ep.http_retries:
                    return dict(status="TRANSPORT_ERROR", error=self._redact(last_err), http_attempts=http_attempts,
                                escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
                self._sleep_backoff(http_attempts)
                continue
            text = self._redact(text)
            if status in (401, 403):
                return dict(status="AUTH_ERROR", http_status=status, error=text[:500], http_attempts=http_attempts,
                            escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
            if status in RETRYABLE_HTTP:
                last_err = f"HTTP {status}: {text[:300]}"
                if http_attempts > self.ep.http_retries:
                    return dict(status="HTTP_ERROR", http_status=status, error=last_err, http_attempts=http_attempts,
                                escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
                self._sleep_backoff(http_attempts, hdrs.get("Retry-After") or hdrs.get("retry-after"))
                continue
            if status != 200:
                return dict(status="HTTP_ERROR", http_status=status, error=text[:500], http_attempts=http_attempts,
                            escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
            try:
                env = json.loads(text)
                choice = env["choices"][0]
                msg = choice.get("message") or {}
                content = msg.get("content")
                finish = choice.get("finish_reason")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                last_err = f"malformed envelope: {text[:300]}"
                if http_attempts > self.ep.http_retries:
                    return dict(status="HTTP_ERROR", http_status=status, error=last_err, http_attempts=http_attempts,
                                escalations=escalations, max_tokens_final=max_tokens, latency=time.monotonic() - t0)
                self._sleep_backoff(http_attempts)
                continue
            if isinstance(content, list):  # some vendors return content parts
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            empty = content is None or not str(content).strip()
            if empty and finish in ("length", "max_tokens") and max_tokens < self.ep.max_tokens_cap:
                max_tokens = min(self.ep.max_tokens_cap, max_tokens * 2)
                escalations += 1
                continue
            usage = env.get("usage") if isinstance(env.get("usage"), dict) else {}
            tool = bool(msg.get("tool_calls") or msg.get("function_call"))
            return dict(status="RESPONSE", content=content if isinstance(content, str) else None,
                        finish_reason=finish, usage=usage, response_model=env.get("model"), response_id=env.get("id"),
                        reasoning_chars=len(reasoning) if isinstance(reasoning, str) else None, tool_call=tool,
                        http_status=status, http_attempts=http_attempts, escalations=escalations,
                        max_tokens_final=max_tokens, latency=time.monotonic() - t0)


def query_one(client: ChatClient, messages, task, allowed=None):
    """Up to 1 + parse_retries completions until a strictly valid answer is returned."""
    tries, reasons, total_http, total_esc, flags = 0, [], 0, 0, []
    last = {}
    for _ in range(client.ep.parse_retries + 1):
        tries += 1
        r = client.call(messages)
        last = r
        total_http += r.get("http_attempts", 0)
        total_esc += r.get("escalations", 0)
        if r["status"] != "RESPONSE":
            return dict(status=r["status"], reason=r["status"].lower(), prediction=None, attempts=tries,
                        http_attempts=total_http, escalations=total_esc, **_meta(r))
        if r.get("tool_call"):
            reasons.append("unexpected_tool_call")
            continue
        content = r.get("content")
        if (content is None or not str(content).strip()) and r.get("finish_reason") in ("length", "max_tokens"):
            reasons.append("truncated_reasoning")
            continue
        try:
            pred, fl = parse_prediction(content, task, allowed)
        except Unparseable as exc:
            reasons.append(str(exc))
            continue
        flags.extend(fl)
        return dict(status="OK", reason=";".join(reasons) or None, prediction=pred, attempts=tries,
                    http_attempts=total_http, escalations=total_esc, flags=flags, **_meta(r))
    return dict(status="INVALID", reason=";".join(reasons), prediction=None, attempts=tries,
                http_attempts=total_http, escalations=total_esc, **_meta(last))


def _meta(r):
    return dict(content=r.get("content"), finish_reason=r.get("finish_reason"), usage=r.get("usage") or {},
                response_model=r.get("response_model"), response_id=r.get("response_id"),
                http_status=r.get("http_status"), error=r.get("error"), latency=r.get("latency"),
                max_tokens_final=r.get("max_tokens_final"), reasoning_chars=r.get("reasoning_chars"))


# ======================================================================================
# checkpoint store (sqlite + jsonl)
# ======================================================================================
_COLUMNS = ("qkey", "block", "dataset", "case_key", "sample_id", "slot", "model_id", "request_sha256", "status",
            "reason", "prediction", "content", "finish_reason", "attempts", "http_attempts", "escalations",
            "max_tokens_final", "http_status", "response_model", "response_id", "usage", "latency", "error",
            "flags", "reasoning_chars", "ts")


class LLMStore:
    def __init__(self, db_path, jsonl_path=None):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl = Path(jsonl_path) if jsonl_path else self.path.with_suffix(".jsonl")
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        cols = ", ".join(f"{c} TEXT" if c != "qkey" else "qkey TEXT PRIMARY KEY" for c in _COLUMNS)
        self.db.execute(f"CREATE TABLE IF NOT EXISTS queries ({cols})")
        self.db.commit()

    def get(self, qkey):
        with self._lock:
            cur = self.db.execute(f"SELECT {', '.join(_COLUMNS)} FROM queries WHERE qkey=?", (qkey,))
            row = cur.fetchone()
        return self._decode(row) if row else None

    def all(self):
        with self._lock:
            rows = self.db.execute(f"SELECT {', '.join(_COLUMNS)} FROM queries").fetchall()
        return [self._decode(r) for r in rows]

    @staticmethod
    def _decode(row):
        d = dict(zip(_COLUMNS, row))
        for k in ("prediction", "usage", "flags"):
            if d.get(k) is not None:
                try:
                    d[k] = json.loads(d[k])
                except ValueError:
                    pass
        for k in ("attempts", "http_attempts", "escalations", "max_tokens_final", "http_status", "reasoning_chars"):
            if d.get(k) not in (None, ""):
                try:
                    d[k] = int(float(d[k]))
                except ValueError:
                    pass
        if d.get("latency") not in (None, ""):
            d["latency"] = float(d["latency"])
        return d

    def put(self, rec):
        rec = dict(rec)
        rec["ts"] = now_iso()
        vals = []
        for c in _COLUMNS:
            v = rec.get(c)
            if c in ("prediction", "usage", "flags"):
                v = json.dumps(v, ensure_ascii=False) if v is not None else None
            elif v is not None and not isinstance(v, str):
                v = str(v)
            vals.append(v)
        line = json.dumps({c: rec.get(c) for c in _COLUMNS}, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            self.db.execute(f"INSERT OR REPLACE INTO queries ({', '.join(_COLUMNS)}) VALUES "
                            f"({', '.join('?' * len(_COLUMNS))})", vals)
            self.db.commit()
            with open(self.jsonl, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def close(self):
        with self._lock:
            self.db.close()


# ======================================================================================
# concurrent runner
# ======================================================================================
@dataclass
class LLMJob:
    qkey: str
    block: str
    dataset: str
    case_key: str
    sample_id: str
    messages: list
    task: str
    allowed: tuple = None


def store_for(out_dir, slot):
    return LLMStore(Path(out_dir) / "llm" / f"{slot}.sqlite", Path(out_dir) / "llm" / f"{slot}.jsonl")


def run_llm_jobs(jobs_by_slot, endpoints, out_dir, progress=None, retry_invalid=False, progress_every=15.0,
                 allow_prompt_change=False):
    """Run all slots concurrently (one worker pool per slot). Returns per-slot counters."""
    counters, threads = {}, []
    stop_monitor = threading.Event()

    def slot_worker(slot, jobs):
        ep = endpoints[slot]
        c = counters[slot]
        store = store_for(out_dir, slot)
        try:
            client = ChatClient(ep)
        except ValueError as exc:
            c["state"] = f"NOT_CONFIGURED ({exc})"
            store.close()
            return
        pending = []
        for j in jobs:
            req_hash = sha256_bytes(encode(client.identity_payload(j.messages)))
            prev = store.get(j.qkey)
            if prev is not None and prev["status"] in TERMINAL_OK:
                if prev["request_sha256"] != req_hash and not allow_prompt_change:
                    c["state"] = "PROMPT_CHANGED"
                    raise RuntimeError(f"{slot}: stored query {j.qkey} was built from a different prompt/model; "
                                       "use a new output dir or --llm-allow-prompt-change")
                if prev["status"] == "OK" or not retry_invalid:
                    c["cached"] += 1
                    c["ok" if prev["status"] == "OK" else "invalid"] += 1
                    continue
            pending.append((j, req_hash))
        c["state"] = "RUNNING"

        def work(item):
            j, req_hash = item
            if client.stop.is_set():
                return None
            c["in_flight"] += 1
            try:
                res = query_one(client, j.messages, j.task, j.allowed)
            finally:
                c["in_flight"] -= 1
            rec = dict(qkey=j.qkey, block=j.block, dataset=j.dataset, case_key=j.case_key, sample_id=j.sample_id,
                       slot=slot, model_id=ep.model_id, request_sha256=req_hash, **res)
            if res["status"] == "AUTH_ERROR":
                client.stop.set()
                c["state"] = f"STOPPED_AUTH_ERROR (HTTP {res.get('http_status')})"
            if res["status"] != "ABORTED":
                store.put(rec)
            return rec

        with ThreadPoolExecutor(max_workers=ep.concurrency, thread_name_prefix=f"llm-{slot}") as pool:
            futs = [pool.submit(work, it) for it in pending]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                except Exception as exc:  # noqa: BLE001
                    c["errors"] += 1
                    c["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
                    continue
                if rec is None:
                    continue
                c["done"] += 1
                key = {"OK": "ok", "INVALID": "invalid"}.get(rec["status"], "failed")
                c[key] += 1
                if rec["status"] not in ("OK", "INVALID"):
                    c["last_error"] = f"{rec['status']}: {str(rec.get('error'))[:200]}"
        if c["state"] == "RUNNING":
            c["state"] = "FINISHED"
        store.close()

    for slot, jobs in jobs_by_slot.items():
        counters[slot] = dict(total=len(jobs), cached=0, done=0, ok=0, invalid=0, failed=0, errors=0, in_flight=0,
                              state="QUEUED", started=time.time(), last_error="")

    def monitor():
        while not stop_monitor.wait(progress_every):
            if progress:
                progress(counters)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    for slot, jobs in jobs_by_slot.items():
        t = threading.Thread(target=slot_worker, args=(slot, jobs), name=f"slot-{slot}", daemon=False)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    stop_monitor.set()
    if progress:
        progress(counters)
    return counters


def status_lines(counters):
    lines = []
    for slot, c in counters.items():
        el = max(1e-6, time.time() - c["started"])
        resolved = c["cached"] + c["done"]
        rate = c["done"] / el * 60
        remain = max(0, c["total"] - resolved)
        eta = f"{remain / (c['done'] / el) / 60:.1f} min" if c["done"] else "n/a"
        lines.append(f"  {slot:<16} {c['state']:<22} {resolved}/{c['total']} resolved "
                     f"(ok {c['ok']}, invalid {c['invalid']}, failed {c['failed']}, cached {c['cached']}, "
                     f"in-flight {c['in_flight']}) {rate:.1f}/min ETA {eta}"
                     + (f"\n      last error: {c['last_error']}" if c.get("last_error") else ""))
    return lines


# ======================================================================================
# identity / quality / smoke
# ======================================================================================
def llm_identity(endpoints, out_dir, slots_used, extra=None):
    ident = dict(generated_at=now_iso(), protocol=dict(
        kind="Direct LLM, no tools, no feedback loop", retrieval="cosine top-5 on full training spectra",
        channels=N_CHANNELS, temperature_default=DEFAULTS["temperature"], answer='{"prediction": ...} strict JSON',
        regression_system_prompt=V2_SYSTEM_REGRESSION, classification_system_prompt=SYSTEM_CLASSIFICATION,
        prompt_sha256=sha256_bytes((V2_SYSTEM_REGRESSION + "\n" + SYSTEM_CLASSIFICATION).encode())), slots={})
    for slot in slots_used:
        ep = endpoints.get(slot)
        if ep is None:
            continue
        info = ep.public()
        db = Path(out_dir) / "llm" / f"{slot}.sqlite"
        if db.exists():
            st = LLMStore(db)
            recs = st.all()
            st.close()
            models = sorted({r["response_model"] for r in recs if r.get("response_model")})
            info.update(records=len(recs), observed_response_models=models,
                        first_ts=min((r["ts"] for r in recs), default=None),
                        last_ts=max((r["ts"] for r in recs), default=None))
        ident["slots"][slot] = info
    if extra:
        ident.update(extra)
    return ident


def quality_rows(out_dir, endpoints, expected):
    """expected: {(block, dataset, slot): n_expected_queries}."""
    rows = []
    by_slot = {}
    for (block, ds, slot), n in sorted(expected.items()):
        if slot not in by_slot:
            db = Path(out_dir) / "llm" / f"{slot}.sqlite"
            if db.exists():
                st = LLMStore(db)
                by_slot[slot] = st.all()
                st.close()
            else:
                by_slot[slot] = []
        recs = [r for r in by_slot[slot] if r["block"] == block and r["dataset"] == ds]
        cnt = {}
        for r in recs:
            cnt[r["status"]] = cnt.get(r["status"], 0) + 1
        reasons = {}
        for r in recs:
            for part in str(r.get("reason") or "").split(";"):
                if part:
                    reasons[part] = reasons.get(part, 0) + 1
        responded = sum(int(r.get("attempts") or 0) for r in recs if r["status"] in ("OK", "INVALID"))
        invalid_attempts = sum(reasons.get(k, 0) for k in ("invalid_json", "invalid_schema", "invalid_label",
                                                            "duplicate_key", "nonfinite", "empty_content",
                                                            "truncated_reasoning", "unexpected_tool_call"))
        usage = [r.get("usage") or {} for r in recs]

        def tok(key):
            return int(sum(int(u.get(key) or 0) for u in usage if isinstance(u, dict)))

        reasoning_tokens = 0
        for u in usage:
            if isinstance(u, dict):
                det = u.get("completion_tokens_details") or {}
                if isinstance(det, dict):
                    reasoning_tokens += int(det.get("reasoning_tokens") or 0)
        lat = [r["latency"] for r in recs if isinstance(r.get("latency"), float)]
        ep = endpoints.get(slot)
        rows.append(dict(
            block=block, dataset=ds, slot=slot, model_id=ep.model_id if ep else None, expected=n,
            ok=cnt.get("OK", 0), invalid=cnt.get("INVALID", 0), http_error=cnt.get("HTTP_ERROR", 0),
            transport_error=cnt.get("TRANSPORT_ERROR", 0), auth_error=cnt.get("AUTH_ERROR", 0),
            unvisited=max(0, n - len(recs)), valid_coverage=round(cnt.get("OK", 0) / n, 6) if n else None,
            invalid_attempt_rate=round(invalid_attempts / responded, 6) if responded else None,
            unparseable_rate=round(reasons.get("invalid_json", 0) / responded, 6) if responded else None,
            invalid_json=reasons.get("invalid_json", 0), invalid_schema=reasons.get("invalid_schema", 0),
            invalid_label=reasons.get("invalid_label", 0), empty_content=reasons.get("empty_content", 0),
            truncated_reasoning=reasons.get("truncated_reasoning", 0),
            unexpected_tool_call=reasons.get("unexpected_tool_call", 0),
            max_tokens_escalations=sum(int(r.get("escalations") or 0) for r in recs),
            think_stripped=sum(1 for r in recs if "think_stripped" in (r.get("flags") or [])),
            prompt_tokens=tok("prompt_tokens"), completion_tokens=tok("completion_tokens"),
            reasoning_tokens=reasoning_tokens,
            mean_latency_s=round(float(np.mean(lat)), 3) if lat else None))
    return rows


def _probe_candidates(ep):
    yield dict(extra_body=dict(ep.extra_body), max_tokens=ep.max_tokens, max_tokens_cap=ep.max_tokens_cap,
               temperature=ep.temperature, prompt_suffix=ep.prompt_suffix, label="configured")
    yield dict(extra_body={"thinking": {"type": "disabled"}}, max_tokens=1024, max_tokens_cap=max(ep.max_tokens_cap, 16384),
               temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX, label="thinking_disabled+hint")
    yield dict(extra_body={"enable_thinking": False}, max_tokens=1024, max_tokens_cap=max(ep.max_tokens_cap, 16384),
               temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX, label="enable_thinking_false+hint")
    yield dict(extra_body={"reasoning_effort": "minimal"}, max_tokens=1024, max_tokens_cap=max(ep.max_tokens_cap, 16384),
               temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX, label="reasoning_minimal+hint")
    yield dict(extra_body={"reasoning_effort": "low"}, max_tokens=1024, max_tokens_cap=max(ep.max_tokens_cap, 16384),
               temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX, label="reasoning_low+hint")
    yield dict(extra_body={"chat_template_kwargs": {"enable_thinking": False}}, max_tokens=1024,
               max_tokens_cap=max(ep.max_tokens_cap, 16384), temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX,
               label="chat_template_no_think+hint")
    yield dict(extra_body={}, max_tokens=4096, max_tokens_cap=max(ep.max_tokens_cap, 16384),
               temperature=ep.temperature, prompt_suffix=NO_THINK_SUFFIX, label="budget_4096_16384+hint")


def smoke_test(endpoints, slots, out_path=None, auto_probe=True, resolved_path=None):
    """One tiny v2-format regression query per slot; auto-probes thinking-off params if slow or truncated."""
    from dataclasses import replace
    rng = np.random.default_rng(0)
    xtr = np.abs(rng.normal(1.0, 0.1, size=(8, 64))) + np.linspace(0, 0.5, 64)
    ytr = np.round(10 + 5 * xtr[:, 10], 3)
    xte = xtr[:1] * 1.01
    rows = []
    resolved_slots = {}
    for slot in slots:
        ep = endpoints[slot]
        row = dict(slot=slot, model_id=ep.model_id, base_url=ep.base_url, configured=ep.configured,
                   api_key_source=ep.key_source)
        if not ep.configured:
            row.update(status="NOT_CONFIGURED")
            rows.append(row)
            continue
        best = None
        cands = list(_probe_candidates(ep)) if auto_probe else [next(_probe_candidates(ep))]
        for idx, cand in enumerate(cands):
            test_ep = replace(ep, extra_body=cand["extra_body"], max_tokens=cand["max_tokens"],
                              max_tokens_cap=cand["max_tokens_cap"], temperature=cand["temperature"],
                              prompt_suffix=cand["prompt_suffix"])
            msgs, _ = next(build_messages("regression", "smoke-test target (%)", xtr, ytr, xte,
                                          prompt_suffix=test_ep.prompt_suffix))
            client = ChatClient(test_ep)
            try:
                r = query_one(client, msgs, "regression")
            except Exception as exc:  # noqa: BLE001
                r = dict(status="EXCEPTION", error=f"{type(exc).__name__}: {exc}")
            lat = float(r.get("latency") or 9999.0)
            rtok = int(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            cand_res = (r, cand, test_ep, lat, rtok)
            if best is None or (r.get("status") == "OK" and (best[0].get("status") != "OK" or lat < best[3])):
                best = cand_res
            # stop early if OK and fast (< 15s) with zero reasoning overhead
            if r.get("status") == "OK" and lat <= 15.0 and rtok == 0:
                break
            # if first (configured) worked cleanly and fast, also break
            if idx == 0 and r.get("status") == "OK" and lat <= 15.0:
                break
        r, cand, best_ep, lat, _ = best
        resolved_slots[slot] = dict(extra_body=best_ep.extra_body, max_tokens=best_ep.max_tokens,
                                    max_tokens_cap=best_ep.max_tokens_cap, temperature=best_ep.temperature,
                                    prompt_suffix=best_ep.prompt_suffix, probe_label=cand["label"],
                                    smoke_status=r.get("status"), smoke_latency_s=round(lat, 2))
        row.update(status=r.get("status"), reason=r.get("reason"), prediction=r.get("prediction"),
                   finish_reason=r.get("finish_reason"), response_model=r.get("response_model"),
                   escalations=r.get("escalations"), max_tokens_final=r.get("max_tokens_final"),
                   latency_s=round(r.get("latency") or 0, 2), usage=r.get("usage"),
                   probe_label=cand["label"], extra_body_used=best_ep.extra_body,
                   content_preview=(r.get("content") or "")[:200], error=(r.get("error") or "")[:300])
        rows.append(row)
    if out_path:
        write_json(out_path, dict(generated_at=now_iso(), results=rows))
    if resolved_path and resolved_slots:
        write_json(resolved_path, dict(generated_at=now_iso(), slots=resolved_slots))
    return rows
