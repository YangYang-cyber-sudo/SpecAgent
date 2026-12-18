"""SpecAgent Classification LLM Planner supporting Full, Single-round, and No-feedback variants
using existing DeepSeek_Flash configuration from v3_root.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from cls_space import Candidate


def _parse_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _expand_env(val: Any, env_map: Dict[str, str]) -> Any:
    if not isinstance(val, str):
        return val
    return re.sub(
        r"\$\{([A-Za-z0-9_]+)\}|\$([A-Za-z0-9_]+)",
        lambda m: env_map.get(m.group(1) or m.group(2), os.environ.get(m.group(1) or m.group(2), "")),
        val,
    )


def resolve_deepseek_config(v3_root: Path, slot_name: str = "DeepSeek_Flash") -> Dict[str, Any]:
    slot_name = os.environ.get("SUITE_LLM_SLOT", slot_name)
    env_map = dict(os.environ)
    for fname in ["llm_keys.env", ".env", "keys.env"]:
        env_map.update(_parse_env_file(v3_root / fname))

    cfg: Dict[str, Any] = {}
    yaml_path = v3_root / "llm_endpoints.yaml"
    if yaml_path.exists():
        try:
            import yaml  # type: ignore
            raw_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:
            raw_yaml = {}
        slots = raw_yaml.get("slots", raw_yaml) if isinstance(raw_yaml, dict) else {}
        if isinstance(slots, dict) and slot_name in slots:
            cfg = dict(slots[slot_name])

    resolved_path = v3_root / "baseline_outputs_v3_unified" / "llm_endpoints_resolved.json"
    if resolved_path.exists():
        res = json.loads(resolved_path.read_text(encoding="utf-8"))
        rcfg = res.get("slots", {}).get(slot_name, {})
        for k in ["extra_body", "max_tokens", "temperature"]:
            if k in rcfg and rcfg[k] is not None:
                cfg[k] = rcfg[k]

    base_url = _expand_env(cfg.get("base_url") or env_map.get("DEEPSEEK_BASE_URL") or env_map.get("TOKENHUB_BASE_URL") or "https://tokenhub.tencentmaas.com/v1", env_map)
    api_key = _expand_env(cfg.get("api_key") or "", env_map)
    if not api_key and cfg.get("api_key_env"):
        api_key = env_map.get(str(cfg["api_key_env"]), "")
    if not api_key:
        for k in ["DEEPSEEK_API_KEY", "TOKENHUB_API_KEY", "OPENAI_API_KEY"]:
            if env_map.get(k):
                api_key = env_map[k]
                break
    model_id = _expand_env(cfg.get("model_id") or cfg.get("model") or "deepseek/deepseek-flash", env_map)
    # Explicit per-run overrides (official DeepSeek API when the TokenHub key is unavailable).
    env_base = env_map.get("ALIGN_DEEPSEEK_BASE_URL") or env_map.get("DEEPSEEK_BASE_URL")
    env_key = env_map.get("ALIGN_DEEPSEEK_API_KEY") or env_map.get("DEEPSEEK_API_KEY")
    env_model = env_map.get("ALIGN_DEEPSEEK_MODEL_ID") or env_map.get("DEEPSEEK_MODEL_ID")
    env_extra = env_map.get("ALIGN_DEEPSEEK_EXTRA_BODY_JSON")
    extra_body = cfg.get("extra_body", {"thinking": {"type": "disabled"}})
    if env_extra is not None:
        extra_body = json.loads(env_extra)
    return {
        "slot": slot_name,
        "base_url": str(env_base or base_url).rstrip("/"),
        "api_key": str(env_key or api_key),
        "model_id": str(env_model or model_id),
        "temperature": cfg.get("temperature", 0),
        "max_tokens": int(env_map.get("ALIGN_DEEPSEEK_MAX_TOKENS") or cfg.get("max_tokens", 1024)),
        "extra_body": extra_body,
    }


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


class SpecAgentClsPlanner:
    def __init__(self, llm_cfg: Dict[str, Any], timeout_s: int = 90):
        self.cfg = llm_cfg
        self.timeout_s = timeout_s

    def _call(self, sys_prompt: str, user_prompt: str) -> Tuple[str, Dict[str, Any]]:
        url = f"{self.cfg['base_url']}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.cfg["model_id"],
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            "max_tokens": max(1024, int(self.cfg.get("max_tokens", 1024))),
        }
        if self.cfg.get("temperature") is not None:
            payload["temperature"] = self.cfg["temperature"]
        if isinstance(self.cfg.get("extra_body"), dict):
            payload.update(self.cfg["extra_body"])

        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg['api_key']}"}
        body = json.dumps(payload).encode("utf-8")
        last_err = None
        for attempt in range(1, 5):
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                content = (raw["choices"][0]["message"].get("content") or "").strip()
                if content:
                    return content, {"latency_s": round(time.time() - t0, 3), "usage": raw.get("usage", {}), "attempt": attempt}
                last_err = RuntimeError("Empty content")
            except Exception as exc:
                last_err = exc
            time.sleep(min(10.0, 1.5 * attempt))
        raise RuntimeError(f"LLM call failed: {last_err}")

    def smoke_test(self) -> Dict[str, Any]:
        if not self.cfg.get("api_key"):
            raise RuntimeError("Missing API key for DeepSeek_Flash.")
        content, meta = self._call("Strict JSON generator.", 'Return ONLY JSON: {"status": "ok"}')
        return {"status": "OK", "parsed": _extract_json(content), **meta}

    @staticmethod
    def _validate(selected: Sequence[str], allowed: Sequence[str], exclude: Sequence[str], k: int) -> List[str]:
        aset, eset = set(allowed), set(exclude)
        out: List[str] = []
        for cid in selected:
            s = str(cid).strip()
            if s in aset and s not in eset and s not in out:
                out.append(s)
            if len(out) == k:
                break
        for cid in allowed:
            if len(out) == k:
                break
            if cid not in eset and cid not in out:
                out.append(cid)
        return out

    def plan_round1(self, meta: Dict[str, Any], pool: List[Candidate], k: int = 10) -> Tuple[List[str], Dict[str, Any]]:
        pool_txt = "\n".join(c.summary_str() for c in pool)
        content, info = self._call(
            "You are SpecAgent, an infrared chemometrics planner. Output ONLY one JSON object.",
            f"Classification task metadata (train only):\n{json.dumps(meta, ensure_ascii=False)}\n\n"
            f"Candidate library ({len(pool)} total):\n{pool_txt}\n\n"
            f"Select EXACTLY {k} diverse candidate IDs covering multiple preprocessing methods and classifier families.\n"
            f'Return JSON: {{"selected_ids": ["C001", ...], "reason": "brief rationale"}}',
        )
        obj = _extract_json(content)
        valid = self._validate(obj.get("selected_ids") or [], [c.cid for c in pool], [], k)
        return valid, {"valid_ids": valid, "reason": obj.get("reason", ""), **info}

    def plan_round2_feedback(self, meta: Dict[str, Any], pool: List[Candidate], r1_res: List[Dict[str, Any]], k: int = 10) -> Tuple[List[str], Dict[str, Any]]:
        used = [r["cid"] for r in r1_res]
        rem = [c for c in pool if c.cid not in set(used)]
        ranked = sorted(r1_res, key=lambda r: r["primary_metric"], reverse=True)
        lb = "\n".join(f"#{i} {r['cid']} ({r['preprocessing']}+{r['family']} {r['params']}): Macro-F1={r['macro_f1']:.4f}, BalAcc={r['balanced_accuracy']:.4f}" for i, r in enumerate(ranked, 1))
        rem_txt = "\n".join(c.summary_str() for c in rem)
        content, info = self._call(
            "You are SpecAgent's Critic and Round-2 Planner. Output ONLY one JSON object.",
            f"Task metadata: {json.dumps(meta, ensure_ascii=False)}\n\n"
            f"Round-1 inner-CV results (higher Macro-F1 is better):\n{lb}\n\n"
            f"Remaining unseen candidates:\n{rem_txt}\n\n"
            f"Select EXACTLY {k} NEW non-duplicate candidate IDs refining top-performing families while testing strong alternatives.\n"
            f'Return JSON: {{"critic_summary": "concise audit", "selected_ids": ["C010", ...], "reason": "revision rationale"}}',
        )
        obj = _extract_json(content)
        valid = self._validate(obj.get("selected_ids") or [], [c.cid for c in rem], used, k)
        return valid, {"valid_ids": valid, "critic_summary": obj.get("critic_summary", ""), "reason": obj.get("reason", ""), **info}

    def plan_round2_nofeedback(self, meta: Dict[str, Any], pool: List[Candidate], used_ids: List[str], k: int = 10) -> Tuple[List[str], Dict[str, Any]]:
        rem = [c for c in pool if c.cid not in set(used_ids)]
        rem_txt = "\n".join(c.summary_str() for c in rem)
        content, info = self._call(
            "You are SpecAgent in No-feedback control mode. Output ONLY one JSON object.",
            f"Task metadata: {json.dumps(meta, ensure_ascii=False)}\n"
            f"Already selected in Round 1 (scores withheld): {used_ids}\n\n"
            f"Remaining unseen candidates:\n{rem_txt}\n\n"
            f"Select EXACTLY {k} NEW non-duplicate candidate IDs.\n"
            f'Return JSON: {{"selected_ids": ["C010", ...], "reason": "brief rationale"}}',
        )
        obj = _extract_json(content)
        valid = self._validate(obj.get("selected_ids") or [], [c.cid for c in rem], used_ids, k)
        return valid, {"valid_ids": valid, "reason": obj.get("reason", ""), **info}
