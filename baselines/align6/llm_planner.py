"""SpecAgent FULL_V2_DIVERSE two-round LLM Planner + Critic (DeepSeek_Flash).
Reads existing v3 server LLM credentials (llm_keys.env / llm_endpoints.yaml / llm_endpoints_resolved.json)
with strict JSON validation, retry, and full audit receipt logging.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from candidate_space import Candidate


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
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        out[k] = v
    return out


def _expand_env(val: Any, env_map: Dict[str, str]) -> Any:
    if not isinstance(val, str):
        return val
    def repl(m):
        name = m.group(1) or m.group(2)
        return env_map.get(name, os.environ.get(name, ""))
    return re.sub(r"\$\{([A-Za-z0-9_]+)\}|\$([A-Za-z0-9_]+)", repl, val)


def resolve_deepseek_config(v3_root: Path, slot_name: str = "DeepSeek_Flash") -> Dict[str, Any]:
    """Load DeepSeek_Flash endpoint, model_id, api_key, and resolved extra_body from v3 directory."""
    slot_name = os.environ.get("SUITE_LLM_SLOT", slot_name)
    env_map = dict(os.environ)
    for fname in ["llm_keys.env", ".env", "keys.env"]:
        env_map.update(_parse_env_file(v3_root / fname))

    yaml_path = v3_root / "llm_endpoints.yaml"
    cfg: Dict[str, Any] = {}
    if yaml_path.exists():
        try:
            import yaml  # type: ignore
            raw_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:
            raw_yaml = {}
        slots = raw_yaml.get("slots", raw_yaml) if isinstance(raw_yaml, dict) else {}
        if isinstance(slots, dict) and slot_name in slots:
            cfg = dict(slots[slot_name])
        elif isinstance(slots, list):
            for item in slots:
                if isinstance(item, dict) and item.get("name") == slot_name:
                    cfg = dict(item)
                    break

    resolved_path = v3_root / "baseline_outputs_v3_unified" / "llm_endpoints_resolved.json"
    if resolved_path.exists():
        res = json.loads(resolved_path.read_text(encoding="utf-8"))
        rcfg = res.get("slots", {}).get(slot_name, {})
        for k in ["extra_body", "max_tokens", "temperature", "prompt_suffix"]:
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

    # Explicit per-run overrides (used when the owner points this task at the official DeepSeek API).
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


def _extract_json_obj(text: str) -> Dict[str, Any]:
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


class SpecAgentLLMPlanner:
    """Two-round evidence-driven planner (FULL_V2_DIVERSE) with strict schema validation."""

    def __init__(self, llm_cfg: Dict[str, Any], mock: bool = False, timeout_s: int = 90):
        self.cfg = llm_cfg
        self.mock = mock
        self.timeout_s = timeout_s

    def _call_api(self, system_prompt: str, user_prompt: str) -> Tuple[str, Dict[str, Any]]:
        url = f"{self.cfg['base_url']}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.cfg["model_id"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(1024, int(self.cfg.get("max_tokens", 1024))),
        }
        if self.cfg.get("temperature") is not None:
            payload["temperature"] = self.cfg["temperature"]
        extra = self.cfg.get("extra_body")
        if isinstance(extra, dict):
            payload.update(extra)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg['api_key']}",
        }
        body = json.dumps(payload).encode("utf-8")

        last_err = None
        for attempt in range(1, 5):
            t0 = time.time()
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                msg = raw["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                meta = {
                    "latency_s": round(time.time() - t0, 3),
                    "usage": raw.get("usage", {}),
                    "response_model": raw.get("model", self.cfg["model_id"]),
                    "response_id": raw.get("id", ""),
                    "attempt": attempt,
                }
                if content:
                    return content, meta
                last_err = RuntimeError("Empty content returned by provider")
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as exc:
                last_err = exc
            time.sleep(min(10.0, 1.5 * attempt))
        raise RuntimeError(f"LLM API call failed after retries: {last_err}")

    def smoke_test(self) -> Dict[str, Any]:
        if self.mock:
            return {"status": "OK", "mock": True, "latency_s": 0.0}
        if not self.cfg.get("api_key"):
            raise RuntimeError("Missing API key for DeepSeek_Flash. Check llm_keys.env or environment variables.")
        content, meta = self._call_api(
            "You are a strict JSON generator.",
            'Return ONLY valid JSON: {"status": "ok"}',
        )
        obj = _extract_json_obj(content)
        return {"status": "OK", "parsed": obj, **meta}

    @staticmethod
    def _validate_selection(
        selected: Sequence[str],
        allowed_ids: Sequence[str],
        exclude_ids: Sequence[str],
        k: int,
    ) -> List[str]:
        allowed_set = set(allowed_ids)
        excl_set = set(exclude_ids)
        clean: List[str] = []
        for cid in selected:
            cid_s = str(cid).strip()
            if cid_s in allowed_set and cid_s not in excl_set and cid_s not in clean:
                clean.append(cid_s)
            if len(clean) == k:
                break
        # Deterministic backfill only if provider returned fewer than k valid IDs
        if len(clean) < k:
            for cid in allowed_ids:
                if cid not in excl_set and cid not in clean:
                    clean.append(cid)
                if len(clean) == k:
                    break
        return clean

    def plan_round1(
        self,
        dataset_meta: Dict[str, Any],
        pool: List[Candidate],
        k: int = 10,
    ) -> Tuple[List[str], Dict[str, Any]]:
        allowed_ids = [c.cid for c in pool]
        if self.mock:
            # Deterministic diverse selection across model families
            by_fam: Dict[str, List[str]] = {}
            for c in pool:
                by_fam.setdefault(c.family, []).append(c.cid)
            chosen: List[str] = []
            idx = 0
            fams = list(by_fam.keys())
            while len(chosen) < k:
                f = fams[idx % len(fams)]
                if by_fam[f]:
                    chosen.append(by_fam[f].pop(0))
                idx += 1
            return chosen, {"reason": "mock diverse round-1 plan", "mock": True}

        pool_lines = "\n".join(c.summary_str() for c in pool)
        sys_prompt = (
            "You are SpecAgent, a rigorous chemometrics scientist designing Round-1 NIR calibration experiments. "
            "Output ONLY a single JSON object without markdown fences."
        )
        user_prompt = (
            f"Task metadata (training split only):\n{json.dumps(dataset_meta, ensure_ascii=False)}\n\n"
            f"Available deterministic candidates ({len(pool)} total):\n{pool_lines}\n\n"
            f"Select EXACTLY {k} diverse candidate IDs for Round-1 exploration covering multiple preprocessing "
            f"methods and all available model families.\n"
            f'Return JSON: {{"selected_ids": ["C001", ...], "reason": "concise scientific rationale"}}'
        )
        content, meta = self._call_api(sys_prompt, user_prompt)
        obj = _extract_json_obj(content)
        raw_ids = obj.get("selected_ids") or obj.get("candidates") or []
        valid_ids = self._validate_selection(raw_ids, allowed_ids, [], k)
        reason = obj.get("reason") or obj.get("scientific_reason") or ""
        return valid_ids, {"raw_ids": raw_ids, "valid_ids": valid_ids, "reason": reason, **meta}

    def plan_round2(
        self,
        dataset_meta: Dict[str, Any],
        pool: List[Candidate],
        round1_results: List[Dict[str, Any]],
        task: str,
        k: int = 10,
    ) -> Tuple[List[str], Dict[str, Any]]:
        used_ids = [r["cid"] for r in round1_results]
        remaining = [c for c in pool if c.cid not in set(used_ids)]
        remaining_ids = [c.cid for c in remaining]

        reverse = (task == "classification")
        ranked = sorted(round1_results, key=lambda r: r["primary_metric"], reverse=reverse)

        if self.mock:
            best_fam = ranked[0]["family"]
            best_pre = ranked[0]["preprocessing"]
            scored = sorted(
                remaining,
                key=lambda c: (0 if c.family == best_fam else 1, 0 if c.preprocessing == best_pre else 1, c.cid),
            )
            chosen = [c.cid for c in scored[:k]]
            return chosen, {"critic_summary": f"mock critic refining {best_fam}/{best_pre}", "mock": True}

        metric_name = "inner OOF RMSE (lower is better)" if task == "regression" else "inner OOF Macro-F1 (higher is better)"
        r1_lines = []
        for rank_i, r in enumerate(ranked, 1):
            r1_lines.append(
                f"#{rank_i} {r['cid']} ({r['preprocessing']} + {r['family']} {r['params']}): "
                f"primary={r['primary_metric']:.5f}, fold_sd={r['fold_primary_sd']:.5f}"
            )
        rem_lines = "\n".join(c.summary_str() for c in remaining)

        sys_prompt = (
            "You are SpecAgent's Critic and Round-2 Planner. Based strictly on Round-1 inner-CV evidence, "
            "propose non-duplicate Round-2 candidates that refine top-performing preprocessing/model families "
            "while testing complementary alternatives. Output ONLY a single JSON object."
        )
        user_prompt = (
            f"Task metadata: {json.dumps(dataset_meta, ensure_ascii=False)}\n"
            f"Primary metric: {metric_name}\n\n"
            f"Round-1 inner-CV leaderboard:\n" + "\n".join(r1_lines) + "\n\n"
            f"Remaining unseen candidates ({len(remaining)} total):\n{rem_lines}\n\n"
            f"Select EXACTLY {k} NEW candidate IDs from the remaining list (no duplicates from Round 1).\n"
            f'Return JSON: {{"critic_summary": "concise evidence audit", "selected_ids": ["C010", ...], "reason": "revision rationale"}}'
        )
        content, meta = self._call_api(sys_prompt, user_prompt)
        obj = _extract_json_obj(content)
        raw_ids = obj.get("selected_ids") or obj.get("candidates") or []
        valid_ids = self._validate_selection(raw_ids, remaining_ids, used_ids, k)
        return valid_ids, {
            "raw_ids": raw_ids,
            "valid_ids": valid_ids,
            "critic_summary": obj.get("critic_summary", ""),
            "reason": obj.get("reason") or obj.get("scientific_reason") or "",
            **meta,
        }
