"""Tiny YAML-subset reader used only when PyYAML is not installed.

Supports: comments, nested block mappings, block lists ("- x" and "- key: v"), quoted / plain
scalars (str, int, float, bool, null) and simple flow collections ({a: 1, b: [x, y]}).
"""
from __future__ import annotations

import re


def load_yaml(text):
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except ImportError:
        return parse(text)


def _strip_comment(line):
    out, q = [], None
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def scalar(tok):
    tok = tok.strip()
    if tok == "":
        return None
    if tok[0] in "{[":
        val, rest = _flow(tok, 0)
        return val
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
        body = tok[1:-1]
        return body.replace("''", "'") if tok[0] == "'" else bytes(body, "utf-8").decode("unicode_escape")
    low = tok.lower()
    if low in ("null", "~", "none"):
        return None
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if re.fullmatch(r"[-+]?\d+", tok):
        return int(tok)
    if re.fullmatch(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?", tok):
        return float(tok)
    return tok


def _flow(s, i):
    """Parse a flow collection starting at s[i]; returns (value, next_index)."""
    def skip(j):
        while j < len(s) and s[j] in " \t":
            j += 1
        return j

    def token(j, stops):
        j = skip(j)
        if j < len(s) and s[j] in "{[":
            return _flow(s, j)
        if j < len(s) and s[j] in "'\"":
            q = s[j]
            k = s.index(q, j + 1)
            return scalar(s[j:k + 1]), k + 1
        k = j
        while k < len(s) and s[k] not in stops:
            k += 1
        return scalar(s[j:k]), k

    if s[i] == "[":
        out, j = [], skip(i + 1)
        if j < len(s) and s[j] == "]":
            return out, j + 1
        while True:
            v, j = token(j, ",]")
            out.append(v)
            j = skip(j)
            if s[j] == ",":
                j += 1
                continue
            if s[j] == "]":
                return out, j + 1
            raise ValueError(f"Bad flow list: {s}")
    out, j = {}, skip(i + 1)
    if j < len(s) and s[j] == "}":
        return out, j + 1
    while True:
        k, j = token(j, ":")
        j = skip(j)
        if s[j] != ":":
            raise ValueError(f"Bad flow mapping: {s}")
        v, j = token(j + 1, ",}")
        out[str(k)] = v
        j = skip(j)
        if s[j] == ",":
            j += 1
            continue
        if s[j] == "}":
            return out, j + 1
        raise ValueError(f"Bad flow mapping: {s}")


def parse(text):
    lines = []
    for raw in text.splitlines():
        if raw.strip().startswith("---"):
            continue
        line = _strip_comment(raw.replace("\t", "  "))
        if line.strip():
            lines.append((len(line) - len(line.lstrip(" ")), line.strip()))
    value, idx = _block(lines, 0, lines[0][0] if lines else 0)
    return value


def _split_key(item):
    m = re.match(r"^(\"[^\"]*\"|'[^']*'|[^:]+?):(\s+|$)(.*)$", item)
    if not m:
        return None
    key = m.group(1)
    if key[0] in "'\"":
        key = key[1:-1]
    return key.strip(), m.group(3)


def _block(lines, i, indent):
    if i >= len(lines):
        return None, i
    if lines[i][1].startswith("- ") or lines[i][1] == "-":
        out = []
        while i < len(lines) and lines[i][0] == indent and (lines[i][1].startswith("- ") or lines[i][1] == "-"):
            body = lines[i][1][1:].strip()
            if not body:
                v, i = _block(lines, i + 1, lines[i + 1][0]) if i + 1 < len(lines) and lines[i + 1][0] > indent else (None, i + 1)
                out.append(v)
                continue
            kv = _split_key(body) if not body.startswith(("{", "[", "'", '"')) else None
            if kv:
                # a mapping that starts on the dash line
                sub_indent = indent + 2
                fake = [(sub_indent, body)]
                j = i + 1
                while j < len(lines) and lines[j][0] > indent:
                    fake.append(lines[j])
                    j += 1
                v, _ = _block(fake, 0, sub_indent)
                out.append(v)
                i = j
            else:
                out.append(scalar(body))
                i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        kv = _split_key(lines[i][1])
        if kv is None:
            raise ValueError(f"Cannot parse YAML line: {lines[i][1]}")
        key, rest = kv
        if rest.strip() == "":
            if i + 1 < len(lines) and lines[i + 1][0] > indent:
                v, i = _block(lines, i + 1, lines[i + 1][0])
            elif i + 1 < len(lines) and lines[i + 1][0] == indent and lines[i + 1][1].startswith("- "):
                v, i = _block(lines, i + 1, indent)
            else:
                v, i = None, i + 1
            out[key] = v
        else:
            out[key] = scalar(rest)
            i += 1
    return out, i
