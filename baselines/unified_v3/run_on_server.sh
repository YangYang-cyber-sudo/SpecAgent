#!/usr/bin/env bash
# SpecAgent unified 5 ML + 5 DL + 5 LLM baselines (v3) -- one-command launcher (Linux).
#
#   bash run_on_server.sh --check            discover assets -> manifest + 1 smoke request per LLM slot
#   bash run_on_server.sh --stage1 [--bg]    Blocks A-D, all ML (multi-core) + DL (GPU); foreground unless --bg
#   bash run_on_server.sh --stage2 [--fg]    Blocks A-D, 5 LLMs concurrently in the BACKGROUND; live STATUS.txt
#   bash run_on_server.sh --status           show STATUS.txt and whether background jobs are alive
#   bash run_on_server.sh --report           rebuild the four tables from checkpoints
#   bash run_on_server.sh --pack             report + SpecAgent_Unified_5x3_Baselines_v3.zip
#   bash run_on_server.sh --stop             stop background stage jobs
# Options: --repo-root DIR (default: parent of this folder)  --device auto|cpu|cuda:0  --python PY
#          --out DIR  -- <extra args passed to run_all_benchmarks.py>
# Environment: PYTHON, REPO_ROOT, OUT_DIR, BASELINE_DEVICE, LLM keys (see llm_endpoints.yaml);
#              optional llm_keys.env next to this script (KEY=VALUE lines) is sourced automatically.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
REPO_ROOT="${REPO_ROOT:-$(dirname "$HERE")}"
DEVICE="${BASELINE_DEVICE:-auto}"
OUT="${OUT_DIR:-}"
ACTION=""
BG=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check|--stage1|--stage2|--status|--report|--pack|--stop|--discover) ACTION="$1"; shift ;;
    --bg) BG=1; shift ;;
    --fg) BG=0; shift ;;
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --) shift; EXTRA+=("$@"); break ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[[ -z "$ACTION" ]] && { sed -n '2,13p' "$0"; exit 2; }
REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd)"
OUT="${OUT:-$REPO_ROOT/baseline_outputs_v3_unified}"
mkdir -p "$OUT/logs"
if [[ -f "$HERE/llm_keys.env" ]]; then set -a; # shellcheck disable=SC1091
  source "$HERE/llm_keys.env"; set +a; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
STAMP="$(date +%Y%m%d_%H%M%S)"
COMMON=(--repo-root "$REPO_ROOT" --out "$OUT")
RUN=("$PY" -u -B "$HERE/run_all_benchmarks.py")

env_report() {
  "$PY" - <<'EOF'
import sys
print("python", sys.version.split()[0])
for m in ("numpy", "scipy", "sklearn", "pandas", "torch", "yaml"):
    try:
        mod = __import__(m); print(f"{m:8s}", getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(f"{m:8s} MISSING ({e})")
try:
    import torch
    print("cuda   ", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except Exception:
    pass
EOF
}

launch_bg() {  # name, args...
  local name="$1"; shift
  local log="$OUT/logs/${name}_${STAMP}.log"
  nohup "$@" >>"$log" 2>&1 < /dev/null &
  echo $! > "$OUT/${name}.pid"
  echo "$name started in background: PID $(cat "$OUT/${name}.pid")"
  echo "  log    : $log"
  echo "  status : bash $0 --status   (or: watch -n 15 cat '$OUT/STATUS.txt')"
}

case "$ACTION" in
  --discover)
    "$PY" -u -B "$HERE/discover_assets.py" --repo-root "$REPO_ROOT" --out "$OUT/manifest_discovered.json"
    ;;
  --check)
    echo "== environment"; env_report
    echo "== asset discovery (manifest: $OUT/manifest_discovered.json)"
    "$PY" -u -B "$HERE/discover_assets.py" --repo-root "$REPO_ROOT" --out "$OUT/manifest_discovered.json" | tee "$OUT/logs/check_${STAMP}.log"
    echo "== LLM smoke test (1 request per slot)"
    set +e
    "${RUN[@]}" --stage llm_smoke "${COMMON[@]}" "${EXTRA[@]}" | tee -a "$OUT/logs/check_${STAMP}.log"
    rc=${PIPESTATUS[0]}
    set -e
    [[ $rc -ne 0 ]] && echo "!! at least one LLM slot failed the smoke test -> see $OUT/LLM_SMOKE.json"
    exit 0
    ;;
  --stage1)
    CMD=("${RUN[@]}" --stage ml_dl "${COMMON[@]}" --device "$DEVICE" "${EXTRA[@]}")
    if [[ "${BG:-0}" == "1" ]]; then launch_bg stage1 "${CMD[@]}"; else
      "${CMD[@]}" 2>&1 | tee "$OUT/logs/stage1_${STAMP}.log"; fi
    ;;
  --stage2)
    CMD=("${RUN[@]}" --stage llm "${COMMON[@]}" "${EXTRA[@]}")
    if [[ "${BG:-1}" == "0" ]]; then "${CMD[@]}" 2>&1 | tee "$OUT/logs/stage2_${STAMP}.log"; else launch_bg stage2 "${CMD[@]}"; fi
    ;;
  --status)
    [[ -f "$OUT/STATUS.txt" ]] && cat "$OUT/STATUS.txt" || echo "no STATUS.txt yet"
    for n in stage1 stage2; do
      if [[ -f "$OUT/$n.pid" ]]; then
        pid="$(cat "$OUT/$n.pid")"
        if kill -0 "$pid" 2>/dev/null; then echo "$n: RUNNING (PID $pid)"; else echo "$n: not running (last PID $pid)"; fi
      fi
    done
    ;;
  --report)
    "${RUN[@]}" --stage report "${COMMON[@]}" "${EXTRA[@]}"
    ;;
  --pack)
    "${RUN[@]}" --stage report "${COMMON[@]}" "${EXTRA[@]}"
    "$PY" -u -B "$HERE/pack_results.py" --out "$OUT" || true
    ;;
  --stop)
    for n in stage1 stage2; do
      if [[ -f "$OUT/$n.pid" ]] && kill -0 "$(cat "$OUT/$n.pid")" 2>/dev/null; then
        kill "$(cat "$OUT/$n.pid")" && echo "stopped $n (checkpoints are kept; re-run to resume)"
      fi
    done
    ;;
esac
