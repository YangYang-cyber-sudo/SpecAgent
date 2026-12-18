"""Supervisor: keep running agent_runner --all until all 117 fold states exist."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

BASE = pathlib.Path(r"C:\Yang\光谱\GENERAL_AGENT_BASELINE_V1")
PY = sys.executable
RUNNER = BASE / "code" / "agent_runner.py"
STATE = BASE / "outputs" / "state"
LOG = BASE / "supervisor.log"


PLAN = __import__("json").loads((BASE / "PLAN.json").read_text(encoding="utf-8"))
TARGET = len(PLAN)
PLAN_KEYS = {f"{p['dataset']}__{p['case']}" for p in PLAN}


def count() -> int:
    if not STATE.exists():
        return 0
    return sum(1 for p in STATE.glob("*.json") if p.stem in PLAN_KEYS)


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def main() -> None:
    with LOG.open("a", encoding="utf-8") as log:
        while count() < TARGET:
            log.write(f"[{time.strftime('%H:%M:%S')}] launch, states={count()}\n"); log.flush()
            p = subprocess.Popen([str(PY), "-u", "-X", "utf8", "-B", str(RUNNER), "--all"],
                                 cwd=str(BASE), stdout=log, stderr=log)
            last_count = count()
            last_change = time.time()
            while True:
                time.sleep(15)
                if p.poll() is not None:
                    log.write(f"[{time.strftime('%H:%M:%S')}] runner exit {p.returncode}, states={count()}\n"); log.flush()
                    break
                c = count()
                if c != last_count:
                    last_count, last_change = c, time.time()
                elif time.time() - last_change > 1100:
                    log.write(f"[{time.strftime('%H:%M:%S')}] stalled {int(time.time()-last_change)}s, killing tree\n"); log.flush()
                    kill_tree(p.pid)
                    break
            time.sleep(5)
        log.write(f"[{time.strftime('%H:%M:%S')}] all done states={count()}\n"); log.flush()


if __name__ == "__main__":
    main()
