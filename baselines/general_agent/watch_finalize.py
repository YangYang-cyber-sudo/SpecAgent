import json, pathlib, subprocess, sys, time
base=pathlib.Path(r"C:\Yang\光谱\GENERAL_AGENT_BASELINE_V1")
states=base/"outputs"/"state"
pidfile=base/"run_all.pid"
pid=int(pidfile.read_text().strip()) if pidfile.exists() else None
while True:
    alive=False
    if pid:
        try:
            import os
            os.kill(pid,0); alive=True
        except Exception:
            alive=False
    n=len(list(states.glob("*.json"))) if states.exists() else 0
    if (not alive) or n>=117:
        break
    time.sleep(30)
time.sleep(5)
py=sys.executable
log=base/"finalize_pack.log"
with log.open("w",encoding="utf-8") as f:
    for script in ("finalize_general_agent.py","pack_general_agent.py"):
        r=subprocess.run([py,"-u","-X","utf8","-B",str(base/"code"/script)],capture_output=True,text=True)
        f.write(f"== {script} exit {r.returncode}\n{r.stdout}\n{r.stderr}\n")
print("watcher done")
