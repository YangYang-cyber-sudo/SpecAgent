"""Package GENERAL_AGENT_BASELINE_V1 results."""
from __future__ import annotations

import hashlib
import pathlib
import zipfile

BASE = pathlib.Path(r"C:\Yang\光谱\GENERAL_AGENT_BASELINE_V1")
OUT = BASE / "outputs"


def main() -> None:
    z = BASE / "GENERAL_AGENT_BASELINE_V1_RESULTS.zip"
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for name in ("GeneralAgent_PerFold.csv", "GeneralAgent_Summary.csv", "RUN_INFO.json", "README.md"):
            p = OUT / name
            if p.exists():
                f.write(p, name)
        for sub in ("predictions", "transcripts", "code"):
            d = OUT / sub
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.is_file():
                        f.write(p, p.relative_to(OUT).as_posix())
        man = []
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and "GeneralAgent" in p.name:
                man.append(f"{p.relative_to(OUT).as_posix()},{hashlib.sha256(p.read_bytes()).hexdigest().upper()}")
        f.writestr("SHA256_MANIFEST.csv", "path,sha256\n" + "\n".join(man) + "\n")
    print("zip", z, z.stat().st_size)
    print("sha", hashlib.sha256(z.read_bytes()).hexdigest().upper())


if __name__ == "__main__":
    main()
