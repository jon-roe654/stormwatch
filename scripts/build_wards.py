"""Build several wards' processed data one after another, at low CPU priority.

Problem: city-scale runs need roads, census trees, criticality, storms and the risk
model for many wards; the dashboard's picker builds one at a time on demand.
Idea: run the same pipeline steps as the ward picker (stormwatch/api/wards.py) for each
named ward in sequence, as below-normal-priority subprocesses so the machine stays usable;
already-built wards are skipped. Time: minutes per ward (OSM download + model fit).
Space: one data/wards/<slug>/ folder per ward.

Usage: python scripts/build_wards.py "Ward A" "Ward B" ...
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from stormwatch import config
from stormwatch.api.wards import READY_FILE, STEPS

LOW_PRIORITY = 0x00004000 if os.name == "nt" else 0  # BELOW_NORMAL_PRIORITY_CLASS


def build(name: str) -> bool:
    if (config.ward_dir(name) / READY_FILE).exists():
        print(f"{name}: already built")
        return True
    config.ward_dir(name).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "STORMWATCH_WARD": name, "PYTHONIOENCODING": "utf-8"}
    t0 = time.perf_counter()
    for label, module in STEPS:
        p = subprocess.run([sys.executable, "-m", module], env=env, cwd=config.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           check=False, creationflags=LOW_PRIORITY)
        if p.returncode != 0:
            print(f"{name}: FAILED at '{label}'\n{(p.stdout + p.stderr)[-800:]}", flush=True)
            return False
    print(f"{name}: built in {time.perf_counter() - t0:.0f} s", flush=True)
    return True


if __name__ == "__main__":
    ok = []
    for n in sys.argv[1:]:
        done = build(n)
        for _ in range(config.WARD_BUILD_RETRIES):
            if done:
                break
            # Overpass rate-limits bursts of downloads; wait for it to reset, then retry.
            print(f"{n}: cooling down {config.WARD_BUILD_COOLDOWN_S:.0f} s", flush=True)
            time.sleep(config.WARD_BUILD_COOLDOWN_S)
            done = build(n)
        ok.append(done)
    raise SystemExit(0 if all(ok) else 1)
