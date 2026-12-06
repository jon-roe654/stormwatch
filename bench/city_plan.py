"""City-scale planning on real ward graphs (Phase 3a): per-ward and end-to-end plan time.

Problem: E10 measures scaling on SYNTHETIC grids; a city run means planning every built ward
(real OSM drive network + real census trees; storm probabilities are the synth_ storms).
Idea: each ward has its own processed folder and the config binds one ward per process, so
every ward is planned in its own below-normal-priority subprocess (STORMWATCH_WARD set),
config.CITY_PLAN_WORKERS at a time (multiprocessing across wards, kept small so a laptop
stays usable). Each worker builds the instance and runs lazy greedy (Ours-G).
End-to-end city time = wall clock of the whole run.
Time: sum over wards of (instance build + greedy) / workers. Space: one ward at a time per
worker. Writes bench/results/city_plan.csv and report/figures/city_plan.png.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from stormwatch import config

LOW_PRIORITY = 0x00004000 if os.name == "nt" else 0
RESULTS = config.ROOT / "bench" / "results" / "city_plan.csv"
FIGURE = config.ROOT / "report" / "figures" / "city_plan.png"


def worker() -> None:
    """Plan the ward named by STORMWATCH_WARD and print one JSON line."""
    from stormwatch.plan.greedy import ours_greedy
    from stormwatch.plan.ward import ward_instance, ward_tables
    from stormwatch.risk.pipeline import load_risk

    t0 = time.perf_counter()
    t = ward_tables()
    storm = int(load_risk()["storm_id"].max())  # the last (most recent) synth_ storm
    inst = ward_instance(storm)
    t1 = time.perf_counter()
    sol = ours_greedy(inst)
    t2 = time.perf_counter()
    print(json.dumps({"ward": config.DEV_WARD, "nodes": len(t["nodes"]),
                      "edges": len(t["edges"]), "candidates": inst.n,
                      "near_road_trees": int(t["meta"]["near_road_total"][0]),
                      "storm_id": storm, "build_s": t1 - t0, "plan_s": t2 - t1,
                      "stops": sum(len(r) for r in sol.routes), "value": float(sol.value)}))


def built_wards() -> list[str]:
    names = pd.read_parquet(config.DATA_PROCESSED / "wards.parquet")["ward"].tolist()
    return [n for n in names if (config.ward_dir(n) / "synth_risk.parquet").exists()]


def run_one(name: str) -> dict:
    env = {**os.environ, "STORMWATCH_WARD": name, "PYTHONIOENCODING": "utf-8"}
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, __file__, "--worker"], env=env, cwd=config.ROOT,
                       capture_output=True, text=True, check=True, creationflags=LOW_PRIORITY)
    row = json.loads(p.stdout.strip().splitlines()[-1])
    row["process_s"] = time.perf_counter() - t0
    return row


def plot(df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3))
    d = df.sort_values("candidates")
    ax.barh(d["ward"], d["build_s"], label="instance build")
    ax.barh(d["ward"], d["plan_s"], left=d["build_s"], label="greedy plan")
    ax.set_xlabel("seconds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)


def main() -> int:
    wards = built_wards()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(config.CITY_PLAN_WORKERS) as ex:
        rows = list(ex.map(run_one, wards))
    wall = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    df["city_wall_s"] = wall
    df["workers"] = config.CITY_PLAN_WORKERS
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS, index=False)
    plot(df)
    print(df[["ward", "candidates", "build_s", "plan_s"]].to_string(index=False))
    print(f"{len(df)} wards planned end to end in {wall:.1f} s "
          f"({config.CITY_PLAN_WORKERS} workers)")
    return 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        sys.exit(main())
