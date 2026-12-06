"""Ward picker: list Bengaluru's wards, build one on demand, switch the API to it.

Problem: the pipeline (roads, census trees, min-cut impact, storms, risk model) runs for
one ward at a time; the dashboard should cover any ward.

Idea: each ward's processed data lives in its own folder (config.ward_dir). Building a
ward runs the normal pipeline steps as subprocesses with STORMWATCH_WARD set, in a
background thread, one build at a time. Switching points config.DATA_PROCESSED at the
ward's folder and clears every in-process cache that holds ward data.

Time: a build is minutes (OSM download + model fit); a switch is O(1) plus the lazy
reload on the next request. Space: one folder of parquet files per built ward.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pandas as pd
from fastapi import APIRouter, HTTPException

from stormwatch import config
from stormwatch.api import lab, views
from stormwatch.api.state import STATE
from stormwatch.plan import ward as ward_mod

router = APIRouter(prefix="/wards", tags=["ward picker"])
STEPS = (("Downloading roads and census trees", "stormwatch.io.build_data"),
         ("Computing road criticality (min-cut)", "stormwatch.graph.impact"),
         ("Generating synthetic complaints", "stormwatch.io.synth_complaints"),
         ("Generating synthetic storms", "stormwatch.io.synth_storms"),
         ("Training the fall-risk model", "stormwatch.risk.pipeline"))
READY_FILE = "synth_risk.parquet"  # the last step's output: present = ward is built
JOBS: dict[str, dict] = {}
_lock = threading.Lock()


def ward_table() -> pd.DataFrame:
    return pd.read_parquet(config.ward_dir(config.DEFAULT_WARD) / "wards.parquet")


def is_built(name: str) -> bool:
    return (config.ward_dir(name) / READY_FILE).exists()


@router.get("")
def list_wards() -> dict:
    w = ward_table().sort_values("ward")
    return {"active": config.DEV_WARD, "wards": [
        {"name": r.ward, "population": None if pd.isna(r.population) else int(r.population),
         "area_km2": round(float(r.area_km2), 2), "built": is_built(r.ward),
         "status": JOBS.get(r.ward, {}).get("state")} for r in w.itertuples()]}


def _run(name: str) -> None:
    job = JOBS[name]
    env = {**os.environ, "STORMWATCH_WARD": name, "PYTHONIOENCODING": "utf-8"}
    config.ward_dir(name).mkdir(parents=True, exist_ok=True)
    for k, (label, module) in enumerate(STEPS):
        job.update(step=k + 1, label=label)
        p = subprocess.run([sys.executable, "-m", module], check=False, env=env, cwd=config.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        job["log"] = (p.stdout + p.stderr)[-1500:]
        if p.returncode != 0:
            job["state"] = "failed"
            return
    job["state"] = "ready"


@router.post("/{name}/build")
def build(name: str) -> dict:
    if name not in set(ward_table()["ward"]):
        raise HTTPException(404, "unknown ward")
    with _lock:
        if any(j["state"] == "building" for j in JOBS.values()):
            raise HTTPException(409, "another ward is building; try again when it finishes")
        JOBS[name] = {"state": "building", "step": 0, "steps": len(STEPS), "label": "starting"}
    threading.Thread(target=_run, args=(name,), daemon=True).start()
    return JOBS[name]


@router.get("/{name}/status")
def status(name: str) -> dict:
    if is_built(name) and JOBS.get(name, {}).get("state") != "building":
        return {"state": "ready"}
    return JOBS.get(name, {"state": "not built"})


@router.post("/{name}/activate")
def activate(name: str) -> dict:
    if not is_built(name):
        raise HTTPException(409, "ward not built yet")
    config.DEV_WARD, config.DATA_PROCESSED = name, config.ward_dir(name)
    ward_mod.ward_tables.cache_clear()
    ward_mod._base.cache_clear()
    views.road_graph.cache_clear()
    lab._cache.clear()
    for prop in ("tables", "resolver", "tree_table"):
        STATE.__dict__.pop(prop, None)
    STATE.set_storm(0)
    return {"active": name}
