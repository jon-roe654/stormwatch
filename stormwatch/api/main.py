"""StormWatch-BLR API (SPEC 7): every algorithm behind a typed endpoint.

Run: `make api` (uvicorn stormwatch.api.main:app). The dashboard is served at /.
"""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from stormwatch import config
from stormwatch.api import views
from stormwatch.api.lab import router as lab_router
from stormwatch.api.state import STATE
from stormwatch.api.wards import router as wards_router
from stormwatch.io.projection import to_lonlat
from stormwatch.plan import baselines
from stormwatch.plan.alns import alns
from stormwatch.plan.greedy import ours_greedy
from stormwatch.plan.orienteering_ilp import solve_ilp
from stormwatch.sim.replay import evaluate
from stormwatch.strings.dedup import dedup_posterior

WEB = Path(__file__).resolve().parents[2] / "web"
app = FastAPI(title="StormWatch-BLR", version="1.0",
              description="Storm-time tree inspection planning (synthetic storms)")
app.include_router(lab_router)
app.include_router(wards_router)


class ComplaintIn(BaseModel):
    text: str
    lat: float | None = None
    lon: float | None = None


class PlanIn(BaseModel):
    crews: int = Field(config.N_CREWS, ge=1, le=12)
    storm_eta_h: float = Field(config.STORM_LEAD_S / 3600, gt=0, le=24)
    solver: str = Field("greedy", pattern="^(greedy|alns|ilp|fifo|risk|impact)$")
    time_budget_s: float = Field(config.ALNS_TIME_BUDGET_S, gt=0, le=60)


class EventIn(BaseModel):
    type: str = Field(pattern="^(forecast|fall|crew_report|priority)$")
    payload: dict = {}


@app.get("/trees")
def trees(min_risk: float = 0.0, limit: int = 5000) -> dict:
    t = STATE.tree_table
    t = t[t["p"] >= min_risk].nlargest(limit, "harm")
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
              "properties": {"id": int(r.tree_id), "p": round(r.p, 4), "w": round(r.w, 3),
                             "harm": round(r.harm, 5), "abstain": bool(r.abstain),
                             "reason": r.abstain_reason, "species": str(r.species_clean)}}
             for r in t.itertuples()]
    return {"type": "FeatureCollection", "features": feats}


@app.get("/trees/{tree_id}")
def tree(tree_id: int) -> dict:
    t = STATE.tree_table
    row = t[t["tree_id"] == tree_id]
    if row.empty:
        raise HTTPException(404, "unknown tree")
    r = row.iloc[0]
    return {"tree_id": tree_id, "species": str(r["species_clean"]), "p": float(r["p"]),
            "w": float(r["w"]), "block": float(r["block"]), "height_assumed":
            bool(r["height_assumed"]), "abstain": bool(r["abstain"]),
            "reason": r["abstain_reason"], "expert_class": None if np.isnan(r["ds_class"])
            else int(r["ds_class"])}


@app.post("/complaints")
def complaint(c: ComplaintIn) -> dict:
    gps = (c.lon, c.lat) if c.lat is not None and c.lon is not None else None
    res = STATE.resolver.resolve(c.text, gps)
    STATE.complaints.append({"text": c.text, "post": res.posterior,
                             "xy": res.location or (np.nan, np.nan)})
    cl = STATE.complaints
    d = dedup_posterior([x["text"] for x in cl], [x["post"] for x in cl],
                        np.array([x["xy"] for x in cl], dtype=float))
    return {"matched_tree": res.tree_id, "score": round(res.score, 3), "candidates":
            res.candidates, "needs_review": res.needs_review, "reason": res.reason,
            "confidence": round(res.confidence, 3),
            "dispatch_lonlat": None if res.location is None else
            [float(v[0]) for v in to_lonlat(np.array([res.location[0]]),
                                            np.array([res.location[1]]))],
            "posterior_points": _posterior_points(res.posterior),
            "streets": res.streets, "hazards": res.hazards, "cluster_id": int(d.labels[-1]),
            "cluster_size": int((d.labels == d.labels[-1]).sum())}


def _posterior_points(post: dict[int, float]) -> list[list[float]]:
    """[lat, lon, P] of the most probable trees (the dashboard's heat ring)."""
    top = sorted(post.items(), key=lambda kv: -kv[1])[: config.POSTERIOR_RING_MAX]
    t = STATE.tables["trees"].set_index("tree_id")
    return [[float(t.at[i, "lat"]), float(t.at[i, "lon"]), round(float(p), 4)]
            for i, p in top if i in t.index]


@app.post("/plan")
def plan(req: PlanIn) -> dict:
    inst = STATE.instance(req.crews, req.storm_eta_h * 3600)
    t0, gap = time.perf_counter(), None
    if req.solver == "alns":
        sol = alns(inst, budget_s=req.time_budget_s)[0]
    elif req.solver == "ilp":
        top = np.argsort(-inst.q)[: config.ILP_MAX_TREES]
        sub = inst.subset(top)
        sub.n_crews = min(req.crews, config.ILP_MAX_CREWS)
        res = solve_ilp(sub, time_limit_s=req.time_budget_s)
        from stormwatch.plan.objective import Objective
        from stormwatch.plan.routes import Solution

        routes = [[int(top[i]) for i in r] for r in res["routes"]] + [[]] * (
            req.crews - sub.n_crews)
        sol = Solution(inst, Objective(inst.q, inst.seg, inst.weight), routes)
        gap = 0.0 if res["optimal"] else None
    elif req.solver == "fifo":
        sol = baselines.fifo(inst, [c["tree"] for c in STATE.complaints if c["tree"] >= 0])
    elif req.solver == "risk":
        sol = baselines.risk_greedy(inst, inst.q)
    elif req.solver == "impact":
        sol = baselines.impact_greedy(inst)
    else:
        sol = ours_greedy(inst)
    pid = STATE.store_plan(inst, sol, req.solver, time.perf_counter() - t0, gap)
    return STATE.plan_json(pid)


@app.get("/plans/latest")
def latest_plan() -> dict:
    if not STATE.plans:
        raise HTTPException(404, "no plan yet")
    return STATE.plan_json(max(STATE.plans))


@app.get("/crew")
def crew_view() -> FileResponse:
    """Phone view for one crew: next stops, Done / Fell buttons posting to /events."""
    return FileResponse(WEB / "crew.html")


@app.get("/plan/{pid}")
def get_plan(pid: int) -> dict:
    if pid not in STATE.plans:
        raise HTTPException(404, "unknown plan")
    return STATE.plan_json(pid)


@app.post("/events")
def events(e: EventIn) -> dict:
    """forecast: {'scale': f} scales risk; fall: {'tree_id'} blocks its road;
    crew_report: {'tree_id'} marks it done; priority: {'tree_id'} (e.g. a citizen
    complaint) forces it into the plan. Each triggers a warm-started re-plan."""
    if not STATE.plans:
        raise HTTPException(400, "make a plan first")
    pid = max(STATE.plans)
    rec = STATE.plans[pid]
    inst, sol = rec["inst"], rec["sol"]
    ids = list(STATE.tables["trees"]["tree_id"])
    if e.type == "forecast":
        inst.q = inst.q * float(e.payload.get("scale", 1.2))
    elif e.type == "priority":
        i = ids.index(int(e.payload["tree_id"]))
        inst.q[i] = max(float(inst.q.max()), config.DASH_HIGH_RISK_P) * config.PRIORITY_BOOST
    elif e.type in ("fall", "crew_report"):
        tid = int(e.payload["tree_id"])
        i = ids.index(tid)
        (STATE.done if e.type == "crew_report" else STATE.fallen).add(tid)
        inst.q[i] = 0.0
        for r in sol.routes:
            if i in r:
                r.remove(i)
        if e.type == "fall":
            STATE.blocked_edges.add(int(STATE.tables["trees"].iloc[i]["nearest_edge_id"]))
    t0 = time.perf_counter()
    from stormwatch.plan.routes import Solution

    new, _ = alns(inst, budget_s=config.REPLAN_TIME_BUDGET_S,
                  init=Solution(inst, sol.obj.__class__(inst.q, inst.seg, inst.weight),
                                sol.routes))
    new_id = STATE.store_plan(inst, new, rec["solver"] + "+replan", time.perf_counter() - t0)
    return STATE.plan_json(new_id)


@app.get("/storms")
def storms() -> dict:
    return {"active": STATE.storm_id, "storms": views.storms()}


@app.post("/storm/{storm_id}")
def set_storm(storm_id: int) -> dict:
    if storm_id not in {s["storm_id"] for s in views.storms()}:
        raise HTTPException(404, "unknown storm")
    STATE.set_storm(storm_id)
    return summary()


@app.get("/summary")
def summary() -> dict:
    t = STATE.tree_table
    s = next(x for x in views.storms() if x["storm_id"] == STATE.storm_id)
    nodes = STATE.tables["nodes"]
    hosp = nodes[nodes["is_hospital"].astype(bool)]
    return {**s, "ward": config.DEV_WARD, "trees": len(t),
            "trees_total": int(STATE.tables["meta"]["near_road_total"].iloc[0]),
            "high_risk_p": config.DASH_HIGH_RISK_P, "high_risk": int((t["p"] >= config.DASH_HIGH_RISK_P).sum()),
            "expected_falls": round(float(t["p"].sum()), 1),
            "abstained": int(t["abstain"].sum()),
            "hospitals": [[float(r.lat), float(r.lon)] for r in hosp.itertuples()],
            "depot": [float(nodes.iloc[views.road_graph()[1]]["lat"]),
                      float(nodes.iloc[views.road_graph()[1]]["lon"])]}


@app.websocket("/ws/plan/{pid}")
async def ws_plan(ws: WebSocket, pid: int) -> None:
    await ws.accept()
    last = None
    while True:
        latest = max(STATE.plans) if STATE.plans else None
        if latest and latest != last:
            await ws.send_json(STATE.plan_json(latest))
            last = latest
        await asyncio.sleep(1.0)


@app.get("/export/{pid}")
def export(pid: int, format: str = "csv") -> PlainTextResponse:
    p = get_plan(pid)
    if format == "gpx":
        pts = "".join(f'<rtept lat="{s["lat"]}" lon="{s["lon"]}"><name>tree {s["tree_id"]}'
                      f"</name></rtept>" for r in p["routes"] for s in r["stops"])
        return PlainTextResponse(f'<?xml version="1.0"?><gpx version="1.1" creator="stormwatch">'
                                 f"<rte>{pts}</rte></gpx>", media_type="application/gpx+xml")
    buf = io.StringIO()
    buf.write("crew,order,tree_id,lat,lon,eta_min,p,w,marginal_gain\n")
    for r in p["routes"]:
        for k, s in enumerate(r["stops"]):
            buf.write(f'{r["crew"]},{k + 1},{s["tree_id"]},{s["lat"]},{s["lon"]},'
                      f'{s["eta_min"]},{s["p"]},{s["w"]},{s["marginal_gain"]}\n')
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")


@app.post("/replay")
def replay(crews: int = 4, lead_h: float = 6.0) -> dict:
    inst = STATE.instance(crews, lead_h * 3600)
    falls = pd.read_parquet(config.DATA_PROCESSED / "synth_falls.parquet")
    ids = STATE.tables["trees"]["tree_id"]
    fell = ids.isin(falls.loc[falls["storm_id"] == STATE.storm_id, "tree_id"]).to_numpy()
    out = {}
    for name, make in (("B0 FIFO", lambda: baselines.fifo(inst)),
                       ("B2 risk", lambda: baselines.risk_greedy(inst, inst.q)),
                       ("B3 impact", lambda: baselines.impact_greedy(inst)),
                       ("Ours-G", lambda: ours_greedy(inst))):
        out[name] = evaluate(inst, make(), np.random.default_rng(0), draws=200, fell=fell)
    return {"storm_id": STATE.storm_id, "crews": crews, "lead_h": lead_h, "planners": out}


@app.get("/abstention")
def abstention() -> list[dict]:
    t = STATE.tree_table
    q = t[t["abstain"]].nlargest(200, "p")
    why = {"RATERS": "arborists disagree on this tree's condition",
           "CONFORMAL": "model can't tell if it will fall: needs a look",
           "DQ": "census record looks wrong (size/species)"}
    return [{"tree_id": int(r.tree_id), "p": round(r.p, 4), "reason": why.get(
                 r.abstain_reason.split(",")[0], r.abstain_reason), "street":
             views.stop_details(STATE.tables["trees"].index[STATE.tables["trees"]["tree_id"]
                                == r.tree_id][0], r.p)["street"],
             "code": r.abstain_reason, "lon": r.lon, "lat": r.lat,
             "species": str(r.species_clean)} for r in q.itertuples()]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
