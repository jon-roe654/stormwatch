"""Operator-facing views of a plan: road-following routes, work-order text, storm KPIs.

Problem: a plan is a list of tree indices; a crew needs the streets to drive, the address
of each stop and a one-line reason, and the control room needs storm-level numbers.

Idea: each route leg (depot -> stop 1 -> stop 2 ...) is a target-stopped Dijkstra on the
ward road graph (graph/dijkstra.py, by hand); the path's edge geometries are chained into
one polyline. Reasons come from the stop's own terms: fall probability, the road it
would block (name, class) and that road's min-cut criticality / detour (graph/critical.py).

Time: one Dijkstra per leg, O(L (m + n) log n) for L legs. Space: O(n + m).
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.csr import CSRGraph, from_frames
from stormwatch.graph.dijkstra import dijkstra, path_edges
from stormwatch.plan.instance import depot_node
from stormwatch.plan.objective import exact_harm
from stormwatch.plan.ward import ward_tables


@lru_cache(maxsize=1)
def road_graph() -> tuple[CSRGraph, int, dict[int, np.ndarray], pd.DataFrame]:
    """Ward graph, depot node index, edge id -> (k, 2) lon/lat geometry, edge info."""
    t = ward_tables()
    g = from_frames(t["nodes"], t["edges"])
    depot = depot_node(t["nodes"], t["pois"])
    geom = {int(e): np.vstack(c) for e, c in zip(t["edges"]["edge_id"], t["edges"]["coords"])}
    info = t["edges"].merge(t["edge_criticality"], on="edge_id").set_index("edge_id")
    return g, depot, geom, info


def _leg(g: CSRGraph, geom: dict, a: int, b: int, xy: np.ndarray) -> list[list[float]]:
    """[lat, lon] polyline along the shortest road path from node a to node b."""
    if a == b:
        return []
    res = dijkstra(g, a, b)
    out: list[list[float]] = []
    for e in path_edges(g, res, a, b):
        c = geom.get(e)
        if c is None or len(c) == 0:
            continue
        if out:  # orient each edge so it continues from where the last one ended
            last = np.array(out[-1][::-1])
            if np.abs(c[-1] - last).sum() < np.abs(c[0] - last).sum():
                c = c[::-1]
        elif np.abs(c[-1] - xy[a]).sum() < np.abs(c[0] - xy[a]).sum():
            c = c[::-1]
        out += [[float(y), float(x)] for x, y in c]
    return out


def route_path(stops: list[int]) -> list[list[float]]:
    """Polyline for one crew: depot, then the access node of each stop (tree row index)."""
    t = ward_tables()
    g, depot, geom, _ = road_graph()
    xy = t["nodes"][["lon", "lat"]].to_numpy()
    nodes = [depot] + list(g.index_of(t["trees"]["access_node"].to_numpy()[stops]))
    path: list[list[float]] = []
    for a, b in itertools.pairwise(nodes):
        path += _leg(g, geom, int(a), int(b), xy)
    return path


def stop_details(i: int, q: float) -> dict:
    """Address and plain-English reason for inspecting tree row i."""
    t = ward_tables()["trees"]
    _, _, _, info = road_graph()
    row = t.iloc[i]
    e = info.loc[int(row["nearest_edge_id"])]
    street = e["name"] if isinstance(e["name"], str) and e["name"] else f"unnamed {e['road_class']} road"
    why = [f"{100 * q:.1f}% chance it falls and blocks the road"]
    if bool(e["on_min_cut"]):
        why.append("road is a bottleneck (on the ward min-cut)")
    detour, homes = np.nan_to_num(float(e["detour_s"])), np.nan_to_num(float(e["homes_cut_off"]))
    if detour > config.DETOUR_NOTE_S:
        why.append(f"a fall forces a {detour / 60:.0f} min detour")
    if homes > 0:
        why.append(f"{int(homes)} homes cut off if blocked")
    if bool(row.get("power_line_near", False)):
        why.append("power line nearby")
    return {"street": street, "road_class": str(e["road_class"]), "why": "; ".join(why)}


def coverage(q: np.ndarray, seg: np.ndarray, weight: np.ndarray, picked: list[int]) -> float:
    """Share of expected road-blocking harm removed by inspecting `picked`."""
    base = exact_harm(q, seg, weight, [])
    return 0.0 if base <= 0 else 1 - exact_harm(q, seg, weight, picked) / base


def storms() -> list[dict]:
    """One summary row per SYNTHETIC storm: peak gust, total rain, recorded falls."""
    p = config.DATA_PROCESSED
    w = pd.read_parquet(p / "synth_storm_weather.parquet")
    falls = pd.read_parquet(p / "synth_falls.parquet")
    ward = set(ward_tables()["trees"]["tree_id"])
    out = []
    for sid, g in w.groupby("storm_id"):
        f = falls[(falls["storm_id"] == sid) & falls["tree_id"].isin(ward)]
        out.append({"storm_id": int(sid), "peak_gust_kmh": round(3.6 * g["gust_ms"].max()),
                    "rain_mm": round(float(g["rain_mm"].sum())), "hours": len(g),
                    "ward_falls": len(f)})
    return out
