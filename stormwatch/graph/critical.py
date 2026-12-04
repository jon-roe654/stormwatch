"""Edge criticality from max-flow / min-cut, and exact detour costs (SPEC 5.2, I1).

Problem: score each road edge by how much access to emergency care a ward loses if that
edge is blocked by a fallen tree.

Idea:
  1. Ward network: super-source s -> each residential node of the ward (capacity = the
     ward population split evenly over those nodes); each hospital node -> super-sink t
     (capacity larger than any cut, i.e. never the bottleneck). Road edge capacity =
     lanes x a per-class flow constant (arterials carry more than residential lanes).
  2. Max-flow (Dinic or push-relabel, graph/maxflow.py).
  3. c_e = flow_e / cap_e (saturation) + 1 if e crosses the min s-t cut.
  4. For the top DETOUR_TOP_FRAC of edges by c_e, block the road (both directions) and
     rerun one multi-source Dijkstra from all hospitals on the reversed graph; the detour
     cost is the rise in population-weighted mean home -> nearest-hospital time.

Time: one max-flow (Dinic O(n^2 m)) plus k Dijkstras, O(k (n + m) log n) for k top edges.
Space: O(n + m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.csr import from_arrays
from stormwatch.graph.dijkstra import dijkstra
from stormwatch.graph.maxflow import FlowNetwork, FlowResult, Method, build_network, max_flow
from stormwatch.spatial.geometry import point_in_polygon


def _base_class(road_class: pd.Series) -> pd.Series:
    return road_class.fillna("").astype(str).str.removesuffix("_link")


def edge_lanes(edges: pd.DataFrame) -> np.ndarray:
    """OSM lanes, or the per-class default from config when the tag is missing."""
    default = _base_class(edges["road_class"]).map(config.DEFAULT_LANES)
    lanes = edges["lanes"].astype(float).fillna(default).fillna(config.DEFAULT_LANES_OTHER)
    return lanes.clip(lower=1.0).to_numpy(np.float64)


def edge_capacity(edges: pd.DataFrame) -> np.ndarray:
    """Road capacity (vehicles/hour) = lanes x per-lane flow constant of the road class."""
    per_lane = _base_class(edges["road_class"]).map(config.FLOW_PER_LANE_VPH)
    per_lane = per_lane.fillna(config.DEFAULT_FLOW_PER_LANE_VPH).to_numpy(np.float64)
    return edge_lanes(edges) * per_lane


def road_width_m(edges: pd.DataFrame) -> np.ndarray:
    """Carriageway width estimate = lanes x LANE_WIDTH_M."""
    return edge_lanes(edges) * config.LANE_WIDTH_M


def residential_nodes(nodes: pd.DataFrame, edges: pd.DataFrame, parts: list) -> np.ndarray:
    """Indices (row order of `nodes`) of nodes on residential-class roads inside the ward.

    parts: the ward's multipolygon, [[exterior, hole, ...], ...] in lon/lat.
    """
    res_edges = _base_class(edges["road_class"]).isin(config.RESIDENTIAL_CLASSES)
    ids = set(edges.loc[res_edges, "u"]).union(edges.loc[res_edges, "v"])
    out = [
        i
        for i, (nid, lon, lat) in enumerate(nodes[["node_id", "lon", "lat"]].itertuples(False))
        if nid in ids and any(point_in_polygon(lon, lat, rings) for rings in parts)
    ]
    return np.array(out, dtype=np.int64)


@dataclass(frozen=True)
class WardNetwork:
    net: FlowNetwork
    s: int
    t: int
    n_road_edges: int  # flow edges 0..n_road_edges-1 are the road edges, in `edges` order
    homes: np.ndarray  # residential node indices
    hospitals: np.ndarray  # hospital node indices


def node_index(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(tail, head) node indices of each edge, in the row order of `nodes`."""
    lookup = pd.Series(np.arange(len(nodes), dtype=np.int64), index=nodes["node_id"].to_numpy())
    return (lookup.loc[edges["u"].to_numpy()].to_numpy(),
            lookup.loc[edges["v"].to_numpy()].to_numpy())


def build_ward_network(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    homes: np.ndarray,
    hospitals: np.ndarray,
    population: float,
) -> WardNetwork:
    """Super-source/sink flow network for one ward (SPEC 5.2 steps 1-2)."""
    if len(homes) == 0 or len(hospitals) == 0:
        raise ValueError("ward needs at least one residential node and one hospital node")
    n = len(nodes)
    s, t = n, n + 1
    u, v = node_index(nodes, edges)
    cap = edge_capacity(edges)
    big = float(cap.sum() + population + 1.0)  # exceeds every s-t cut: never the bottleneck
    homes = np.asarray(homes, dtype=np.int64)
    hospitals = np.asarray(hospitals, dtype=np.int64)
    tails = np.concatenate([u, np.full(len(homes), s), hospitals])
    heads = np.concatenate([v, homes, np.full(len(hospitals), t)])
    caps = np.concatenate([cap, np.full(len(homes), population / len(homes)),
                           np.full(len(hospitals), big)])
    return WardNetwork(build_network(n + 2, tails, heads, caps), s, t, len(edges), homes,
                       hospitals)


def edge_criticality(wn: WardNetwork, method: Method = "dinic") -> tuple[np.ndarray, FlowResult]:
    """c_e = saturation + 1[e on the min cut], one value per road edge (SPEC 5.2 step 4)."""
    res = max_flow(wn.net, wn.s, wn.t, method=method)
    k = wn.n_road_edges
    cap = wn.net.cap[:k]
    sat = np.divide(res.flow[:k], cap, out=np.zeros(k), where=cap > 0)
    on_cut = np.zeros(k)
    on_cut[res.cut_edges[res.cut_edges < k]] = 1.0
    return sat + on_cut, res


def top_edges(crit: np.ndarray, frac: float = config.DETOUR_TOP_FRAC) -> np.ndarray:
    """Row indices of the top `frac` edges by criticality (at least one), highest first."""
    k = max(1, int(np.ceil(frac * len(crit))))
    return np.argsort(-crit, kind="stable")[:k]


def _twins(u: np.ndarray, v: np.ndarray) -> dict[tuple[int, int], list[int]]:
    out: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(zip(u.tolist(), v.tolist())):
        out.setdefault((min(a, b), max(a, b)), []).append(i)
    return out


def detour_costs(
    nodes: pd.DataFrame, edges: pd.DataFrame, homes: np.ndarray, hospitals: np.ndarray,
    rows: np.ndarray,
) -> pd.DataFrame:
    """Exact rise in mean home -> nearest-hospital travel time when each edge is blocked.

    Blocking edge (u, v) also blocks every edge between the same two nodes (the other
    direction and parallel edges): a fallen tree closes the whole road. Returns one row per
    entry of `rows`: base_s and blocked_s (mean over homes that still reach a hospital, so
    the two are comparable), detour_s = blocked_s - base_s >= 0, and homes_cut_off (homes
    that lose every route to a hospital).
    """
    n = len(nodes)
    u, v = node_index(nodes, edges)
    # Reverse graph + virtual node n -> every hospital: one search gives each node's time
    # to its nearest hospital.
    hospitals = np.asarray(hospitals, dtype=np.int64)
    tails = np.concatenate([v, np.full(len(hospitals), n)])
    heads = np.concatenate([u, hospitals])
    w = np.concatenate([edges["travel_s"].to_numpy(np.float64), np.zeros(len(hospitals))])
    g = from_arrays(n + 1, tails, heads, w)
    slot = np.empty(g.m, dtype=np.int64)
    slot[g.edge_id] = np.arange(g.m)
    base = dijkstra(g, n).dist[homes]
    twins = _twins(u, v)
    out = []
    for r in np.asarray(rows, dtype=np.int64):
        wt = g.weight.copy()
        wt[slot[twins[(min(u[r], v[r]), max(u[r], v[r]))]]] = np.inf
        d = dijkstra(g.with_weights(wt), n).dist[homes]
        ok = np.isfinite(d)  # blocking never shortens a path, so ok implies base finite
        b0 = float(base[ok].mean()) if ok.any() else np.nan
        b1 = float(d[ok].mean()) if ok.any() else np.nan
        out.append({"edge_id": int(edges["edge_id"].iloc[r]), "base_s": b0,
                    "blocked_s": b1, "detour_s": b1 - b0,
                    "homes_cut_off": int((np.isfinite(base) & ~ok).sum())})
    return pd.DataFrame(out, columns=["edge_id", "base_s", "blocked_s", "detour_s",
                                      "homes_cut_off"])
