"""Tree-to-road snapping (SPEC 4 step 3, SPEC 5.1).

Problem: for every tree, the nearest road edge, its distance, the position along that
edge, and the graph node a crew drives to in order to reach the tree.

Idea: sample points every config.SNAP_SAMPLE_STEP_M along each edge polyline (UTM
metres) into the k-d tree. Any edge within distance d of a tree has a sample point within
d + step/2, so a radius query of (cut-off + step/2) returns every candidate edge, and the
exact point-to-segment distance is then taken over each candidate's segments. The result
is exact for trees within the cut-off; beyond it, the nearest samples give the distance
used to flag the tree as off-road. The access node is the edge endpoint nearer the snap
point along the edge.

Time: O(S log S) to build over S samples; per tree O(log S + c * k) for c candidate edges
of k segments. Space: O(S).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.spatial.geometry import point_segment_distance
from stormwatch.spatial.kdtree import KDTree


def edge_samples(edges: pd.DataFrame, step: float):
    """(points (S, 2), owner edge row (S,), per-edge UTM polylines)."""
    xs, ys, owner, segs = [], [], [], []
    for row, coords in enumerate(edges["coords"]):
        c = np.asarray([list(p) for p in coords], dtype=float)
        ex, ey = to_utm(c[:, 0], c[:, 1])
        segs.append(np.column_stack([ex, ey]))
        for k in range(len(ex) - 1):
            seg_len = float(np.hypot(ex[k + 1] - ex[k], ey[k + 1] - ey[k]))
            n = max(1, int(np.ceil(seg_len / step)))
            t = np.arange(n + (k == len(ex) - 2)) / n
            xs.extend(ex[k] + t * (ex[k + 1] - ex[k]))
            ys.extend(ey[k] + t * (ey[k + 1] - ey[k]))
            owner.extend([row] * len(t))
    return np.column_stack([xs, ys]), np.asarray(owner, dtype=np.int64), segs


def dist_to_polyline(px: float, py: float, seg: np.ndarray) -> tuple[float, float]:
    """(distance, fraction of polyline length at the closest point)."""
    lens = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
    total = float(lens.sum())
    best_d, best_pos, run = np.inf, 0.0, 0.0
    for k in range(len(seg) - 1):
        d, t = point_segment_distance(px, py, *seg[k], *seg[k + 1])
        if d < best_d:
            best_d, best_pos = d, run + t * lens[k]
        run += lens[k]
    return best_d, (best_pos / total if total > 0 else 0.0)


def snap_to_edges(
    df: pd.DataFrame,
    edges: pd.DataFrame,
    max_dist: float = config.SNAP_MAX_DIST_M,
    step: float = config.SNAP_SAMPLE_STEP_M,
) -> pd.DataFrame:
    """Add nearest_edge_id, snap_dist_m, snap_frac (0 = edge's u end) and near_road."""
    out = df.copy()
    if len(df) == 0 or len(edges) == 0:
        out["nearest_edge_id"], out["snap_dist_m"] = -1, np.inf
        out["snap_frac"], out["near_road"] = np.nan, False
        return out
    pts, owner, segs = edge_samples(edges, step)
    tree = KDTree(pts)
    tx, ty = to_utm(df["lon"].values, df["lat"].values)
    edge_ids = edges["edge_id"].to_numpy()
    best_e = np.full(len(df), -1, dtype=np.int64)
    best_d = np.full(len(df), np.inf)
    best_f = np.full(len(df), np.nan)
    for i, (px, py) in enumerate(zip(tx, ty)):
        cand = {int(owner[j]) for j in tree.query_radius((px, py), max_dist + step / 2)}
        if not cand:  # far from every road: nearest samples are enough to report a distance
            _, j = tree.query((px, py), k=config.SNAP_CANDIDATES)
            cand = {int(owner[jj]) for jj in j}
        for r in sorted(cand):
            d, f = dist_to_polyline(px, py, segs[r])
            if d < best_d[i]:
                best_d[i], best_e[i], best_f[i] = d, edge_ids[r], f
    out["nearest_edge_id"] = best_e
    out["snap_dist_m"] = best_d
    out["snap_frac"] = best_f
    out["near_road"] = best_d <= max_dist
    return out


def access_nodes(trees: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    """OSM node id a crew drives to for each tree: the snapped edge's nearer endpoint.

    Trees with no snapped edge get -1.
    """
    by_id = edges.set_index("edge_id")[["u", "v"]]
    out = np.full(len(trees), -1, dtype=np.int64)
    ok = trees["nearest_edge_id"].to_numpy() >= 0
    if ok.any():
        uv = by_id.loc[trees.loc[ok, "nearest_edge_id"].to_numpy()]
        frac = trees.loc[ok, "snap_frac"].fillna(0.0).to_numpy()
        out[ok] = np.where(frac <= 0.5, uv["u"].to_numpy(), uv["v"].to_numpy())
    return out
