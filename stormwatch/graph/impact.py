"""Tree impact w_i from edge criticality (SPEC 5.2 step 6) and the `make impact` pipeline.

Problem: turn per-edge criticality into a per-tree impact score: how much would this tree
falling cut off emergency access.

Idea: w_i = crit(edge_i) x block_i, block_i = min(1, height_i / road_width_e): a tall tree
on a narrow road blocks it fully, a short tree on a wide road only partly. Plus
POWER_LINE_WEIGHT if a power line lies within the tree's height (it can bring it down).
Trees farther than SNAP_MAX_DIST_M from any road keep impact 0 (SPEC 4 step 3).
The census has no heights, so a missing height uses config.DEFAULT_TREE_HEIGHT_M — an
assumption, recorded per tree in `height_assumed`.

Time: O(T) for T trees plus O(T x P) point-to-line distances for P power-line vertices.
Space: O(T + E).

Run as `python -m stormwatch.graph.impact`: reads data/processed/, runs the dev ward's
max-flow, writes edge_criticality.parquet and updates impact_w in trees.parquet.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph import critical
from stormwatch.io import wards as wards_io
from stormwatch.io.projection import to_utm
from stormwatch.spatial.snap import dist_to_polyline


def power_line_near(trees: pd.DataFrame, lines: pd.DataFrame, height: np.ndarray) -> np.ndarray:
    """True where some power line passes within the tree's height of the tree."""
    near = np.zeros(len(trees), dtype=bool)
    if len(trees) == 0 or len(lines) == 0:
        return near
    tx, ty = to_utm(trees["lon"].to_numpy(), trees["lat"].to_numpy())
    for coords in lines["coords"]:
        pts = np.asarray([list(c) for c in coords], dtype=np.float64)
        if len(pts) < 2:
            continue
        seg = np.column_stack(to_utm(pts[:, 0], pts[:, 1]))
        for i in np.flatnonzero(~near):
            near[i] = dist_to_polyline(tx[i], ty[i], seg)[0] <= height[i]
    return near


def tree_impact(
    trees: pd.DataFrame, edges: pd.DataFrame, crit: np.ndarray, lines: pd.DataFrame | None = None
) -> pd.DataFrame:
    """trees with impact_w, block, height_used, height_assumed and power_line_near columns.

    crit: criticality per row of `edges`.
    """
    out = trees.copy()
    height = out["height_m"].astype(float)
    out["height_assumed"] = height.isna().to_numpy()
    h = height.fillna(config.DEFAULT_TREE_HEIGHT_M).to_numpy(np.float64)
    pos = pd.Series(np.arange(len(edges)), index=edges["edge_id"].to_numpy())
    row = pos.reindex(out["nearest_edge_id"].to_numpy()).to_numpy()
    has_edge = ~np.isnan(row)
    r = np.where(has_edge, row, 0).astype(np.int64)
    width = critical.road_width_m(edges)
    block = np.where(has_edge, np.minimum(1.0, h / width[r]), 0.0)
    c = np.where(has_edge, np.asarray(crit, dtype=np.float64)[r], 0.0)
    near_line = power_line_near(out, lines if lines is not None else pd.DataFrame(), h)
    near_road = out["near_road"].astype(bool).to_numpy()
    out["height_used"] = h
    out["block"] = block
    out["power_line_near"] = near_line
    out["impact_w"] = np.where(near_road, c * block + config.POWER_LINE_WEIGHT * near_line, 0.0)
    return out


def ward_inputs(nodes: pd.DataFrame, edges: pd.DataFrame, ward: str):
    """(homes, hospitals, population) for the named ward from data/raw + wards.parquet."""
    ward_file = wards_io.find_ward_file(config.DATA_RAW)
    polys = dict(wards_io.load_wards(ward_file)) if ward_file else {}
    key = next((k for k in polys if k.casefold() == ward.casefold()), None)
    if key is None:
        raise LookupError(f"no ward polygon named {ward!r} in data/raw/")
    homes = critical.residential_nodes(nodes, edges, polys[key])
    hospitals = np.flatnonzero(nodes["is_hospital"].to_numpy())
    table = pd.read_parquet(config.DATA_PROCESSED / "wards.parquet")
    pop = table.loc[table["ward"].str.casefold() == ward.casefold(), "population"]
    if pop.empty or not np.isfinite(pop.iloc[0]):
        raise LookupError(f"no population for ward {ward!r} in wards.parquet")
    return homes, hospitals, float(pop.iloc[0])


def main() -> int:
    p = config.DATA_PROCESSED
    try:
        nodes, edges = pd.read_parquet(p / "nodes.parquet"), pd.read_parquet(p / "edges.parquet")
        trees = pd.read_parquet(p / "trees.parquet")
    except FileNotFoundError:
        print("run `make data` first", file=sys.stderr)
        return 1
    lines_path = p / "power_lines.parquet"
    lines = pd.read_parquet(lines_path) if lines_path.exists() else pd.DataFrame()
    lines = lines[lines["coords"].map(lambda c: c is not None and len(c) >= 2)] if len(lines) else lines
    ward = config.DEV_WARD
    homes, hospitals, pop = ward_inputs(nodes, edges, ward)
    wn = critical.build_ward_network(nodes, edges, homes, hospitals, pop)
    crit, res = critical.edge_criticality(wn)
    print(f"ward {ward}: {len(homes)} residential nodes, {len(hospitals)} hospital nodes, "
          f"max flow {res.value:,.0f} veh/h of {pop:,.0f} demand, "
          f"{int((res.cut_edges < wn.n_road_edges).sum())} road edges on the min cut")
    top = critical.top_edges(crit)
    det = critical.detour_costs(nodes, edges, homes, hospitals, top)
    out = pd.DataFrame({"edge_id": edges["edge_id"], "capacity_vph": wn.net.cap[: len(edges)],
                        "flow_vph": res.flow[: len(edges)], "criticality": crit})
    out["on_min_cut"] = False
    out.loc[res.cut_edges[res.cut_edges < len(edges)], "on_min_cut"] = True
    out = out.merge(det[["edge_id", "detour_s", "homes_cut_off"]], on="edge_id", how="left")
    out.to_parquet(p / "edge_criticality.parquet", index=False)
    print(f"  wrote data/processed/edge_criticality.parquet; detour computed for {len(top)} "
          f"edges (median +{det['detour_s'].median():.1f} s)")
    trees = tree_impact(trees, edges, crit, lines)
    trees.to_parquet(p / "trees.parquet", index=False)
    print(f"  updated impact_w for {len(trees):,} trees "
          f"({trees['height_assumed'].mean():.0%} with assumed height "
          f"{config.DEFAULT_TREE_HEIGHT_M:.0f} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
