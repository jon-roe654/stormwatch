"""Planning instance: candidate trees, harm terms, travel matrix, crews (SPEC 5.5-5.6).

Problem: bundle everything a planner needs into plain arrays.

Idea: candidate i has q_i = p_i * block_i, a road segment seg(i) (its snapped edge,
relabelled 0..S-1) with weight W_j = W_FLOOR + criticality c_e (SPEC 5.2), and an access
node. Matrix index 0 is the crew depot (the graph node nearest a real fire station), index
i + 1 is candidate i; travel[a, b] in seconds from the bounded Dijkstra matrix
(graph/matrix.py). Every crew leaves the depot at time 0 and must finish its last
inspection by the deadline tau.

Time: O(M) Dijkstra runs for M = n + 1 matrix nodes. Space: O(M^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.graph.csr import from_frames
from stormwatch.graph.matrix import travel_matrix
from stormwatch.io.projection import to_utm
from stormwatch.spatial.kdtree import KDTree


@dataclass
class Instance:
    tree_ids: np.ndarray  # (n,)
    q: np.ndarray  # (n,) P(fall and block)
    seg: np.ndarray  # (n,) segment index 0..S-1
    weight: np.ndarray  # (S,) segment weights W_j
    travel: np.ndarray  # (n + 1, n + 1) seconds, index 0 = depot
    n_crews: int = config.N_CREWS
    deadline: float = config.STORM_LEAD_S
    service: float = config.SERVICE_S

    @property
    def n(self) -> int:
        return len(self.q)

    def subset(self, idx: np.ndarray) -> Instance:
        """Instance restricted to candidates idx (depot kept)."""
        idx = np.asarray(idx, dtype=np.int64)
        m = np.concatenate([[0], idx + 1])
        segs, seg = np.unique(self.seg[idx], return_inverse=True)
        return Instance(self.tree_ids[idx], self.q[idx], seg, self.weight[segs],
                        self.travel[np.ix_(m, m)], self.n_crews, self.deadline, self.service)


def depot_node(nodes: pd.DataFrame, pois: pd.DataFrame) -> int:
    """Index (row of nodes) of the graph node nearest the closest fire station."""
    kd = KDTree(np.column_stack(to_utm(nodes["lon"].to_numpy(), nodes["lat"].to_numpy())))
    fs = pois[pois["kind"] == "fire_station"]
    if fs.empty:
        cx, cy = to_utm(np.array([nodes["lon"].mean()]), np.array([nodes["lat"].mean()]))
        return int(kd.query((cx[0], cy[0]), 1)[1][0])
    fx, fy = to_utm(fs["lon"].to_numpy(), fs["lat"].to_numpy())
    best = min((kd.query((x, y), 1) for x, y in zip(fx, fy)), key=lambda r: r[0][0])
    return int(best[1][0])


def build_instance(
    trees: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    p: np.ndarray,
    crit: pd.DataFrame,
    pois: pd.DataFrame,
    n_crews: int = config.N_CREWS,
    deadline: float = config.STORM_LEAD_S,
    seg_weight: np.ndarray | None = None,
) -> Instance:
    """Instance over all rows of `trees` (p: storm fall probability per row; crit: the
    edge_criticality table). seg_weight overrides W per row of `edges` (E4 ablation)."""
    g = from_frames(nodes, edges)
    access = g.index_of(trees["access_node"].to_numpy())
    depot = depot_node(nodes, pois)
    mat = travel_matrix(g, np.concatenate([[depot], access]), cutoff=deadline)
    eid = trees["nearest_edge_id"].to_numpy()
    segs, seg = np.unique(eid, return_inverse=True)
    if seg_weight is None:
        c = crit.set_index("edge_id")["criticality"].reindex(segs).fillna(0.0).to_numpy()
        w = config.W_FLOOR + c
    else:
        w = pd.Series(seg_weight, index=edges["edge_id"].to_numpy()).reindex(segs).fillna(0.0)
        w = w.to_numpy()
    q = np.asarray(p, dtype=float) * trees["block"].astype(float).fillna(0.0).to_numpy()
    q = np.where(trees["near_road"].astype(bool).to_numpy(), q, 0.0)
    return Instance(trees["tree_id"].to_numpy(), q, seg, w, mat, n_crews, deadline)
