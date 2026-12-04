"""Bounded many-to-many travel-time matrix (SPEC 5.1).

Problem: travel times between every pair of M candidate locations (trees' access nodes and
crew depots), M <= config.MAX_MATRIX_CANDIDATES, for the routing stage.

Idea: one Dijkstra per candidate, cut off at the storm deadline (a bounded search never
settles nodes farther than the cut-off, so far-away rows stay cheap), then read the M
candidate columns of each distance array into a dense matrix. Pairs beyond the cut-off
are np.inf: no crew could use that leg before the storm anyway.

Time: O(M (n' + m') log n') where n', m' are the nodes / edges within the cut-off.
Space: O(M^2) for the matrix, O(n + m) per search.
"""

from __future__ import annotations

import numpy as np

from stormwatch import config
from stormwatch.graph.csr import CSRGraph
from stormwatch.graph.dijkstra import dijkstra


def travel_matrix(
    g: CSRGraph,
    nodes: np.ndarray | list[int],
    cutoff: float = np.inf,
    use_numba: bool | None = None,
) -> np.ndarray:
    """M x M matrix: entry [i, j] = shortest travel time nodes[i] -> nodes[j] (inf if > cutoff)."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) > config.MAX_MATRIX_CANDIDATES:
        raise ValueError(
            f"{len(nodes)} candidates exceeds MAX_MATRIX_CANDIDATES="
            f"{config.MAX_MATRIX_CANDIDATES}; select candidates first"
        )
    out = np.full((len(nodes), len(nodes)), np.inf)
    rows: dict[int, np.ndarray] = {}  # repeated nodes (two trees, same access node) share a row
    for i, s in enumerate(nodes):
        s = int(s)
        if s not in rows:
            rows[s] = dijkstra(g, s, cutoff=cutoff, use_numba=use_numba).dist[nodes]
        out[i] = rows[s]
    return out
