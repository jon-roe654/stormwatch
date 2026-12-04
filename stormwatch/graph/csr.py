"""Compressed sparse row (CSR) directed graph (SPEC 5.1).

Problem: store a road graph so the out-edges of any node can be scanned with no pointer
chasing, as plain arrays that numba kernels can read.

Idea: sort edges by tail node. indptr[v]..indptr[v+1] is the slice of `indices` (heads)
and `weight` (travel seconds) for node v's out-edges; `edge_id` maps each CSR slot back to
the row in data/processed/edges.parquet. OSM node ids are relabelled 0..n-1 (`node_ids`
holds the original ids). Parallel edges are kept; Dijkstra simply relaxes both.

Time: build O(m log m) (one stable sort); out-edge scan O(deg v).
Space: O(n + m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CSRGraph:
    indptr: np.ndarray  # (n + 1,) int64
    indices: np.ndarray  # (m,) int64 head node of each slot
    weight: np.ndarray  # (m,) float64 travel time (s); np.inf = blocked
    edge_id: np.ndarray  # (m,) int64 original edge id per slot
    node_ids: np.ndarray  # (n,) int64 original (OSM) node id per index

    @property
    def n(self) -> int:
        return len(self.indptr) - 1

    @property
    def m(self) -> int:
        return len(self.indices)

    def neighbours(self, v: int) -> tuple[np.ndarray, np.ndarray]:
        """(heads, weights) of v's out-edges."""
        a, b = self.indptr[v], self.indptr[v + 1]
        return self.indices[a:b], self.weight[a:b]

    def index_of(self, node_ids: np.ndarray | list[int]) -> np.ndarray:
        """Map original node ids to 0..n-1 indices (KeyError if any is unknown)."""
        lookup = {int(x): i for i, x in enumerate(self.node_ids)}
        return np.array([lookup[int(x)] for x in np.atleast_1d(node_ids)], dtype=np.int64)

    def reverse(self) -> CSRGraph:
        """Graph with every edge flipped (same node labels, same edge ids)."""
        tails = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        return from_arrays(self.n, self.indices, tails, self.weight, self.edge_id, self.node_ids)

    def with_weights(self, weight: np.ndarray) -> CSRGraph:
        """Same topology, new weights (used to block edges by setting np.inf)."""
        w = np.asarray(weight, dtype=np.float64)
        if w.shape != self.weight.shape:
            raise ValueError("weight must have one entry per CSR slot")
        return CSRGraph(self.indptr, self.indices, w, self.edge_id, self.node_ids)


def from_arrays(
    n: int,
    tails: np.ndarray,
    heads: np.ndarray,
    weight: np.ndarray,
    edge_id: np.ndarray | None = None,
    node_ids: np.ndarray | None = None,
) -> CSRGraph:
    """Build a CSR graph from parallel arrays of 0-based tails, heads and weights."""
    tails = np.asarray(tails, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    weight = np.asarray(weight, dtype=np.float64)
    if not (len(tails) == len(heads) == len(weight)):
        raise ValueError("tails, heads and weight must have equal length")
    if len(tails) and (min(tails.min(), heads.min()) < 0 or max(tails.max(), heads.max()) >= n):
        raise ValueError("node index out of range")
    if np.any(weight < 0) or np.any(np.isnan(weight)):
        raise ValueError("weights must be non-negative")
    eid = np.arange(len(tails), dtype=np.int64) if edge_id is None else np.asarray(edge_id)
    order = np.argsort(tails, kind="stable")
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(tails, minlength=n), out=indptr[1:])
    ids = np.arange(n, dtype=np.int64) if node_ids is None else np.asarray(node_ids, np.int64)
    return CSRGraph(indptr, heads[order], weight[order], eid[order].astype(np.int64), ids)


def from_frames(nodes: pd.DataFrame, edges: pd.DataFrame, weight: str = "travel_s") -> CSRGraph:
    """CSR graph from the processed nodes / edges tables (OSM ids relabelled)."""
    node_ids = nodes["node_id"].to_numpy(np.int64)
    lookup = pd.Series(np.arange(len(node_ids), dtype=np.int64), index=node_ids)
    return from_arrays(
        len(node_ids),
        lookup.loc[edges["u"].to_numpy()].to_numpy(),
        lookup.loc[edges["v"].to_numpy()].to_numpy(),
        edges[weight].to_numpy(np.float64),
        edges["edge_id"].to_numpy(np.int64),
        node_ids,
    )
