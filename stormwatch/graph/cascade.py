"""Cascade update after a tree falls: decremental shortest paths (SPEC 5.8, I8).

Problem: an edge becomes impassable (travel time -> inf). Update every node's distance to
its nearest hospital without recomputing everything.

Idea (Ramalingam-Reps style): keep the shortest-path tree of a multi-source search from
all hospitals on the reversed graph. Only nodes whose tree path used the blocked edge can
get worse: the subtree hanging below it. Mark that subtree "affected", reset their
distances to inf, seed each affected node with its best edge from an unaffected neighbour,
and run Dijkstra restricted to the affected set. Unaffected nodes keep exact labels because
removing an edge never shortens a path.

Time: O(|A| + |E(A)|) log |A| for affected set A, versus O((n + m) log n) from scratch.
Space: O(n + m).
"""

from __future__ import annotations

import numpy as np

from stormwatch.graph.csr import CSRGraph
from stormwatch.graph.dijkstra import dijkstra
from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap


class HospitalAccess:
    """Distance from every node to the nearest hospital, maintained under edge blocking."""

    def __init__(self, g: CSRGraph, hospitals: np.ndarray) -> None:
        n = g.n
        tails = np.repeat(np.arange(n), np.diff(g.indptr))
        # reversed graph + virtual source n -> each hospital (weight 0)
        from stormwatch.graph.csr import from_arrays

        hosp = np.asarray(hospitals, dtype=np.int64)
        self.rg = from_arrays(n + 1, np.concatenate([g.indices, np.full(len(hosp), n)]),
                              np.concatenate([tails, hosp]),
                              np.concatenate([g.weight, np.zeros(len(hosp))]),
                              np.concatenate([g.edge_id, np.full(len(hosp), -1)]))
        res = dijkstra(self.rg, n)
        self.dist, self.pred = res.dist.copy(), res.pred.copy()
        self.weight = self.rg.weight.copy()
        self.n = n
        self._tails = np.repeat(np.arange(n + 1), np.diff(self.rg.indptr))

    def block_edges(self, edge_ids) -> int:
        """Block original edges; returns the number of affected nodes recomputed."""
        slots = np.flatnonzero(np.isin(self.rg.edge_id, list(edge_ids)))
        self.weight[slots] = np.inf
        bad = set(slots.tolist())
        children: dict[int, list[int]] = {}
        for v in range(self.n + 1):
            if self.pred[v] >= 0:
                children.setdefault(int(self._tails[self.pred[v]]), []).append(v)
        affected, stack = set(), [int(self.rg.indices[s]) for s in slots
                                  if self.pred[self.rg.indices[s]] == s]
        while stack:
            v = stack.pop()
            if v not in affected:
                affected.add(v)
                stack.extend(children.get(v, []))
        for v in affected:
            self.dist[v], self.pred[v] = np.inf, -1
        for s in range(self.rg.m):
            h = int(self.rg.indices[s])
            if h in affected and s not in bad:
                u = int(self._tails[s])
                if u not in affected and self.dist[u] + self.weight[s] < self.dist[h]:
                    self.dist[h], self.pred[h] = self.dist[u] + self.weight[s], s
        heap = IndexedBinaryHeap(self.n + 1)
        for v in affected:
            if np.isfinite(self.dist[v]):
                heap.push(v, float(self.dist[v]))
        while len(heap):
            u, d = heap.pop()
            for s in range(self.rg.indptr[u], self.rg.indptr[u + 1]):
                v = int(self.rg.indices[s])
                nd = d + self.weight[s]
                if v in affected and nd < self.dist[v]:
                    self.dist[v], self.pred[v] = nd, s
                    if v in heap:
                        heap.change_key(v, float(nd))
                    else:
                        heap.push(v, float(nd))
        return len(affected)

    def access(self) -> np.ndarray:
        """(n,) seconds to the nearest hospital (inf if cut off)."""
        return self.dist[: self.n]
