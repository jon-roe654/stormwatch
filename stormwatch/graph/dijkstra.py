"""Dijkstra's algorithm, two versions (SPEC 5.1).

Problem: shortest travel times from one source node on a road graph with non-negative
edge weights (optionally stopping at a target or a distance cut-off).

Idea:
  * dijkstra(): binary heap with lazy deletion (graph/_kernel.py), compiled with numba
    when config.USE_NUMBA is True; the same source runs as plain Python otherwise.
  * dijkstra_pairing(): pairing heap with true decrease-key (heaps/pairing_heap.py),
    so each node is in the heap at most once.
Both settle nodes in non-decreasing distance order; a node's label is final when settled.

Time: binary / lazy O((n + m) log n); pairing O(m + n log n) amortised with o(log n)
decrease-key. Space: O(n + m) and O(n) heap respectively.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stormwatch import config
from stormwatch.graph import _kernel
from stormwatch.graph.csr import CSRGraph
from stormwatch.heaps.pairing_heap import PairingHeap

_jitted = None


@dataclass(frozen=True)
class SearchResult:
    dist: np.ndarray  # (n,) shortest distance from source; inf if unreached / not settled
    pred: np.ndarray  # (n,) CSR slot of the last edge on the path; -1 for source / unreached
    settled: int  # nodes settled (the work measure used in benchmarks)


def search_fn(use_numba: bool | None = None):
    """The search kernel: numba-compiled or plain Python."""
    global _jitted
    if not (config.USE_NUMBA if use_numba is None else use_numba):
        return _kernel.search
    if _jitted is None:
        from numba import njit

        _jitted = njit(cache=True)(_kernel.search)
    return _jitted


def _check(g: CSRGraph, *nodes: int) -> None:
    for v in nodes:
        if not 0 <= v < g.n:
            raise IndexError(f"node {v} out of range 0..{g.n - 1}")


def dijkstra(
    g: CSRGraph,
    source: int,
    target: int = -1,
    cutoff: float = np.inf,
    use_numba: bool | None = None,
) -> SearchResult:
    """Binary-heap (lazy deletion) Dijkstra from `source`; target < 0 searches everything."""
    _check(g, source, *([target] if target >= 0 else []))
    lm = np.empty((0, g.n), dtype=np.float64)
    with np.errstate(invalid="ignore"):  # inf - inf in plain-Python mode is expected
        dist, pred, settled = search_fn(use_numba)(
            g.indptr, g.indices, g.weight, np.int64(source), np.int64(target), float(cutoff), lm, lm
        )
    return SearchResult(dist, pred, int(settled))


def dijkstra_pairing(
    g: CSRGraph, source: int, target: int = -1, cutoff: float = np.inf
) -> SearchResult:
    """Pairing-heap Dijkstra with decrease-key (pure Python)."""
    _check(g, source, *([target] if target >= 0 else []))
    indptr, indices, weight = g.indptr.tolist(), g.indices.tolist(), g.weight.tolist()
    dist = [np.inf] * g.n
    pred = [-1] * g.n
    done = [False] * g.n
    heap = PairingHeap(g.n)
    dist[source] = 0.0
    heap.push(source, 0.0)
    settled = 0
    while len(heap):
        v, dv = heap.pop()
        if dv > cutoff:
            dist[v], pred[v] = np.inf, -1
            break
        done[v] = True
        settled += 1
        if v == target:
            break
        for s in range(indptr[v], indptr[v + 1]):
            u, nd = indices[s], dv + weight[s]
            if done[u] or nd >= dist[u]:
                continue
            dist[u], pred[u] = nd, s
            if u in heap:
                heap.decrease_key(u, nd)
            else:
                heap.push(u, nd)
    d = np.where(done, dist, np.inf)
    p = np.where(done, pred, -1).astype(np.int64)
    return SearchResult(d, p, settled)


def path_edges(g: CSRGraph, res: SearchResult, source: int, target: int) -> list[int]:
    """Original edge ids along the shortest source -> target path ([] if unreachable)."""
    if not np.isfinite(res.dist[target]):
        return []
    tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
    out = []
    v = target
    while v != source:
        s = res.pred[v]
        out.append(int(g.edge_id[s]))
        v = int(tails[s])
    return out[::-1]


def path_nodes(g: CSRGraph, res: SearchResult, source: int, target: int) -> list[int]:
    """Node indices along the shortest source -> target path ([] if unreachable)."""
    if not np.isfinite(res.dist[target]):
        return []
    tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
    out = [target]
    while out[-1] != source:
        out.append(int(tails[res.pred[out[-1]]]))
    return out[::-1]
