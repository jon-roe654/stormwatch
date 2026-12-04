"""A* with landmarks and the triangle inequality, "ALT" (SPEC 5.1; Goldberg & Harrelson 2005).

Problem: fast point-to-point shortest paths on a road graph that is queried many times.

Idea: precompute exact distances to and from a few landmarks L. By the triangle
inequality, for any v and target t on a directed graph
    d(v,t) >= d(L,t) - d(L,v)   and   d(v,t) >= d(v,L) - d(t,L),
so h(v) = max over L of those bounds (and 0) never overestimates (admissible) and is
consistent, letting A* settle far fewer nodes than Dijkstra while staying exact.
Landmarks are chosen by farthest-point selection: start from the node farthest from a
seeded random node, then repeatedly add the node whose distance to its nearest chosen
landmark is largest. (SPEC 5.1 writes the undirected form |d(L,t) - d(L,v)|; one-way
streets make the directed pair above the correct version.)

Blocking an edge (setting its weight to inf) can only increase true distances, so bounds
computed on the original graph stay admissible after a tree falls (needed by SPEC 5.8).

Time: preprocessing 2L full Dijkstra runs, O(L (n + m) log n); query same worst case as
Dijkstra plus O(L) per heuristic evaluation. Space: O(L n) for the distance tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stormwatch import config
from stormwatch.graph.csr import CSRGraph
from stormwatch.graph.dijkstra import SearchResult, dijkstra, search_fn


@dataclass(frozen=True)
class Landmarks:
    nodes: np.ndarray  # (L,) landmark node indices
    fwd: np.ndarray  # (L, n) d(L, v)
    bwd: np.ndarray  # (L, n) d(v, L)


def select_landmarks(
    g: CSRGraph, k: int = config.N_LANDMARKS, seed: int = config.LANDMARK_SEED
) -> Landmarks:
    """k landmarks by farthest-point selection (fewer if the graph runs out of nodes)."""
    if g.n == 0 or k <= 0:
        empty = np.empty((0, g.n))
        return Landmarks(np.empty(0, dtype=np.int64), empty, empty)
    rev = g.reverse()
    rng = np.random.default_rng(seed)
    start = int(rng.integers(g.n))
    d0 = dijkstra(g, start).dist
    finite = np.isfinite(d0)
    first = int(np.argmax(np.where(finite, d0, -1.0)))
    chosen: list[int] = []
    fwd: list[np.ndarray] = []
    bwd: list[np.ndarray] = []
    nearest = np.full(g.n, np.inf)  # distance from v to its nearest chosen landmark
    nxt = first
    while len(chosen) < k:
        chosen.append(nxt)
        f = dijkstra(g, nxt).dist
        b = dijkstra(rev, nxt).dist
        fwd.append(f)
        bwd.append(b)
        # symmetric distance so one-way streets do not bias the spread
        sym = np.minimum(f, b)
        nearest = np.minimum(nearest, sym)
        score = np.where(np.isfinite(nearest), nearest, -1.0)
        score[chosen] = -1.0
        best = int(np.argmax(score))
        if score[best] <= 0.0:
            break  # every remaining node coincides with a landmark or is unreachable
        nxt = best
    return Landmarks(np.array(chosen, dtype=np.int64), np.vstack(fwd), np.vstack(bwd))


def heuristic(lm: Landmarks, v: int, t: int) -> float:
    """ALT lower bound on d(v, t) (same rule as the search kernel)."""
    with np.errstate(invalid="ignore"):
        a = lm.fwd[:, t] - lm.fwd[:, v]
        b = lm.bwd[:, v] - lm.bwd[:, t]
    vals = np.concatenate([a, b, [0.0]])
    return float(np.max(vals[~np.isnan(vals)]))


def astar(
    g: CSRGraph,
    source: int,
    target: int,
    lm: Landmarks,
    cutoff: float = np.inf,
    use_numba: bool | None = None,
) -> SearchResult:
    """Exact source -> target shortest path guided by landmark bounds."""
    for v in (source, target):
        if not 0 <= v < g.n:
            raise IndexError(f"node {v} out of range 0..{g.n - 1}")
    if lm.fwd.shape[1:] != (g.n,):
        raise ValueError("landmark tables do not match this graph")
    with np.errstate(invalid="ignore"):  # inf - inf in plain-Python mode is expected
        dist, pred, settled = search_fn(use_numba)(
            g.indptr, g.indices, g.weight, np.int64(source), np.int64(target), float(cutoff),
            np.ascontiguousarray(lm.fwd), np.ascontiguousarray(lm.bwd),
        )
    return SearchResult(dist, pred, int(settled))
