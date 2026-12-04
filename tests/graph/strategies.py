"""Hypothesis strategies and networkx references for graph tests."""

from __future__ import annotations

import networkx as nx
import numpy as np
from hypothesis import strategies as st

from stormwatch.graph.csr import CSRGraph, from_arrays


@st.composite
def digraphs(draw, max_n: int = 25, max_m: int = 80) -> CSRGraph:
    """Random directed multigraphs with self-loops, parallel edges and zero weights.

    Weights are multiples of 0.25 so path sums are exact in floating point.
    """
    n = draw(st.integers(1, max_n))
    m = draw(st.integers(0, max_m))
    node = st.integers(0, n - 1)
    edges = draw(st.lists(st.tuples(node, node, st.integers(0, 400)), min_size=m, max_size=m))
    tails = np.array([e[0] for e in edges], dtype=np.int64)
    heads = np.array([e[1] for e in edges], dtype=np.int64)
    w = np.array([e[2] / 4 for e in edges], dtype=np.float64)
    return from_arrays(n, tails, heads, w)


def to_networkx(g: CSRGraph) -> nx.DiGraph:
    """Simple DiGraph keeping the cheapest of any parallel edges (same shortest paths)."""
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n))
    tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
    for a, b, w in zip(tails, g.indices, g.weight):
        if not np.isfinite(w):
            continue
        a, b, w = int(a), int(b), float(w)
        if not G.has_edge(a, b) or G[a][b]["weight"] > w:
            G.add_edge(a, b, weight=w)
    return G


def nx_dist(G: nx.DiGraph, s: int) -> np.ndarray:
    d = np.full(G.number_of_nodes(), np.inf)
    for k, v in nx.single_source_dijkstra_path_length(G, s).items():
        d[k] = v
    return d
