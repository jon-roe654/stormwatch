import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.graph.astar_alt import astar, heuristic, select_landmarks
from stormwatch.graph.csr import from_arrays
from stormwatch.graph.dijkstra import dijkstra
from tests.graph.strategies import digraphs, nx_dist, to_networkx


@settings(max_examples=150, deadline=None)
@given(g=digraphs(), k=st.integers(1, 6), data=st.data())
def test_astar_exact_and_heuristic_admissible(g, k, data) -> None:
    lm = select_landmarks(g, k=k)
    assert 1 <= len(lm.nodes) <= k and len(set(lm.nodes.tolist())) == len(lm.nodes)
    s = data.draw(st.integers(0, g.n - 1))
    t = data.draw(st.integers(0, g.n - 1))
    G = to_networkx(g)
    ref = nx_dist(G, s)[t]
    for use_numba in (True, False):
        res = astar(g, s, t, lm, use_numba=use_numba)
        assert res.dist[t] == ref
    # admissible: h(v) <= d(v, t) for every v; consistent: h(a) <= w(a,b) + h(b)
    to_t = np.array([nx_dist(G, v)[t] for v in range(g.n)])
    for v in range(g.n):
        assert heuristic(lm, v, t) <= to_t[v] + 1e-9
    tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
    for a, b, w in zip(tails, g.indices, g.weight):
        assert heuristic(lm, a, t) <= w + heuristic(lm, b, t) + 1e-9


@settings(max_examples=80, deadline=None)
@given(g=digraphs(max_n=20), data=st.data())
def test_bounds_stay_admissible_after_blocking(g, data) -> None:
    """SPEC 5.1/5.8: landmark tables from the intact graph remain valid after a fall."""
    lm = select_landmarks(g, k=4)
    if g.m == 0:
        return
    blocked = data.draw(st.integers(0, g.m - 1))
    w = g.weight.copy()
    w[blocked] = np.inf
    g2 = g.with_weights(w)
    s = data.draw(st.integers(0, g.n - 1))
    t = data.draw(st.integers(0, g.n - 1))
    assert astar(g2, s, t, lm).dist[t] == dijkstra(g2, s).dist[t]


def test_settles_fewer_nodes_on_grid() -> None:
    # Random weights: with unit weights every node of the s-t rectangle lies on some
    # shortest path, so no exact method could prune it.
    side = 30
    idx = np.arange(side * side).reshape(side, side)
    tails, heads = [], []
    for a, b in [(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])]:
        tails += [*a.ravel(), *b.ravel()]
        heads += [*b.ravel(), *a.ravel()]
    w = np.random.default_rng(0).integers(1, 10, len(tails)).astype(float)
    g = from_arrays(side * side, tails, heads, w)
    lm = select_landmarks(g, k=8)
    s, t = side // 2, side * side - side // 2  # middle of the top row -> bottom row
    a, d = astar(g, s, t, lm), dijkstra(g, s, target=t)
    assert a.dist[t] == d.dist[t]
    assert a.settled < d.settled / 3


def test_validation() -> None:
    g = from_arrays(2, [0], [1], [1.0])
    lm = select_landmarks(g, k=2)
    with pytest.raises(IndexError):
        astar(g, 0, 5, lm)
    with pytest.raises(ValueError):
        astar(from_arrays(3, [0], [1], [1.0]), 0, 1, lm)
    assert len(select_landmarks(g, k=0).nodes) == 0
