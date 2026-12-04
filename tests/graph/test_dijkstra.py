import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.graph.csr import from_arrays
from stormwatch.graph.dijkstra import dijkstra, dijkstra_pairing, path_edges, path_nodes
from tests.graph.strategies import digraphs, nx_dist, to_networkx

VARIANTS = {
    "binary_numba": lambda g, s, **kw: dijkstra(g, s, use_numba=True, **kw),
    "binary_python": lambda g, s, **kw: dijkstra(g, s, use_numba=False, **kw),
    "pairing": lambda g, s, **kw: dijkstra_pairing(g, s, **kw),
}


@pytest.mark.parametrize("name", VARIANTS)
@settings(max_examples=150, deadline=None)
@given(g=digraphs(), data=st.data())
def test_matches_networkx(name, g, data) -> None:
    s = data.draw(st.integers(0, g.n - 1))
    res = VARIANTS[name](g, s)
    np.testing.assert_array_equal(res.dist, nx_dist(to_networkx(g), s))
    assert res.settled == int(np.isfinite(res.dist).sum())


@pytest.mark.parametrize("name", VARIANTS)
@settings(max_examples=100, deadline=None)
@given(g=digraphs(), data=st.data())
def test_target_and_cutoff(name, g, data) -> None:
    s = data.draw(st.integers(0, g.n - 1))
    t = data.draw(st.integers(0, g.n - 1))
    cutoff = data.draw(st.integers(0, 300)) / 2
    full = nx_dist(to_networkx(g), s)
    assert VARIANTS[name](g, s, target=t).dist[t] == full[t]
    got = VARIANTS[name](g, s, cutoff=cutoff).dist
    np.testing.assert_array_equal(got, np.where(full <= cutoff, full, np.inf))


@settings(max_examples=100, deadline=None)
@given(g=digraphs(), data=st.data())
def test_paths_are_shortest(g, data) -> None:
    s = data.draw(st.integers(0, g.n - 1))
    t = data.draw(st.integers(0, g.n - 1))
    res = dijkstra(g, s)
    nodes = path_nodes(g, res, s, t)
    eids = path_edges(g, res, s, t)
    if not np.isfinite(res.dist[t]):
        assert nodes == [] and eids == []
        return
    assert nodes[0] == s and nodes[-1] == t and len(eids) == len(nodes) - 1
    slot_of = {int(e): i for i, e in enumerate(g.edge_id)}
    tails = np.repeat(np.arange(g.n), np.diff(g.indptr))
    total = 0.0
    for a, b, e in zip(nodes, nodes[1:], eids):
        slot = slot_of[e]
        assert tails[slot] == a and g.indices[slot] == b
        total += g.weight[slot]
    assert total == res.dist[t]


def test_blocked_edge_and_bad_node() -> None:
    g = from_arrays(3, [0, 1, 0], [1, 2, 2], [1.0, 1.0, 5.0])
    assert dijkstra(g, 0).dist[2] == 2.0
    blocked = g.with_weights(np.where(g.edge_id == 1, np.inf, g.weight))
    for fn in (dijkstra, dijkstra_pairing):
        assert fn(blocked, 0).dist[2] == 5.0
    with pytest.raises(IndexError):
        dijkstra(g, 3)
    with pytest.raises(IndexError):
        dijkstra_pairing(g, 0, target=7)
