"""Max-flow / min-cut tests: networkx is the reference (allowed in tests/ only)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.graph.maxflow import build_network, cut_capacity, max_flow

METHODS = ("dinic", "push_relabel")


@st.composite
def flow_instances(draw, max_n: int = 14, max_m: int = 50):
    """Random multigraphs (self-loops, parallel and zero-capacity edges) with integer caps."""
    n = draw(st.integers(2, max_n))
    node = st.integers(0, n - 1)
    edges = draw(st.lists(st.tuples(node, node, st.integers(0, 20)), max_size=max_m))
    s = draw(node)
    t = draw(node.filter(lambda x: x != s))
    tails = np.array([e[0] for e in edges], dtype=np.int64)
    heads = np.array([e[1] for e in edges], dtype=np.int64)
    cap = np.array([e[2] for e in edges], dtype=np.float64)
    return n, tails, heads, cap, s, t


def nx_value(n, tails, heads, cap, s, t) -> float:
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for a, b, c in zip(tails, heads, cap):
        if a == b:
            continue
        a, b = int(a), int(b)
        prev = G[a][b]["capacity"] if G.has_edge(a, b) else 0.0
        G.add_edge(a, b, capacity=prev + float(c))
    return float(nx.maximum_flow_value(G, s, t))


def check_flow(net, res, s, t) -> None:
    """Capacity constraints, conservation, and max-flow == min-cut."""
    assert np.all(res.flow >= -1e-9) and np.all(res.flow <= net.cap + 1e-9)
    bal = np.zeros(net.n)
    np.add.at(bal, net.tails, -res.flow)
    np.add.at(bal, net.heads, res.flow)
    inner = np.ones(net.n, dtype=bool)
    inner[[s, t]] = False
    assert np.allclose(bal[inner], 0.0, atol=1e-7)
    assert bal[t] == pytest.approx(res.value, abs=1e-7)
    assert cut_capacity(net, res) == pytest.approx(res.value, abs=1e-7)
    assert res.source_side[s] and not res.source_side[t]
    assert np.allclose(res.flow[res.cut_edges], net.cap[res.cut_edges])


@pytest.mark.parametrize("method", METHODS)
@settings(max_examples=150, deadline=None)
@given(inst=flow_instances())
def test_matches_networkx_python(method, inst):
    n, tails, heads, cap, s, t = inst
    net = build_network(n, tails, heads, cap)
    res = max_flow(net, s, t, method=method, use_numba=False)
    assert res.value == pytest.approx(nx_value(*inst), abs=1e-7)
    check_flow(net, res, s, t)


@pytest.mark.parametrize("method", METHODS)
@settings(max_examples=60, deadline=None)
@given(inst=flow_instances(max_n=30, max_m=120))
def test_matches_networkx_numba(method, inst):
    n, tails, heads, cap, s, t = inst
    net = build_network(n, tails, heads, cap)
    res = max_flow(net, s, t, method=method, use_numba=True)
    assert res.value == pytest.approx(nx_value(*inst), abs=1e-7)
    check_flow(net, res, s, t)


@settings(max_examples=60, deadline=None)
@given(inst=flow_instances(), scale=st.floats(0.01, 100.0))
def test_real_capacities_methods_agree(inst, scale):
    n, tails, heads, cap, s, t = inst
    net = build_network(n, tails, heads, cap * scale)
    a = max_flow(net, s, t, "dinic", use_numba=False)
    b = max_flow(net, s, t, "push_relabel", use_numba=False)
    assert a.value == pytest.approx(b.value, rel=1e-9, abs=1e-7)
    check_flow(net, b, s, t)


def test_classic_example():
    # CLRS figure 26.1: max flow 23.
    e = [(0, 1, 16), (0, 2, 13), (2, 1, 4), (1, 3, 12), (3, 2, 9), (2, 4, 14), (4, 3, 7),
         (3, 5, 20), (4, 5, 4)]
    net = build_network(6, [x[0] for x in e], [x[1] for x in e], [x[2] for x in e])
    for method in METHODS:
        res = max_flow(net, 0, 5, method)
        assert res.value == pytest.approx(23.0)
        assert cut_capacity(net, res) == pytest.approx(23.0)


def test_disconnected_gives_zero():
    net = build_network(3, [0], [1], [5.0])
    for method in METHODS:
        res = max_flow(net, 0, 2, method)
        assert res.value == 0.0 and len(res.cut_edges) == 0


def test_input_validation():
    with pytest.raises(ValueError):
        build_network(2, [0], [1], [-1.0])
    with pytest.raises(ValueError):
        build_network(2, [0], [2], [1.0])
    net = build_network(2, [0], [1], [1.0])
    with pytest.raises(ValueError):
        max_flow(net, 0, 0)
    with pytest.raises(ValueError):
        max_flow(net, 0, 1, method="ford")  # type: ignore[arg-type]
