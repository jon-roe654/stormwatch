"""Criticality, detour cost and tree impact on small hand-built road networks."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch import config
from stormwatch.graph import critical
from stormwatch.graph.impact import power_line_near, tree_impact
from stormwatch.graph.maxflow import cut_capacity


def frames(edge_list, hospitals=(), road_class="residential", lanes=np.nan):
    """nodes/edges tables for edges [(u, v, travel_s), ...] on nodes 0..n-1 (ids 100+i)."""
    n = 1 + max(max(a, b) for a, b, _ in edge_list)
    nodes = pd.DataFrame({"node_id": np.arange(n) + 100, "lon": np.arange(n) * 1e-3,
                          "lat": np.zeros(n), "is_hospital": np.isin(np.arange(n), hospitals)})
    edges = pd.DataFrame({"edge_id": np.arange(len(edge_list)),
                          "u": [a + 100 for a, _, _ in edge_list],
                          "v": [b + 100 for _, b, _ in edge_list],
                          "travel_s": [w for _, _, w in edge_list],
                          "road_class": road_class, "lanes": lanes})
    return nodes, edges


def test_capacity_and_width_defaults():
    edges = pd.DataFrame({"road_class": ["primary", "residential", "primary_link", None],
                          "lanes": [np.nan, 3.0, np.nan, np.nan]})
    lanes = critical.edge_lanes(edges)
    assert lanes.tolist() == [config.DEFAULT_LANES["primary"], 3.0,
                              config.DEFAULT_LANES["primary"], config.DEFAULT_LANES_OTHER]
    cap = critical.edge_capacity(edges)
    assert cap[0] == lanes[0] * config.FLOW_PER_LANE_VPH["primary"]
    assert cap[1] == 3.0 * config.FLOW_PER_LANE_VPH["residential"]
    assert cap[3] == lanes[3] * config.DEFAULT_FLOW_PER_LANE_VPH
    assert np.allclose(critical.road_width_m(edges), lanes * config.LANE_WIDTH_M)


def test_bridge_is_critical_and_has_detour_cutoff():
    # homes 0,1 -> bridge 1-2 -> hospital 3 via 2; a slow bypass 0 -> 3 exists.
    nodes, edges = frames([(0, 1, 10), (1, 2, 10), (2, 3, 10), (0, 3, 100)], hospitals=[3])
    homes = np.array([0, 1])
    wn = critical.build_ward_network(nodes, edges, homes, np.array([3]), population=1e6)
    crit, res = critical.edge_criticality(wn)
    assert cut_capacity(wn.net, res) == pytest.approx(res.value)
    # Demand exceeds road capacity. s feeds both homes directly, so 0->1 carries nothing,
    # the source side is {s, 0, 1} and the cut is {1->2, 0->3}; 2->3 is saturated only.
    assert crit.tolist() == pytest.approx([0.0, 2.0, 1.0, 2.0])
    det = critical.detour_costs(nodes, edges, homes, np.array([3]), np.array([1, 3]))
    # blocking 1-2: home 1 is cut off; home 0 falls back from 30 s to its 100 s bypass
    assert det.loc[0, "homes_cut_off"] == 1 and det.loc[0, "detour_s"] == pytest.approx(70.0)
    # blocking the unused bypass 0-3 changes nothing
    assert det.loc[1, "homes_cut_off"] == 0 and det.loc[1, "detour_s"] == pytest.approx(0.0)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_detour_matches_networkx(data):
    n = data.draw(st.integers(3, 10))
    node = st.integers(0, n - 1)
    el = data.draw(st.lists(st.tuples(node, node, st.integers(1, 50)), min_size=2, max_size=25))
    el = [(a, b, float(w)) for a, b, w in el if a != b] or [(0, 1, 1.0)]
    nodes, edges = frames(el, hospitals=[0])
    homes = np.arange(1, len(nodes))
    r = data.draw(st.integers(0, len(edges) - 1))
    det = critical.detour_costs(nodes, edges, homes, np.array([0]), np.array([r]))
    a, b = el[r][0], el[r][1]
    G0, G1 = nx.DiGraph(), nx.DiGraph()
    for G, block in ((G0, False), (G1, True)):
        G.add_nodes_from(range(len(nodes)))
        for x, y, w in el:
            if block and {x, y} == {a, b}:
                continue
            if not G.has_edge(x, y) or G[x][y]["weight"] > w:
                G.add_edge(x, y, weight=w)
    d0 = nx.single_source_dijkstra_path_length(G0.reverse(), 0)
    d1 = nx.single_source_dijkstra_path_length(G1.reverse(), 0)
    both = [h for h in homes if h in d1]
    cut = sum(1 for h in homes if h in d0 and h not in d1)
    assert det.loc[0, "homes_cut_off"] == cut
    if both:
        want = np.mean([d1[h] for h in both]) - np.mean([d0[h] for h in both])
        assert det.loc[0, "detour_s"] == pytest.approx(want)
        assert det.loc[0, "detour_s"] >= -1e-9


def test_top_edges():
    crit = np.array([0.1, 2.0, 0.5, 1.5])
    assert critical.top_edges(crit, 0.5).tolist() == [1, 3]
    assert critical.top_edges(crit, 0.0).tolist() == [1]


def test_build_needs_homes_and_hospitals():
    nodes, edges = frames([(0, 1, 1.0)])
    with pytest.raises(ValueError):
        critical.build_ward_network(nodes, edges, np.array([], int), np.array([1]), 10.0)


def test_residential_nodes_inside_polygon():
    nodes, edges = frames([(0, 1, 1.0), (1, 2, 1.0)])
    square = np.array([[-1e-4, -1], [1.5e-3, -1], [1.5e-3, 1], [-1e-4, 1], [-1e-4, -1]])
    assert critical.residential_nodes(nodes, edges, [[square]]).tolist() == [0, 1]
    edges["road_class"] = "primary"
    assert critical.residential_nodes(nodes, edges, [[square]]).tolist() == []


def test_tree_impact_block_and_offroad():
    _, edges = frames([(0, 1, 1.0), (1, 2, 1.0)], road_class="residential", lanes=2.0)
    trees = pd.DataFrame({"lon": [0.0, 0.0, 0.0], "lat": [0.0, 0.0, 0.0],
                          "height_m": [3.5, np.nan, 20.0], "nearest_edge_id": [0, 1, 1],
                          "near_road": [True, True, False]})
    out = tree_impact(trees, edges, np.array([1.0, 2.0]))
    width = 2.0 * config.LANE_WIDTH_M
    assert out["block"].tolist() == pytest.approx(
        [3.5 / width, min(1.0, config.DEFAULT_TREE_HEIGHT_M / width), 1.0])
    assert out["impact_w"].tolist() == pytest.approx([3.5 / width, 2.0 * out["block"][1], 0.0])
    assert out["height_assumed"].tolist() == [False, True, False]


def test_power_line_term():
    trees = pd.DataFrame({"lon": [77.6, 77.6], "lat": [12.9, 12.95]})
    lines = pd.DataFrame({"coords": [[[77.59, 12.9], [77.61, 12.9]]]})
    near = power_line_near(trees, lines, np.array([10.0, 10.0]))
    assert near.tolist() == [True, False]
    assert not power_line_near(trees, pd.DataFrame(), np.array([10.0, 10.0])).any()
