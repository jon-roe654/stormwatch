"""Phase 2 'done when': distances match networkx on 1,000 random pairs of the real graph."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from stormwatch import config
from stormwatch.graph.astar_alt import astar, select_landmarks
from stormwatch.graph.csr import from_frames
from stormwatch.graph.dijkstra import dijkstra

NODES = config.DATA_PROCESSED / "nodes.parquet"
EDGES = config.DATA_PROCESSED / "edges.parquet"
pytestmark = pytest.mark.skipif(
    not (NODES.exists() and EDGES.exists()), reason="run `make data` first"
)


def test_1000_pairs_match_networkx() -> None:
    nodes, edges = pd.read_parquet(NODES), pd.read_parquet(EDGES)
    g = from_frames(nodes, edges)
    G = nx.MultiDiGraph()
    G.add_nodes_from(nodes["node_id"])
    G.add_weighted_edges_from(zip(edges["u"], edges["v"], edges["travel_s"]))
    lm = select_landmarks(g)
    rng = np.random.default_rng(config.BENCH_SEED)
    pairs = rng.integers(0, g.n, size=(config.BENCH_N_PAIRS, 2))
    ids = g.node_ids
    for s, t in pairs:
        try:
            ref = nx.dijkstra_path_length(G, int(ids[s]), int(ids[t]))
        except nx.NetworkXNoPath:
            ref = np.inf
        assert dijkstra(g, int(s), target=int(t)).dist[t] == pytest.approx(ref, rel=1e-12)
        assert astar(g, int(s), int(t), lm).dist[t] == pytest.approx(ref, rel=1e-12)
