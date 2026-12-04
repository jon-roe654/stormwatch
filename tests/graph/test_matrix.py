import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch import config
from stormwatch.graph.csr import from_arrays
from stormwatch.graph.matrix import travel_matrix
from tests.graph.strategies import digraphs, nx_dist, to_networkx


@settings(max_examples=100, deadline=None)
@given(g=digraphs(), data=st.data())
def test_matrix_matches_pairwise(g, data) -> None:
    nodes = data.draw(st.lists(st.integers(0, g.n - 1), min_size=1, max_size=8))
    cutoff = data.draw(st.sampled_from([np.inf, 10.0, 40.0]))
    M = travel_matrix(g, nodes, cutoff=cutoff)
    G = to_networkx(g)
    for i, s in enumerate(nodes):
        ref = nx_dist(G, s)[nodes]
        np.testing.assert_array_equal(M[i], np.where(ref <= cutoff, ref, np.inf))


def test_candidate_limit(monkeypatch) -> None:
    g = from_arrays(3, [0], [1], [1.0])
    monkeypatch.setattr(config, "MAX_MATRIX_CANDIDATES", 2)
    with pytest.raises(ValueError):
        travel_matrix(g, [0, 1, 2])
    assert travel_matrix(g, [0, 1]).tolist() == [[0.0, 1.0], [np.inf, 0.0]]
