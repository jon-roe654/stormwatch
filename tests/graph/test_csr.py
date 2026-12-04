import numpy as np
import pandas as pd
import pytest
from hypothesis import given

from stormwatch.graph.csr import from_arrays, from_frames
from tests.graph.strategies import digraphs


def test_from_arrays_layout() -> None:
    g = from_arrays(3, [2, 0, 0, 1], [0, 1, 2, 2], [5.0, 1.0, 2.0, 3.0], [10, 11, 12, 13])
    assert g.n == 3 and g.m == 4
    assert list(g.indptr) == [0, 2, 3, 4]
    heads, w = g.neighbours(0)
    assert list(heads) == [1, 2] and list(w) == [1.0, 2.0]
    assert list(g.edge_id) == [11, 12, 13, 10]


def test_validation() -> None:
    with pytest.raises(ValueError):
        from_arrays(2, [0], [2], [1.0])
    with pytest.raises(ValueError):
        from_arrays(2, [0], [1], [-1.0])
    with pytest.raises(ValueError):
        from_arrays(2, [0, 1], [1], [1.0])
    g = from_arrays(2, [0], [1], [1.0])
    with pytest.raises(ValueError):
        g.with_weights(np.ones(3))


@given(digraphs())
def test_reverse_is_involution_on_edge_multiset(g) -> None:
    def edges(h):
        tails = np.repeat(np.arange(h.n), np.diff(h.indptr))
        return sorted(zip(tails.tolist(), h.indices.tolist(), h.weight.tolist(), h.edge_id.tolist()))

    r = g.reverse()
    assert sorted((b, a, w, e) for a, b, w, e in edges(r)) == edges(g)
    assert edges(r.reverse()) == edges(g)


def test_from_frames_relabels_osm_ids() -> None:
    nodes = pd.DataFrame({"node_id": [900, 700, 800]})
    edges = pd.DataFrame({"edge_id": [0, 1], "u": [700, 800], "v": [800, 900],
                          "travel_s": [4.0, 6.0]})
    g = from_frames(nodes, edges)
    assert list(g.index_of([700, 900])) == [1, 0]
    heads, w = g.neighbours(1)
    assert list(heads) == [2] and list(w) == [4.0]
    with pytest.raises(KeyError):
        g.index_of([1])
