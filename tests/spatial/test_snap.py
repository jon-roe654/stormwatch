import numpy as np
import pandas as pd

from stormwatch.io.osm import graph_to_frames
from stormwatch.spatial.snap import access_nodes, dist_to_polyline, snap_to_edges
from tests.conftest import LAT0, LON0


def test_dist_to_polyline_fraction() -> None:
    seg = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    assert dist_to_polyline(5.0, 2.0, seg) == (2.0, 0.25)
    d, f = dist_to_polyline(12.0, 10.0, seg)
    assert d == 2.0 and f == 1.0


def test_snap_frac_and_access_nodes(synth_graph) -> None:
    _, edges = graph_to_frames(synth_graph)
    # Node 1 (west end) and node 2 (east end) of the first road; trees near each end.
    trees = pd.DataFrame({"lon": [LON0 - 0.0009, LON0 + 0.0009, LON0 + 0.05],
                          "lat": [LAT0 - 0.0002, LAT0 - 0.0002, LAT0]})
    out = snap_to_edges(trees, edges)
    assert list(out["near_road"]) == [True, True, False]
    acc = access_nodes(out, edges)
    assert acc[0] == 1 and acc[1] == 2
    empty = snap_to_edges(trees.iloc[:0], edges)
    assert len(empty) == 0 and "snap_frac" in empty.columns


def test_access_nodes_unsnapped() -> None:
    edges = pd.DataFrame({"edge_id": [0], "u": [5], "v": [6]})
    trees = pd.DataFrame({"nearest_edge_id": [-1, 0], "snap_frac": [np.nan, 0.9]})
    assert list(access_nodes(trees, edges)) == [-1, 6]
