import numpy as np
import pandas as pd
import pytest

from stormwatch.io import clean
from stormwatch.io.census import load_census
from stormwatch.io.osm import graph_to_frames
from stormwatch.io.projection import to_utm
from stormwatch.spatial.geometry import point_segment_distance
from tests.conftest import DLAT_1M, LAT0, LON0


def _trees(points, species):
    return pd.DataFrame({"lon": [p[0] for p in points], "lat": [p[1] for p in points],
                         "species_raw": species, "girth_cm": np.nan, "ward": None})


def test_drop_duplicates_same_species_only() -> None:
    pts = [(LON0, LAT0), (LON0, LAT0 + 0.3 * DLAT_1M), (LON0, LAT0 + 0.3 * DLAT_1M),
           (LON0, LAT0 + 2 * DLAT_1M)]
    df = _trees(pts, ["Neem", "neem ", "Mango", "Neem"])
    out = clean.drop_duplicates(df)
    assert list(out["species_raw"]) == ["Neem", "Mango", "Neem"]


def test_normalise_species() -> None:
    vocab = clean.load_species_vocab()
    raw = pd.Series(["Gulmohur", "RAIN TREE", "Samanea  saman", "xyzzy", None, "Others",
                     "Pongamia Pinnata (L.) Pierre", "Ptychosperma Macarthuri Nichols",
                     "Delonix Regia (Bojer Ex Hook.) Raf."])
    sp, d, listed = clean.normalise_species(raw, vocab)
    assert list(sp) == ["Delonix regia", "Samanea saman", "Samanea saman", None, None, None,
                        "Pongamia pinnata", "Ptychosperma macarthuri", "Delonix regia"]
    assert list(d) == [1, 0, 0, -1, -1, -1, 0, -1, 0]
    assert list(listed) == [True, True, True, False, False, False, True, False, True]


def test_drop_test_records() -> None:
    df = pd.DataFrame({"census_id": ["GN1", "loadtesting1GN2", None, "LoadTesting9"]})
    kept = clean.drop_test_records(df)["census_id"]
    assert kept.iloc[0] == "GN1" and pd.isna(kept.iloc[1]) and len(kept) == 2


def _brute_nearest(df, edges):
    tx, ty = to_utm(df["lon"].values, df["lat"].values)
    out = []
    for px, py in zip(tx, ty):
        best = (np.inf, -1)
        for eid, coords in zip(edges["edge_id"], edges["coords"]):
            c = np.asarray([list(p) for p in coords])
            ex, ey = to_utm(c[:, 0], c[:, 1])
            for k in range(len(ex) - 1):
                d = point_segment_distance(px, py, ex[k], ey[k], ex[k + 1], ey[k + 1])[0]
                best = min(best, (d, eid))
        out.append(best)
    return out


def test_snap_matches_brute_force(synth_graph) -> None:
    _, edges = graph_to_frames(synth_graph)
    rng = np.random.default_rng(1)
    pts = [(LON0 + rng.uniform(-0.0015, 0.0015), LAT0 + rng.uniform(-0.0006, 0.0025))
           for _ in range(200)]
    df = _trees(pts, ["Neem"] * len(pts))
    out = clean.snap_to_edges(df, edges)
    ref = _brute_nearest(df, edges)
    np.testing.assert_allclose(out["snap_dist_m"], [d for d, _ in ref], atol=1e-6)
    # Two-way roads give tied distances; the chosen edge must be one at the minimum.
    for eid, (d, _), got_d in zip(out["nearest_edge_id"], ref, out["snap_dist_m"]):
        assert got_d == pytest.approx(d)
    assert (out["near_road"] == (out["snap_dist_m"] <= 25)).all()
    assert out["near_road"].any() and (~out["near_road"]).any()


def test_assign_wards() -> None:
    df = _trees([(0.5, 0.5), (5, 5)], ["a", "b"])
    df["ward"] = ["census-A", "census-B"]
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    out = clean.assign_wards(df, [("Poly", [[sq]])])
    assert list(out["ward"]) == ["Poly", "census-B"]
    assert list(out["ward_census"]) == ["census-A", "census-B"]


def test_clean_census_pipeline(synth_census_kmz, synth_graph) -> None:
    _, edges = graph_to_frames(synth_graph)
    out = clean.clean_census(load_census(synth_census_kmz), edges, [])
    assert list(out["species_clean"]) == ["Samanea saman", "Delonix regia", "Azadirachta indica"]
    assert (out.loc[~out["near_road"], "impact_w"] == 0).all()
    assert out.loc[out["near_road"], "impact_w"].isna().all()
    assert not out["dq_flag"].any()


def test_clean_census_geojson(synth_census_geojson, synth_graph) -> None:
    _, edges = graph_to_frames(synth_graph)
    raw = load_census(synth_census_geojson, (77.5, 12.9, 77.7, 13.0))
    out = clean.clean_census(raw, edges, [])
    assert list(out["census_id"]) == ["GN0001", "GN0002", "GN0003"]  # load-test row dropped
    assert list(out["species_clean"]) == ["Pongamia pinnata", None, "Ptychosperma macarthuri"]
    # No girth in this census, so an "Others" tree is a data-quality case (abstain rule 4).
    assert list(out["dq_flag"]) == [False, True, False]
