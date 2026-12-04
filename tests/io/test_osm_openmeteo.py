import numpy as np
import pandas as pd
import pytest

from stormwatch import config
from stormwatch.io import openmeteo
from stormwatch.io.osm import graph_to_frames, mark_nearest_nodes, parse_lanes, parse_speed_kmh


def test_parse_speed_and_lanes() -> None:
    assert parse_speed_kmh("40", "residential") == 40.0
    assert parse_speed_kmh(["50", "30"], "primary") == 50.0
    assert parse_speed_kmh("20 mph", "primary") == pytest.approx(32.18688)
    assert parse_speed_kmh(None, "primary") == config.ROAD_CLASS_SPEED_KMH["primary"]
    assert parse_speed_kmh("signals", "weird") == config.DEFAULT_SPEED_KMH
    assert parse_lanes(["2", "3"]) == 2.0 and np.isnan(parse_lanes("x"))


def test_graph_to_frames(synth_graph) -> None:
    nodes, edges = graph_to_frames(synth_graph)
    assert len(nodes) == 3 and len(edges) == 4
    assert list(edges["edge_id"]) == [0, 1, 2, 3]
    res = edges[edges["road_class"] == "residential"].iloc[0]
    assert res["travel_s"] == pytest.approx(220 / (20 / 3.6))
    prim = edges[edges["road_class"] == "primary"].iloc[0]
    assert prim["speed_kmh"] == 40.0 and len(prim["coords"]) == 2


def test_mark_nearest_nodes(synth_graph) -> None:
    nodes, _ = graph_to_frames(synth_graph)
    pts = pd.DataFrame({"lon": [nodes.loc[2, "lon"] + 1e-5], "lat": [nodes.loc[2, "lat"]]})
    marked = mark_nearest_nodes(nodes, pts, "is_hospital")
    assert list(marked["is_hospital"]) == [False, False, True]


def test_grid_points() -> None:
    pts = openmeteo.grid_points((77.0, 12.0, 77.1, 12.1), step=0.05)
    assert len(pts) == 4 and pts[0] == (12.025, 77.025)
    assert openmeteo.grid_points((77.0, 12.0, 77.01, 12.01), step=0.05) == [(12.005, 77.005)]


def _payload(lat: float) -> dict:
    return {"latitude": lat, "longitude": 77.5, "hourly": {
        "time": ["2026-06-01T00:00", "2026-06-01T01:00"], "wind_speed_10m": [3.0, 4.5],
        "wind_gusts_10m": [7.0, 12.1], "precipitation": [0.0, 2.4]}}


def test_parse_response_single_and_list() -> None:
    one = openmeteo.parse_response(_payload(12.9))
    assert list(one.columns) == openmeteo.FORECAST_FIELDS and len(one) == 2
    many = openmeteo.parse_response([_payload(12.9), _payload(13.0)])
    assert list(many["cell_id"]) == [0, 0, 1, 1] and many["gust_ms"].max() == 12.1


def test_fetch_forecast_uses_api(monkeypatch) -> None:
    seen = {}

    class Resp:
        def raise_for_status(self) -> None: ...
        def json(self) -> list:
            return [_payload(12.9)]

    def fake_get(url, params, timeout):
        seen.update(params)
        return Resp()

    monkeypatch.setattr(openmeteo.requests, "get", fake_get)
    df = openmeteo.fetch_forecast((77.0, 12.0, 77.01, 12.01))
    assert len(df) == 2 and seen["wind_speed_unit"] == "ms"
    assert seen["hourly"] == "wind_speed_10m,wind_gusts_10m,precipitation"


def test_expand_bbox() -> None:
    from stormwatch.io.osm import expand_bbox

    w, s, e, n = expand_bbox((77.0, 12.0, 77.1, 12.1), 8.0)
    assert n - 12.1 == pytest.approx(8 / 111.32) and 12.0 - s == pytest.approx(8 / 111.32)
    assert e - 77.1 == pytest.approx(77.0 - w)
    assert 77.0 - w == pytest.approx((8 / 111.32) / np.cos(np.radians(12.05)))


def test_features_retries_then_handles_empty(monkeypatch) -> None:
    import osmnx

    from stormwatch.io import osm

    monkeypatch.setattr(config, "OSM_RETRY_WAIT_S", 0.0)
    calls = []

    class FakeOx:
        _errors = osmnx._errors

        @staticmethod
        def features_from_bbox(bbox, tags):
            calls.append(tags)
            if len(calls) == 1:
                raise RuntimeError("504 gateway timeout")
            if tags.get("amenity") == ["fire_station"]:
                raise osmnx._errors.InsufficientResponseError("none")
            return "gdf"

    assert osm._features(FakeOx, (0, 0, 1, 1), config.HOSPITAL_TAGS) == "gdf"
    assert len(calls) == 2  # one failure, one retry
    assert osm._features(FakeOx, (0, 0, 1, 1), config.FIRE_STATION_TAGS) is None
    assert len(calls) == 3  # empty result is not retried
