"""End-to-end `make data` on synthetic inputs (OSM and Open-Meteo are stubbed)."""

import shutil
from pathlib import Path

import pandas as pd

from stormwatch import config
from stormwatch.io import build_data, openmeteo, osm


def _setup(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    monkeypatch.setattr(config, "DATA_RAW", raw)
    monkeypatch.setattr(config, "DATA_PROCESSED", proc)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    return raw, proc


def test_missing_census_returns_error(tmp_path, monkeypatch, capsys) -> None:
    _setup(tmp_path, monkeypatch)
    assert build_data.main() == 1
    assert "data/raw/" in capsys.readouterr().err


def test_end_to_end(tmp_path, monkeypatch, synth_census_kmz, synth_graph) -> None:
    raw, proc = _setup(tmp_path, monkeypatch)
    shutil.copy(synth_census_kmz, raw / synth_census_kmz.name)
    nodes, edges = osm.graph_to_frames(synth_graph)
    layers = {"nodes": nodes, "edges": edges,
              "pois": pd.DataFrame(columns=["kind", "name", "lon", "lat"]),
              "power_lines": pd.DataFrame(columns=["power", "coords"])}
    monkeypatch.setattr(osm, "download", lambda bbox, cache: layers)

    def offline(bbox):
        raise ConnectionError("offline")

    monkeypatch.setattr(openmeteo, "fetch_forecast", offline)
    assert build_data.main() == 0
    trees = pd.read_parquet(proc / "trees.parquet")
    assert len(trees) == 3 and set(trees["ward"]) == {"Jayanagar"}
    for name in ["nodes", "edges", "pois", "power_lines"]:
        assert (proc / f"{name}.parquet").exists()
    assert not (proc / "forecast.parquet").exists()
