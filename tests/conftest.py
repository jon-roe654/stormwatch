"""Shared synthetic fixtures (all generated; file names start with synth_)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import networkx as nx
import pytest

LON0, LAT0 = 77.585, 12.930  # inside the dev bbox
DLAT_1M = 1 / 111_000  # ~1 m of latitude in degrees

CENSUS_KML = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
<Placemark><name>T1</name>
  <ExtendedData>
    <Data name="Species"><value>Rain Tree</value></Data>
    <Data name="Girth"><value>210 cm</value></Data>
    <Data name="Height"><value>14</value></Data>
    <Data name="Ward Name"><value>Jayanagar</value></Data>
  </ExtendedData>
  <Point><coordinates>{LON0},{LAT0},0</coordinates></Point></Placemark>
<Placemark><name>T2</name>
  <ExtendedData><SchemaData schemaUrl="#s">
    <SimpleData name="species">Gulmohur</SimpleData>
    <SimpleData name="girth_cm">95</SimpleData>
    <SimpleData name="ward">Jayanagar</SimpleData>
    <SimpleData name="zone">South</SimpleData>
  </SchemaData></ExtendedData>
  <Point><coordinates>{LON0 + 0.001},{LAT0},0</coordinates></Point></Placemark>
<Placemark><name>T3</name>
  <description><![CDATA[<table><tr><td>Species</td><td>Neem</td></tr>
  <tr><td>Girth</td><td>60</td></tr><tr><td>Ward</td><td>Jayanagar</td></tr></table>]]>
  </description>
  <Point><coordinates>{LON0 + 0.0003},{LAT0 + 0.0008},0</coordinates></Point></Placemark>
<Placemark><name>no-geometry</name></Placemark>
</Document></kml>"""


def _feature(lon: float, lat: float, name: str | None, tid: str, ward: str = "110") -> str:
    props = {"WardNumber": ward, "OBJECTID": 1, "TreeName": name, "KGISTreeID": tid, "Status": 1}
    return json.dumps({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                       "properties": props})


# Same layout as the OpenCity 2026 export: one feature per line, comma-terminated.
SYNTH_GEOJSON_FEATURES = [
    _feature(LON0, LAT0, "Pongamia Pinnata (L.) Pierre", "GN0001"),
    _feature(LON0 + 0.0004, LAT0, "Others", "GN0002"),
    _feature(LON0, LAT0 + 0.0004, "Ptychosperma Macarthuri Nichols", "GN0003"),
    _feature(LON0 + 0.0001, LAT0 + 0.0001, "Mangifera Indica L.", "loadtesting1GN0004"),
    _feature(80.0, 15.0, "Mangifera Indica L.", "GN0005"),  # outside the dev bbox
]


@pytest.fixture
def synth_census_geojson(tmp_path: Path) -> Path:
    path = tmp_path / "synth_tree_census.geojson"
    body = ",\n".join(SYNTH_GEOJSON_FEATURES)
    path.write_text('{"type":"FeatureCollection","features":[\n' + body + "\n]}", encoding="utf-8")
    return path


@pytest.fixture
def synth_census_kmz(tmp_path: Path) -> Path:
    path = tmp_path / "synth_tree_census.kmz"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("doc.kml", CENSUS_KML)
    return path


@pytest.fixture
def synth_graph() -> nx.MultiDiGraph:
    """A 3-node L-shaped two-way road: A -(east 220 m)- B -(north 220 m)- C."""
    G = nx.MultiDiGraph()
    pts = {1: (LON0 - 0.001, LAT0 - 0.0002), 2: (LON0 + 0.001, LAT0 - 0.0002),
           3: (LON0 + 0.001, LAT0 + 0.002)}
    for n, (x, y) in pts.items():
        G.add_node(n, x=x, y=y)
    for u, v, hw, ms in [(1, 2, "residential", None), (2, 3, ["primary", "secondary"], "40")]:
        for a, b in ((u, v), (v, u)):
            G.add_edge(a, b, length=220.0, highway=hw, maxspeed=ms, name="synth road")
    return G
