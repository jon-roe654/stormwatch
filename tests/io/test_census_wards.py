import json
import math
from pathlib import Path

import numpy as np

from stormwatch import config
from stormwatch.io.census import CENSUS_FIELDS, find_census_files, load_census
from stormwatch.io.kml import read_kml
from stormwatch.io.wards import find_ward_file, load_ward_table, load_wards, ward_bbox
from tests.conftest import SYNTH_GEOJSON_FEATURES


def test_read_kmz_skips_non_points(synth_census_kmz: Path) -> None:
    pms = read_kml(synth_census_kmz)
    assert len(pms) == 4
    assert pms[3].point is None


def test_load_census_kmz_all_attribute_styles(synth_census_kmz: Path) -> None:
    df = load_census(synth_census_kmz)
    assert list(df.columns) == CENSUS_FIELDS
    assert len(df) == 3
    assert list(df["species_raw"]) == ["Rain Tree", "Gulmohur", "Neem"]
    assert list(df["girth_cm"]) == [210.0, 95.0, 60.0]
    assert df.loc[0, "height_m"] == 14.0 and math.isnan(df.loc[1, "height_m"])
    assert set(df["ward"]) == {"Jayanagar"}
    assert df.loc[1, "census_zone"] == "South"
    assert list(df["tree_id"]) == [0, 1, 2]


def test_load_census_geojson_streamed_with_bbox(synth_census_geojson: Path) -> None:
    full = load_census(synth_census_geojson)
    assert len(full) == len(SYNTH_GEOJSON_FEATURES)
    assert full.loc[0, "species_raw"] == "Pongamia Pinnata (L.) Pierre"
    assert full.loc[0, "census_id"] == "GN0001" and full.loc[0, "ward"] == "110"
    assert np.isnan(full["girth_cm"]).all()
    assert full.loc[0, "extra"] == {"status": 1}
    dev = load_census(synth_census_geojson, config.DEV_BBOX)
    assert len(dev) == 4 and "GN0005" not in set(dev["census_id"])


def test_load_census_geojson_single_document(tmp_path: Path) -> None:
    feats = [json.loads(f) for f in SYNTH_GEOJSON_FEATURES]
    p = tmp_path / "synth_tree_census.json"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))  # one line
    assert list(load_census(p)["census_id"]) == [f["properties"]["KGISTreeID"] for f in feats]


def test_find_files(tmp_path: Path) -> None:
    for name in ["synth_tree_census.kmz", "synth_tree_census.geojson", "synth_other.kmz"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "synth_wards.kml").write_text("<Polygon>")
    assert [p.name for p in find_census_files(tmp_path)] == [
        "synth_tree_census.geojson", "synth_tree_census.kmz"]
    assert find_ward_file(tmp_path).name == "synth_wards.kml"


def test_find_ward_file_by_content(tmp_path: Path) -> None:
    (tmp_path / "synth_tree_census.geojson").write_text('"Polygon"')  # census never chosen
    (tmp_path / "synth_points.kml").write_text("<Point>")
    assert find_ward_file(tmp_path) is None
    (tmp_path / "synth_e56d21e8.kml").write_text("<kml><Polygon>")
    assert find_ward_file(tmp_path).name == "synth_e56d21e8.kml"


SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
WARD_KML = """<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark>
<ExtendedData><SchemaData schemaUrl="#w">
  <SimpleData name="proposed_ward_name_en">150-Jayanagar East</SimpleData>
  <SimpleData name="name_en">Jayanagar  East</SimpleData>
  <SimpleData name="population">33353</SimpleData><SimpleData name="ward_area">0.8</SimpleData>
</SchemaData></ExtendedData>
<Polygon><outerBoundaryIs><LinearRing><coordinates>0,0 1,0 1,1 0,1 0,0</coordinates>
</LinearRing></outerBoundaryIs><innerBoundaryIs><LinearRing>
<coordinates>.2,.2 .4,.2 .4,.4 .2,.2</coordinates></LinearRing></innerBoundaryIs>
</Polygon></Placemark></Document></kml>"""


def test_load_wards_geojson(tmp_path: Path) -> None:
    gj = {"type": "FeatureCollection", "features": [
        {"properties": {"WARD_NAME": "A"}, "geometry": {"type": "Polygon", "coordinates": [SQUARE]}},
        {"properties": {"name": "B"},
         "geometry": {"type": "MultiPolygon", "coordinates": [[SQUARE], [SQUARE]]}},
        {"properties": {"name": "C"}, "geometry": {"type": "Point", "coordinates": [0, 0]}},
    ]}
    p = tmp_path / "synth_wards.geojson"
    p.write_text(json.dumps(gj))
    w = load_wards(p)
    assert [n for n, _ in w] == ["A", "B"] and len(w[1][1]) == 2


def test_load_wards_kml_225_schema(tmp_path: Path) -> None:
    k = tmp_path / "synth_wards.kml"
    k.write_text(WARD_KML)
    (name, parts), = load_wards(k)
    assert name == "Jayanagar East" and len(parts[0]) == 2 and parts[0][0].shape == (5, 2)
    table = load_ward_table(k)
    assert table.loc[0, "population"] == 33353 and table.loc[0, "area_km2"] == 0.8
    assert ward_bbox(table, "jayanagar east", 0.5) == (-0.5, -0.5, 1.5, 1.5)
    assert ward_bbox(table, "Jayanagar", 0.5) is None
