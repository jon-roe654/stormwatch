"""`make data`: raw inputs in data/raw/ -> data/processed/*.parquet.

Inputs:
  data/raw/*tree*|*census*.(geojson|kmz|kml)  OpenCity tree census (required)
  data/raw/ ward polygons (KML/GeoJSON)        optional; *ward* name or any polygon file
  OSM drive network + POIs             downloaded via OSMnx, cached in data/raw/osm/
  Open-Meteo forecast                  downloaded; skipped with a warning if offline
Outputs (data/processed/): trees, nodes, edges, pois, power_lines, forecast (.parquet)
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from stormwatch import config
from stormwatch.io import census, clean, openmeteo, osm, wards
from stormwatch.spatial import snap


def _write(df: pd.DataFrame, name: str) -> None:
    path = config.DATA_PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"  wrote {path.relative_to(config.ROOT)} ({len(df):,} rows)")


def main() -> int:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    files = census.find_census_files(config.DATA_RAW)
    if not files:
        print(
            "No tree-census file found. Download the OpenCity 'Bengaluru Tree Census Data' "
            "GeoJSON (or KMZ) and place it in data/raw/ (file name must contain 'tree' or "
            "'census').",
            file=sys.stderr,
        )
        return 1
    ward_file = wards.find_ward_file(config.DATA_RAW)
    ward_polys = wards.load_wards(ward_file) if ward_file else []
    print(f"Ward boundaries: {ward_file.name if ward_file else 'none (using census ward names)'}")
    bbox = config.active_bbox()
    if ward_file:
        table = wards.load_ward_table(ward_file)
        _write(table, "wards")
        if config.DEV_MODE:
            bbox = wards.ward_bbox(table, config.DEV_WARD, config.DEV_BBOX_MARGIN_DEG) or bbox
    bbox = tuple(round(float(v), 6) for v in bbox)
    print(f"Mode: {'dev ward ' + config.DEV_WARD if config.DEV_MODE else 'city'}; bbox={bbox}")

    print("Loading census:", ", ".join(p.name for p in files))
    trees = pd.concat([census.load_census(p, bbox) for p in files], ignore_index=True)
    print(f"  {len(trees):,} census points inside bbox")

    print("Loading OSM (downloads on first run)...")
    layers = osm.download(bbox, config.DATA_RAW / "osm")
    for name, df in layers.items():
        _write(df, name)

    print("Cleaning (test records, dedup, species, snapping, wards)...")
    n0 = len(trees)
    trees = clean.clean_census(trees, layers["edges"], ward_polys)
    trees["access_node"] = snap.access_nodes(trees, layers["edges"])  # graph node for routing
    print(f"  dropped {n0 - len(trees):,} test/duplicate records; "
          f"species known for {trees['species_clean'].notna().mean():.0%} "
          f"({trees['species_in_list'].mean():.0%} in the curated list); "
          f"{trees['near_road'].mean():.0%} within {config.SNAP_MAX_DIST_M:.0f} m of a road")

    if config.DEV_MODE:
        in_ward = trees["ward"].fillna("").str.casefold() == config.DEV_WARD.casefold()
        if in_ward.any():
            trees = trees.loc[in_ward].reset_index(drop=True)
            print(f"  restricted to ward '{config.DEV_WARD}': {len(trees):,} trees")
        else:
            print(f"  no ward named '{config.DEV_WARD}'; keeping the bbox subset")
    trees["extra"] = trees["extra"].map(json.dumps)
    _write(trees, "trees")

    print("Fetching Open-Meteo forecast...")
    try:
        _write(openmeteo.fetch_forecast(bbox), "forecast")
    except Exception as exc:  # noqa: BLE001 - network is optional for the rest of the pipeline
        print(f"  skipped forecast: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
