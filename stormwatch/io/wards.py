"""Loader for ward boundary polygons (OpenCity ward maps, KML/KMZ or GeoJSON).

The 2025 BBMP/GBA 225-ward KML stores names in `name_en` and also carries ward
population, which Phase 3 uses for the super-source capacities (SPEC 5.2).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from stormwatch.io.census import find_census_files
from stormwatch.io.kml import read_kml

WARD_NAME_KEYS = ("name_en", "ward_name", "wardname", "ward", "name", "kgisward_name")
WARD_ATTR_KEYS = {"population": ("population",), "area_km2": ("ward_area", "area")}
POLYGON_SUFFIXES = {".kmz", ".kml", ".geojson", ".json"}

Parts = list[list[np.ndarray]]  # polygon parts -> rings, lon/lat
Polygons = list[tuple[str, Parts]]


def _norm(attrs: dict) -> dict[str, str]:
    return {re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_"): v for k, v in attrs.items()}


def _name(attrs: dict[str, str], fallback: str | None) -> str | None:
    for k in WARD_NAME_KEYS:
        if attrs.get(k):
            return re.sub(r"\s+", " ", str(attrs[k])).strip()
    return fallback


def _geojson_parts(geom: dict) -> Parts:
    if geom["type"] == "Polygon":
        polys = [geom["coordinates"]]
    elif geom["type"] == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        return []
    return [[np.asarray(r, dtype=np.float64)[:, :2] for r in poly] for poly in polys]


def _read(path: Path) -> list[tuple[str, Parts, dict[str, str]]]:
    out = []
    if path.suffix.lower() in {".geojson", ".json"}:
        fc = json.loads(path.read_text(encoding="utf-8"))
        for f in fc["features"]:
            attrs = _norm({k: str(v) for k, v in (f.get("properties") or {}).items()})
            name = _name(attrs, None)
            parts = _geojson_parts(f["geometry"]) if f.get("geometry") else []
            if name and parts:
                out.append((name, parts, attrs))
        return out
    for pm in read_kml(path):
        attrs = _norm(pm.attrs)
        name = _name(attrs, pm.name)
        if name and pm.polygons:
            out.append((name, pm.polygons, attrs))
    return out


def load_wards(path: str | Path) -> Polygons:
    """Ward polygons as [(ward_name, parts)], coordinates in lon/lat."""
    return [(n, p) for n, p, _ in _read(Path(path))]


def load_ward_table(path: str | Path) -> pd.DataFrame:
    """One row per ward: name, population, area_km2 and lon/lat bounds."""
    rows = []
    for name, parts, attrs in _read(Path(path)):
        allpts = np.vstack([rings[0] for rings in parts])
        row = {"ward": name, "west": allpts[:, 0].min(), "south": allpts[:, 1].min(),
               "east": allpts[:, 0].max(), "north": allpts[:, 1].max()}
        for col, keys in WARD_ATTR_KEYS.items():
            val = next((attrs[k] for k in keys if attrs.get(k)), None)
            row[col] = float(val) if val is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=["ward", "population", "area_km2",
                                       "west", "south", "east", "north"])


def _has_polygons(path: Path) -> bool:
    """Cheap sniff of the first 1 MB for polygon geometry."""
    with path.open("rb") as fh:
        head = fh.read(1 << 20)
    return b"<Polygon" in head or b'"Polygon"' in head or b'"MultiPolygon"' in head


def find_ward_file(raw_dir: Path) -> Path | None:
    """A file named like *ward*, else any non-census polygon file in data/raw/."""
    cands = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in POLYGON_SUFFIXES)
    named = [p for p in cands if "ward" in p.name.lower()]
    if named:
        return named[0]
    census = set(find_census_files(raw_dir))
    for p in cands:
        if p not in census and p.suffix.lower() != ".kmz" and _has_polygons(p):
            return p
    return None


def ward_bbox(table: pd.DataFrame, ward: str, margin: float) -> tuple[float, ...] | None:
    """(west, south, east, north) of the ward whose name matches `ward`, plus margin."""
    hit = table[table["ward"].str.casefold() == ward.casefold()]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return (r.west - margin, r.south - margin, r.east + margin, r.north + margin)
