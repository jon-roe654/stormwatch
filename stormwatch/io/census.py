"""Loader for the Bengaluru tree census (SPEC 4): OpenCity GeoJSON, KMZ or KML.

Attribute names are matched case-insensitively against config.CENSUS_COLUMNS, so schema
changes between snapshots do not break loading. Unrecognised attributes are kept in an
`extra` dict column. The ~240 MB GeoJSON export has one feature per line, so it is
streamed line by line and filtered to a bbox while reading (falls back to json.load
for other layouts).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from stormwatch.config import CENSUS_COLUMNS, CensusColumns
from stormwatch.io.kml import read_kml

_NUM = re.compile(r"[-+]?\d*\.?\d+")
CENSUS_FIELDS = ["tree_id", "census_id", "lon", "lat", "species_raw", "girth_cm", "height_m",
                 "ward", "census_zone", "extra"]
CENSUS_SUFFIXES = {".kmz", ".kml", ".geojson", ".json"}

Record = tuple[float, float, dict[str, str]]  # (lon, lat, attributes)
BBox = tuple[float, float, float, float]


def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_")


def _to_float(v: object) -> float:
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUM.search(str(v).replace(",", ""))
    return float(m.group()) if m else np.nan


def _pick(attrs: dict[str, str], names: tuple[str, ...]) -> str | None:
    for n in names:
        if attrs.get(n) not in (None, ""):
            return str(attrs[n])
    return None


def _inside(lon: float, lat: float, bbox: BBox | None) -> bool:
    return bbox is None or (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3])


def records_to_frame(records: Iterable[Record], cols: CensusColumns = CENSUS_COLUMNS) -> pd.DataFrame:
    """Build the census frame (CENSUS_FIELDS) from (lon, lat, attrs) records."""
    used = set(cols.species + cols.girth + cols.height + cols.ward + cols.zone + cols.census_id)
    rows = []
    for lon, lat, raw in records:
        attrs = {_norm_key(k): v for k, v in raw.items()}
        rows.append({
            "census_id": _pick(attrs, cols.census_id),
            "lon": float(lon),
            "lat": float(lat),
            "species_raw": _pick(attrs, cols.species),
            "girth_cm": _to_float(_pick(attrs, cols.girth)),
            "height_m": _to_float(_pick(attrs, cols.height)),
            "ward": _pick(attrs, cols.ward),
            "census_zone": _pick(attrs, cols.zone),
            "extra": {k: v for k, v in attrs.items() if k not in used},
        })
    df = pd.DataFrame(rows, columns=CENSUS_FIELDS)
    df["tree_id"] = np.arange(len(df), dtype=np.int64)
    return df


def _kml_records(path: Path, bbox: BBox | None) -> Iterator[Record]:
    for pm in read_kml(path):
        if pm.point is not None and _inside(*pm.point, bbox):
            attrs = dict(pm.attrs)
            if pm.name:
                attrs.setdefault("name", pm.name)
            yield pm.point[0], pm.point[1], attrs


def _feature_record(f: dict, bbox: BBox | None) -> Record | None:
    g = f.get("geometry") or {}
    if g.get("type") != "Point":
        return None
    lon, lat = g["coordinates"][:2]
    if not _inside(lon, lat, bbox):
        return None
    return lon, lat, {k: v for k, v in (f.get("properties") or {}).items() if v is not None}


def _geojson_records(path: Path, bbox: BBox | None) -> Iterator[Record]:
    with path.open(encoding="utf-8") as fh:
        streamed = False
        for line in fh:
            s = line.strip().rstrip(",")
            if not s.startswith('{"type": "Feature"') and not s.startswith('{"type":"Feature"'):
                continue
            streamed = True
            rec = _feature_record(json.loads(s), bbox)
            if rec is not None:
                yield rec
    if not streamed:  # not one-feature-per-line: parse the whole document
        for f in json.loads(path.read_text(encoding="utf-8")).get("features", []):
            rec = _feature_record(f, bbox)
            if rec is not None:
                yield rec


def load_census(path: str | Path, bbox: BBox | None = None) -> pd.DataFrame:
    """Load census points (optionally only those inside bbox) into CENSUS_FIELDS columns."""
    path = Path(path)
    if path.suffix.lower() in {".geojson", ".json"}:
        return records_to_frame(_geojson_records(path, bbox))
    return records_to_frame(_kml_records(path, bbox))


def find_census_files(raw_dir: Path) -> list[Path]:
    """Census files under data/raw/: supported formats whose name mentions trees or census."""
    files = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in CENSUS_SUFFIXES)
    return [p for p in files if re.search(r"tree|census", p.name, re.IGNORECASE)]
