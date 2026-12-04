"""WGS84 <-> UTM 43N projection helpers (all distances in stormwatch are in metres)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Transformer

from stormwatch.config import CRS_UTM43N, CRS_WGS84


@lru_cache(maxsize=2)
def _transformer(inverse: bool) -> Transformer:
    src, dst = (CRS_UTM43N, CRS_WGS84) if inverse else (CRS_WGS84, CRS_UTM43N)
    return Transformer.from_crs(src, dst, always_xy=True)


def to_utm(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project lon/lat degrees to UTM 43N easting/northing in metres."""
    x, y = _transformer(False).transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def to_lonlat(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of to_utm."""
    lon, lat = _transformer(True).transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(lon), np.asarray(lat)
