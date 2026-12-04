"""Open-Meteo hourly wind / gust / rain loader for a bounding box (SPEC 4).

The bbox is covered by a regular lat/lon grid (config.WEATHER_GRID_STEP_DEG); each grid
point becomes a forecast cell. One HTTP request fetches all cells (the API accepts
comma-separated coordinate lists). No API key is required.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import requests

from stormwatch import config

FORECAST_FIELDS = ["cell_id", "lat", "lon", "ts", "wind_ms", "gust_ms", "rain_mm"]


def grid_points(
    bbox: tuple[float, float, float, float], step: float = config.WEATHER_GRID_STEP_DEG
) -> list[tuple[float, float]]:
    """Cell centres (lat, lon) covering bbox; at least one point (the bbox centre)."""
    w, s, e, n = bbox
    lats = np.arange(s + step / 2, n, step)
    lons = np.arange(w + step / 2, e, step)
    if len(lats) == 0:
        lats = np.array([(s + n) / 2])
    if len(lons) == 0:
        lons = np.array([(w + e) / 2])
    return [(round(float(a), 4), round(float(o), 4)) for a in lats for o in lons]


def parse_response(payload: Any) -> pd.DataFrame:
    """Flatten an Open-Meteo JSON response (one location or a list) into FORECAST_FIELDS."""
    locs = payload if isinstance(payload, list) else [payload]
    frames = []
    for cell_id, loc in enumerate(locs):
        h = loc["hourly"]
        frames.append(pd.DataFrame({
            "cell_id": cell_id,
            "lat": float(loc["latitude"]),
            "lon": float(loc["longitude"]),
            "ts": pd.to_datetime(h["time"]),
            "wind_ms": np.asarray(h["wind_speed_10m"], dtype=float),
            "gust_ms": np.asarray(h["wind_gusts_10m"], dtype=float),
            "rain_mm": np.asarray(h["precipitation"], dtype=float),
        }))
    if not frames:
        return pd.DataFrame(columns=FORECAST_FIELDS)
    return pd.concat(frames, ignore_index=True)[FORECAST_FIELDS]


def fetch_forecast(
    bbox: tuple[float, float, float, float], days: int = config.WEATHER_FORECAST_DAYS
) -> pd.DataFrame:
    """Hourly forecast (wind in m/s, rain in mm) for every grid cell in bbox."""
    pts = grid_points(bbox)
    params = {
        "latitude": ",".join(str(p[0]) for p in pts),
        "longitude": ",".join(str(p[1]) for p in pts),
        "hourly": ",".join(config.OPEN_METEO_HOURLY),
        "wind_speed_unit": "ms",
        "timezone": "Asia/Kolkata",
        "forecast_days": days,
    }
    r = requests.get(config.OPEN_METEO_URL, params=params, timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    return parse_response(r.json())
