"""OpenStreetMap loaders: drive network, hospitals / fire stations, power lines (SPEC 4).

OSMnx is used only to DOWNLOAD data. Travel times, nearest-node lookups and every
graph algorithm are computed by stormwatch's own code.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stormwatch import config
from stormwatch.io.projection import to_utm
from stormwatch.spatial.kdtree import KDTree

_NUM = re.compile(r"\d+(\.\d+)?")


def _first(v: Any) -> Any:
    return v[0] if isinstance(v, list) and v else v


def parse_speed_kmh(maxspeed: Any, road_class: str) -> float:
    """Speed from an OSM maxspeed tag, falling back to the road-class default."""
    v = _first(maxspeed)
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    if isinstance(v, str):
        m = _NUM.search(v)
        if m:
            kmh = float(m.group())
            return kmh * 1.609344 if "mph" in v else kmh
    return config.ROAD_CLASS_SPEED_KMH.get(road_class, config.DEFAULT_SPEED_KMH)


def parse_lanes(lanes: Any) -> float:
    v = _first(lanes)
    try:
        return float(v) if v is not None and float(v) > 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def graph_to_frames(G: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert an OSMnx MultiDiGraph (lon 'x', lat 'y') into node and edge tables."""
    nodes = pd.DataFrame(
        [(int(n), float(d["x"]), float(d["y"])) for n, d in G.nodes(data=True)],
        columns=["node_id", "lon", "lat"],
    )
    nodes["is_hospital"] = False
    nodes["is_depot"] = False
    rows = []
    for u, v, k, d in G.edges(keys=True, data=True):
        road_class = str(_first(d.get("highway", "unclassified")))
        length = float(d.get("length", 0.0))
        speed = parse_speed_kmh(d.get("maxspeed"), road_class)
        geom = d.get("geometry")
        if geom is not None:
            coords = [list(map(float, c[:2])) for c in geom.coords]
        else:
            coords = [[G.nodes[u]["x"], G.nodes[u]["y"]], [G.nodes[v]["x"], G.nodes[v]["y"]]]
        rows.append({
            "u": int(u), "v": int(v), "key": int(k), "length_m": length,
            "travel_s": length / (speed / 3.6), "speed_kmh": speed, "road_class": road_class,
            "lanes": parse_lanes(d.get("lanes")), "name": str(_first(d.get("name")) or ""),
            "coords": coords,
        })
    edges = pd.DataFrame(rows)
    edges.insert(0, "edge_id", np.arange(len(edges), dtype=np.int64))
    return nodes, edges


def features_to_points(gdf: Any, kind: str) -> pd.DataFrame:
    """Centroids (lon, lat) of OSM features such as hospitals."""
    if gdf is None or len(gdf) == 0:
        return pd.DataFrame(columns=["kind", "name", "lon", "lat"])
    cent = gdf.geometry.to_crs(config.CRS_UTM43N).centroid.to_crs(config.CRS_WGS84)
    names = gdf["name"] if "name" in gdf.columns else pd.Series([""] * len(gdf))
    return pd.DataFrame({"kind": kind, "name": names.fillna("").astype(str).values,
                         "lon": cent.x.values, "lat": cent.y.values})


def lines_to_frame(gdf: Any) -> pd.DataFrame:
    """Power lines as coordinate lists (LineStrings only)."""
    rows = []
    if gdf is not None:
        for geom, tag in zip(gdf.geometry, gdf.get("power", [""] * len(gdf))):
            if geom is not None and geom.geom_type == "LineString":
                rows.append({"power": str(tag), "coords": [list(c[:2]) for c in geom.coords]})
    return pd.DataFrame(rows, columns=["power", "coords"])


def mark_nearest_nodes(nodes: pd.DataFrame, pts: pd.DataFrame, column: str) -> pd.DataFrame:
    """Set nodes[column] = True on the graph node nearest each point (own k-d tree)."""
    nodes = nodes.copy()
    if len(pts) == 0 or len(nodes) == 0:
        return nodes
    tree = KDTree(np.column_stack(to_utm(nodes["lon"].values, nodes["lat"].values)))
    px, py = to_utm(pts["lon"].values, pts["lat"].values)
    for x, y in zip(px, py):
        _, idx = tree.query((x, y), k=1)
        nodes.loc[nodes.index[idx[0]], column] = True
    return nodes


def expand_bbox(bbox: tuple[float, float, float, float], km: float) -> tuple[float, ...]:
    """bbox grown by `km` on every side (degrees scaled by latitude)."""
    w, s, e, n = bbox
    dlat = km / 111.32
    dlon = dlat / np.cos(np.radians((s + n) / 2))
    return (w - dlon, s - dlat, e + dlon, n + dlat)


def _features(ox: Any, bbox: tuple, tags: dict) -> Any:
    """OSM features, retrying server errors; None if the area truly has none."""
    for attempt in range(1, config.OSM_RETRIES + 2):
        try:
            return ox.features_from_bbox(bbox, tags)
        except ox._errors.InsufficientResponseError:
            print(f"  no OSM features for {tags}")
            return None
        except Exception as exc:  # noqa: BLE001 - Overpass rate limits / timeouts
            wait = config.OSM_RETRY_WAIT_S * 2 ** (attempt - 1)
            print(f"  OSM query {tags} failed ({exc.__class__.__name__}), attempt {attempt}; "
                  f"retrying in {wait:.0f} s")
            time.sleep(wait)
    print(f"  giving up on {tags}; that layer will be empty", file=sys.stderr)
    return None


def download(bbox: tuple[float, float, float, float], cache_dir: Path) -> dict[str, pd.DataFrame]:
    """Download (or read the cached) OSM layers for bbox = (west, south, east, north)."""
    import osmnx as ox

    cache_dir.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir / "http_cache")
    if config.OVERPASS_URL:
        ox.settings.overpass_url = config.OVERPASS_URL
    tag = "_".join(f"{v:.4f}" for v in bbox).replace(".", "p")
    gpath = cache_dir / f"drive_{tag}.graphml"  # keyed by bbox so a new ward re-downloads
    if gpath.exists():
        G = ox.load_graphml(gpath)
    else:
        G = ox.graph_from_bbox(bbox, network_type=config.OSM_NETWORK_TYPE)
        ox.save_graphml(G, gpath)
    nodes, edges = graph_to_frames(G)
    # SPEC 5.2 uses hospitals within 8 km of a ward, so search a wider box than the roads.
    poi_bbox = expand_bbox(bbox, config.HOSPITAL_SEARCH_KM)
    # Feature queries go to their own endpoint: the mirror can answer them with an empty
    # result instead of an error, which would silently drop every hospital.
    ox.settings.overpass_url = config.OVERPASS_POI_URL
    hospitals = features_to_points(_features(ox, poi_bbox, config.HOSPITAL_TAGS), "hospital")
    if hospitals.empty:
        raise RuntimeError("no hospitals within the search radius: the Overpass answer is "
                           "incomplete (retry later or set STORMWATCH_OVERPASS_POI_URL)")
    fire = features_to_points(_features(ox, poi_bbox, config.FIRE_STATION_TAGS), "fire_station")
    w, s, e, n = bbox  # only hospitals inside the road graph's box get a graph node
    local = hospitals[hospitals["lon"].between(w, e) & hospitals["lat"].between(s, n)]
    nodes = mark_nearest_nodes(nodes, local, "is_hospital")
    pois = pd.concat([hospitals, fire], ignore_index=True)
    power = lines_to_frame(_features(ox, bbox, config.POWER_LINE_TAGS))
    return {"nodes": nodes, "edges": edges, "pois": pois, "power_lines": power}
