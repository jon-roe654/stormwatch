"""Minimal KML / KMZ reader for point and polygon placemarks.

Reads attributes from ExtendedData (<Data name=..><value>, <SimpleData name=..>) and,
as a fallback, from two-column HTML tables in <description> (the format many KMZ exports,
including OpenCity's, use). Namespaces are ignored so KML 2.2 and gx variants both parse.
"""

from __future__ import annotations

import html
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

_TD_PAIR = re.compile(
    r"<t[dh][^>]*>(.*?)</t[dh]>\s*<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL
)
_TAG = re.compile(r"<[^>]+>")


@dataclass
class Placemark:
    name: str | None
    attrs: dict[str, str] = field(default_factory=dict)
    point: tuple[float, float] | None = None  # (lon, lat)
    polygons: list[list[np.ndarray]] = field(default_factory=list)  # parts -> rings (lon, lat)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el.iter() if _local(c.tag) == name]


def _first_text(el: ET.Element, name: str) -> str | None:
    for c in el:
        if _local(c.tag) == name:
            return (c.text or "").strip()
    return None


def _parse_coords(text: str) -> np.ndarray:
    vals = [tuple(map(float, tok.split(",")[:2])) for tok in text.split() if tok]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 2)


def _description_attrs(desc: str) -> dict[str, str]:
    out = {}
    for k, v in _TD_PAIR.findall(desc):
        key = html.unescape(_TAG.sub("", k)).strip()
        if key:
            out[key] = html.unescape(_TAG.sub("", v)).strip()
    return out


def _placemark(pm: ET.Element) -> Placemark:
    attrs: dict[str, str] = {}
    desc = _first_text(pm, "description")
    if desc:
        attrs.update(_description_attrs(desc))
    for d in _children(pm, "Data"):
        val = next((c.text for c in d if _local(c.tag) == "value"), None)
        if d.get("name") and val is not None:
            attrs[d.get("name")] = val.strip()
    for d in _children(pm, "SimpleData"):
        if d.get("name"):
            attrs[d.get("name")] = (d.text or "").strip()

    out = Placemark(name=_first_text(pm, "name"), attrs=attrs)
    for p in _children(pm, "Point"):
        c = _children(p, "coordinates")
        if c and c[0].text:
            xy = _parse_coords(c[0].text)
            if len(xy):
                out.point = (float(xy[0, 0]), float(xy[0, 1]))
                break
    for poly in _children(pm, "Polygon"):
        rings = []
        for bname in ("outerBoundaryIs", "innerBoundaryIs"):
            for b in _children(poly, bname):
                for c in _children(b, "coordinates"):
                    if c.text:
                        rings.append(_parse_coords(c.text))
        if rings:
            out.polygons.append(rings)
    return out


def read_kml_bytes(data: bytes) -> list[Placemark]:
    """Parse KML document bytes into placemarks."""
    root = ET.fromstring(data)
    return [_placemark(pm) for pm in root.iter() if _local(pm.tag) == "Placemark"]


def read_kml(path: str | Path) -> list[Placemark]:
    """Read a .kml or .kmz file (all .kml members of a KMZ are read)."""
    path = Path(path)
    if path.suffix.lower() == ".kmz":
        out: list[Placemark] = []
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.lower().endswith(".kml"):
                    out.extend(read_kml_bytes(z.read(name)))
        return out
    return read_kml_bytes(path.read_bytes())
