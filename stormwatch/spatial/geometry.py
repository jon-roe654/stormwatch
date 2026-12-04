"""Planar geometry primitives: point-segment distance and point-in-polygon.

Problem: (a) distance from a point to a line segment; (b) whether a point lies inside a
simple polygon (possibly with holes).

Idea: (a) project the point onto the segment, clamping the parameter to [0, 1].
(b) even-odd ray casting: count crossings of a horizontal ray from the point with the
polygon's edges; an odd count means inside. Holes are handled by the same rule (a point
in a hole crosses an even number of edges in total). A bounding-box test rejects most
polygons first.

Time: (a) O(1); (b) O(m) for a polygon with m vertices. Space: O(1) extra.
"""

from __future__ import annotations

import numpy as np

Ring = np.ndarray  # (m, 2) array of vertices; closing vertex optional


def point_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float]:
    """(distance, t) from P to segment AB, where t in [0, 1] is the closest point's position."""
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0.0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
    cx, cy = ax + t * dx, ay + t * dy
    return float(np.hypot(px - cx, py - cy)), t


def _ring_crossings(px: float, py: float, ring: Ring) -> int:
    xs, ys = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    straddles = (ys > py) != (yj > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (xj - xs) * (py - ys) / (yj - ys) + xs
    return int(np.count_nonzero(straddles & (px < x_cross)))


def point_in_polygon(px: float, py: float, rings: list[Ring]) -> bool:
    """Even-odd test against a polygon given as [exterior, hole1, hole2, ...]."""
    if not rings:
        return False
    ext = rings[0]
    if not (ext[:, 0].min() <= px <= ext[:, 0].max() and ext[:, 1].min() <= py <= ext[:, 1].max()):
        return False
    return sum(_ring_crossings(px, py, r) for r in rings) % 2 == 1


def assign_polygons(
    xs: np.ndarray, ys: np.ndarray, polygons: list[tuple[str, list[list[Ring]]]]
) -> list[str | None]:
    """Name of the first polygon containing each point (None if none).

    polygons: [(name, [polygon_rings, ...]), ...] — a multipolygon is a list of parts.
    """
    boxes = []
    for name, parts in polygons:
        allpts = np.vstack([p[0] for p in parts])
        boxes.append((name, parts, allpts[:, 0].min(), allpts[:, 0].max(),
                      allpts[:, 1].min(), allpts[:, 1].max()))
    out: list[str | None] = []
    for px, py in zip(xs, ys):
        hit = None
        for name, parts, x0, x1, y0, y1 in boxes:
            if x0 <= px <= x1 and y0 <= py <= y1 and any(
                point_in_polygon(px, py, rings) for rings in parts
            ):
                hit = name
                break
        out.append(hit)
    return out
