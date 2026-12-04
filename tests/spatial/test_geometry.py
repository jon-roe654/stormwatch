import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import Point, Polygon

from stormwatch.spatial.geometry import assign_polygons, point_in_polygon, point_segment_distance

OUTER = np.array([[0, 0], [10, 0], [10, 10], [5, 14], [0, 10]], float)  # non-convex top
HOLE = np.array([[3, 3], [7, 3], [7, 7], [3, 7]], float)
REF = Polygon(OUTER, [HOLE])
c = st.floats(-2, 16, allow_nan=False)


def test_point_segment_distance() -> None:
    assert point_segment_distance(5, 3, 0, 0, 10, 0) == (3.0, 0.5)
    d, t = point_segment_distance(-4, 3, 0, 0, 10, 0)
    assert (d, t) == (5.0, 0.0)
    assert point_segment_distance(1, 1, 2, 2, 2, 2)[0] == np.hypot(1, 1)


@given(c, c)
def test_pip_matches_shapely(x: float, y: float) -> None:
    p = Point(x, y)
    if REF.boundary.distance(p) < 1e-9:
        return  # boundary points are implementation-defined
    assert point_in_polygon(x, y, [OUTER, HOLE]) == REF.contains(p)


def test_assign_polygons() -> None:
    polys = [("A", [[OUTER]]), ("B", [[OUTER + 20], [OUTER + 40]])]
    got = assign_polygons(np.array([1, 21, 41, 100.0]), np.array([1, 21, 41, 100.0]), polys)
    assert got == ["A", "B", "B", None]
