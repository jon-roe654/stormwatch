import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.spatial import cKDTree

from stormwatch.spatial.kdtree import KDTree

# Centimetre-resolution metres, like projected UTM input. Arbitrary floats such as 1e-240
# make squared distances underflow to 0, which differs from scipy only by rounding.
coords = st.integers(-100_000, 100_000).map(lambda v: v / 100)
point_sets = arrays(np.float64, st.tuples(st.integers(1, 120), st.just(2)), elements=coords)


@settings(max_examples=150, deadline=None)
@given(point_sets, st.tuples(coords, coords), st.integers(1, 10))
def test_knn_matches_scipy(pts: np.ndarray, q: tuple, k: int) -> None:
    k = min(k, len(pts))
    d, idx = KDTree(pts).query(q, k=k)
    ref_d, _ = cKDTree(pts).query(q, k=k)
    ref_d = np.atleast_1d(ref_d)
    np.testing.assert_allclose(d, ref_d, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.hypot(*(pts[idx] - np.asarray(q)).T), d, atol=1e-9)


@settings(max_examples=150, deadline=None)
@given(point_sets, st.tuples(coords, coords), st.floats(0, 800))
def test_radius_matches_scipy(pts: np.ndarray, q: tuple, r: float) -> None:
    got = sorted(KDTree(pts).query_radius(q, r))
    ref = sorted(cKDTree(pts).query_ball_point(q, r))
    assert got == ref


def test_duplicates_and_large() -> None:
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.uniform(0, 1e4, (5000, 2)), np.zeros((50, 2))])
    t = KDTree(pts)
    assert sorted(t.query_radius((0.0, 0.0), 1e-9)) == sorted(
        cKDTree(pts).query_ball_point((0.0, 0.0), 1e-9)
    )
    for q in rng.uniform(0, 1e4, (50, 2)):
        np.testing.assert_allclose(t.query(q, k=5)[0], cKDTree(pts).query(q, k=5)[0])


def test_bad_shape() -> None:
    with pytest.raises(ValueError):
        KDTree(np.zeros((3, 3)))
    assert KDTree(np.zeros((0, 2))).query((0, 0)) == ([], [])
