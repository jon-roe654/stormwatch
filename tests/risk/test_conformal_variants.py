"""Severity-grouped and weighted conformal screens (risk/conformal_variants.py)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.risk.abstain import SplitConformal
from stormwatch.risk.conformal_variants import (
    fit_logistic,
    gust_tercile,
    severity_sets,
    weighted_sets,
    weighted_threshold,
)


def draw(rng, n, shift=0.0):
    z = rng.normal(-4 + shift, 1.5, n)
    p = 1 / (1 + np.exp(-z))
    return p, rng.random(n) < p


def test_logistic_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000)])
    t = rng.random(20000) < 1 / (1 + np.exp(-(X @ np.array([-0.5, 1.5]))))
    assert np.allclose(fit_logistic(X, t.astype(float), ridge=1e-6), [-0.5, 1.5], atol=0.08)


@settings(max_examples=30, deadline=None)
@given(scores=st.lists(st.floats(0, 1), min_size=5, max_size=60), alpha=st.floats(0.05, 0.3))
def test_unit_weights_equal_split_conformal_quantile(scores, alpha):
    s = np.array(scores)
    q = weighted_threshold(s, np.ones(len(s)), np.ones(1), alpha)[0]
    n = len(s)
    level = np.ceil((n + 1) * (1 - alpha))
    expected = np.inf if level > n else np.sort(s)[int(level) - 1]
    assert q == expected


def test_severity_single_group_equals_mondrian():
    rng = np.random.default_rng(1)
    p, y = draw(rng, 3000)
    pt, _ = draw(rng, 500)
    a = severity_sets(p, y, np.zeros(3000, int), pt, 0)
    b = SplitConformal(mondrian=True).fit(p, y).sets(pt)
    assert (a == b).all()
    assert list(gust_tercile([10, 20, 30], np.array([15, 25]))) == [0, 1, 2]


def test_weighted_keeps_class_coverage_without_shift():
    rng = np.random.default_rng(2)
    p, y = draw(rng, 20000)
    pt, yt = draw(rng, 20000)
    sets = weighted_sets(p, y, pt, alpha=0.1)
    assert sets[yt, 1].mean() >= 0.85  # falls caught (nominal 0.9, finite-sample slack)
    assert sets[~yt, 0].mean() >= 0.85
