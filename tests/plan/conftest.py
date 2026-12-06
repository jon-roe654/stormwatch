"""Small random planning instances on a plane (travel = distance / speed)."""

from __future__ import annotations

import numpy as np
import pytest

from stormwatch.plan.instance import Instance

SPEED = 5.0  # m/s


def make_instance(n=12, crews=2, seed=0, deadline=3000.0, service=300.0, n_seg=4) -> Instance:
    rng = np.random.default_rng(seed)
    pts = np.vstack([[0.0, 0.0], rng.uniform(-2000, 2000, (n, 2))])
    travel = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1)) / SPEED
    return Instance(tree_ids=np.arange(n) + 100, q=rng.uniform(0.05, 0.9, n),
                    seg=rng.integers(0, n_seg, n), weight=rng.uniform(0.5, 2.0, n_seg),
                    travel=travel, n_crews=crews, deadline=deadline, service=service)


@pytest.fixture
def inst():
    return make_instance()
