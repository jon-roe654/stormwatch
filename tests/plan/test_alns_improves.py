"""ALNS must escape a provably suboptimal greedy start (two far clusters, time for one)."""

from __future__ import annotations

import numpy as np

from stormwatch.plan.alns import alns
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective
from stormwatch.plan.routes import Solution, greedy_insertion


def two_clusters() -> Instance:
    """Tree 0 sits 10 s from the depot (gain 1); trees 1-5 sit 100 s away, 1 s apart
    (gain 1 each). Deadline 110 s, one crew: the depot -> 0 -> cluster trip is 124 s, so a
    crew serves either tree 0 or the cluster. Greedy insertion (ALNS's start) by gain/time picks tree 0 first
    (1/10 > 1/100) and is stuck at 1; the optimum is the cluster, 5."""
    n = 6
    pos = np.array([[0.0], [10.0], [100.0], [101.0], [102.0], [103.0], [104.0]])  # depot, trees
    travel = np.abs(pos - pos.T)
    travel[1, 2:] = travel[2:, 1] = 110.0  # tree 0 and the cluster are on opposite sides
    return Instance(tree_ids=np.arange(n), q=np.full(n, 0.5), seg=np.arange(n),
                    weight=np.full(n, 2.0), travel=travel, n_crews=1, deadline=110.0,
                    service=0.0)


def insertion_start(inst: Instance) -> Solution:
    s = Solution(inst, Objective(inst.q, inst.seg, inst.weight, mode="modular"))
    greedy_insertion(s)
    return s


def test_greedy_insertion_is_suboptimal_on_crafted_instance():
    inst = two_clusters()
    g = insertion_start(inst)
    assert [i for r in g.routes for i in r] == [0]


def test_alns_strictly_improves_greedy():
    inst = two_clusters()
    g = insertion_start(inst)
    best, stats = alns(inst, budget_s=2.0, mode="modular", max_iter=200)
    assert sorted(i for r in best.routes for i in r) == [1, 2, 3, 4, 5]
    assert best.value > g.value + 1e-9
    assert sum(o["new_best"] for o in stats["operators"].values()) >= 1
