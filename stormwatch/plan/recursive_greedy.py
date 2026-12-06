"""Recursive greedy for submodular orienteering (Chekuri & Pal 2005) - theory baseline.

Problem: one crew, start at the depot, end anywhere, total time <= B: maximise the
submodular F over the visited trees.

Idea: RG(s, t, B, X, depth) returns the best s -> t path of length <= B, valued by the
marginal gain over already-chosen set X. At depth 0 the path is the direct edge. Otherwise
try every middle stop v and every budget split B1 (here RG_BUDGET_SPLITS evenly spaced
values): P1 = RG(s, v, B1, X, depth - 1), then P2 = RG(v, t, B - B1, X + P1, depth - 1);
keep the concatenation with the largest gain. Depth ceil(log2 n) gives an O(log OPT)
approximation in quasi-polynomial time (n B log n)^{O(log n)}: only for n <= RG_MAX_TREES.
Travel between stops includes the service time at the arrival stop.

Time: O((n * splits)^depth) path evaluations. Space: O(depth * n).
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np

from stormwatch import config
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective


def recursive_greedy(inst: Instance, mode: str = "concave") -> tuple[list[int], float]:
    """(route as candidate indices, F value) for a single crew."""
    n = inst.n
    if n > config.RG_MAX_TREES:
        raise ValueError(f"recursive greedy is for <= {config.RG_MAX_TREES} trees")
    obj = Objective(inst.q, inst.seg, inst.weight, mode=mode)
    cost = inst.travel[:, :] + inst.service  # leg cost into a stop includes its service
    depth = max(1, math.ceil(math.log2(max(n, 2))))

    def value(path: tuple[int, ...], base: frozenset) -> float:
        return obj.evaluate(set(base) | {v - 1 for v in path if v > 0}) - obj.evaluate(base)

    @cache
    def rg(s: int, t: int, budget: float, base: frozenset, d: int) -> tuple[tuple[int, ...], float]:
        direct = (t,) if cost[s, t] <= budget + 1e-9 else None
        best = (direct, value(direct, base)) if direct else ((), -1.0)
        if d == 0:
            return best
        for v in range(1, n + 1):
            if v in (s, t):
                continue
            for b1 in np.linspace(0, budget, config.RG_BUDGET_SPLITS + 2)[1:-1]:
                p1, g1 = rg(s, v, float(b1), base, d - 1)
                if not p1 or g1 < 0:
                    continue
                base2 = base | frozenset(x - 1 for x in p1 if x > 0)
                p2, g2 = rg(v, t, float(budget - b1), base2, d - 1)
                if not p2 or g2 < 0:
                    continue
                path = p1 + p2
                if len(set(path)) < len(path):
                    continue
                g = value(path, base)
                if g > best[1]:
                    best = (path, g)
        return best

    best_path, best_v = (), 0.0
    for t in range(1, n + 1):
        p, g = rg(0, t, float(inst.deadline), frozenset(), depth)
        if p and g > best_v:
            best_path, best_v = p, g
    return [v - 1 for v in best_path], best_v
