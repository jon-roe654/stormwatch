"""Budgeted submodular selection by lazy greedy, and the Ours-G planner (SPEC 5.6a).

Problem: choose trees maximising the submodular F(S) subject to a total time budget
sum cost_i <= B (B = crews x deadline), then route them.

Idea: cost_i = service time + estimated travel (mean time to its TRAVEL_EST_NEIGHBOURS
nearest candidates). Cost-benefit greedy repeatedly takes argmax gain_i / cost_i. Because
gains only shrink as S grows (submodularity), a stale gain is an upper bound: keep
ratios in a max-heap (indexed binary heap, negated keys), pop the top, recompute its gain;
if it is still the best, take it, else push it back with the fresh value (Minoux's lazy
evaluation). Return the better of the greedy set and the best single affordable tree:
Khuller-Moss-Naor give (1 - 1/sqrt(e)) for this pair. With partial enumeration over all
seed sets of size PARTIAL_ENUM_SEED completed greedily the bound is (1 - 1/e), at O(n^3)
times the cost.
Ours-G: greedy selection, then cheapest-insertion routing of the selected trees in
decreasing gain order, then greedy insertion of any other tree that still fits.

Time: lazy greedy O(n log n) heap work plus gain evaluations (typically far fewer than the
O(n^2) of plain greedy); partial enumeration O(n^{d+1} log n). Space: O(n).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from stormwatch import config
from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective
from stormwatch.plan.routes import Solution, greedy_insertion


def selection_costs(inst: Instance) -> np.ndarray:
    """service + mean travel to the nearest TRAVEL_EST_NEIGHBOURS candidates (or depot)."""
    T = inst.travel[1:, 1:].copy()
    np.fill_diagonal(T, np.inf)
    k = min(config.TRAVEL_EST_NEIGHBOURS, max(1, inst.n - 1))
    near = np.sort(np.minimum(T, T.T), axis=1)[:, :k] if inst.n > 1 else inst.travel[:1, 1:].T
    est = np.where(np.isfinite(near), near, np.nan)
    est = np.nan_to_num(np.nanmean(est, axis=1), nan=float(np.nanmax(inst.travel[0, 1:][
        np.isfinite(inst.travel[0, 1:])], initial=0.0)))
    return inst.service + est


def lazy_greedy(obj: Objective, cost: np.ndarray, budget: float, seed: tuple[int, ...] = (),
                ) -> tuple[list[int], int]:
    """Cost-benefit lazy greedy from `seed`; returns (chosen, gain evaluations)."""
    n = len(cost)
    obj.reset(seed)
    chosen, spent, evals = list(seed), float(cost[list(seed)].sum()), 0
    heap = IndexedBinaryHeap(n)
    for i in range(n):
        if i not in seed and cost[i] <= budget - spent:
            evals += 1
            heap.push(i, -obj.gain(i) / cost[i])
    while len(heap):
        i, _neg = heap.pop()
        if cost[i] > budget - spent:
            continue
        evals += 1
        fresh = obj.gain(i) / cost[i]
        if len(heap) == 0 or fresh >= -heap.peek()[1] - 1e-15:
            if fresh <= 0:
                break
            obj.add(i)
            chosen.append(i)
            spent += cost[i]
        else:
            heap.push(i, -fresh)
    return chosen, evals


def select(obj: Objective, cost: np.ndarray, budget: float, enumerate_seeds: bool = False,
           ) -> list[int]:
    """Best of (lazy greedy, best singleton), or partial enumeration when asked."""
    if enumerate_seeds:
        best, best_v = [], -1.0
        n, d = len(cost), min(config.PARTIAL_ENUM_SEED, len(cost))
        for size in range(1, d + 1):
            for seed in combinations(range(n), size):
                if cost[list(seed)].sum() > budget:
                    continue
                chosen = lazy_greedy(obj, cost, budget, seed)[0] if size == d else list(seed)
                v = obj.evaluate(chosen)
                if v > best_v:
                    best, best_v = chosen, v
        obj.reset(best)
        return best
    chosen, _ = lazy_greedy(obj, cost, budget)
    afford = [i for i in range(len(cost)) if cost[i] <= budget]
    if afford:
        single = max(afford, key=lambda i: obj.evaluate([i]))
        if obj.evaluate([single]) > obj.evaluate(chosen):
            chosen = [single]
    obj.reset(chosen)
    return chosen


def ours_greedy(inst: Instance, mode: str = "concave") -> Solution:
    """Ours-G: lazy submodular selection + insertion routing + fill-in."""
    obj = Objective(inst.q, inst.seg, inst.weight, mode=mode)
    chosen = select(obj, selection_costs(inst), inst.n_crews * inst.deadline)
    gains = {i: obj.evaluate([i]) for i in chosen}
    sol = Solution(inst, obj)
    for i in sorted(chosen, key=lambda i: -gains[i]):
        delta, crew, pos = sol.insertion_costs(np.array([i]))
        if np.isfinite(delta[0]):
            sol.insert(i, int(crew[0]), int(pos[0]))
    greedy_insertion(sol)
    return sol
