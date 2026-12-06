"""Rolling re-planning (SPEC 5.7, I7).

Problem: during a storm, forecasts change hourly, complaints arrive and crews report back;
the plan must be refreshed in seconds without throwing away routes crews are driving.

Idea: the candidate pool lives in an indexed max-priority queue keyed by each tree's gain
upper bound (its singleton gain rho * q_i * W, valid for a submodular F). A forecast tick
changes q for some trees: increase-key / decrease-key in place (Fibonacci or pairing heap,
or the indexed binary heap). A re-plan freezes each crew's current stop, takes the top
POOL trees from the queue, and warm-starts ALNS from the old routes with a short budget.

Time: forecast tick O(u log n) (O(u) amortised decrease-keys with a Fibonacci heap) for u
changed trees; re-plan = ALNS budget. Space: O(n).
"""

from __future__ import annotations

import time

import numpy as np

from stormwatch import config
from stormwatch.heaps.fibonacci_heap import FibonacciHeap
from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap
from stormwatch.plan.alns import alns
from stormwatch.plan.instance import Instance
from stormwatch.plan.routes import Solution

POOL = 300  # candidates handed to ALNS per re-plan


class Replanner:
    def __init__(self, inst: Instance, heap: str = "fibonacci") -> None:
        self.inst = inst
        self.heap = FibonacciHeap(inst.n) if heap == "fibonacci" else IndexedBinaryHeap(inst.n)
        self.done: set[int] = set()
        self.solution: Solution | None = None
        for i in range(inst.n):
            self.heap.push(i, -self._bound(i))

    def _bound(self, i: int) -> float:
        return config.RHO * self.inst.q[i] * self.inst.weight[self.inst.seg[i]]

    def forecast_tick(self, tree_idx: np.ndarray, new_q: np.ndarray) -> None:
        """Update q for changed trees: decrease / increase their keys in place."""
        for i, q in zip(np.asarray(tree_idx), np.asarray(new_q)):
            self.inst.q[i] = q
            if i in self.heap:
                self.heap.change_key(int(i), -self._bound(int(i)))

    def crew_report(self, i: int) -> None:
        """Tree i inspected (or found fallen): drop it from the pool and the routes."""
        self.done.add(i)
        if i in self.heap:
            self.heap.delete(i)
        if self.solution is not None:
            for r in self.solution.routes:
                if i in r:
                    r.remove(i)

    def top(self, k: int) -> list[int]:
        """Top-k pool items by bound (popped then re-inserted)."""
        out = []
        while len(self.heap) and len(out) < k:
            out.append(self.heap.pop())
        for i, key in out:
            self.heap.push(i, key)
        return [i for i, _ in out]

    def replan(self, budget_s: float = config.REPLAN_TIME_BUDGET_S, seed: int = 0) -> tuple[
            Solution, float]:
        """Warm-started ALNS over the pool; returns (solution, latency seconds)."""
        t0 = time.perf_counter()
        keep = [r[:1] for r in self.solution.routes] if self.solution else []
        frozen = {i for r in keep for i in r}
        pool = sorted(set(self.top(POOL)) | frozen)
        sub = self.inst.subset(np.array(pool, dtype=int))
        pos = {g: k for k, g in enumerate(pool)}
        init = None
        if self.solution is not None:
            routes = [[pos[i] for i in r if i in pos] for r in self.solution.routes]
            init = Solution(sub, _obj(sub), routes)
        best, _ = alns(sub, budget_s=budget_s, init=init, seed=seed)
        routes = [[pool[i] for i in r] for r in best.routes]
        for k, r in enumerate(keep):  # a crew never abandons the stop it is driving to
            if r and (not routes[k] or routes[k][0] != r[0]):
                for rr in routes:
                    if r[0] in rr:
                        rr.remove(r[0])
                routes[k].insert(0, r[0])
        self.solution = Solution(self.inst, _obj(self.inst), routes)
        return self.solution, time.perf_counter() - t0


def _obj(inst: Instance):
    from stormwatch.plan.objective import Objective

    return Objective(inst.q, inst.seg, inst.weight)
