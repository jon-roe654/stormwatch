"""Crew routes: insertion costs, deadline slack, greedy / regret insertion, local search.

Problem: maintain K crew routes from the depot under one deadline and insert / remove /
reorder stops while knowing the objective and feasibility of each move cheaply.

Idea: a route is a list of candidate indices; its end time is sum of travel + service.
Inserting i between u and v costs delta = T[u,i] + s + T[i,v] - T[u,v] (no v: T[u,i] + s).
With a single deadline and no waiting, Savelsbergh's forward time slack of every stop
equals tau - end time of the route, so feasibility is O(1): end + delta <= tau. Insertion
costs for ALL unrouted candidates at ALL positions are computed at once with numpy.
Gains come from the cached Objective (O(1) each).
Local search: 2-opt (reverse a sub-sequence), Or-opt / relocate (move one stop, within or
between routes) - all only shorten routes, buying slack for more insertions.

Time: one insertion sweep O(K L n) for L stops per route; 2-opt O(L^2) per pass.
Space: O(n + K L).
"""

from __future__ import annotations

import numpy as np

from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective


class Solution:
    def __init__(self, inst: Instance, obj: Objective, routes: list[list[int]] | None = None):
        self.inst, self.obj = inst, obj
        self.routes = [list(r) for r in routes] if routes else [[] for _ in range(inst.n_crews)]
        obj.reset([i for r in self.routes for i in r])
        self.end = np.array([self.route_time(r) for r in self.routes])

    def route_time(self, route: list[int]) -> float:
        t, prev = 0.0, 0
        for i in route:
            t += self.inst.travel[prev, i + 1] + self.inst.service
            prev = i + 1
        return t

    def copy(self) -> Solution:
        return Solution(self.inst, self.obj, self.routes)

    @property
    def value(self) -> float:
        return self.obj.value

    def routed(self) -> set[int]:
        return {i for r in self.routes for i in r}

    def feasible(self) -> bool:
        return bool(np.all(self.end <= self.inst.deadline + 1e-6))

    def arrivals(self, k: int) -> list[float]:
        """Arrival time at each stop of route k."""
        t, prev, out = 0.0, 0, []
        for i in self.routes[k]:
            t += self.inst.travel[prev, i + 1]
            out.append(t)
            t += self.inst.service
            prev = i + 1
        return out

    def insertion_costs(self, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each candidate: (best delta, crew, position), with inf where infeasible."""
        T, s = self.inst.travel, self.inst.service
        best = np.full(len(cand), np.inf)
        crew = np.full(len(cand), -1)
        pos = np.full(len(cand), -1)
        c1 = np.asarray(cand) + 1
        for k, r in enumerate(self.routes):
            prev = np.array([0] + [i + 1 for i in r])
            nxt = np.array([i + 1 for i in r] + [-1])
            d = T[np.ix_(prev, c1)] + s  # (L+1, n)
            has = nxt >= 0
            d[has] += T[np.ix_(c1, nxt[has])].T - T[prev[has], nxt[has]][:, None]
            d[~np.isfinite(d)] = np.inf
            j = d.argmin(0)
            dk = d[j, np.arange(len(c1))]
            dk[self.end[k] + dk > self.inst.deadline + 1e-6] = np.inf
            better = dk < best
            best[better], crew[better], pos[better] = dk[better], k, j[better]
        return best, crew, pos

    def insert(self, i: int, k: int, p: int) -> None:
        self.routes[k].insert(p, i)
        self.end[k] = self.route_time(self.routes[k])
        self.obj.add(i)

    def remove(self, i: int) -> None:
        for k, r in enumerate(self.routes):
            if i in r:
                r.remove(i)
                self.end[k] = self.route_time(r)
                self.obj.remove(i)
                return
        raise KeyError(i)


def greedy_insertion(sol: Solution, pool: np.ndarray | None = None, regret: bool = False) -> None:
    """Insert unrouted candidates by best gain / delta-time (or regret-2) until none fits."""
    pool = np.arange(sol.inst.n) if pool is None else np.asarray(pool)
    while True:
        routed = sol.routed()
        cand = np.array([i for i in pool if i not in routed and sol.inst.q[i] > 0], dtype=int)
        if len(cand) == 0:
            return
        delta, crew, pos = sol.insertion_costs(cand)
        ok = np.isfinite(delta)
        if not ok.any():
            return
        gain = np.array([sol.obj.gain(i) for i in cand])
        ratio = np.where(ok, gain / np.maximum(delta, 1e-9), -np.inf)
        if regret and sol.inst.n_crews > 1:
            ratio = ratio + _regret_bonus(sol, cand, gain, delta, ok)
        b = int(np.argmax(ratio))
        if gain[b] <= 0:
            return
        sol.insert(int(cand[b]), int(crew[b]), int(pos[b]))


def _regret_bonus(sol, cand, gain, delta, ok) -> np.ndarray:
    """Regret-2: how much worse the ratio gets if the best crew is not available."""
    second = np.full(len(cand), np.inf)
    end, routes = sol.end.copy(), sol.routes
    for k in range(len(routes)):
        sol_routes = [r if j == k else [] for j, r in enumerate(routes)]  # crew k alone
        sub = Solution.__new__(Solution)
        sub.inst, sub.obj, sub.routes = sol.inst, sol.obj, sol_routes
        sub.end = np.where(np.arange(len(routes)) == k, end, np.inf)
        dk, _, _ = sub.insertion_costs(cand)
        worse = dk > delta + 1e-9
        second = np.where(worse & (dk < second), dk, second)
    r2 = np.where(np.isfinite(second), gain / np.maximum(second, 1e-9), 0.0)
    return np.where(ok, gain / np.maximum(delta, 1e-9) - r2, 0.0)


def two_opt(sol: Solution) -> bool:
    """Best-improvement 2-opt within each route; True if anything changed."""
    changed = False
    for k, r in enumerate(sol.routes):
        improved = True
        while improved and len(r) >= 3:
            improved = False
            base = sol.route_time(r)
            for a in range(len(r) - 1):
                for b in range(a + 1, len(r)):
                    cand = r[:a] + r[a:b + 1][::-1] + r[b + 1:]
                    if sol.route_time(cand) < base - 1e-6:
                        r[:] = cand
                        base = sol.route_time(r)
                        improved = changed = True
        sol.end[k] = sol.route_time(r)
    return changed


def relocate(sol: Solution) -> bool:
    """Move single stops (Or-opt-1 within a route, relocate between routes) while the total
    route time drops and every route stays feasible."""
    changed = False
    for k, r in enumerate(sol.routes):
        for i in list(r):
            r.remove(i)
            t_without = sol.route_time(r)
            r_old_end = sol.end[k]
            sol.end[k] = t_without
            best = (0.0, k, None)
            for k2, r2 in enumerate(sol.routes):
                for p in range(len(r2) + 1):
                    trial = r2[:p] + [i] + r2[p:]
                    t2 = sol.route_time(trial)
                    if t2 > sol.inst.deadline + 1e-6:
                        continue
                    saving = r_old_end + sol.end[k2] - t_without - t2 if k2 != k else \
                        r_old_end - t2
                    if saving > best[0] + 1e-6:
                        best = (saving, k2, p)
            _, k2, p = best
            if p is None:
                r.insert(_best_pos(sol, r, i), i)
            else:
                sol.routes[k2].insert(p, i)
                changed = True
            sol.end[k] = sol.route_time(r)
            sol.end[k2] = sol.route_time(sol.routes[k2])
    return changed


def _best_pos(sol: Solution, r: list[int], i: int) -> int:
    return min(range(len(r) + 1), key=lambda p: sol.route_time(r[:p] + [i] + r[p:]))
