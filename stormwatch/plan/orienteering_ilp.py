"""Exact team orienteering ILP for small instances (SPEC 5.6b) - PuLP + CBC.

Problem: ground truth for small wards (<= ILP_MAX_TREES trees, <= ILP_MAX_CREWS crews):
choose and route trees to maximise the MODULAR objective sum W_seg(i) rho q_i y_i.

Formulation: nodes 0 = depot, 1..n = trees, n + 1 = virtual end (routes end anywhere).
  x_ijk in {0, 1}: crew k drives i -> j;  y_ik in {0, 1}: crew k inspects i;
  a_ik >= 0: arrival time of crew k at i.
  each crew leaves the depot at most once and reaches the end once if it leaves;
  flow conservation: in-flow = out-flow = y_ik at every tree;
  each tree visited by at most one crew;
  time windows (MTZ-style bounds): a_ik in [t_0i, tau - s];
  time propagation with an arc-specific big-M (also eliminates subtours):
     a_jk >= a_ik + s + t_ij - M_ij (1 - x_ijk),  M_ij = tau + t_ij - t_0j
  (the smallest M valid given the bounds on a_ik and a_jk; s_depot = 0, a_depot = 0);
  symmetry breaking: crews are identical, so crew k is used only if crew k - 1 is;
  time-knapsack cut: sum_i (s + min_j t_ji) y_ik <= tau for each crew (every visited tree
  costs its service plus at least its cheapest incoming leg; valid, and it stops the LP
  relaxation from using fractional arcs to dodge travel time).
Legs with infinite travel are not created. The greedy-insertion solution is passed to CBC
as a warm start, and the LP relaxation of this tightened model is solved first: its value
is an upper bound, so a time-limited run reports gap-to-bound, not only an incumbent.

Time: exponential worst case (NP-hard); CBC with a time limit. Space: O(K n^2) variables.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from stormwatch import config
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective
from stormwatch.plan.routes import Solution, greedy_insertion


def solve_ilp(inst: Instance, time_limit_s: float = config.ILP_TIME_LIMIT_S,
              rho: float = config.RHO) -> dict:
    """{'routes', 'objective', 'status', 'seconds', 'optimal', 'lp_bound', 'gap_to_bound'}
    (routes: candidate indices). 'optimal' is False when CBC stopped at the time limit
    with an incumbent only; 'lp_bound' is the LP-relaxation value (an upper bound)."""
    import pulp

    n, K = inst.n, inst.n_crews
    if n > config.ILP_MAX_TREES or K > config.ILP_MAX_CREWS:
        raise ValueError(f"ILP is for <= {config.ILP_MAX_TREES} trees and "
                         f"<= {config.ILP_MAX_CREWS} crews")
    T, s, tau = inst.travel, inst.service, inst.deadline
    end = n + 1
    trees = range(1, n + 1)

    def t(i, j):  # travel between model nodes; the virtual end is free to reach
        return 0.0 if j == end else T[i, j]

    arcs = [(i, j) for i in [0, *trees] for j in [*trees, end]
            if i != j and np.isfinite(t(i, j)) and t(i, j) + s <= tau + 1e-9]
    prob = pulp.LpProblem("team_orienteering", pulp.LpMaximize)
    x = {(i, j, k): pulp.LpVariable(f"x_{i}_{j}_{k}", cat="Binary") for i, j in arcs
         for k in range(K)}
    y = {(i, k): pulp.LpVariable(f"y_{i}_{k}", cat="Binary") for i in trees for k in range(K)}
    a = {(i, k): pulp.LpVariable(f"a_{i}_{k}", min(T[0, i], tau - s), tau - s)
         for i in trees for k in range(K)}
    profit = {i: inst.weight[inst.seg[i - 1]] * rho * inst.q[i - 1] for i in trees}
    prob += pulp.lpSum(profit[i] * y[i, k] for i in trees for k in range(K))
    out_of = {v: [(i, j) for i, j in arcs if i == v] for v in [0, *trees]}
    into = {v: [(i, j) for i, j in arcs if j == v] for v in [*trees, end]}
    cheapest_in = {v: min((T[i, v] for i, _ in into[v]), default=tau) for v in trees}
    for k in range(K):
        prob += pulp.lpSum(x[i, j, k] for i, j in out_of[0]) <= 1
        prob += (pulp.lpSum(x[i, j, k] for i, j in into[end])
                 == pulp.lpSum(x[i, j, k] for i, j in out_of[0]))
        for v in trees:
            prob += pulp.lpSum(x[i, j, k] for i, j in into[v]) == y[v, k]
            prob += pulp.lpSum(x[i, j, k] for i, j in out_of[v]) == y[v, k]
        for i, j in arcs:
            if j == end or i == 0:  # depot legs: a_jk >= t_0j is the variable's lower bound
                continue
            big_m = max(tau + T[i, j] - T[0, j], 0.0)
            prob += a[j, k] >= a[i, k] + s + T[i, j] - big_m * (1 - x[i, j, k])
        prob += pulp.lpSum((s + cheapest_in[v]) * y[v, k] for v in trees) <= tau
        if k > 0:  # symmetry breaking across identical crews
            prob += (pulp.lpSum(x[i, j, k] for i, j in out_of[0])
                     <= pulp.lpSum(x[i, j, k - 1] for i, j in out_of[0]))
    for v in trees:
        prob += pulp.lpSum(y[v, k] for k in range(K)) <= 1
    lp_bound = _lp_bound(prob)
    _warm_start(inst, x, y, a, out_of, end)
    t0 = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_s, warmStart=True))
    secs = time.perf_counter() - t0
    routes = []
    for k in range(K):
        route, cur = [], 0
        while True:
            nxt = [j for (i, j) in out_of[cur] if (x[i, j, k].value() or 0) > 0.5]
            if not nxt or nxt[0] == end:
                break
            cur = nxt[0]
            route.append(cur - 1)
        routes.append(route)
    status = pulp.LpStatus[prob.status]
    obj = float(pulp.value(prob.objective) or 0.0)
    optimal = status == "Optimal" and secs < 0.95 * time_limit_s  # CBC says Optimal on timeout
    bound = obj if optimal else max(lp_bound, obj)
    return {"routes": routes, "objective": obj, "status": status, "seconds": secs,
            "optimal": optimal, "lp_bound": lp_bound,
            "gap_to_bound": 0.0 if bound <= 0 else (bound - obj) / bound}


def _lp_bound(prob) -> float:
    """Value of the LP relaxation (all binaries relaxed to [0, 1]): an upper bound."""
    import pulp

    ints = [v for v in prob.variables() if v.cat == pulp.LpInteger]
    for v in ints:  # relax in place (PuLP copies share variables), restore afterwards
        v.cat = pulp.LpContinuous
    try:
        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        return float(pulp.value(prob.objective) or 0.0)
    finally:
        for v in ints:
            v.cat = pulp.LpInteger


def _warm_start(inst: Instance, x: dict, y: dict, a: dict, out_of: dict, end: int) -> None:
    """Set the greedy-insertion routes as CBC's initial solution (modular objective)."""
    sol = Solution(inst, Objective(inst.q, inst.seg, inst.weight, mode="modular"))
    greedy_insertion(sol)
    for var in (*x.values(), *y.values()):
        var.setInitialValue(0)
    for k, route in enumerate(sorted(sol.routes, key=len, reverse=True)):  # used crews first
        nodes = [0, *[i + 1 for i in route], end]
        for i, j in itertools.pairwise(nodes):
            if (i, j, k) in x:
                x[i, j, k].setInitialValue(1)
        for i, arr in zip(route, sol.arrivals(sol.routes.index(route))):
            y[i + 1, k].setInitialValue(1)
            a[i + 1, k].setInitialValue(arr)
