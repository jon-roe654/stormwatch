"""Exact team orienteering ILP for small instances (SPEC 5.6b) - PuLP + CBC.

Problem: ground truth for small wards (<= ILP_MAX_TREES trees, <= ILP_MAX_CREWS crews):
choose and route trees to maximise the MODULAR objective sum W_seg(i) rho q_i y_i.

Formulation: nodes 0 = depot, 1..n = trees, n + 1 = virtual end (routes end anywhere).
  x_ijk in {0, 1}: crew k drives i -> j;  y_ik in {0, 1}: crew k inspects i;
  a_ik >= 0: arrival time of crew k at i.
  each crew leaves the depot at most once and reaches the end once if it leaves;
  flow conservation: in-flow = out-flow = y_ik at every tree;
  each tree visited by at most one crew;
  time propagation (big-M, also eliminates subtours):
     a_jk >= a_ik + s_i + t_ij - M (1 - x_ijk),  s_depot = 0, a_depot = 0;
  deadline: a_ik + s <= tau.  M = tau + max service + max finite travel.
Legs with infinite travel are not created.

Time: exponential worst case (NP-hard); CBC with a time limit. Space: O(K n^2) variables.
"""

from __future__ import annotations

import time

import numpy as np

from stormwatch import config
from stormwatch.plan.instance import Instance


def solve_ilp(inst: Instance, time_limit_s: float = config.ILP_TIME_LIMIT_S,
              rho: float = config.RHO) -> dict:
    """{'routes', 'objective', 'status', 'seconds', 'optimal'} (routes: candidate indices).
    'optimal' is False when CBC stopped at the time limit with an incumbent only."""
    import pulp

    n, K = inst.n, inst.n_crews
    if n > config.ILP_MAX_TREES or K > config.ILP_MAX_CREWS:
        raise ValueError(f"ILP is for <= {config.ILP_MAX_TREES} trees and "
                         f"<= {config.ILP_MAX_CREWS} crews")
    T, s, tau = inst.travel, inst.service, inst.deadline
    end = n + 1
    trees = range(1, n + 1)
    finite = T[np.isfinite(T)]
    M = tau + s + (finite.max() if finite.size else 0.0)

    def t(i, j):  # travel between model nodes; the virtual end is free to reach
        return 0.0 if j == end else T[i, j]

    arcs = [(i, j) for i in [0, *trees] for j in [*trees, end]
            if i != j and np.isfinite(t(i, j)) and t(i, j) + s <= tau + 1e-9]
    prob = pulp.LpProblem("team_orienteering", pulp.LpMaximize)
    x = {(i, j, k): pulp.LpVariable(f"x_{i}_{j}_{k}", cat="Binary") for i, j in arcs
         for k in range(K)}
    y = {(i, k): pulp.LpVariable(f"y_{i}_{k}", cat="Binary") for i in trees for k in range(K)}
    a = {(i, k): pulp.LpVariable(f"a_{i}_{k}", 0, tau) for i in trees for k in range(K)}
    profit = {i: inst.weight[inst.seg[i - 1]] * rho * inst.q[i - 1] for i in trees}
    prob += pulp.lpSum(profit[i] * y[i, k] for i in trees for k in range(K))
    out_of = {v: [(i, j) for i, j in arcs if i == v] for v in [0, *trees]}
    into = {v: [(i, j) for i, j in arcs if j == v] for v in [*trees, end]}
    for k in range(K):
        prob += pulp.lpSum(x[i, j, k] for i, j in out_of[0]) <= 1
        prob += (pulp.lpSum(x[i, j, k] for i, j in into[end])
                 == pulp.lpSum(x[i, j, k] for i, j in out_of[0]))
        for v in trees:
            prob += pulp.lpSum(x[i, j, k] for i, j in into[v]) == y[v, k]
            prob += pulp.lpSum(x[i, j, k] for i, j in out_of[v]) == y[v, k]
            prob += a[v, k] + s <= tau
        for i, j in arcs:
            if j == end:
                continue
            if i == 0:
                prob += a[j, k] >= T[0, j] - M * (1 - x[i, j, k])
            else:
                prob += a[j, k] >= a[i, k] + s + T[i, j] - M * (1 - x[i, j, k])
    for v in trees:
        prob += pulp.lpSum(y[v, k] for k in range(K)) <= 1
    t0 = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_s))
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
    return {"routes": routes, "objective": obj, "status": status, "seconds": secs,
            "optimal": status == "Optimal" and secs < 0.95 * time_limit_s}  # CBC says Optimal on timeout
