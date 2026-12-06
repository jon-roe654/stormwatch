"""Adaptive Large Neighbourhood Search for the team orienteering problem (SPEC 5.6c).

Problem: city-scale selection + routing: K crews, one deadline, maximise F(S) over the
trees visited (submodular surrogate by default; modular for comparison with the ILP).

Idea (Ropke & Pisinger 2006): start from greedy insertion; each iteration
  destroy 10-30% of stops with an operator picked by adaptive roulette weight:
    random | worst-ratio (lowest loss / time saved) | Shaw-related (stops close to a random
    seed stop in travel time) | route removal (empty one crew);
  repair with greedy insertion (gain / delta-time) or regret-2 insertion, first WITHOUT
    the trees just removed (removal tabu), then with them: greedy insertion is
    deterministic, so without the tabu it puts the removed trees straight back and the
    search cycles on its start (measured: ~80% of iterations rebuilt the same tree set);
  local search: 2-opt within routes, relocate within / between routes, then re-insert;
  accept by simulated annealing on F (T0 = ALNS_T0_FRAC x initial F, geometric cooling);
  operator scores: new best 33, improved 9, accepted 3; every ALNS_SEGMENT iterations
  w <- (1 - r) w + r * score / uses.
Feasibility of each insertion is O(1) via forward slack (routes.py); objective deltas are
O(1) via cached segment sums (objective.py).

Time: until the time budget; one iteration is O(K L n) for the insertion sweeps.
Space: O(n + K L).
"""

from __future__ import annotations

import math
import time

import numpy as np

from stormwatch import config
from stormwatch.plan.instance import Instance
from stormwatch.plan.objective import Objective
from stormwatch.plan.routes import Solution, greedy_insertion, relocate, two_opt

DESTROY = ("random", "worst", "shaw", "route")
REPAIR = ("greedy", "regret")


def _destroy(sol: Solution, op: str, rng: np.random.Generator) -> list[int]:
    """Remove stops with operator `op`; returns the removed trees."""
    stops = [i for r in sol.routes for i in r]
    if not stops:
        return []
    lo, hi = config.ALNS_REMOVE_FRAC
    k = max(1, round(rng.uniform(lo, hi) * len(stops)))
    if op == "random":
        out = list(rng.choice(stops, size=min(k, len(stops)), replace=False))
    elif op == "worst":
        T = sol.inst.travel
        ratio = []
        for r in sol.routes:
            for p, i in enumerate(r):
                a = 0 if p == 0 else r[p - 1] + 1
                b = r[p + 1] + 1 if p + 1 < len(r) else None
                saved = T[a, i + 1] + sol.inst.service + (T[i + 1, b] - T[a, b] if b else 0.0)
                ratio.append((sol.obj.loss(i) / max(saved, 1e-9), i))
        out = [i for _, i in sorted(ratio)[:k]]
    elif op == "shaw":
        seed = int(rng.choice(stops))
        d = sol.inst.travel[seed + 1, np.array(stops) + 1]
        out = [stops[j] for j in np.argsort(d)[:k]]
    else:  # route removal
        nonempty = [r for r in sol.routes if r]
        out = list(nonempty[int(rng.integers(len(nonempty)))])
    for i in out:
        sol.remove(int(i))
    return [int(i) for i in out]


def _pick(weights: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(weights), p=weights / weights.sum()))


def alns(inst: Instance, budget_s: float = config.ALNS_TIME_BUDGET_S, mode: str = "concave",
         init: Solution | None = None, seed: int = config.ALNS_SEED,
         max_iter: int | None = None) -> tuple[Solution, dict]:
    """Best solution found and run statistics. init: warm start (re-planning)."""
    rng = np.random.default_rng(seed)
    obj = Objective(inst.q, inst.seg, inst.weight, mode=mode)
    cur = Solution(inst, obj, init.routes if init is not None else None)
    greedy_insertion(cur)
    best_routes, best_v = [list(r) for r in cur.routes], cur.value
    temp = max(config.ALNS_T0_FRAC * max(best_v, 1e-9), 1e-12)
    wd, wr = np.ones(len(DESTROY)), np.ones(len(REPAIR))
    sd, sr = np.zeros(len(DESTROY)), np.zeros(len(REPAIR))
    ud, ur = np.zeros(len(DESTROY)), np.zeros(len(REPAIR))
    s_best, s_imp, s_acc = config.ALNS_SCORES
    t0, it, history = time.perf_counter(), 0, []
    log = {op: {"used": 0, "accepted": 0, "improved": 0, "new_best": 0} for op in DESTROY}
    while time.perf_counter() - t0 < budget_s and (max_iter is None or it < max_iter):
        it += 1
        old_routes, old_v = [list(r) for r in cur.routes], cur.value
        d, r = _pick(wd, rng), _pick(wr, rng)
        removed = _destroy(cur, DESTROY[d], rng)
        two_opt(cur)
        relocate(cur)
        regret = REPAIR[r] == "regret"
        if config.ALNS_REMOVAL_TABU:
            greedy_insertion(cur, pool=np.setdiff1d(np.arange(inst.n), removed), regret=regret)
        greedy_insertion(cur, regret=regret)
        new_v = cur.value
        score = 0.0
        if new_v > best_v + 1e-12:
            best_routes, best_v, score = [list(x) for x in cur.routes], new_v, s_best
            log[DESTROY[d]]["new_best"] += 1
        elif new_v > old_v + 1e-12:
            score = s_imp
            log[DESTROY[d]]["improved"] += 1
        elif rng.random() < math.exp((new_v - old_v) / temp):
            score = s_acc
            log[DESTROY[d]]["accepted"] += 1
        else:
            cur = Solution(inst, obj, old_routes)  # reject: restore
        log[DESTROY[d]]["used"] += 1
        sd[d] += score
        sr[r] += score
        ud[d] += 1
        ur[r] += 1
        temp *= config.ALNS_COOLING
        if it % config.ALNS_SEGMENT == 0:
            rho = config.ALNS_REACTION
            wd = np.where(ud > 0, (1 - rho) * wd + rho * sd / np.maximum(ud, 1), wd) + 1e-3
            wr = np.where(ur > 0, (1 - rho) * wr + rho * sr / np.maximum(ur, 1), wr) + 1e-3
            sd[:], sr[:], ud[:], ur[:] = 0, 0, 0, 0
        history.append(best_v)
    best = Solution(inst, obj, best_routes)
    stats = {"iterations": it, "seconds": time.perf_counter() - t0, "best": best_v,
             "destroy_weights": dict(zip(DESTROY, wd.round(3))),
             "repair_weights": dict(zip(REPAIR, wr.round(3))), "history": history,
             "operators": log}
    return best, stats
