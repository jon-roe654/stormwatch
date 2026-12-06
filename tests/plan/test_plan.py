"""Objective, heap, lazy greedy, routes, ALNS, ILP, recursive greedy and baselines."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap
from stormwatch.plan import baselines
from stormwatch.plan.alns import alns
from stormwatch.plan.greedy import lazy_greedy, ours_greedy, select, selection_costs
from stormwatch.plan.objective import (
    Objective,
    exact_harm,
    exact_prevented,
    supermodular_counterexample,
)
from stormwatch.plan.orienteering_ilp import solve_ilp
from stormwatch.plan.recursive_greedy import recursive_greedy
from stormwatch.plan.routes import Solution, greedy_insertion, relocate, two_opt
from tests.plan.conftest import make_instance


def obj_of(inst, mode="concave"):
    return Objective(inst.q, inst.seg, inst.weight, mode=mode)


@settings(max_examples=100)
@given(seed=st.integers(0, 10_000), a=st.sets(st.integers(0, 11)), b=st.sets(st.integers(0, 11)),
       i=st.integers(0, 11))
def test_objective_submodular_and_incremental(seed, a, b, i):
    inst = make_instance(seed=seed)
    o = obj_of(inst)
    small, big = a, a | b
    o.reset(small)
    assert o.value == pytest.approx(o.evaluate(small))
    g_small = o.gain(i) if i not in small else 0.0
    o.reset(big)
    g_big = o.gain(i) if i not in big else 0.0
    if i not in big:
        assert g_small >= g_big - 1e-12  # diminishing returns
    assert o.evaluate(big) >= o.evaluate(small) - 1e-12  # monotone
    for x in list(big):
        o.remove(x)
    assert o.value == pytest.approx(0.0, abs=1e-12)


def test_modular_mode_is_additive(inst):
    o = obj_of(inst, "modular")
    total = o.evaluate(range(inst.n))
    assert total == pytest.approx(sum(o.evaluate([i]) for i in range(inst.n)))
    with pytest.raises(ValueError):
        Objective(inst.q, inst.seg, inst.weight, mode="cubic")


def test_exact_model_is_supermodular():
    g = supermodular_counterexample()
    assert g["gain_given_empty"] < g["gain_given_{0}"] < g["gain_given_{0,1}"]
    q, seg, w = np.array([0.5, 0.5]), np.array([0, 0]), np.array([1.0])
    assert exact_harm(q, seg, w, []) == pytest.approx(0.75)
    assert exact_prevented(q, seg, w, [0, 1], rho=1.0) == pytest.approx(0.75)


@settings(max_examples=100)
@given(ops=st.lists(st.tuples(st.sampled_from("pucd"), st.integers(0, 19),
                              st.floats(-100, 100)), max_size=80))
def test_indexed_heap_matches_reference(ops):
    h, ref = IndexedBinaryHeap(20), {}
    for op, item, key in ops:
        if op == "p" and item not in ref:
            h.push(item, key)
            ref[item] = key
        elif op == "u" and item in ref:
            h.change_key(item, key)
            ref[item] = key
        elif op == "d" and item in ref:
            h.delete(item)
            del ref[item]
        elif op == "c" and ref:
            it, k = h.pop()
            assert k == min(ref.values())
            del ref[it]
        assert len(h) == len(ref)
    while ref:
        it, k = h.pop()
        assert k == min(ref.values()) and ref.pop(it) == k
    with pytest.raises(IndexError):
        h.pop()


def test_lazy_greedy_equals_plain_greedy(inst):
    cost = selection_costs(inst)
    budget = cost.sum() * 0.4
    o = obj_of(inst)
    lazy, evals = lazy_greedy(o, cost, budget)
    o.reset()
    plain, spent = [], 0.0
    while True:
        cands = [i for i in range(inst.n) if i not in plain and cost[i] <= budget - spent]
        if not cands:
            break
        b = max(cands, key=lambda i: (o.gain(i) / cost[i], -i))
        if o.gain(b) <= 0:
            break
        o.add(b)
        plain.append(b)
        spent += cost[b]
    assert o.evaluate(lazy) == pytest.approx(o.evaluate(plain))
    assert evals <= inst.n * (len(lazy) + 1)


def test_partial_enumeration_not_worse(inst):
    cost = selection_costs(inst)
    budget = cost.sum() * 0.3
    o = obj_of(inst)
    g = o.evaluate(select(o, cost, budget))
    e = o.evaluate(select(o, cost, budget, enumerate_seeds=True))
    assert e >= g - 1e-12


def test_insertion_costs_match_brute_force(inst):
    sol = Solution(inst, obj_of(inst), [[0, 3], [5]])
    cand = np.array([1, 2, 4])
    delta, crew, pos = sol.insertion_costs(cand)
    for c, d, k, p in zip(cand, delta, crew, pos):
        best = min((sol.route_time(r[:j] + [c] + r[j:]) - sol.end[kk], kk, j)
                   for kk, r in enumerate(sol.routes) for j in range(len(r) + 1)
                   if sol.route_time(r[:j] + [c] + r[j:]) <= inst.deadline)
        assert d == pytest.approx(best[0])


@pytest.mark.parametrize("seed", range(5))
def test_planners_feasible(seed):
    inst = make_instance(n=15, crews=2, seed=seed)
    sols = {"ours": ours_greedy(inst), "alns": alns(inst, budget_s=5, max_iter=40)[0],
            "fifo": baselines.fifo(inst, [3, 1]), "random": baselines.random_order(inst),
            "risk": baselines.risk_greedy(inst, inst.q), "impact": baselines.impact_greedy(inst)}
    for name, s in sols.items():
        assert s.feasible(), name
        flat = [i for r in s.routes for i in r]
        assert len(flat) == len(set(flat)), name
        assert s.value == pytest.approx(s.obj.evaluate(flat)), name
    assert sols["alns"].value >= sols["ours"].value * 0.95  # ALNS starts from insertion


def test_local_search_keeps_stops_and_shortens(inst):
    sol = Solution(inst, obj_of(inst))
    greedy_insertion(sol)
    before_set, before_t = sol.routed(), sol.end.sum()
    two_opt(sol)
    relocate(sol)
    assert sol.routed() == before_set and sol.end.sum() <= before_t + 1e-6 and sol.feasible()


def brute_force_top(inst, profit):
    """Best modular profit over all assignments of trees to crews (or none)."""
    best = 0.0
    for assign in product(range(inst.n_crews + 1), repeat=inst.n):
        total, ok = 0.0, True
        for k in range(inst.n_crews):
            stops = [i for i, a in enumerate(assign) if a == k + 1]
            if stops and min(Solution.route_time(_S(inst), list(p))
                             for p in permutations(stops)) > inst.deadline:
                ok = False
                break
            total += sum(profit[i] for i in stops)
        if ok:
            best = max(best, total)
    return best


class _S:
    def __init__(self, inst):
        self.inst = inst


def test_ilp_equals_brute_force_and_bounds_alns():
    inst = make_instance(n=6, crews=2, seed=3, deadline=1200.0)
    o = obj_of(inst, "modular")
    profit = [o.evaluate([i]) for i in range(inst.n)]
    res = solve_ilp(inst, time_limit_s=30)
    assert res["status"] == "Optimal"
    assert res["objective"] == pytest.approx(brute_force_top(inst, profit), rel=1e-6)
    sol = Solution(inst, o, res["routes"])
    assert sol.feasible() and sol.value == pytest.approx(res["objective"], rel=1e-6)
    a, _ = alns(inst, mode="modular", budget_s=5, max_iter=60)
    assert a.value <= res["objective"] + 1e-6
    with pytest.raises(ValueError):
        solve_ilp(make_instance(n=41))


def test_recursive_greedy_feasible_and_bounded():
    inst = make_instance(n=5, crews=1, seed=2, deadline=1500.0)
    route, v = recursive_greedy(inst)
    sol = Solution(inst, obj_of(inst), [route])
    assert sol.feasible() and v == pytest.approx(sol.value)
    best = max((obj_of(inst).evaluate(p) for r in range(1, 6) for p in permutations(range(5), r)
                if Solution.route_time(_S(inst), list(p)) <= inst.deadline), default=0.0)
    assert v <= best + 1e-9 and v >= 0.3 * best


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 10_000), crews=st.integers(1, 2), n=st.integers(3, 6))
def test_tight_ilp_equals_brute_force_and_lp_bounds_it(seed, crews, n):
    """Tightened ILP (MTZ bounds, arc big-M, symmetry breaking, warm start) is still exact,
    and its LP relaxation is a valid upper bound."""
    inst = make_instance(n=n, crews=crews, seed=seed, deadline=1500.0)
    o = obj_of(inst, "modular")
    profit = [o.evaluate([i]) for i in range(inst.n)]
    res = solve_ilp(inst, time_limit_s=30)
    assert res["optimal"]
    assert res["objective"] == pytest.approx(brute_force_top(inst, profit), rel=1e-6, abs=1e-9)
    assert res["lp_bound"] >= res["objective"] - 1e-6
    assert res["gap_to_bound"] == 0.0
    assert Solution(inst, o, res["routes"]).feasible()
