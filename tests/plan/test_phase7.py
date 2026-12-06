"""Fibonacci heap, cascade update, re-planner and replay simulator."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.graph.cascade import HospitalAccess
from stormwatch.graph.dijkstra import dijkstra
from stormwatch.heaps.fibonacci_heap import FibonacciHeap
from stormwatch.plan.greedy import ours_greedy
from stormwatch.plan.replanner import Replanner
from stormwatch.sim.replay import evaluate, sample_falls, segment_harm
from tests.graph.strategies import digraphs
from tests.plan.conftest import make_instance


@settings(max_examples=150)
@given(ops=st.lists(st.tuples(st.sampled_from("pdcx"), st.integers(0, 29),
                              st.floats(-1000, 1000)), max_size=120))
def test_fibonacci_heap_matches_reference(ops):
    h, ref = FibonacciHeap(30), {}
    for op, item, key in ops:
        if op == "p" and item not in ref:
            h.push(item, key)
            ref[item] = key
        elif op == "d" and item in ref and key <= ref[item]:
            h.decrease_key(item, key)
            ref[item] = key
        elif op == "x" and item in ref:
            h.delete(item)
            del ref[item]
        elif op == "c" and ref:
            it, k = h.pop()
            assert k == min(ref.values())
            del ref[it]
        assert len(h) == len(ref)
    out = [h.pop()[1] for _ in range(len(ref))]
    assert out == sorted(ref.values())


@settings(max_examples=60, deadline=None)
@given(g=digraphs(max_n=15, max_m=50), data=st.data())
def test_cascade_equals_recompute(g, data):
    hosp = np.array(sorted(data.draw(st.sets(st.integers(0, g.n - 1), min_size=1, max_size=3))))
    acc = HospitalAccess(g, hosp)
    if g.m == 0:
        return
    blocked = data.draw(st.sets(st.sampled_from(g.edge_id.tolist()), max_size=4))
    acc.block_edges(blocked)
    w = g.weight.copy()
    w[np.isin(g.edge_id, list(blocked))] = np.inf
    full = np.min([dijkstra(g.reverse().with_weights(w_rev(g, w)), int(h)).dist
                   for h in hosp], axis=0)
    assert np.allclose(acc.access(), full, equal_nan=False)


def w_rev(g, w):
    """Weights of g.reverse() slots matching edge ids of g."""
    r = g.reverse()
    lookup = dict(zip(g.edge_id.tolist(), w.tolist()))
    return np.array([lookup[e] for e in r.edge_id.tolist()])


def test_replanner_ticks_and_freezes():
    inst = make_instance(n=20, crews=2, seed=4, deadline=4000.0)
    rp = Replanner(inst)
    sol, lat = rp.replan(budget_s=0.3)
    assert sol.feasible() and lat < 5
    first = [r[0] for r in sol.routes if r]
    rp.forecast_tick(np.arange(5), inst.q[:5] * 0.1)
    sol2, _ = rp.replan(budget_s=0.3)
    assert [r[0] for r in sol2.routes if r][: len(first)] == first  # current stops frozen
    rp.crew_report(first[0])
    assert first[0] not in rp.heap and all(first[0] not in r for r in rp.solution.routes)


def test_replay_metrics():
    inst = make_instance(n=15, crews=2, seed=1)
    rng = np.random.default_rng(0)
    f = sample_falls(inst.q, np.zeros(inst.n, bool), rng, 5000)
    assert np.allclose(f.mean(0), inst.q, atol=0.03)
    assert segment_harm(np.zeros((1, inst.n), bool), inst.seg, inst.weight)[0] == 0
    m = evaluate(inst, ours_greedy(inst), rng, fell=np.ones(inst.n, bool))
    assert 0 < m["harm_captured_exact"] <= 1 and 0 < m["trees_reached"] <= 1
    assert m["harm_captured_mc"] == pytest.approx(m["harm_captured_exact"], abs=0.15)
