"""Algorithm Lab endpoints (SPEC 7 page 7): live comparisons for the viva."""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter

from stormwatch.api.state import STATE
from stormwatch.graph.astar_alt import astar, select_landmarks
from stormwatch.graph.csr import from_frames
from stormwatch.graph.dijkstra import dijkstra, dijkstra_pairing
from stormwatch.heaps.fibonacci_heap import FibonacciHeap
from stormwatch.heaps.indexed_binary_heap import IndexedBinaryHeap
from stormwatch.heaps.pairing_heap import PairingHeap
from stormwatch.strings.aho_corasick import AhoCorasick
from stormwatch.strings.kmp import kmp_find_all
from stormwatch.strings.normalise import normalise

router = APIRouter(prefix="/lab", tags=["algorithm lab"])
_cache: dict = {}


def _graph():
    if "g" not in _cache:
        t = STATE.tables
        _cache["g"] = from_frames(t["nodes"], t["edges"])
        _cache["lm"] = select_landmarks(_cache["g"])
    return _cache["g"], _cache["lm"]


@router.get("/shortest-path")
def shortest_path(pairs: int = 50, seed: int = 0) -> dict:
    g, lm = _graph()
    rng = np.random.default_rng(seed)
    out = {"dijkstra_binary": [0, 0.0], "dijkstra_pairing": [0, 0.0], "alt_astar": [0, 0.0]}
    for _ in range(pairs):
        s, t = (int(x) for x in rng.integers(0, g.n, 2))
        for name, fn in (("dijkstra_binary", lambda: dijkstra(g, s, t)),  # noqa: B023
                         ("dijkstra_pairing", lambda: dijkstra_pairing(g, s, t)),  # noqa: B023
                         ("alt_astar", lambda: astar(g, s, t, lm))):  # noqa: B023
            t0 = time.perf_counter()
            r = fn()
            out[name][0] += r.settled
            out[name][1] += time.perf_counter() - t0
    return {k: {"nodes_settled_avg": v[0] / pairs, "ms_avg": 1e3 * v[1] / pairs}
            for k, v in out.items()}


@router.get("/matching")
def matching(text: str = "portia tree near 41st cross road near 29th main road broken branch") -> dict:
    pats = [t.text for t in STATE.resolver.terms]
    norm = normalise(text)
    tb = time.perf_counter()
    auto = AhoCorasick(pats)  # built once per gazetteer in production (Resolver)
    t0 = time.perf_counter()
    ac = auto.find(norm)
    t1 = time.perf_counter()
    km = kmp_find_all(norm, pats)
    t2 = time.perf_counter()
    return {"patterns": len(pats), "matches": [pats[p] for _, _, p in ac],
            "aho_corasick_build_ms": 1e3 * (t0 - tb), "aho_corasick_ms": 1e3 * (t1 - t0), "repeated_kmp_ms": 1e3 * (t2 - t1),
            "agree": sorted(ac) == sorted(km)}


@router.get("/heaps")
def heaps(n: int = 5000, ops: int = 20000) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for name, cls in (("binary", IndexedBinaryHeap), ("pairing", PairingHeap),
                      ("fibonacci", FibonacciHeap)):
        h, keys = cls(n), rng.uniform(0, 1e6, n)
        for i in range(n):
            h.push(i, float(keys[i]))
        t0 = time.perf_counter()
        for _ in range(ops):
            i = int(rng.integers(n))
            keys[i] *= 0.9
            h.decrease_key(i, float(keys[i]))
        out[name] = {"decrease_key_us": 1e6 * (time.perf_counter() - t0) / ops}
    return out
