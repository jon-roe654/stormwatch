"""Maximum s-t flow and minimum cut (SPEC 5.2).

Problem: given a directed network with edge capacities, find a maximum flow from s to t,
the flow on every edge, and a minimum s-t cut.

Idea: build the paired-arc residual network once (FlowNetwork), then run either Dinic or
FIFO push-relabel from graph/_flow_kernel.py (numba @njit when config.USE_NUMBA, plain
Python otherwise). Edge flow = cap - residual on the forward arc. The min cut is the set of
edges leaving the residual-reachable set of s.

Time: Dinic O(n^2 m), push-relabel O(n^3); network build O(m log m); min cut O(n + m).
Space: O(n + m).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from stormwatch import config
from stormwatch.graph import _flow_kernel

Method = Literal["dinic", "push_relabel"]
_jit: dict[str, object] = {}


def _kernel(name: str, use_numba: bool | None):
    """The named kernel: numba-compiled or plain Python."""
    fn = getattr(_flow_kernel, name)
    if not (config.USE_NUMBA if use_numba is None else use_numba):
        return fn
    if name not in _jit:
        from numba import njit

        _jit[name] = njit(cache=True)(fn)
    return _jit[name]


@dataclass(frozen=True)
class FlowNetwork:
    n: int
    tails: np.ndarray  # (m,) int64
    heads: np.ndarray  # (m,) int64
    cap: np.ndarray  # (m,) float64
    adj_ptr: np.ndarray  # (n + 1,) CSR over arcs leaving each node
    adj: np.ndarray  # (2m,) arc ids; arc 2i = edge i forward, 2i+1 = its reverse
    arc_head: np.ndarray  # (2m,) int64


@dataclass(frozen=True)
class FlowResult:
    value: float
    flow: np.ndarray  # (m,) flow on each input edge
    source_side: np.ndarray  # (n,) bool: reachable from s in the final residual graph
    cut_edges: np.ndarray  # indices of input edges crossing the min cut
    work: int  # Dinic phases or push-relabel relabels


def build_network(n: int, tails: np.ndarray, heads: np.ndarray, cap: np.ndarray) -> FlowNetwork:
    """Paired-arc residual network for edges tails[i] -> heads[i] with capacity cap[i]."""
    tails = np.asarray(tails, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    cap = np.asarray(cap, dtype=np.float64)
    if not (len(tails) == len(heads) == len(cap)):
        raise ValueError("tails, heads and cap must have equal length")
    if len(tails) and (min(tails.min(), heads.min()) < 0 or max(tails.max(), heads.max()) >= n):
        raise ValueError("node index out of range")
    if np.any(cap < 0) or np.any(np.isnan(cap)):
        raise ValueError("capacities must be non-negative")
    m = len(tails)
    arc_tail = np.empty(2 * m, dtype=np.int64)
    arc_head = np.empty(2 * m, dtype=np.int64)
    arc_tail[0::2], arc_tail[1::2] = tails, heads
    arc_head[0::2], arc_head[1::2] = heads, tails
    adj = np.argsort(arc_tail, kind="stable").astype(np.int64)
    adj_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(arc_tail, minlength=n), out=adj_ptr[1:])
    return FlowNetwork(n, tails, heads, cap, adj_ptr, adj, arc_head)


def max_flow(
    net: FlowNetwork,
    s: int,
    t: int,
    method: Method = "dinic",
    use_numba: bool | None = None,
) -> FlowResult:
    """Maximum s-t flow with per-edge flows and a minimum cut."""
    if not (0 <= s < net.n and 0 <= t < net.n):
        raise IndexError("s or t out of range")
    if s == t:
        raise ValueError("s and t must differ")
    res = np.zeros(2 * len(net.cap), dtype=np.float64)
    res[0::2] = net.cap
    eps = config.FLOW_EPS
    if method not in ("dinic", "push_relabel"):
        raise ValueError(f"unknown method {method!r}")
    value, work = _kernel(method, use_numba)(net.adj_ptr, net.adj, net.arc_head, res, s, t, eps)
    level = _kernel("bfs_levels", use_numba)(net.adj_ptr, net.adj, net.arc_head, res, s, eps)
    side = level >= 0
    flow = np.clip(net.cap - res[0::2], 0.0, None)
    cut = np.flatnonzero(side[net.tails] & ~side[net.heads] & (net.cap > 0))
    return FlowResult(float(value), flow, side, cut, int(work))


def cut_capacity(net: FlowNetwork, result: FlowResult) -> float:
    """Total capacity of the min-cut edges (equals the flow value at optimality)."""
    return float(net.cap[result.cut_edges].sum())
