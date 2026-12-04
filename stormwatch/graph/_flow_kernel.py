"""Max-flow kernels: Dinic and FIFO push-relabel (SPEC 5.2).

Problem: maximum s-t flow in a directed network with non-negative real capacities.

Representation (shared by both kernels): every input edge i becomes two arcs, 2i (forward,
residual = cap_i) and 2i+1 (reverse, residual = 0), so the partner of arc a is a ^ 1.
`adj_ptr` / `adj` is a CSR list of the arcs leaving each node; `head[a]` is the arc's head
and `res[a]` its residual capacity, updated in place. Residuals <= eps count as zero.

Dinic: BFS from s builds the level graph; an iterative DFS with per-node arc pointers
(`it`) finds augmenting paths only along level-increasing residual arcs, and dead-end nodes
are cut off (level = -1). Each phase raises dist(s, t), so there are at most n phases.
  Time O(n^2 m) worst case (O(m sqrt n) on unit graphs); space O(n + m).

Push-relabel (Goldberg-Tarjan): saturate s's arcs, then repeatedly discharge an active
node (FIFO queue), pushing along admissible arcs (h[v] = h[w] + 1) and relabelling to
1 + min neighbour height when none is left. Gap heuristic: when no node is left at height
k < n, every node above k (and below n) is lifted to n + 1, since it can no longer reach t.
  Time O(n^3) for FIFO selection; space O(n + m).

min-cut helper: nodes reachable from s in the final residual graph form the source side S;
the arcs S -> V \\ S are saturated and their capacity equals the flow value (max-flow
min-cut theorem).  O(n + m).

All functions use the numba-compatible subset of Python; graph/maxflow.py compiles them
with @njit or runs the same source as plain Python when config.USE_NUMBA is False.
"""

from __future__ import annotations

import numpy as np


def bfs_levels(adj_ptr, adj, head, res, s, eps):
    """BFS distance (in arcs) from s over residual arcs; -1 if unreachable."""
    n = len(adj_ptr) - 1
    level = np.full(n, -1, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    level[s] = 0
    queue[0] = s
    lo, hi = 0, 1
    while lo < hi:
        v = queue[lo]
        lo += 1
        for k in range(adj_ptr[v], adj_ptr[v + 1]):
            a = adj[k]
            w = head[a]
            if res[a] > eps and level[w] < 0:
                level[w] = level[v] + 1
                queue[hi] = w
                hi += 1
    return level


def dinic(adj_ptr, adj, head, res, s, t, eps):
    """Augments `res` in place to a maximum flow; returns (value, phases)."""
    n = len(adj_ptr) - 1
    value = 0.0
    phases = 0
    path = np.empty(n, dtype=np.int64)  # arcs of the current DFS path
    level = np.empty(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    while True:
        # BFS level graph (inlined so the numba-compiled kernel calls nothing external)
        level[:] = -1
        level[s] = 0
        queue[0] = s
        lo, hi = 0, 1
        while lo < hi:
            v = queue[lo]
            lo += 1
            for k in range(adj_ptr[v], adj_ptr[v + 1]):
                a = adj[k]
                if res[a] > eps and level[head[a]] < 0:
                    level[head[a]] = level[v] + 1
                    queue[hi] = head[a]
                    hi += 1
        if level[t] < 0:
            break
        phases += 1
        it = adj_ptr[:-1].copy()
        while True:
            v = s
            depth = 0
            while v != t:
                advanced = False
                while it[v] < adj_ptr[v + 1]:
                    a = adj[it[v]]
                    w = head[a]
                    if res[a] > eps and level[w] == level[v] + 1:
                        path[depth] = a
                        depth += 1
                        v = w
                        advanced = True
                        break
                    it[v] += 1
                if not advanced:
                    if depth == 0:
                        break
                    level[v] = -1  # dead end: never enter v again this phase
                    depth -= 1
                    v = head[path[depth] ^ 1]  # tail of the popped arc
                    it[v] += 1
            if v != t:
                break  # s itself is a dead end: blocking flow found
            bottleneck = np.inf
            for i in range(depth):
                bottleneck = min(bottleneck, res[path[i]])
            for i in range(depth):
                res[path[i]] -= bottleneck
                res[path[i] ^ 1] += bottleneck
            value += bottleneck
    return value, phases


def push_relabel(adj_ptr, adj, head, res, s, t, eps):
    """FIFO push-relabel with the gap heuristic; returns (value, relabels)."""
    n = len(adj_ptr) - 1
    height = np.zeros(n, dtype=np.int64)
    excess = np.zeros(n, dtype=np.float64)
    count = np.zeros(2 * n + 2, dtype=np.int64)  # nodes per height
    it = adj_ptr[:-1].copy()
    queue = np.empty(n, dtype=np.int64)  # circular buffer; each node queued at most once
    queued = np.zeros(n, dtype=np.bool_)
    qhead, qsize = 0, 0
    relabels = 0
    height[s] = n
    count[0] = n - 1
    count[n] += 1
    queued[s] = True
    queued[t] = True  # s and t are never discharged
    for k in range(adj_ptr[s], adj_ptr[s + 1]):
        a = adj[k]
        d = res[a]
        if d > eps:
            w = head[a]
            res[a] -= d
            res[a ^ 1] += d
            excess[w] += d
            excess[s] -= d
            if not queued[w]:
                queued[w] = True
                queue[(qhead + qsize) % n] = w
                qsize += 1
    while qsize > 0:
        v = queue[qhead]
        qhead = (qhead + 1) % n
        qsize -= 1
        queued[v] = False
        while excess[v] > eps:
            if it[v] == adj_ptr[v + 1]:
                # relabel
                old = height[v]
                best = 2 * n
                for k in range(adj_ptr[v], adj_ptr[v + 1]):
                    a = adj[k]
                    if res[a] > eps and height[head[a]] < best:
                        best = height[head[a]]
                newh = best + 1
                newh = min(newh, 2 * n)
                count[old] -= 1
                height[v] = newh
                count[newh] += 1
                relabels += 1
                it[v] = adj_ptr[v]
                if count[old] == 0 and old < n:  # gap: nodes above `old` are cut off
                    for u in range(n):
                        if old < height[u] < n and u != s:
                            count[height[u]] -= 1
                            height[u] = n + 1
                            count[n + 1] += 1
                            it[u] = adj_ptr[u]
                continue
            a = adj[it[v]]
            w = head[a]
            if res[a] > eps and height[v] == height[w] + 1:
                d = min(res[a], excess[v])
                res[a] -= d
                res[a ^ 1] += d
                excess[v] -= d
                excess[w] += d
                if not queued[w]:
                    queued[w] = True
                    queue[(qhead + qsize) % n] = w
                    qsize += 1
            else:
                it[v] += 1
    return excess[t], relabels
