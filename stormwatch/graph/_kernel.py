"""Label-setting search kernel shared by Dijkstra and ALT A* (SPEC 5.1).

Problem: single-source shortest paths on a CSR graph with non-negative weights, optionally
stopping at a target, at a distance cut-off, and guided by landmark lower bounds.

Idea: Dijkstra with a hand-written array binary heap and LAZY DELETION: a node may be
pushed several times; stale entries (node already settled) are skipped when popped, so no
decrease-key is needed. The heap key is g(v) + h(v), where h is the ALT landmark bound
  h(v) = max_L max( d(L,t) - d(L,v),  d(v,L) - d(t,L),  0 )
(triangle inequality on a directed graph; with zero landmarks h = 0 and this is plain
Dijkstra). These potentials are consistent, so each node is settled at most once.
Infinite landmark distances are handled so the bound stays admissible: inf - x means v
cannot reach t (prune), x - inf and inf - inf give no information (skipped).

Time: O((n + m) log m) with lazy deletion (at most m + 1 heap entries) plus O(L) per
heuristic evaluation. Space: O(n + m).

The function is written in the numba-compatible subset of Python: graph/dijkstra.py
compiles it with @njit, or runs the same source as plain Python when config.USE_NUMBA
is False.
"""

from __future__ import annotations

import numpy as np


def search(indptr, indices, weight, source, target, cutoff, lm_fwd, lm_bwd):
    """Returns (dist, pred_slot, settled_count). target < 0 means "all nodes"."""
    n = len(indptr) - 1
    dist = np.full(n, np.inf)
    pred = np.full(n, -1, dtype=np.int64)
    done = np.zeros(n, dtype=np.bool_)
    cap = len(indices) + 1
    hkey = np.empty(cap, dtype=np.float64)  # binary min-heap on key, values in hval
    hval = np.empty(cap, dtype=np.int64)
    n_lm = lm_fwd.shape[0]

    dist[source] = 0.0
    hkey[0] = 0.0
    hval[0] = source
    size = 1
    settled = 0
    while size > 0:
        # ---- pop min (swap last into root, sift down)
        key, v = hkey[0], hval[0]
        size -= 1
        if size > 0:
            k_last, v_last = hkey[size], hval[size]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and hkey[c + 1] < hkey[c]:
                    c += 1
                if hkey[c] >= k_last:
                    break
                hkey[i], hval[i] = hkey[c], hval[c]
                i = c
            hkey[i], hval[i] = k_last, v_last
        if done[v]:
            continue  # stale entry (lazy deletion)
        if key > cutoff:
            break
        done[v] = True
        settled += 1
        if v == target:
            break
        dv = dist[v]
        for s in range(indptr[v], indptr[v + 1]):
            u = indices[s]
            w = weight[s]
            if done[u] or w == np.inf:
                continue
            nd = dv + w
            if nd >= dist[u]:
                continue
            dist[u] = nd
            pred[u] = s
            # ---- ALT potential h(u)
            h = 0.0
            if target >= 0:
                for li in range(n_lm):
                    a = lm_fwd[li, target] - lm_fwd[li, u]
                    b = lm_bwd[li, u] - lm_bwd[li, target]
                    if not np.isnan(a) and a > h:  # NaN = inf - inf: no information
                        h = a
                    if not np.isnan(b) and b > h:
                        h = b
            if h == np.inf:
                continue  # u cannot reach the target
            # ---- push (append, sift up)
            k_new = nd + h
            i = size
            size += 1
            while i > 0:
                p = (i - 1) // 2
                if hkey[p] <= k_new:
                    break
                hkey[i], hval[i] = hkey[p], hval[p]
                i = p
            hkey[i], hval[i] = k_new, u
    # Only settled labels are final; tentative ones (early stop / cut-off) are reported
    # as unreachable so callers never read a non-shortest distance.
    for i in range(n):
        if not done[i]:
            dist[i] = np.inf
            pred[i] = -1
    return dist, pred, settled
