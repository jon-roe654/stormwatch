"""2-d tree for nearest-neighbour and radius queries (SPEC 5.9).

Problem: given n points in the plane (projected metres, UTM 43N), answer
k-nearest-neighbour and fixed-radius queries quickly.

Idea: recursively split on the median coordinate (alternating x / y), using
np.argpartition for O(n) median selection, so the tree is balanced. The tree is stored
implicitly: the points are permuted so each subtree is a contiguous slice [lo, hi) with
the splitting point at mid = (lo + hi) // 2; points left of mid have coordinate <= the
median on the split axis, points right of it >= the median. Queries descend to the
nearer child first and skip a subtree whenever a lower bound on its distance to q (the
squared distance to the splitting plane) is no better than the current k-th best (kNN)
or exceeds the radius.

Time: build O(n log n); kNN / radius average O(log n + k) on well-spread data,
worst case O(n). Space: O(n) (an index permutation; no node objects).
"""

from __future__ import annotations

import heapq

import numpy as np

_LEAF_SIZE = 16  # below this a node is scanned linearly (implementation constant)


class KDTree:
    """Static 2-d tree over an (n, 2) float array."""

    def __init__(self, points: np.ndarray) -> None:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points must have shape (n, 2)")
        self.points = pts
        self.n = len(pts)
        self.idx = np.arange(self.n, dtype=np.int64)
        self._build()
        self._sorted = pts[self.idx]

    def _build(self) -> None:
        stack = [(0, self.n, 0)]
        while stack:
            lo, hi, depth = stack.pop()
            if hi - lo <= _LEAF_SIZE:
                continue
            axis = depth & 1
            mid = (lo + hi) // 2
            seg = self.idx[lo:hi]
            order = np.argpartition(self.points[seg, axis], mid - lo)
            self.idx[lo:hi] = seg[order]
            stack.append((lo, mid, depth + 1))
            stack.append((mid + 1, hi, depth + 1))

    def query(
        self, q: tuple[float, float] | np.ndarray, k: int = 1
    ) -> tuple[list[float], list[int]]:
        """k nearest points to q: (distances ascending, original indices)."""
        if self.n == 0 or k <= 0:
            return [], []
        qx, qy = float(q[0]), float(q[1])
        pts = self._sorted
        best: list[tuple[float, int]] = []  # max-heap of (-d2, sorted position)

        def worst() -> float:
            return -best[0][0] if len(best) == k else np.inf

        def consider(i: int) -> None:
            d2 = (pts[i, 0] - qx) ** 2 + (pts[i, 1] - qy) ** 2
            if len(best) < k:
                heapq.heappush(best, (-d2, i))
            elif d2 < -best[0][0]:
                heapq.heapreplace(best, (-d2, i))

        stack = [(0, self.n, 0, 0.0)]  # (lo, hi, depth, lower bound on d2)
        while stack:
            lo, hi, depth, bound = stack.pop()
            if bound >= worst():
                continue
            if hi - lo <= _LEAF_SIZE:
                for i in range(lo, hi):
                    consider(i)
                continue
            axis = depth & 1
            mid = (lo + hi) // 2
            diff = (qx if axis == 0 else qy) - pts[mid, axis]
            consider(mid)
            left, right = (lo, mid), (mid + 1, hi)
            near, far = (left, right) if diff < 0 else (right, left)
            stack.append((far[0], far[1], depth + 1, max(bound, diff * diff)))
            stack.append((near[0], near[1], depth + 1, bound))  # popped first
        out = sorted((-nd, i) for nd, i in best)
        return [float(np.sqrt(d2)) for d2, _ in out], [int(self.idx[i]) for _, i in out]

    def query_radius(self, q: tuple[float, float] | np.ndarray, r: float) -> list[int]:
        """Original indices of all points within distance r of q (unordered)."""
        qx, qy = float(q[0]), float(q[1])
        r2 = r * r
        pts = self._sorted
        found: list[int] = []
        stack = [(0, self.n, 0)]
        while stack:
            lo, hi, depth = stack.pop()
            if hi - lo <= _LEAF_SIZE:
                if hi > lo:
                    block = pts[lo:hi]
                    d2 = (block[:, 0] - qx) ** 2 + (block[:, 1] - qy) ** 2
                    found.extend(int(self.idx[lo + j]) for j in np.nonzero(d2 <= r2)[0])
                continue
            axis = depth & 1
            mid = (lo + hi) // 2
            diff = (qx if axis == 0 else qy) - pts[mid, axis]
            if (pts[mid, 0] - qx) ** 2 + (pts[mid, 1] - qy) ** 2 <= r2:
                found.append(int(self.idx[mid]))
            if diff <= r:  # ball reaches the <= median side
                stack.append((lo, mid, depth + 1))
            if diff >= -r:  # ball reaches the >= median side
                stack.append((mid + 1, hi, depth + 1))
        return found
