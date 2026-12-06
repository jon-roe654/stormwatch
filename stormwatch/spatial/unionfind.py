"""Disjoint-set union (union-find) (SPEC 5.4).

Problem: maintain a partition of {0..n-1} under "merge the sets of a and b" and
"which set is x in?".

Idea: a forest with one root per set. find() compresses the path (every visited node is
re-pointed at the root, done iteratively); union() hangs the shorter tree (by rank)
under the taller one.

Time: amortised O(alpha(n)) per operation (inverse Ackermann, < 5 in practice).
Space: O(n).
"""

from __future__ import annotations

import numpy as np


class UnionFind:
    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.parent = list(range(n))
        self.rank = [0] * n
        self.n_sets = n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge the sets of a and b; False if they were already together."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.n_sets -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def labels(self) -> np.ndarray:
        """Set label per element: 0..n_sets-1 in order of first appearance."""
        out = np.empty(len(self.parent), dtype=np.int64)
        seen: dict[int, int] = {}
        for x in range(len(self.parent)):
            out[x] = seen.setdefault(self.find(x), len(seen))
        return out
