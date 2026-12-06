"""BK-tree for fuzzy lookup under edit distance (SPEC 5.3 step 3).

Problem: given a vocabulary, return every word within edit distance k of a query.

Idea: Levenshtein distance is a metric. Each node stores a word; a child hangs off the
edge labelled d = dist(child, node). For a query q with d = dist(q, node), the triangle
inequality says only children with labels in [d - k, d + k] can hold answers. We never
need d exactly when it is large: banded_levenshtein with bound k + (largest child label)
returns "too far" in O(bound * n), and then no child label can reach [d - k, d + k].

Time: build O(V L^2) expected; query visits a fraction of nodes that shrinks as k drops,
each costing O(k' L) with the banded DP. Space: O(V).
"""

from __future__ import annotations

from stormwatch.strings.edit_distance import banded_levenshtein, levenshtein


class BKTree:
    def __init__(self, words: list[str]) -> None:
        self.root: str | None = None
        self.children: dict[str, dict[int, str]] = {}
        self.size = 0
        for w in words:
            self.add(w)

    def add(self, word: str) -> None:
        if self.root is None:
            self.root = word
            self.children[word] = {}
            self.size = 1
            return
        node = self.root
        while True:
            d = levenshtein(word, node)
            if d == 0:
                return  # already present
            nxt = self.children[node].get(d)
            if nxt is None:
                self.children[node][d] = word
                self.children[word] = {}
                self.size += 1
                return
            node = nxt

    def query(self, word: str, k: int) -> list[tuple[int, str]]:
        """All (distance, vocabulary word) within k of word, sorted by distance then word."""
        if k < 0:
            raise ValueError("k must be non-negative")
        if self.root is None:
            return []
        out: list[tuple[int, str]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            kids = self.children[node]
            bound = k + max(kids, default=0)
            d = banded_levenshtein(word, node, bound)
            if d <= k:
                out.append((d, node))
            if d > bound:
                continue  # every child label <= bound - k < d - k
            for label, child in kids.items():
                if d - k <= label <= d + k:
                    stack.append(child)
        return sorted(out)

    def nearest(self, word: str, k: int) -> tuple[str | None, int]:
        """Closest vocabulary word within k (ties: alphabetical), else (None, k + 1)."""
        hits = self.query(word, k)
        return (hits[0][1], hits[0][0]) if hits else (None, k + 1)
