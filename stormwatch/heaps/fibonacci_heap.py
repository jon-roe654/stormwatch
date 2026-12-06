"""Indexed Fibonacci heap (Fredman & Tarjan) with decrease-key (SPEC 5.7).

Problem: a min-priority queue over items 0..n-1 with very cheap decrease-key, for
re-planning workloads where forecast ticks lower many keys at once.

Idea: a forest of heap-ordered trees in a circular root list. push / decrease-key are
lazy: push adds a root; decrease-key cuts the node to the root list and CASCADING-CUTS its
ancestors that had already lost a child (marked). pop-min consolidates roots of equal
degree (link the larger root under the smaller) until all degrees differ, which keeps
degrees O(log n) (subtree size >= F_{d+2}).
Amortised analysis, potential Phi = trees + 2 * marked:
  push O(1), decrease-key O(1), pop-min O(log n).
Increase-key is delete + push (O(log n)).

Space: O(n) arrays (parent, child, left, right, degree, mark, key).
"""

from __future__ import annotations

import math

NIL = -1


class FibonacciHeap:
    def __init__(self, capacity: int) -> None:
        self.key = [0.0] * capacity
        self.parent = [NIL] * capacity
        self.child = [NIL] * capacity
        self.left = list(range(capacity))
        self.right = list(range(capacity))
        self.degree = [0] * capacity
        self.mark = [False] * capacity
        self.inside = [False] * capacity
        self.min = NIL
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def __contains__(self, item: int) -> bool:
        return 0 <= item < len(self.inside) and self.inside[item]

    def _splice(self, a: int, b: int) -> None:
        """Insert singleton b into the circular list containing a (right of a)."""
        self.right[b] = self.right[a]
        self.left[b] = a
        self.left[self.right[a]] = b
        self.right[a] = b

    def _unlink(self, x: int) -> None:
        self.right[self.left[x]] = self.right[x]
        self.left[self.right[x]] = self.left[x]
        self.left[x] = self.right[x] = x

    def push(self, item: int, key: float) -> None:
        if self.inside[item]:
            raise KeyError(f"item {item} already in heap")
        self.key[item], self.parent[item], self.child[item] = key, NIL, NIL
        self.degree[item], self.mark[item], self.inside[item] = 0, False, True
        self.left[item] = self.right[item] = item
        if self.min == NIL:
            self.min = item
        else:
            self._splice(self.min, item)
            if key < self.key[self.min]:
                self.min = item
        self.size += 1

    def peek(self) -> tuple[int, float]:
        if self.min == NIL:
            raise IndexError("peek from empty heap")
        return self.min, self.key[self.min]

    def pop(self) -> tuple[int, float]:
        z, k = self.peek()
        c = self.child[z]
        if c != NIL:  # move children to the root list
            kids = [c]
            x = self.right[c]
            while x != c:
                kids.append(x)
                x = self.right[x]
            for x in kids:
                self._unlink(x)
                self.parent[x] = NIL
                self._splice(z, x)
            self.child[z] = NIL
        nxt = self.right[z]
        self._unlink(z)
        self.inside[z] = False
        self.size -= 1
        self.min = NIL if nxt == z else nxt
        if self.min != NIL:
            self._consolidate()
        return z, k

    def _consolidate(self) -> None:
        table: list[int] = [NIL] * (int(math.log2(max(self.size, 1)) * 1.45) + 3)
        roots = [self.min]
        x = self.right[self.min]
        while x != self.min:
            roots.append(x)
            x = self.right[x]
        for w in roots:
            x = w
            d = self.degree[x]
            while table[d] != NIL:
                y = table[d]
                if self.key[y] < self.key[x]:
                    x, y = y, x
                self._link(y, x)
                table[d] = NIL
                d += 1
            table[d] = x
        self.min = NIL
        for x in table:
            if x == NIL:
                continue
            self.left[x] = self.right[x] = x
            if self.min == NIL:
                self.min = x
            else:
                self._splice(self.min, x)
                if self.key[x] < self.key[self.min]:
                    self.min = x

    def _link(self, y: int, x: int) -> None:
        """Make root y a child of root x."""
        self._unlink(y)
        c = self.child[x]
        if c == NIL:
            self.child[x] = y
        else:
            self._splice(c, y)
        self.parent[y] = x
        self.degree[x] += 1
        self.mark[y] = False

    def _cut(self, x: int, p: int) -> None:
        if self.child[p] == x:
            self.child[p] = self.right[x] if self.right[x] != x else NIL
        self._unlink(x)
        self.degree[p] -= 1
        self.parent[x] = NIL
        self.mark[x] = False
        self._splice(self.min, x)

    def decrease_key(self, item: int, key: float) -> None:
        if not self.inside[item]:
            raise KeyError(f"item {item} not in heap")
        if key > self.key[item]:
            raise ValueError("new key is larger")
        self.key[item] = key
        p = self.parent[item]
        if p != NIL and key < self.key[p]:
            self._cut(item, p)
            while p != NIL and self.parent[p] != NIL:  # cascading cut
                if not self.mark[p]:
                    self.mark[p] = True
                    break
                gp = self.parent[p]
                self._cut(p, gp)
                p = gp
        if key < self.key[self.min]:
            self.min = item

    def delete(self, item: int) -> None:
        self.decrease_key(item, -math.inf)
        self.pop()

    def change_key(self, item: int, key: float) -> None:
        if key <= self.key[item]:
            self.decrease_key(item, key)
        else:
            self.delete(item)
            self.push(item, key)
