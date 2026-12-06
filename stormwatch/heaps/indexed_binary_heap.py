"""Indexed binary min-heap with decrease-key, increase-key and delete (SPEC 5.6-5.7).

Problem: a priority queue over items 0..n-1 whose keys change in both directions (lazy
greedy upper bounds; re-planner gain bounds after forecast ticks).

Idea: the usual array heap plus pos[item] = index in the array, kept in sync on every
swap, so any item can be found in O(1) and sifted up (key decreased) or down (increased).
Use negated keys for a max-heap.

Time: push, pop, change_key, delete O(log n); peek, contains O(1). Space: O(n).
"""

from __future__ import annotations


class IndexedBinaryHeap:
    def __init__(self, capacity: int) -> None:
        self.heap: list[int] = []
        self.key = [0.0] * capacity
        self.pos = [-1] * capacity

    def __len__(self) -> int:
        return len(self.heap)

    def __contains__(self, item: int) -> bool:
        return 0 <= item < len(self.pos) and self.pos[item] >= 0

    def _swap(self, a: int, b: int) -> None:
        h = self.heap
        h[a], h[b] = h[b], h[a]
        self.pos[h[a]], self.pos[h[b]] = a, b

    def _up(self, i: int) -> None:
        while i > 0:
            p = (i - 1) // 2
            if self.key[self.heap[i]] < self.key[self.heap[p]]:
                self._swap(i, p)
                i = p
            else:
                return

    def _down(self, i: int) -> None:
        n = len(self.heap)
        while True:
            c = 2 * i + 1
            if c >= n:
                return
            if c + 1 < n and self.key[self.heap[c + 1]] < self.key[self.heap[c]]:
                c += 1
            if self.key[self.heap[c]] < self.key[self.heap[i]]:
                self._swap(i, c)
                i = c
            else:
                return

    def push(self, item: int, key: float) -> None:
        if item in self:
            raise KeyError(f"item {item} already in heap")
        self.key[item] = key
        self.pos[item] = len(self.heap)
        self.heap.append(item)
        self._up(len(self.heap) - 1)

    def peek(self) -> tuple[int, float]:
        if not self.heap:
            raise IndexError("peek from empty heap")
        return self.heap[0], self.key[self.heap[0]]

    def pop(self) -> tuple[int, float]:
        item, k = self.peek()
        self.delete(item)
        return item, k

    def change_key(self, item: int, key: float) -> None:
        """Decrease or increase the key of an item already in the heap."""
        if item not in self:
            raise KeyError(f"item {item} not in heap")
        old = self.key[item]
        self.key[item] = key
        (self._up if key < old else self._down)(self.pos[item])

    def decrease_key(self, item: int, key: float) -> None:
        if key > self.key[item]:
            raise ValueError("new key is larger")
        self.change_key(item, key)

    def delete(self, item: int) -> None:
        if item not in self:
            raise KeyError(f"item {item} not in heap")
        i, last = self.pos[item], len(self.heap) - 1
        if i != last:
            self._swap(i, last)
        self.heap.pop()
        self.pos[item] = -1
        if i < len(self.heap):
            moved = self.heap[i]
            self._up(i)
            self._down(self.pos[moved])
