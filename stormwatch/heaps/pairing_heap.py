"""Indexed pairing heap with decrease-key (SPEC 5.1, 5.7).

Problem: a min-priority queue over items 0..n-1 supporting push, pop-min and
decrease-key, as needed by Dijkstra without lazy deletion.

Idea: a heap-ordered multiway tree stored as arrays (child = leftmost child,
sibling = right sibling, prev = left sibling, or parent for a leftmost child).
  meld(a, b): the larger root becomes the leftmost child of the smaller.  O(1)
  push: meld a singleton with the root.                                    O(1)
  decrease-key: cut the item's subtree out and meld it with the root.      O(1) actual
  pop-min: remove the root, then the two-pass merge of its children: meld
    them in pairs left to right, then meld the results right to left.     O(log n) amortised
Amortised bounds: push / meld O(1), pop-min O(log n), decrease-key o(log n)
(O(2^{2 sqrt(log log n)}), Pettie 2005); the potential-method analysis goes in the report.

Space: O(n) for the four arrays.
"""

from __future__ import annotations

NIL = -1


class PairingHeap:
    """Min pairing heap over integer items 0..capacity-1, each present at most once."""

    def __init__(self, capacity: int) -> None:
        self.key = [0.0] * capacity
        self.child = [NIL] * capacity
        self.sibling = [NIL] * capacity
        self.prev = [NIL] * capacity
        self.in_heap = [False] * capacity
        self.root = NIL
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def __contains__(self, item: int) -> bool:
        return self.in_heap[item]

    def _meld(self, a: int, b: int) -> int:
        if a == NIL:
            return b
        if b == NIL:
            return a
        if self.key[b] < self.key[a]:
            a, b = b, a
        # b becomes the leftmost child of a
        first = self.child[a]
        self.sibling[b] = first
        if first != NIL:
            self.prev[first] = b
        self.prev[b] = a
        self.child[a] = b
        return a

    def push(self, item: int, key: float) -> None:
        if self.in_heap[item]:
            raise KeyError(f"item {item} already in heap")
        self.key[item] = key
        self.child[item] = self.sibling[item] = self.prev[item] = NIL
        self.in_heap[item] = True
        self.root = self._meld(self.root, item)
        self.size += 1

    def peek(self) -> tuple[int, float]:
        if self.root == NIL:
            raise IndexError("peek from empty heap")
        return self.root, self.key[self.root]

    def decrease_key(self, item: int, key: float) -> None:
        if not self.in_heap[item]:
            raise KeyError(f"item {item} not in heap")
        if key > self.key[item]:
            raise ValueError("new key is larger than the current key")
        self.key[item] = key
        if item == self.root:
            return
        p, s = self.prev[item], self.sibling[item]
        if self.child[p] == item:  # leftmost child: p is the parent
            self.child[p] = s
        else:  # p is the left sibling
            self.sibling[p] = s
        if s != NIL:
            self.prev[s] = p
        self.prev[item] = self.sibling[item] = NIL
        self.root = self._meld(self.root, item)

    def pop(self) -> tuple[int, float]:
        """Remove and return (item, key) with the smallest key."""
        r = self.root
        if r == NIL:
            raise IndexError("pop from empty heap")
        kids = []
        c = self.child[r]
        while c != NIL:
            nxt = self.sibling[c]
            self.prev[c] = self.sibling[c] = NIL
            kids.append(c)
            c = nxt
        paired = [
            self._meld(kids[i], kids[i + 1]) if i + 1 < len(kids) else kids[i]
            for i in range(0, len(kids), 2)
        ]
        root = NIL
        for t in reversed(paired):
            root = self._meld(t, root)
        self.root = root
        self.child[r] = NIL
        self.in_heap[r] = False
        self.size -= 1
        return r, self.key[r]
