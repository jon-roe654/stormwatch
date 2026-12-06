"""Aho-Corasick multi-pattern matching (SPEC 5.3 step 2).

Problem: find every occurrence of every pattern from a dictionary in a text.

Idea: build a trie of the patterns (goto function), then BFS to set each state's failure
link to the longest proper suffix of its string that is also a trie prefix, and merge
output sets along failure links. Scanning the text follows goto edges, falling back
along failure links on a mismatch, so each text character is processed in amortised
O(1) and every match is reported once.

Time: build O(m sigma') where m = total pattern length (dict transitions); search
O(n + z) for text length n and z matches. Space: O(m).
"""

from __future__ import annotations

from collections import deque


class AhoCorasick:
    def __init__(self, patterns: list[str]) -> None:
        if any(p == "" for p in patterns):
            raise ValueError("patterns must be non-empty")
        self.patterns = list(patterns)
        self.goto: list[dict[str, int]] = [{}]
        self.fail: list[int] = [0]
        self.out: list[list[int]] = [[]]  # pattern ids ending at this state (own + via fail)
        for pid, p in enumerate(self.patterns):
            s = 0
            for ch in p:
                nxt = self.goto[s].get(ch)
                if nxt is None:
                    nxt = len(self.goto)
                    self.goto[s][ch] = nxt
                    self.goto.append({})
                    self.fail.append(0)
                    self.out.append([])
                s = nxt
            self.out[s].append(pid)
        self._link()

    def _link(self) -> None:
        queue = deque(self.goto[0].values())
        while queue:
            s = queue.popleft()
            for ch, nxt in self.goto[s].items():
                queue.append(nxt)
                f = self.fail[s]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                cand = self.goto[f].get(ch, 0)
                self.fail[nxt] = cand if cand != nxt else 0
                self.out[nxt] = self.out[nxt] + self.out[self.fail[nxt]]

    @property
    def n_states(self) -> int:
        return len(self.goto)

    def find(self, text: str) -> list[tuple[int, int, int]]:
        """All matches as (start, end_exclusive, pattern_id), ordered by end position."""
        s = 0
        hits: list[tuple[int, int, int]] = []
        for i, ch in enumerate(text):
            while s and ch not in self.goto[s]:
                s = self.fail[s]
            s = self.goto[s].get(ch, 0)
            for pid in self.out[s]:
                hits.append((i + 1 - len(self.patterns[pid]), i + 1, pid))
        return hits
