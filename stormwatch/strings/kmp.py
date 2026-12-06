"""Knuth-Morris-Pratt single-pattern search (SPEC 5.3 step 4, benchmark baseline).

Problem: find every occurrence of a pattern p in a text t.

Idea: the prefix function pi[i] = length of the longest proper border (prefix that is
also a suffix) of p[:i+1]. On a mismatch after matching q characters, continue from
pi[q-1] instead of restarting, so the text pointer never moves backwards.

Time: O(|p|) preprocessing + O(|t|) search. Space: O(|p|).
Matching a dictionary of k patterns this way costs O(k |t| + m), versus O(|t| + m + z)
for Aho-Corasick: that gap is what experiment E6 measures.
"""

from __future__ import annotations


def prefix_function(p: str) -> list[int]:
    """pi[i] = length of the longest proper border of p[: i + 1]."""
    pi = [0] * len(p)
    k = 0
    for i in range(1, len(p)):
        while k and p[i] != p[k]:
            k = pi[k - 1]
        if p[i] == p[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text: str, pattern: str) -> list[int]:
    """Start indices of all (possibly overlapping) occurrences of pattern in text."""
    if pattern == "":
        raise ValueError("pattern must be non-empty")
    pi = prefix_function(pattern)
    hits: list[int] = []
    q = 0
    for i, ch in enumerate(text):
        while q and ch != pattern[q]:
            q = pi[q - 1]
        if ch == pattern[q]:
            q += 1
        if q == len(pattern):
            hits.append(i + 1 - q)
            q = pi[q - 1]
    return hits


def kmp_find_all(text: str, patterns: list[str]) -> list[tuple[int, int, int]]:
    """Dictionary matching by repeated KMP: (start, end_exclusive, pattern_id), by end."""
    hits = [(s, s + len(p), pid) for pid, p in enumerate(patterns) for s in kmp_search(text, p)]
    return sorted(hits, key=lambda h: (h[1], h[2]))
