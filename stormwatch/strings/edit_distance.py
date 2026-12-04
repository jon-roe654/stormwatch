"""Edit (Levenshtein) distance.

Problem: minimum number of single-character insertions, deletions and substitutions
turning string a into string b.

Idea: classic DP, D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + [a_i != b_j]),
kept as two rolling rows. The banded variant only fills cells with |i - j| <= k and
returns k + 1 as soon as every cell in a row exceeds k (Ukkonen's cut-off).

Time: full O(|a|·|b|); banded O(k·min(|a|,|b|)).
Space: O(min(|a|,|b|)) for both.
"""

from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    """Exact edit distance between a and b."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def banded_levenshtein(a: str, b: str, k: int) -> int:
    """Edit distance if it is <= k, else k + 1 (computed in O(k·n))."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if abs(len(a) - len(b)) > k:
        return k + 1
    if len(a) < len(b):
        a, b = b, a
    n, m = len(a), len(b)
    big = k + 1
    prev = [j if j <= k else big for j in range(m + 1)]
    for i in range(1, n + 1):
        lo, hi = max(1, i - k), min(m, i + k)
        cur = [big] * (m + 1)
        if i <= k:
            cur[0] = i
        row_min = cur[0]
        ca = a[i - 1]
        for j in range(lo, hi + 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
            cur[j] = min(big, v)
            row_min = min(row_min, cur[j])
        if row_min > k:
            return big
        prev = cur
    return prev[m] if prev[m] <= k else big


def closest(word: str, vocabulary: list[str], max_dist: int) -> tuple[str | None, int]:
    """Nearest vocabulary entry to word within max_dist (ties: first in list).

    Linear scan with the banded DP; Phase 4 replaces the scan with a BK-tree.
    Returns (None, max_dist + 1) if nothing is close enough.
    """
    best, best_d = None, max_dist + 1
    for cand in vocabulary:
        d = banded_levenshtein(word, cand, min(max_dist, best_d - 1) if best_d > 0 else 0)
        if d < best_d:
            best, best_d = cand, d
            if d == 0:
                break
    return best, best_d
