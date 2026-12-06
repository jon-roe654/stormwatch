"""Rabin-Karp rolling hash: pattern search and k-shingle hashes (SPEC 5.3-5.4).

Problem: (a) find a pattern in a text; (b) hash every length-k substring (shingle) of a
text for MinHash de-duplication.

Idea: polynomial hash H(s) = sum s_i * B^(k-1-i) mod P with P = 2^61 - 1 (a Mersenne
prime, so collisions are ~1/P per pair). Sliding the window one character costs O(1):
H' = (H - s_out * B^(k-1)) * B + s_in (mod P). Search verifies every hash hit, so it is
always exact (Las Vegas).

Time: search O(|t| + |p|) expected (O(|t||p|) worst case with adversarial collisions);
shingles O(|t|). Space: O(1) beyond the output.
"""

from __future__ import annotations

from stormwatch import config

P = config.MERSENNE_61
B = config.RK_BASE


def poly_hash(s: str) -> int:
    """H(s) mod 2^61 - 1."""
    h = 0
    for ch in s:
        h = (h * B + ord(ch)) % P
    return h


def rolling_hashes(text: str, k: int) -> list[int]:
    """Hash of every length-k window of text, in order (empty if len(text) < k)."""
    if k <= 0:
        raise ValueError("k must be positive")
    if len(text) < k:
        return []
    top = pow(B, k - 1, P)
    h = poly_hash(text[:k])
    out = [h]
    for i in range(k, len(text)):
        h = ((h - ord(text[i - k]) * top) * B + ord(text[i])) % P
        out.append(h)
    return out


def rabin_karp_search(text: str, pattern: str) -> list[int]:
    """Start indices of all occurrences of pattern in text (hash hits verified)."""
    if pattern == "":
        raise ValueError("pattern must be non-empty")
    target = poly_hash(pattern)
    k = len(pattern)
    return [i for i, h in enumerate(rolling_hashes(text, k))
            if h == target and text[i:i + k] == pattern]


def shingles(text: str, k: int = config.SHINGLE_K) -> set[int]:
    """Set of hashed k-character shingles (a text shorter than k is one shingle)."""
    if len(text) < k:
        return {poly_hash(text)} if text else set()
    return set(rolling_hashes(text, k))
