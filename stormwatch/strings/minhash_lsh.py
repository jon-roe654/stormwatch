"""MinHash signatures and banded LSH (SPEC 5.4).

Problem: among N complaint texts, find the pairs with high Jaccard similarity of their
shingle sets without comparing all N^2 / 2 pairs.

Idea: MinHash. For a random hash h, P[min h(A) = min h(B)] = J(A, B), so a signature of
128 independent minima estimates J by the fraction of equal entries. We use universal
hashes h_i(x) = (a_i x + b_i) mod (2^61 - 1) over the Rabin-Karp shingle hashes.
LSH: cut the signature into b = 32 bands of r = 4 rows; two texts become a candidate pair
if any band is identical, which happens with probability 1 - (1 - J^r)^b (an S-curve
with threshold ~ (1/b)^(1/r) = 0.42 for 32 x 4).

Time: signatures O(N S H) for S shingles per text and H hashes (vectorised with numpy);
banding O(N b) expected plus the candidate pairs. Space: O(N H).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from stormwatch import config

P = config.MERSENNE_61


def _mulmod(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(a * x) mod 2^61-1 for uint64 arrays with a, x < 2^61, without overflow.

    Split x = xh * 2^31 + xl (xh < 2^30, xl < 2^31); each partial product a * xl < 2^92
    would overflow, so split a too: a = ah * 2^31 + al. All four partial products fit
    in 2^62, and 2^61 = 1 (mod P) folds the high parts down.
    """
    mask31 = np.uint64((1 << 31) - 1)
    ah, al = a >> np.uint64(31), a & mask31
    xh, xl = x >> np.uint64(31), x & mask31

    def fold(v: np.ndarray) -> np.ndarray:  # v < 2^64 -> v mod P (partially reduced)
        return (v & np.uint64(P)) + (v >> np.uint64(61))

    hh = fold(ah * xh)  # weight 2^62 = 2 (mod P)
    mid = fold(ah * xl) + fold(al * xh)  # weight 2^31
    ll = fold(al * xl)
    # mid * 2^31: split mid = mh * 2^30 + ml so mid * 2^31 = mh * 2^61 + ml * 2^31.
    mh, ml = mid >> np.uint64(30), mid & np.uint64((1 << 30) - 1)
    total = fold(hh * np.uint64(2)) + mh + fold(ml << np.uint64(31)) + ll
    total = fold(total)
    return np.where(total >= np.uint64(P), total - np.uint64(P), total)


class MinHasher:
    def __init__(self, n_hashes: int = config.MINHASH_N, seed: int = config.MINHASH_SEED):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, P, n_hashes, dtype=np.uint64)
        self.b = rng.integers(0, P, n_hashes, dtype=np.uint64)

    @property
    def n_hashes(self) -> int:
        return len(self.a)

    def signature(self, shingle_set: set[int]) -> np.ndarray:
        """(n_hashes,) uint64 minima; all P for an empty set."""
        if not shingle_set:
            return np.full(self.n_hashes, P, dtype=np.uint64)
        x = np.fromiter(shingle_set, dtype=np.uint64, count=len(shingle_set))
        h = _mulmod(self.a[:, None], x[None, :]) + self.b[:, None]
        h = np.where(h >= np.uint64(P), h - np.uint64(P), h)
        return h.min(axis=1)

    def signatures(self, sets: list[set[int]]) -> np.ndarray:
        return np.array([self.signature(s) for s in sets], dtype=np.uint64).reshape(
            len(sets), self.n_hashes)


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


def jaccard(a: set, b: set) -> float:
    """Exact Jaccard similarity (1.0 for two empty sets)."""
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def lsh_candidates(
    sigs: np.ndarray, bands: int = config.LSH_BANDS, rows: int = config.LSH_ROWS
) -> set[tuple[int, int]]:
    """Pairs (i < j) whose signatures agree on at least one whole band."""
    if sigs.shape[1] != bands * rows:
        raise ValueError("signature length must equal bands * rows")
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        block = np.ascontiguousarray(sigs[:, band * rows:(band + 1) * rows])
        for i in range(len(sigs)):
            buckets.setdefault(block[i].tobytes(), []).append(i)
        for members in buckets.values():
            pairs.update(combinations(members, 2))
    return pairs


def candidate_probability(j: float, bands: int = config.LSH_BANDS,
                          rows: int = config.LSH_ROWS) -> float:
    """P[a pair with Jaccard j becomes an LSH candidate] = 1 - (1 - j^r)^b."""
    return 1.0 - (1.0 - j**rows) ** bands
