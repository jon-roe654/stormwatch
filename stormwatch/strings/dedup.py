"""Complaint de-duplication: MinHash LSH + union-find (SPEC 5.4, I6).

Problem: many people report the same leaning tree in different words; group complaints
about the same incident without comparing every pair.

Idea: hash 5-character shingles of the normalised text (Rabin-Karp, mod 2^61-1), take
128-entry MinHash signatures, and use 32 x 4 LSH bands to propose candidate pairs. A
candidate pair is merged (union-find) when its estimated Jaccard exceeds DEDUP_JACCARD
AND both complaints resolved to the same tree, or their locations lie within
COMPLAINT_DEDUP_RADIUS_M. If either complaint has no precise location (no confident tree,
no GPS), place cannot vouch for the pair, so it is merged only on near-copy text (estimated
Jaccard >= DEDUP_JACCARD_NO_LOCATION) naming exactly the same, non-empty set of streets.
Cluster signal = log(1 + cluster size).

Posterior mode (dedup_posterior, used by the pipeline): every complaint carries the
resolver's posterior over trees and a dispatch point. Candidate pairs = LSH text pairs
UNION spatial pairs (k-d tree, dispatch points within DEDUP_BLOCK_M). The location
similarity of a pair is the Bhattacharyya coefficient BC = sum_t sqrt(p_i(t) p_j(t)),
the overlap of the two beliefs about which tree is meant (1 = identical, 0 = disjoint).
Merge when BC >= DEDUP_BC and Jaccard >= DEDUP_JACCARD_LOC (same place, related text),
or when Jaccard >= DEDUP_JACCARD_NO_LOCATION and BC >= DEDUP_BC_COPY (a forwarded copy
whose location is vague). Thresholds are tuned on a separate synthetic seed (bench/e7).

Time: O(N S H) signatures + O(N b) banding + O(C alpha(N)) merges for C candidate pairs.
Space: O(N H).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stormwatch import config
from stormwatch.spatial.kdtree import KDTree
from stormwatch.spatial.unionfind import UnionFind
from stormwatch.strings.minhash_lsh import MinHasher, lsh_candidates
from stormwatch.strings.normalise import normalise
from stormwatch.strings.rabin_karp import shingles


@dataclass(frozen=True)
class DedupResult:
    labels: np.ndarray  # (N,) cluster id per complaint
    cluster_signal: np.ndarray  # (N,) log(1 + size of its cluster)
    n_candidate_pairs: int  # LSH candidate pairs examined
    n_merged_pairs: int  # candidate pairs that passed both tests


def dedup(
    texts: list[str],
    tree_ids: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    hasher: MinHasher | None = None,
    streets: list[frozenset[str]] | None = None,
) -> DedupResult:
    """Cluster complaints. tree_ids: resolved tree per complaint (-1 = none);
    xy: (N, 2) precise UTM location per complaint (NaN = unknown);
    streets: matched street names per complaint (enables the no-location fallback)."""
    n = len(texts)
    tree_ids = np.full(n, -1) if tree_ids is None else np.asarray(tree_ids)
    xy = np.full((n, 2), np.nan) if xy is None else np.asarray(xy, dtype=float)
    hasher = hasher or MinHasher()
    sigs = hasher.signatures([shingles(normalise(t)) for t in texts])
    pairs = lsh_candidates(sigs)
    uf = UnionFind(n)
    merged = 0
    located = (tree_ids >= 0) | np.isfinite(xy).all(1)
    for i, j in pairs:
        est = np.mean(sigs[i] == sigs[j])
        if est <= config.DEDUP_JACCARD:
            continue
        if located[i] and located[j]:
            same_tree = tree_ids[i] >= 0 and tree_ids[i] == tree_ids[j]
            ok = same_tree or bool(np.hypot(*(xy[i] - xy[j])) <= config.COMPLAINT_DEDUP_RADIUS_M)
        else:
            ok = (streets is not None and bool(streets[i]) and streets[i] == streets[j]
                  and est >= config.DEDUP_JACCARD_NO_LOCATION)
        if ok:
            merged += 1
            uf.union(i, j)
    labels = uf.labels()
    sizes = np.bincount(labels)
    return DedupResult(labels, np.log1p(sizes[labels]), len(pairs), merged)


def bhattacharyya(a: dict[int, float], b: dict[int, float]) -> float:
    """Overlap sum_t sqrt(a_t b_t) of two sparse distributions over tree ids."""
    if len(a) > len(b):
        a, b = b, a
    return float(sum(np.sqrt(v * b[k]) for k, v in a.items() if k in b))


def dedup_posterior(
    texts: list[str],
    posteriors: list[dict[int, float]],
    locs: np.ndarray,
    hasher: MinHasher | None = None,
    bc_min: float = config.DEDUP_BC,
    j_min: float = config.DEDUP_JACCARD_LOC,
) -> DedupResult:
    """Cluster complaints from resolver posteriors (see module docstring).

    posteriors: per complaint, tree id -> probability (empty = unresolved);
    locs: (N, 2) UTM dispatch points (NaN = none)."""
    n = len(texts)
    locs = np.asarray(locs, dtype=float).reshape(n, 2)
    hasher = hasher or MinHasher()
    sigs = hasher.signatures([shingles(normalise(t)) for t in texts])
    pairs = set(lsh_candidates(sigs))
    ok = np.flatnonzero(np.isfinite(locs).all(1))
    if len(ok) > 1:
        kd = KDTree(locs[ok])
        for a, i in enumerate(ok):
            for b in kd.query_radius(locs[i], config.DEDUP_BLOCK_M):
                if b > a:
                    pairs.add((int(i), int(ok[b])))
    uf = UnionFind(n)
    merged = 0
    for i, j in pairs:
        est = float(np.mean(sigs[i] == sigs[j]))
        bc = bhattacharyya(posteriors[i], posteriors[j])
        if (bc >= bc_min and est >= j_min) or (
                est >= config.DEDUP_JACCARD_NO_LOCATION and bc >= config.DEDUP_BC_COPY):
            merged += 1
            uf.union(i, j)
    labels = uf.labels()
    sizes = np.bincount(labels)
    return DedupResult(labels, np.log1p(sizes[labels]), len(pairs), merged)
