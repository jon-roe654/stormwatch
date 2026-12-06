"""BK-tree, normaliser, MinHash/LSH, union-find and de-duplication."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch import config
from stormwatch.spatial.unionfind import UnionFind
from stormwatch.strings.bk_tree import BKTree
from stormwatch.strings.dedup import dedup
from stormwatch.strings.edit_distance import levenshtein
from stormwatch.strings.minhash_lsh import (
    MinHasher,
    _mulmod,
    candidate_probability,
    estimate_jaccard,
    jaccard,
    lsh_candidates,
)
from stormwatch.strings.normalise import normalise, ordinal

word = st.text(alphabet="abcde", max_size=7)


@settings(max_examples=150, deadline=None)
@given(words=st.lists(word, max_size=40), q=word, k=st.integers(0, 3))
def test_bk_tree_equals_linear_scan(words, q, k):
    bk = BKTree(words)
    want = sorted({(levenshtein(q, w), w) for w in words if levenshtein(q, w) <= k})
    assert bk.query(q, k) == want
    assert bk.size == len(set(words))


def test_bk_tree_nearest():
    bk = BKTree(["jayanagar", "jakkur", "banashankari"])
    assert bk.nearest("jayanagr", 2) == ("jayanagar", 1)
    assert bk.nearest("xyz", 1) == (None, 2)
    assert BKTree([]).query("a", 1) == []


@pytest.mark.parametrize("raw,want", [
    ("4th Crs Rd", "4th cross road"),
    ("4 th cross", "4th cross"),
    ("41 Cross Road", "41st cross road"),
    ("nr 27 mn", "near 27th main"),
    ("Jayanagara 4 blk", "jayanagar 4th block"),
    ("Kodihally opp temple", "kodihally opposite temple"),
    ("  Tree,  LEANING!! ", "tree leaning"),
])
def test_normalise(raw, want):
    assert normalise(raw) == want


def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]


@given(a=st.integers(0, config.MERSENNE_61 - 1), x=st.integers(0, config.MERSENNE_61 - 1))
def test_mulmod_matches_python(a, x):
    got = _mulmod(np.array([a], dtype=np.uint64), np.array([x], dtype=np.uint64))[0]
    assert int(got) == a * x % config.MERSENNE_61


def test_minhash_estimates_jaccard():
    h = MinHasher(n_hashes=512, seed=1)
    a, b = set(range(200)), set(range(100, 300))  # J = 1/3
    est = estimate_jaccard(h.signature(a), h.signature(b))
    assert abs(est - jaccard(a, b)) < 0.08
    assert estimate_jaccard(h.signature(a), h.signature(set(a))) == 1.0
    assert jaccard(set(), set()) == 1.0


def test_lsh_candidates_and_curve():
    h = MinHasher()
    sigs = h.signatures([set(range(100)), set(range(100)), set(range(1000, 1100))])
    assert lsh_candidates(sigs) == {(0, 1)}
    assert candidate_probability(0.0) == 0.0 and candidate_probability(1.0) == 1.0
    assert candidate_probability(0.8) > 0.99
    assert candidate_probability(0.2) < 0.3
    with pytest.raises(ValueError):
        lsh_candidates(sigs[:, :10])


@settings(max_examples=100)
@given(n=st.integers(1, 30), ops=st.lists(st.tuples(st.integers(0, 29), st.integers(0, 29))))
def test_union_find_matches_naive(n, ops):
    uf, comp = UnionFind(n), list(range(n))
    for a, b in ops:
        a, b = a % n, b % n
        merged = uf.union(a, b)
        assert merged == (comp[a] != comp[b])
        old, new = comp[b], comp[a]
        comp = [new if c == old else c for c in comp]
    assert uf.n_sets == len(set(comp))
    labels = uf.labels()
    for i in range(n):
        for j in range(n):
            assert (labels[i] == labels[j]) == (comp[i] == comp[j]) == uf.connected(i, j)


def test_dedup_needs_text_and_place():
    texts = ["big honge tree leaning on 4th cross road near 27th main",
             "big honge tree leaning on 4th cross road near 27th main road",
             "big honge tree leaning on 4th cross road near 27th main",
             "gulmohar fell across 9th main, blocking traffic badly"]
    trees = np.array([5, 5, 9, 7])  # 2 has the same text as 0 but another tree
    res = dedup(texts, trees)
    assert res.labels[0] == res.labels[1] != res.labels[2]
    assert res.labels[3] not in (res.labels[0], res.labels[2])
    assert res.cluster_signal[0] == pytest.approx(np.log(3))
    xy = np.array([[0.0, 0.0], [500.0, 0.0], [10.0, 0.0], [0.0, 0.0]])
    res2 = dedup(texts, np.full(4, -1), xy)  # no trees: location decides
    assert res2.labels[0] == res2.labels[2] != res2.labels[1]
    streets = [frozenset({"4th cross road"})] * 3 + [frozenset({"9th main road"})]
    res3 = dedup(texts, np.full(4, -1), streets=streets)  # no location: near-copies merge
    assert res3.labels[0] == res3.labels[1] == res3.labels[2] != res3.labels[3]


def test_bhattacharyya_overlap():
    from stormwatch.strings.dedup import bhattacharyya

    assert bhattacharyya({1: 0.5, 2: 0.5}, {1: 0.5, 2: 0.5}) == pytest.approx(1.0)
    assert bhattacharyya({1: 1.0}, {2: 1.0}) == 0.0
    assert bhattacharyya({1: 1.0}, {1: 0.25, 2: 0.75}) == pytest.approx(0.5)


def test_dedup_posterior_merges_same_place_and_related_text():
    from stormwatch.strings.dedup import dedup_posterior

    texts = ["big honge tree leaning on 4th cross road near 27th main",
             "honge tree on 4th cross road is leaning, near 27th main",
             "big honge tree leaning on 4th cross road near 27th main",
             "gulmohar fell across 9th main, blocking traffic badly"]
    posts = [{5: 0.8, 6: 0.2}, {5: 0.7, 6: 0.3}, {9: 1.0}, {7: 1.0}]
    locs = np.array([[0.0, 0.0], [3.0, 0.0], [400.0, 0.0], [5.0, 0.0]])
    res = dedup_posterior(texts, posts, locs, bc_min=0.5, j_min=0.2)
    assert res.labels[0] == res.labels[1]  # same place, related text
    assert res.labels[2] != res.labels[0]  # identical text, other tree, no overlap
    assert res.labels[3] not in (res.labels[0], res.labels[2])  # nearby, unrelated text
