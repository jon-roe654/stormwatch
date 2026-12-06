"""Aho-Corasick, KMP and Rabin-Karp against a brute-force reference."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch import config
from stormwatch.strings.aho_corasick import AhoCorasick
from stormwatch.strings.kmp import kmp_find_all, kmp_search, prefix_function
from stormwatch.strings.rabin_karp import poly_hash, rabin_karp_search, rolling_hashes, shingles

small = st.text(alphabet="ab c", max_size=60)  # tiny alphabet -> many overlaps
pattern = st.text(alphabet="ab c", min_size=1, max_size=6)


def naive(text: str, p: str) -> list[int]:
    return [i for i in range(len(text) - len(p) + 1) if text[i:i + len(p)] == p]


@settings(max_examples=300)
@given(text=small, p=pattern)
def test_kmp_and_rk_match_naive(text, p):
    assert kmp_search(text, p) == naive(text, p)
    assert rabin_karp_search(text, p) == naive(text, p)


@settings(max_examples=300)
@given(text=small, pats=st.lists(pattern, min_size=1, max_size=8))
def test_aho_corasick_finds_every_occurrence(text, pats):
    got = sorted(AhoCorasick(pats).find(text))
    want = sorted((s, s + len(p), pid) for pid, p in enumerate(pats) for s in naive(text, p))
    assert got == want
    assert sorted(kmp_find_all(text, pats)) == want


def test_aho_corasick_classic():
    ac = AhoCorasick(["he", "she", "his", "hers"])
    assert sorted((a, b) for a, b, _ in ac.find("ushers")) == [(1, 4), (2, 4), (2, 6)]
    assert ac.n_states == 10
    with pytest.raises(ValueError):
        AhoCorasick([""])


def test_prefix_function():
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    with pytest.raises(ValueError):
        kmp_search("abc", "")


@given(text=st.text(max_size=40), k=st.integers(1, 6))
def test_rolling_hash_equals_direct(text, k):
    assert rolling_hashes(text, k) == [poly_hash(text[i:i + k]) for i in range(len(text) - k + 1)]
    assert all(0 <= h < config.MERSENNE_61 for h in rolling_hashes(text, k))


def test_shingles():
    assert shingles("") == set()
    assert len(shingles("abc", 5)) == 1  # short text is one shingle
    assert shingles("aaaaaaa", 5) == {poly_hash("aaaaa")}
    with pytest.raises(ValueError):
        rolling_hashes("abc", 0)
