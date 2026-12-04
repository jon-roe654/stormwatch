from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.strings.edit_distance import banded_levenshtein, closest, levenshtein

words = st.text(alphabet="abcde", max_size=12)


def test_known_values() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("gulmohur", "gulmohar") == 1


@given(words, words)
def test_symmetric_and_bounded(a: str, b: str) -> None:
    d = levenshtein(a, b)
    assert d == levenshtein(b, a)
    assert abs(len(a) - len(b)) <= d <= max(len(a), len(b))


@settings(max_examples=300)
@given(words, words, st.integers(min_value=0, max_value=5))
def test_banded_matches_full(a: str, b: str, k: int) -> None:
    d = levenshtein(a, b)
    assert banded_levenshtein(a, b, k) == (d if d <= k else k + 1)


def test_closest() -> None:
    vocab = ["rain tree", "gulmohar", "neem"]
    assert closest("gulmohur", vocab, 2) == ("gulmohar", 1)
    assert closest("neem", vocab, 2) == ("neem", 0)
    assert closest("eucalyptus", vocab, 2) == (None, 3)
