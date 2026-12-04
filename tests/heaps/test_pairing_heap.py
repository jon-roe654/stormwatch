import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stormwatch.heaps.pairing_heap import PairingHeap

N = 30
ops = st.lists(
    st.one_of(
        st.tuples(st.just("push"), st.integers(0, N - 1), st.integers(0, 1000)),
        st.tuples(st.just("dec"), st.integers(0, N - 1), st.integers(0, 1000)),
        st.tuples(st.just("pop"), st.just(0), st.just(0)),
    ),
    max_size=200,
)


@settings(max_examples=300)
@given(ops)
def test_matches_reference(seq) -> None:
    h, ref = PairingHeap(N), {}
    for op, item, key in seq:
        if op == "push" and item not in ref:
            h.push(item, key)
            ref[item] = key
        elif op == "dec" and item in ref:
            new = min(key, ref[item])
            h.decrease_key(item, new)
            ref[item] = new
        elif op == "pop" and ref:
            got_item, got_key = h.pop()
            assert got_key == min(ref.values())
            assert ref.pop(got_item) == got_key
        assert len(h) == len(ref)
        assert all((i in h) == (i in ref) for i in range(N))
    # drain: keys come out sorted
    out = [h.pop()[1] for _ in range(len(ref))]
    assert out == sorted(ref.values())


def test_errors() -> None:
    h = PairingHeap(3)
    with pytest.raises(IndexError):
        h.pop()
    with pytest.raises(IndexError):
        h.peek()
    h.push(1, 5.0)
    assert h.peek() == (1, 5.0)
    with pytest.raises(KeyError):
        h.push(1, 2.0)
    with pytest.raises(ValueError):
        h.decrease_key(1, 9.0)
    with pytest.raises(KeyError):
        h.decrease_key(2, 1.0)
