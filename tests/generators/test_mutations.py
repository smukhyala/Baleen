import numpy as np
import pytest

from baleen.core.seeding import stable_hex
from baleen.generators.candidate import ALPHABET, is_valid_string, make_candidate
from baleen.generators.mutations import (
    MUTATION_OPS,
    crossover,
    delete,
    insert,
    mutate,
    replace_prefix,
    replace_suffix,
    substitute,
    transpose,
)


def _random_valid(rng: np.random.Generator, min_len: int = 3, max_len: int = 8) -> str:
    length = int(rng.integers(min_len, max_len + 1))
    letters = []
    for _ in range(length):
        letters.append(ALPHABET[int(rng.integers(0, len(ALPHABET)))])
    return "".join(letters)


def test_make_candidate_cid_is_stable_hash_of_string_origin_parents():
    c = make_candidate("abc", "uniform", ("p1", "p2"))
    assert c.string == "abc"
    assert c.origin == "uniform"
    assert c.parent_ids == ("p1", "p2")
    assert c.cid == stable_hex("abc", "uniform", "p1", "p2")
    assert make_candidate("abc", "uniform").cid != make_candidate("abc", "ngram").cid


def test_is_valid_string():
    assert is_valid_string("abc", 3, 8)
    assert not is_valid_string("ab", 3, 8)
    assert not is_valid_string("abcdefghi", 3, 8)
    assert not is_valid_string("abC", 3, 8)
    assert not is_valid_string("ab ", 3, 8)
    assert not is_valid_string("abé", 3, 8)


def test_every_mutation_output_valid():
    rng = np.random.default_rng(0)
    unary_ops = [substitute, insert, delete, transpose]
    for _ in range(1000):
        a = make_candidate(_random_valid(rng), "test")
        b = make_candidate(_random_valid(rng), "test")
        outputs = []
        for op in unary_ops:
            outputs.append(op(a, rng))
        k = int(rng.integers(1, 4))
        outputs.append(replace_prefix(a, rng, k))
        outputs.append(replace_suffix(a, rng, k))
        outputs.append(crossover(a, b, rng))
        outputs.append(mutate(a, rng))
        for out in outputs:
            assert is_valid_string(out.string, 3, 8), (a.string, b.string, out)


def test_mutations_respect_custom_length_bounds():
    rng = np.random.default_rng(1)
    for _ in range(300):
        a = make_candidate(_random_valid(rng, 4, 5), "test")
        b = make_candidate(_random_valid(rng, 4, 5), "test")
        for op in (substitute, insert, delete, transpose):
            assert is_valid_string(op(a, rng, min_len=4, max_len=5).string, 4, 5)
        assert is_valid_string(crossover(a, b, rng, min_len=4, max_len=5).string, 4, 5)


def test_mutation_records_parents():
    rng = np.random.default_rng(2)
    a = make_candidate("bacon", "uniform")
    b = make_candidate("quilt", "uniform")
    for op in (substitute, insert, delete, transpose):
        child = op(a, rng)
        assert child.parent_ids == (a.cid,)
        assert child.origin.startswith("mut:")
        assert child.cid == stable_hex(child.string, child.origin, a.cid)
    child = crossover(a, b, rng)
    assert child.parent_ids == (a.cid, b.cid)
    assert child.origin == "mut:crossover"


def test_substitute_changes_exactly_one_position():
    rng = np.random.default_rng(3)
    a = make_candidate("aaaaa", "test")
    for _ in range(50):
        child = substitute(a, rng)
        assert len(child.string) == 5
        diffs = 0
        for x, y in zip(a.string, child.string, strict=True):
            if x != y:
                diffs += 1
        assert diffs == 1


def test_insert_at_max_length_falls_back_and_stays_valid():
    rng = np.random.default_rng(4)
    full = make_candidate("abcdefgh", "test")
    child = insert(full, rng)
    assert len(child.string) <= 8
    short = make_candidate("abc", "test")
    assert len(delete(short, rng).string) >= 3


def test_prefix_and_suffix_replacement_keep_the_other_end():
    rng = np.random.default_rng(5)
    a = make_candidate("abcdefg", "test")
    for _ in range(20):
        p = replace_prefix(a, rng, 2).string
        s = replace_suffix(a, rng, 2).string
        assert p[2:] == "cdefg" and p[:2] != "ab"
        assert s[:5] == "abcde" and s[5:] != "fg"


def test_crossover_combines_head_and_tail():
    rng = np.random.default_rng(6)
    a = make_candidate("aaaaa", "test")
    b = make_candidate("zzzzz", "test")
    for _ in range(50):
        child = crossover(a, b, rng).string
        assert child[0] == "a" and child[-1] == "z"


def test_mutate_is_deterministic_given_rng():
    a = make_candidate("lemon", "test")
    first = []
    second = []
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    for _ in range(100):
        first.append(mutate(a, rng1).string)
        second.append(mutate(a, rng2).string)
    assert first == second


def test_mutation_ops_names():
    assert set(MUTATION_OPS) == {
        "substitute",
        "insert",
        "delete",
        "transpose",
        "replace_prefix",
        "replace_suffix",
    }


def test_mutation_rejects_invalid_op_name():
    with pytest.raises(KeyError):
        mutate(make_candidate("abc", "t"), np.random.default_rng(0), ops=("nope",))
