from baleen.evaluation.selection import diversify_pool
from fakes import make_pool


def _strings(pool):
    out = []
    for entry in pool:
        out.append(entry.candidate.string)
    return out


def test_radius_zero_is_identity():
    pool = make_pool(["bonos", "bonus", "kelsa"])
    assert _strings(diversify_pool(pool, 0)) == ["bonos", "bonus", "kelsa"]


def test_near_duplicates_are_deferred_in_stable_order():
    pool = make_pool(["bonos", "bonus", "kelsa", "kelso", "zzzzz"])
    assert _strings(diversify_pool(pool, 1)) == ["bonos", "kelsa", "zzzzz", "bonus", "kelso"]


def test_diversify_keeps_every_entry_once():
    pool = make_pool(["aaaa", "aaab", "aabb", "abbb", "bbbb"])
    out = diversify_pool(pool, 2)
    assert sorted(_strings(out)) == sorted(_strings(pool))
    assert len(out) == len(pool)


def test_shared_ngram_defers_strings_sharing_a_substring():
    # "qbonq" is 2 edits from "xbonx" (radius 1 keeps it) but shares the 3-gram "bon".
    pool = make_pool(["xbonx", "qbonq", "kelsa", "zzzzz"])
    assert _strings(diversify_pool(pool, 1)) == ["xbonx", "qbonq", "kelsa", "zzzzz"]
    assert _strings(diversify_pool(pool, 1, ngram=3)) == ["xbonx", "kelsa", "zzzzz", "qbonq"]


def test_ngram_none_is_the_edit_only_rule():
    pool = make_pool(["bonos", "bonus", "kelsa", "kelso", "zzzzz", "abone"])
    assert _strings(diversify_pool(pool, 1, ngram=None)) == _strings(diversify_pool(pool, 1))


def test_ngram_works_with_radius_zero_and_keeps_every_entry():
    # Radius 0 turns the edit rule off; "bcde" shares the 3-gram "bcd" with "abcd" and is deferred,
    # while "xbcy" shares only the 2-gram "bc" and stays.
    pool = make_pool(["abcd", "bcde", "qrst", "xbcy"])
    out = diversify_pool(pool, 0, ngram=3)
    assert _strings(out) == ["abcd", "qrst", "xbcy", "bcde"]
    assert sorted(_strings(out)) == sorted(_strings(pool))


def test_ngram_below_two_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        diversify_pool(make_pool(["abc"]), 1, ngram=1)


def test_answer_aware_order_defers_strings_whose_validation_answers_are_covered():
    from baleen.evaluation.selection import answer_aware_order

    pool = make_pool(["aaaa", "bbbb", "cccc", "dddd"])
    # (context, input_string, accepted, answer_id, reward): "bbbb" hits the same answer as
    # "aaaa" on both contexts; "cccc" hits a new answer on one context.
    feedback = [
        ("e/q1", "aaaa", True, "A1", 5.0), ("e/q2", "aaaa", True, "A2", 5.0),
        ("e/q1", "bbbb", True, "A1", 5.0), ("e/q2", "bbbb", True, "A2", 4.0),
        ("e/q1", "cccc", True, "C1", 3.0), ("e/q2", "cccc", False, None, 0.0),
        ("e/q1", "dddd", False, None, 0.0),
    ]
    out = answer_aware_order(pool, feedback, top=4)
    assert _strings(out) == ["aaaa", "cccc", "bbbb", "dddd"]


def test_answer_aware_order_only_reorders_the_top_and_skips_masked_rewards():
    from baleen.evaluation.selection import answer_aware_order

    pool = make_pool(["aaaa", "bbbb", "cccc", "dddd", "eeee"])
    feedback = [
        ("e/q1", "aaaa", True, "A1", 1.0),
        ("e/q1", "bbbb", True, "B1", None),  # masked reward: ignored, never imputed
        ("e/q1", "cccc", True, "C1", 2.0),
        ("e/q1", "eeee", True, "E1", 9.0),  # outside the top 3: never moved forward
    ]
    out = answer_aware_order(pool, feedback, top=3)
    assert _strings(out) == ["cccc", "aaaa", "bbbb", "dddd", "eeee"]
    assert sorted(_strings(out)) == sorted(_strings(pool))
