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
