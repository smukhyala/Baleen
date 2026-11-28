"""Connected-component category splits."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from baleen.data.splits import component_category_split, within_one_edit
from fakes import levenshtein

ROOT = Path(__file__).resolve().parents[2]


def _universe(seed: int = 0, n_categories: int = 30, n_members: int = 5) -> dict[str, frozenset[str]]:
    rng = np.random.default_rng(seed)
    letters = "abcdef"
    universe: dict[str, frozenset[str]] = {}
    for c in range(n_categories):
        members = set()
        while len(members) < n_members:
            chars = []
            for _ in range(4):
                chars.append(letters[int(rng.integers(0, len(letters)))])
            members.add("".join(chars))
        universe[f"cat{c:02d}"] = frozenset(members)
    return universe


def _members_by_split(universe, assignment) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for cid, split in assignment.assignment.items():
        for member in universe[cid]:
            out[split].add(member)
    return out


def test_component_split_zero_member_overlap():
    universe = _universe()
    split = component_category_split(universe, seed=3)
    members = _members_by_split(universe, split)
    assert members["train"] & members["val"] == set()
    assert members["train"] & members["test"] == set()
    assert members["val"] & members["test"] == set()
    for component in split.components:
        splits_seen = set()
        for cid in component:
            splits_seen.add(split.assignment[cid])
        assert len(splits_seen) == 1
    assert set(split.assignment) == set(universe)


def test_shared_member_links_categories_into_one_component():
    universe = {
        "a": frozenset({"apple", "pear"}),
        "b": frozenset({"Pear ", "plum"}),
        "c": frozenset({"plum", "fig"}),
        "d": frozenset({"oak"}),
        "e": frozenset({"elm"}),
        "f": frozenset({"ash"}),
    }
    split = component_category_split(universe, fractions=(0.5, 0.25, 0.25), seed=0)
    linked = None
    for component in split.components:
        if "a" in component:
            linked = component
    assert linked == ["a", "b", "c"]
    assert split.assignment["a"] == split.assignment["b"] == split.assignment["c"]


def test_split_sizes_follow_fractions_roughly():
    universe = _universe(seed=1, n_categories=60, n_members=2)
    split = component_category_split(universe, seed=0)
    counts = {"train": 0, "val": 0, "test": 0}
    for value in split.assignment.values():
        counts[value] += 1
    assert abs(counts["train"] - 42) <= 4
    assert counts["val"] >= 5
    assert counts["test"] >= 5


def test_split_deterministic_and_manifest_hash_stable():
    universe = _universe()
    first = component_category_split(universe, seed=11)
    second = component_category_split(universe, seed=11)
    assert first.assignment == second.assignment
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64
    other = component_category_split(universe, seed=12)
    assert other.sha256 != first.sha256

    script = (
        "import numpy as np\n"
        "from baleen.data.splits import component_category_split\n"
        "rng = np.random.default_rng(0)\n"
        "letters = 'abcdef'\n"
        "u = {}\n"
        "for c in range(30):\n"
        "    m = set()\n"
        "    while len(m) < 5:\n"
        "        m.add(''.join(letters[int(rng.integers(0, 6))] for _ in range(4)))\n"
        "    u[f'cat{c:02d}'] = frozenset(m)\n"
        "print(component_category_split(u, seed=11).sha256)\n"
    )
    hashes = set()
    for hash_seed in ("0", "123"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        out = subprocess.run([sys.executable, "-c", script], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
        hashes.add(out.stdout.strip())
    assert hashes == {first.sha256}


def test_test_members_within_one_edit_of_train_are_dropped():
    universe = _universe()
    split = component_category_split(universe, seed=3)
    members = _members_by_split(universe, split)
    dropped_all: set[str] = set()
    for cid, dropped in split.dropped_test_members.items():
        assert split.assignment[cid] == "test"
        for member in dropped:
            dropped_all.add(member)
    expected: set[str] = set()
    for member in members["test"]:
        for train_member in members["train"]:
            if levenshtein(member, train_member) <= 1:
                expected.add(member)
    assert expected, "fixture should contain cross-split near-duplicates"
    assert dropped_all == expected


def test_within_one_edit_matches_levenshtein():
    rng = np.random.default_rng(5)
    letters = "abc"
    for _ in range(2000):
        a_len = int(rng.integers(0, 5))
        b_len = int(rng.integers(0, 5))
        a = ""
        for _ in range(a_len):
            a += letters[int(rng.integers(0, 3))]
        b = ""
        for _ in range(b_len):
            b += letters[int(rng.integers(0, 3))]
        assert within_one_edit(a, b) == (levenshtein(a, b) <= 1), (a, b)


def test_manifest_contains_assignment_and_hash():
    split = component_category_split(_universe(), seed=3)
    manifest = split.manifest()
    assert manifest["sha256"] == split.sha256
    assert manifest["assignment"] == split.assignment
    assert manifest["seed"] == 3


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        component_category_split(_universe(), fractions=(0.5, 0.2, 0.2), seed=0)


def test_empty_split_raises():
    universe = {"a": frozenset({"x"}), "b": frozenset({"x"})}
    with pytest.raises(ValueError):
        component_category_split(universe, seed=0)


def _pool(prefix: str, n: int) -> dict[str, frozenset[str]]:
    out = {}
    for i in range(n):
        out[f"{prefix}{i:03d}"] = frozenset({f"{prefix}word{i}a", f"{prefix}word{i}b"})
    return out


def test_pooled_split_disjoint_test_slices_and_dev_only_train():
    from baleen.data.splits import pooled_category_split

    dev = _pool("d", 20)
    conf = _pool("c", 30)
    seen_test: set[str] = set()
    for p in range(5):
        split = pooled_category_split(dev, conf, partition=p, test_per_partition=6, seed=100 + p, slice_seed=9)
        test = set(split.categories("test"))
        assert len(test) == 6 and test <= set(conf)
        assert test.isdisjoint(seen_test)
        seen_test |= test
        assert set(split.categories("train")) | set(split.categories("val")) <= set(dev)
        assert split.categories("train") and split.categories("val")


def test_pooled_split_raises_when_pool_too_small_and_reports_near_duplicates():
    import pytest

    from baleen.data.splits import pooled_category_split

    dev = {"d1": frozenset({"crane"}), "d2": frozenset({"heron"}), "d3": frozenset({"otter"})}
    conf = {"c1": frozenset({"crake", "zebra"}), "c2": frozenset({"mango"})}
    with pytest.raises(ValueError):
        pooled_category_split(dev, conf, partition=1, test_per_partition=2, seed=1, slice_seed=1)
    split = pooled_category_split(dev, conf, partition=0, test_per_partition=2, seed=1, slice_seed=1, train_val_fractions=(0.67, 0.33))
    flat = set()
    for members in split.dropped_test_members.values():
        flat.update(members)
    assert ("crake" in flat) == (split.assignment["d1"] in ("train", "val"))


def test_pooled_split_exact_fit_uses_every_confirmatory_category_once():
    """The draft v2 design uses 38 x 6 = 228 test categories, i.e. the whole pool exactly."""
    import pytest

    from baleen.data.splits import pooled_category_split

    dev = _pool("d", 20)
    conf = _pool("c", 228)
    seen: list[str] = []
    for p in range(38):
        split = pooled_category_split(dev, conf, partition=p, test_per_partition=6, seed=500 + p, slice_seed=11)
        seen.extend(split.categories("test"))
    assert len(seen) == 228 and set(seen) == set(conf)
    with pytest.raises(ValueError):
        pooled_category_split(dev, conf, partition=38, test_per_partition=6, seed=1, slice_seed=11)


def test_pooled_split_refuses_overlapping_pools():
    import pytest

    from baleen.data.splits import pooled_category_split

    dev = _pool("d", 20)
    conf = dict(_pool("c", 30))
    conf["d000"] = dev["d000"]
    with pytest.raises(ValueError):
        pooled_category_split(dev, conf, partition=0, test_per_partition=6, seed=1, slice_seed=2)
