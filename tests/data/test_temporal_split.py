"""Tests for temporal_category_split (split_mode: temporal)."""

from __future__ import annotations

import pytest

from baleen.data.splits import temporal_category_split

DATES = {}
for day in range(1, 11):
    for prompt in range(1, 4):
        DATES[f"kr2026-08-{day:02d}-p{prompt}"] = f"2026-08-{day:02d}"


def test_assignment_follows_the_date_boundaries():
    split = temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=0, test_per_partition=None, slice_seed=5)
    for cid, date in DATES.items():
        expected = "train" if date < "2026-08-06" else ("val" if date < "2026-08-08" else "test")
        assert split.assignment[cid] == expected
    assert len(split.categories("train")) == 15
    assert len(split.categories("val")) == 6
    assert len(split.categories("test")) == 9
    assert split.dropped_test_members == {}


def test_partitions_take_disjoint_test_slices():
    seen: set[str] = set()
    for partition in range(3):
        split = temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=partition, test_per_partition=3, slice_seed=5)
        test = set(split.categories("test"))
        assert len(test) == 3
        assert not test & seen
        for cid in test:
            assert DATES[cid] >= "2026-08-08"
        assert len(split.categories("train")) == 15  # train/val never change across partitions
        seen |= test
    with pytest.raises(ValueError, match="cannot supply"):
        temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=3, test_per_partition=3, slice_seed=5)


def test_deterministic_and_seed_sensitive():
    a = temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=0, test_per_partition=3, slice_seed=5)
    b = temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=0, test_per_partition=3, slice_seed=5)
    c = temporal_category_split(DATES, val_from="2026-08-06", test_from="2026-08-08", partition=0, test_per_partition=3, slice_seed=6)
    assert a.sha256 == b.sha256
    assert a.categories("test") == b.categories("test")
    assert a.sha256 != c.sha256


@pytest.mark.parametrize(
    ("val_from", "test_from", "message"),
    [
        ("2026-08-08", "2026-08-06", "before"),
        ("2026-8-6", "2026-08-08", "YYYY-MM-DD"),
        ("2026-08-01", "2026-08-08", "train"),
        ("2026-08-06", "2026-08-30", "test"),
    ],
)
def test_rejects_bad_boundaries(val_from, test_from, message):
    with pytest.raises(ValueError, match=message):
        temporal_category_split(DATES, val_from=val_from, test_from=test_from, partition=0, test_per_partition=None, slice_seed=5)
