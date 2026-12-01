"""Category splits by connected components of shared members.

Two categories that share any normalized member are linked; whole connected components are
assigned to train/val/test, so no member surface crosses splits. Test members within edit
distance 1 of any reference-split member (train by default) are reported as dropped.

NOTE: ``EnvironmentFamily.make_environment`` currently takes only ``category_ids``, so the
dropped members cannot yet be removed from test environments through the frozen contract.
They are recorded in the split manifest (see the supervisor contract request).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from baleen.core.seeding import make_rng
from baleen.core.types import Split

SPLIT_ORDER: tuple[Split, Split, Split] = ("train", "val", "test")


def normalize_member(surface: str) -> str:
    return " ".join(surface.lower().split())


def within_one_edit(a: str, b: str) -> bool:
    """True iff the Levenshtein distance between ``a`` and ``b`` is at most 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        mismatches = 0
        for i in range(len(a)):
            if a[i] != b[i]:
                mismatches += 1
                if mismatches > 1:
                    return False
        return True
    shorter = a
    longer = b
    if len(a) > len(b):
        shorter = b
        longer = a
    i = 0
    while i < len(shorter) and shorter[i] == longer[i]:
        i += 1
    return shorter[i:] == longer[i + 1 :]


class _EditOneIndex:
    """Exact edit-distance-<=1 lookup against a fixed member set, linear in string length."""

    def __init__(self, members: Sequence[str]) -> None:
        self.exact: set[str] = set()
        self.deletions: set[str] = set()
        self.wildcards: set[str] = set()
        for member in members:
            self.exact.add(member)
            for i in range(len(member)):
                self.deletions.add(member[:i] + member[i + 1 :])
                self.wildcards.add(member[:i] + "\x00" + member[i + 1 :])

    def near(self, x: str) -> bool:
        if x in self.exact or x in self.deletions:
            return True
        for i in range(len(x)):
            if x[:i] + x[i + 1 :] in self.exact:
                return True
            if x[:i] + "\x00" + x[i + 1 :] in self.wildcards:
                return True
        return False


class SplitAssignment(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    fractions: tuple[float, float, float]
    assignment: dict[str, Split]
    components: list[list[str]]
    dropped_test_members: dict[str, list[str]]
    sha256: str

    def categories(self, split: Split) -> list[str]:
        out = []
        for cid in sorted(self.assignment):
            if self.assignment[cid] == split:
                out.append(cid)
        return out

    def manifest(self) -> dict[str, Any]:
        body = _manifest_body(self.seed, self.fractions, self.assignment, self.components, self.dropped_test_members)
        body["sha256"] = self.sha256
        return body


def _manifest_body(
    seed: int,
    fractions: tuple[float, float, float],
    assignment: Mapping[str, Split],
    components: list[list[str]],
    dropped: Mapping[str, list[str]],
) -> dict[str, Any]:
    sorted_assignment = {}
    for cid in sorted(assignment):
        sorted_assignment[cid] = assignment[cid]
    sorted_dropped = {}
    for cid in sorted(dropped):
        sorted_dropped[cid] = list(dropped[cid])
    return {
        "seed": seed,
        "fractions": list(fractions),
        "assignment": sorted_assignment,
        "components": components,
        "dropped_test_members": sorted_dropped,
    }


def _sha256(body: Mapping[str, Any]) -> str:
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _components(categories: Mapping[str, frozenset[str]]) -> list[list[str]]:
    parent: dict[str, str] = {}
    for cid in categories:
        parent[cid] = cid

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    owner: dict[str, str] = {}
    for cid in sorted(categories):
        for surface in sorted(categories[cid]):
            member = normalize_member(surface)
            if member == "":
                continue
            if member in owner:
                a = find(owner[member])
                b = find(cid)
                if a != b:
                    if a < b:
                        parent[b] = a
                    else:
                        parent[a] = b
            else:
                owner[member] = cid

    groups: dict[str, list[str]] = {}
    for cid in sorted(categories):
        root = find(cid)
        if root not in groups:
            groups[root] = []
        groups[root].append(cid)
    out = list(groups.values())
    out.sort(key=lambda group: group[0])
    return out


def component_category_split(
    categories: Mapping[str, frozenset[str]],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    *,
    seed: int,
    against: tuple[Split, ...] = ("train",),
) -> SplitAssignment:
    """Assign whole connected components to splits; report near-duplicate test members.

    Components are shuffled with a seeded rng, then placed largest-first into the split
    with the largest remaining deficit against ``fractions``. Raises if a split with a
    positive fraction ends up empty.
    """
    if len(fractions) != 3:
        raise ValueError("fractions must have three entries (train, val, test)")
    total = 0.0
    for fraction in fractions:
        if fraction < 0.0:
            raise ValueError("fractions must be non-negative")
        total += fraction
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {total}")

    components = _components(categories)
    rng = make_rng(seed, "component_category_split")
    order = rng.permutation(len(components))
    shuffled = []
    for index in order:
        shuffled.append(components[int(index)])
    shuffled.sort(key=len, reverse=True)

    n_categories = len(categories)
    targets = []
    for fraction in fractions:
        targets.append(fraction * n_categories)
    counts = [0, 0, 0]
    assignment: dict[str, Split] = {}
    for component in shuffled:
        best = 0
        for s in range(1, 3):
            if targets[s] - counts[s] > targets[best] - counts[best]:
                best = s
        counts[best] += len(component)
        for cid in component:
            assignment[cid] = SPLIT_ORDER[best]

    for s in range(3):
        if fractions[s] > 0.0 and counts[s] == 0:
            raise ValueError(
                f"split '{SPLIT_ORDER[s]}' is empty: {len(components)} components over {n_categories} categories"
            )

    reference: list[str] = []
    for cid in sorted(categories):
        if assignment[cid] in against:
            for surface in sorted(categories[cid]):
                reference.append(normalize_member(surface))
    index = _EditOneIndex(reference)
    dropped: dict[str, list[str]] = {}
    for cid in sorted(categories):
        if assignment[cid] != "test":
            continue
        near = set()
        for surface in categories[cid]:
            member = normalize_member(surface)
            if member != "" and index.near(member):
                near.add(member)
        if near:
            dropped[cid] = sorted(near)

    clean_fractions = (float(fractions[0]), float(fractions[1]), float(fractions[2]))
    body = _manifest_body(seed, clean_fractions, assignment, components, dropped)
    return SplitAssignment(
        seed=seed,
        fractions=clean_fractions,
        assignment=body["assignment"],
        components=components,
        dropped_test_members=body["dropped_test_members"],
        sha256=_sha256(body),
    )


def pooled_category_split(
    dev: Mapping[str, frozenset[str]],
    confirmatory: Mapping[str, frozenset[str]],
    *,
    partition: int,
    test_per_partition: int,
    train_val_fractions: tuple[float, float] = (0.8, 0.2),
    seed: int,
    slice_seed: int,
    against: tuple[Split, ...] = ("train", "val"),
) -> SplitAssignment:
    """Train/val from a DEV pool; test = a disjoint per-partition slice of a sealed pool.

    The confirmatory pool is shuffled once with ``slice_seed`` (the same for every partition),
    and partition ``p`` takes items ``[p * k, (p + 1) * k)``. Different partitions therefore
    have DISJOINT test categories: exchangeable clusters, conditionally independent given the fixed
    dev pool (Agent E2 review 2.3). Train and val are a component split
    of the dev pool, seeded per partition. Test members within edit distance 1 of any member of
    the ``against`` splits are reported in ``dropped_test_members``.
    """
    total = train_val_fractions[0] + train_val_fractions[1]
    if total <= 0:
        raise ValueError("train/val fractions must be positive")
    dev_split = component_category_split(
        dev,
        (train_val_fractions[0] / total, train_val_fractions[1] / total, 0.0),
        seed=seed,
        against=("train",),
    )
    overlap = set(dev) & set(confirmatory)
    if overlap:
        raise ValueError(f"dev and confirmatory pools overlap in {len(overlap)} categories")
    pool = sorted(confirmatory)
    rng = make_rng(slice_seed, "pooled_category_split")
    order = rng.permutation(len(pool))
    start = partition * test_per_partition
    stop = start + test_per_partition
    if test_per_partition < 1 or stop > len(pool):
        raise ValueError(f"confirmatory pool of {len(pool)} cannot supply partition {partition} with {test_per_partition} categories")
    test_ids = []
    for index in order[start:stop]:
        test_ids.append(pool[int(index)])

    assignment: dict[str, Split] = {}
    for cid, split in dev_split.assignment.items():
        assignment[cid] = split
    for cid in test_ids:
        assignment[cid] = "test"
    components = [list(c) for c in dev_split.components]
    for cid in sorted(test_ids):
        components.append([cid])

    reference: list[str] = []
    for cid in sorted(dev):
        if assignment[cid] in against:
            for surface in sorted(dev[cid]):
                reference.append(normalize_member(surface))
    index = _EditOneIndex(reference)
    dropped: dict[str, list[str]] = {}
    for cid in sorted(test_ids):
        near = set()
        for surface in confirmatory[cid]:
            member = normalize_member(surface)
            if member != "" and index.near(member):
                near.add(member)
        if near:
            dropped[cid] = sorted(near)

    fractions = (float(train_val_fractions[0] / total), float(train_val_fractions[1] / total), 0.0)
    body = _manifest_body(seed, fractions, assignment, components, dropped)
    body["pooled"] = {"partition": partition, "test_per_partition": test_per_partition, "slice_seed": slice_seed}
    return SplitAssignment(
        seed=seed,
        fractions=fractions,
        assignment=body["assignment"],
        components=components,
        dropped_test_members=body["dropped_test_members"],
        sha256=_sha256(body),
    )


def temporal_category_split(
    dates: Mapping[str, str],
    *,
    val_from: str,
    test_from: str,
    partition: int,
    test_per_partition: int | None,
    slice_seed: int,
) -> SplitAssignment:
    """Split dated categories by time: train before ``val_from``, val before ``test_from``, then test.

    Dates are ISO ``YYYY-MM-DD`` strings, so string order is time order. For a real archive
    (the Krillion archive), this asks the deployment question directly: do strings found on
    earlier prompts score on later ones?

    There are no components and no near-duplicate drops. Later prompts in the real game share
    answers with earlier ones, so removing shared answers would test a world the game is not.

    With ``test_per_partition``, the test categories are shuffled once with ``slice_seed``, and
    partition ``p`` takes items ``[p * k, (p + 1) * k)``. These are disjoint slices, as in
    ``pooled_category_split``. Without it, every partition gets every test category.
    """
    for boundary in (val_from, test_from):
        if len(boundary) != 10 or boundary[4] != "-" or boundary[7] != "-" or not boundary.replace("-", "").isdigit():
            raise ValueError(f"temporal boundary {boundary!r} must be YYYY-MM-DD")
    if not val_from < test_from:
        raise ValueError(f"val_from {val_from} must be before test_from {test_from}")
    assignment: dict[str, Split] = {}
    test_pool: list[str] = []
    for cid in sorted(dates):
        date = dates[cid]
        if date < val_from:
            assignment[cid] = "train"
        elif date < test_from:
            assignment[cid] = "val"
        else:
            test_pool.append(cid)
    counts = {"train": 0, "val": 0}
    for split in assignment.values():
        counts[split] += 1
    for split_name in ("train", "val"):
        if counts[split_name] == 0:
            raise ValueError(f"temporal split leaves the {split_name} split empty")
    if not test_pool:
        raise ValueError("temporal split leaves the test split empty")
    if test_per_partition is None:
        test_ids = list(test_pool)
    else:
        rng = make_rng(slice_seed, "temporal_category_split")
        order = rng.permutation(len(test_pool))
        start = partition * test_per_partition
        stop = start + test_per_partition
        if test_per_partition < 1 or stop > len(test_pool):
            raise ValueError(f"test period of {len(test_pool)} categories cannot supply partition {partition} with {test_per_partition} categories")
        test_ids = []
        for index in order[start:stop]:
            test_ids.append(test_pool[int(index)])
    for cid in test_ids:
        assignment[cid] = "test"
    components: list[list[str]] = []
    for cid in sorted(assignment):
        components.append([cid])
    total = len(assignment)
    fractions = (counts["train"] / total, counts["val"] / total, len(test_ids) / total)
    body = _manifest_body(slice_seed, fractions, assignment, components, {})
    body["temporal"] = {
        "val_from": val_from,
        "test_from": test_from,
        "partition": partition,
        "test_per_partition": test_per_partition,
        "slice_seed": slice_seed,
    }
    return SplitAssignment(
        seed=slice_seed,
        fractions=fractions,
        assignment=body["assignment"],
        components=components,
        dropped_test_members={},
        sha256=_sha256(body),
    )
