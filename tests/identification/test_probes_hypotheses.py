"""Diagnostic probes, hypothesis prediction and equivalence classes."""

from __future__ import annotations

import numpy as np

from baleen.core.registry import PROBE_STRATEGIES
from baleen.core.types import ComponentSpec
from baleen.identification.hypotheses import (
    HypothesisSet,
    ReferenceAnchor,
    equivalence_classes,
    hypothesis_grid,
)
from baleen.identification.probes import PROPERTIES, diagnostic_probes
from baleen.matching.matcher import MatcherSpec


def test_probes_vary_one_property_and_are_a_function_of_the_anchor_only():
    probes = diagnostic_probes("bonos")
    strings = []
    for probe in probes:
        assert probe.property in PROPERTIES
        assert probe.string != "bonos"
        assert probe.string.strip() != ""
        strings.append(probe.string)
    assert len(strings) == len(set(strings))
    assert diagnostic_probes("bonos") == probes
    expected = {
        "BONOS": "case",
        "Bonos": "case",
        "bonoss": "plural",
        "the bonos": "article",
        "  bonos ": "whitespace",
        "bo nos": "whitespace",
        "obnos": "transposition",
        "bonso": "transposition",
        "oonos": "substitution",
        "bonof": "substitution",
        "onos": "deletion",
        "bono": "deletion",
        "bonnos": "repeat",
        "bonosz": "length",
        "bonoszq": "length",
        "bonoszqx": "length",
    }
    by_string = {}
    for probe in probes:
        by_string[probe.string] = probe.property
    for string, prop in expected.items():
        assert by_string.get(string) == prop, string


def test_probes_handle_short_and_spaced_anchors():
    for anchor in ["ab", "abc", "ice cream", "x"]:
        probes = diagnostic_probes(anchor)
        assert probes
        for probe in probes:
            assert probe.string != anchor
            assert probe.string.strip() != ""


def test_strategies_registered():
    for name in ("eig", "random", "battery"):
        assert name in PROBE_STRATEGIES
        strategy = PROBE_STRATEGIES.build(ComponentSpec(name=name))
        assert strategy.name == name


def test_hypothesis_set_predicts_known_index_or_reject():
    hset = HypothesisSet(hypothesis_grid())
    known = ("cheddar cheese", "brie")
    pred = hset.predict("cheddar", known)
    assert pred.shape == (54,)
    for i, spec in enumerate(hset.specs):
        if spec.metric == "partial":
            assert pred[i] == 0, spec
        if spec.metric == "levenshtein" and spec.threshold == "strict":
            assert pred[i] == -1, spec
    assert np.all(hset.predict("zzzzqqq", known) == -1)
    assert np.all(hset.predict("brie", known) == 1)


def test_equivalence_classes_partition_and_merge_indistinguishable():
    grid = hypothesis_grid()
    classes = equivalence_classes(grid, [ReferenceAnchor("chedar", ("cheddar",))])
    seen = []
    for cls in classes:
        assert cls == sorted(cls)
        seen.extend(cls)
    assert sorted(seen) == list(range(54))
    # With a single known answer there is never a collision, so collision rules are
    # indistinguishable: every class contains both collision variants.
    for cls in classes:
        collisions = set()
        for i in cls:
            collisions.add(grid[i].collision)
        assert collisions == {"nearest_then_frequent", "frequency_weighted"}
    assert len(classes) < 27
    assert equivalence_classes(grid, [ReferenceAnchor("chedar", ("cheddar",))]) == classes


def test_case_probe_separates_normalizer_sets():
    grid = hypothesis_grid()
    hset = HypothesisSet(grid)
    pred = hset.predict("CHEDDAR", ("cheddar",))
    for i, spec in enumerate(grid):
        if spec.normalizers == () and spec.metric != "partial":
            assert pred[i] == -1, spec
        if "case" in spec.normalizers:
            assert pred[i] == 0, spec
    assert MatcherSpec(normalizers=("case", "whitespace")) in grid
