"""Natural lexicon (OEWN categories) and synthetic worlds (F4)."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import pytest

from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    CategoryRule,
    LemmaGraph,
    jaccard,
    load_natural_lexicon,
    normalize_lemma,
    records_to_jsonl,
    select_categories,
)
from baleen.environments.synthetic import sample_synthetic_world

META_PATH = Path(str(DEFAULT_LEXICON_PATH).replace(".jsonl", ".meta.json"))
VALID = re.compile(r"[a-z]+(?: [a-z]+)*")


def _toy_graph(shuffle_seed: int | None = None) -> LemmaGraph:
    lemmas = {
        "r1": ("Fruit",),
        "r2": ("Tool",),
        "r3": ("Edible_Fruit",),
        "a1": ("apple", "Malus_pumila"),
        "a2": ("mango",),
        "a3": ("pear",),
        "a4": ("plum", "Prunus"),
        "a5": ("kiwi", "Chinese_gooseberry"),
        "a6": ("café",),
        "b1": ("hammer",),
        "b2": ("saw", "handsaw"),
        "b3": ("drill",),
        "b4": ("wrench", "spanner"),
        "b5": ("plum",),
        "b6": ("x",),
    }
    children = {
        "r1": ("r3", "a5", "a6"),
        "r3": ("a1", "a2", "a3", "a4"),
        "r2": ("b1", "b2", "b3", "b4", "b5", "b6"),
    }
    for key in lemmas:
        children.setdefault(key, ())
    if shuffle_seed is not None:
        keys = list(lemmas)
        random.Random(shuffle_seed).shuffle(keys)
        lemmas = {k: lemmas[k] for k in keys}
        children = {k: children[k] for k in keys}
    return LemmaGraph(lemmas=lemmas, children=children, lexfiles={k: "noun.test" for k in lemmas})


TOY_RULE = CategoryRule(min_lemmas=4, max_lemmas=12, max_categories=5)


def test_normalize_lemma_rule():
    assert normalize_lemma("Canis_familiaris") == "canis familiaris"
    assert normalize_lemma("  blue   cheese ") == "blue cheese"
    assert normalize_lemma("café") is None
    assert normalize_lemma("jack-o'-lantern") is None
    assert normalize_lemma("x2") is None
    assert normalize_lemma("ox") is None
    assert normalize_lemma("a" * 21) is None
    assert normalize_lemma("a" * 20) == "a" * 20


def test_lexicon_build_deterministic():
    first = records_to_jsonl(select_categories(_toy_graph(), TOY_RULE))
    second = records_to_jsonl(select_categories(_toy_graph(), TOY_RULE))
    shuffled = records_to_jsonl(select_categories(_toy_graph(shuffle_seed=3), TOY_RULE))
    assert hashlib.sha256(first.encode()).hexdigest() == hashlib.sha256(second.encode()).hexdigest()
    assert first == shuffled


def test_toy_category_rule():
    records = select_categories(_toy_graph(), TOY_RULE)
    cids = []
    for record in records:
        cids.append(record["cid"])
    # Closure lemma counts: r1 = 9 (includes r3's subtree), r2 = 7, r3 = 6. r1 and r2 share
    # "plum"; r1 is larger and wins. r3 lies inside r1. Only r1 survives disjointness.
    assert cids == ["r1"]
    record = records[0]
    assert record["question_text"] == "Name a kind of fruit"
    canonicals = []
    for member in record["members"]:
        canonicals.append(member["canonical"])
    assert "cafe" not in canonicals and "café" not in canonicals
    assert "edible fruit" in canonicals
    for member in record["members"]:
        assert member["canonical"] not in member["aliases"]


def test_toy_disjoint_selection_keeps_both_when_no_overlap():
    graph = _toy_graph()
    lemmas = dict(graph.lemmas)
    lemmas["b5"] = ("chisel",)
    records = select_categories(LemmaGraph(lemmas=lemmas, children=graph.children, lexfiles=graph.lexfiles), TOY_RULE)
    cids = set()
    for record in records:
        cids.add(record["cid"])
    assert cids == {"r1", "r2"}


@pytest.fixture(scope="module")
def natural():
    if not DEFAULT_LEXICON_PATH.exists():
        pytest.skip("lexicon not built; run `make lexicon`")
    return load_natural_lexicon(DEFAULT_LEXICON_PATH)


def test_members_normalized_ascii(natural):
    assert 1 <= len(natural.categories) <= 60
    for category in natural.categories.values():
        assert category.question_text.startswith("Name a kind of ")
        seen: set[str] = set()
        for member in category.members:
            surfaces = [member.canonical, *member.aliases]
            for surface in surfaces:
                assert surface.isascii()
                assert VALID.fullmatch(surface), surface
                assert 3 <= len(surface) <= 20
                assert surface not in seen, (category.cid, surface)
                seen.add(surface)
            assert member.zipf >= 0.0


def test_natural_categories_are_disjoint_and_low_jaccard(natural):
    cats = list(natural.categories.values())
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            a = natural.surfaces(cats[i].cid)
            b = natural.surfaces(cats[j].cid)
            assert jaccard(a, b) < 0.3
            assert not (a & b), (cats[i].cid, cats[j].cid, sorted(a & b)[:5])


def test_committed_lexicon_matches_meta_hash():
    if not DEFAULT_LEXICON_PATH.exists() or not META_PATH.exists():
        pytest.skip("lexicon not built; run `make lexicon`")
    meta = json.loads(META_PATH.read_text())
    digest = hashlib.sha256(DEFAULT_LEXICON_PATH.read_bytes()).hexdigest()
    assert meta["sha256"] == digest
    assert meta["n_categories"] == len(load_natural_lexicon(DEFAULT_LEXICON_PATH).categories)


def _morpheme_rate(lexicon, bank) -> float:
    hits = 0
    total = 0
    for category in lexicon.categories.values():
        for member in category.members:
            total += 1
            for morpheme in bank:
                if morpheme in member.canonical:
                    hits += 1
                    break
    return hits / total


def test_world_seed_determinism():
    a = sample_synthetic_world(5, n_categories=6, p_shared=0.3, rho=0.5)
    b = sample_synthetic_world(5, n_categories=6, p_shared=0.3, rho=0.5)
    c = sample_synthetic_world(6, n_categories=6, p_shared=0.3, rho=0.5)
    assert a == b
    assert a != c
    assert a.is_synthetic


def test_world_members_unique_and_bounded():
    world = sample_synthetic_world(1, n_categories=10, p_shared=0.4, rho=0.5)
    seen: set[str] = set()
    for category in world.categories.values():
        assert category.question_text.startswith("Name a kind of ")
        for member in category.members:
            assert member.canonical not in seen
            seen.add(member.canonical)
            assert re.fullmatch(r"[a-z]{3,16}", member.canonical)
            assert member.aliases == ()


def test_morphemes_not_designer_chosen():
    banks = set()
    for seed in range(5):
        bank = sample_synthetic_world(seed, n_categories=2, p_shared=0.4, rho=0.5).hidden["morphemes"]
        assert len(bank) == 12
        assert len(set(bank)) == 12
        for morpheme in bank:
            assert re.fullmatch(r"[a-z]{2,4}", morpheme)
        banks.add(tuple(bank))
    assert len(banks) == 5


def test_p_shared_zero_has_no_shared_morpheme_enrichment():
    null_a = sample_synthetic_world(11, n_categories=30, p_shared=0.0, rho=0.5)
    null_b = sample_synthetic_world(12, n_categories=30, p_shared=0.0, rho=0.5)
    bank = null_a.hidden["morphemes"]
    rate_a = _morpheme_rate(null_a, bank)
    rate_b = _morpheme_rate(null_b, bank)
    assert abs(rate_a - rate_b) < 0.05, (rate_a, rate_b)
    # Positive control: the same bank is strongly enriched when p_shared > 0.
    planted = sample_synthetic_world(11, n_categories=30, p_shared=0.4, rho=0.5)
    assert planted.hidden["morphemes"] == bank
    assert _morpheme_rate(planted, bank) > rate_b + 0.2


def test_rho_upweights_obscure_members():
    world = sample_synthetic_world(3, n_categories=30, p_shared=0.4, rho=1.0)
    obscure_hits = 0
    obscure_total = 0
    popular_hits = 0
    popular_total = 0
    for category in world.categories.values():
        flags = world.hidden["has_morpheme"][category.cid]
        zipfs = []
        for member in category.members:
            zipfs.append(member.zipf)
        ranked = sorted(zipfs)
        median = ranked[len(ranked) // 2]
        for member, flag in zip(category.members, flags, strict=True):
            if member.zipf < median:
                obscure_total += 1
                obscure_hits += int(flag)
            else:
                popular_total += 1
                popular_hits += int(flag)
    assert obscure_hits / obscure_total > popular_hits / popular_total + 0.15
