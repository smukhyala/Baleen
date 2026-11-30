"""Benchmark v2: lexicon v2, sealed dev/confirmatory pools, salted ids and the f4 redesign."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.seeding import make_rng
from baleen.core.types import ComponentSpec
from baleen.environments.families import salted_question_id
from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    REPO_ROOT,
    V2_LEXICON_PATH,
    V2_POOLS_MANIFEST_PATH,
    V2_POOLS_PATH,
    CategoryRule,
    LemmaGraph,
    ids_sha256,
    load_category_pools,
    load_natural_lexicon,
    partition_pools,
    record_surfaces,
    records_to_jsonl,
    select_categories,
)
from baleen.environments.synthetic import (
    ALPHABET,
    _category_model,
    _conditional_cdfs,
    _length_law,
    _overwrite,
    _sample_word,
    _sample_word_of_length,
    base_bigram_model,
    sample_synthetic_world,
)
from baleen.generators.random import ENGLISH_LETTER_FREQ

V2_META_PATH = REPO_ROOT / "data" / "lexicons" / "oewn_categories_v2.meta.json"
WN_DB = REPO_ROOT / "data" / "external" / "wn" / "wn.db"


def _records(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def _family(name: str, **params):
    return FAMILIES.build(ComponentSpec(name=name, params=params))


def _env(family, cids, seed: int, split: str = "train"):
    return family.make_environment(env_id=f"e{seed}", split=split, category_ids=cids, instance_seed=seed, world_seed=0)


# ---------------------------------------------------------------------------- lexicon v2


def _toy_graph() -> LemmaGraph:
    lemmas = {
        "big": ("Big",),
        "small": ("Small",),
        "s1": ("aaa",),
        "s2": ("bbb",),
        "s3": ("ccc",),
        "x1": ("ddd", "dddd"),
        "x2": ("eee", "eeee"),
        "x3": ("fff", "ffff"),
        "x4": ("ggg", "gggg"),
        "t1": ("hhh",),
        "t2": ("iii",),
        "t3": ("jjj",),
    }
    # "big" has 8 lemmas but only 4 members; "small" (3 members) is disjoint from it.
    children = {"big": ("x1", "x2", "x3", "x4"), "small": ("t1", "t2", "t3")}
    for key in lemmas:
        children.setdefault(key, ())
    return LemmaGraph(lemmas=lemmas, children=children, lexfiles={k: "noun.test" for k in lemmas})


def test_min_members_rejects_before_disjointness():
    loose = select_categories(_toy_graph(), CategoryRule(min_lemmas=3, max_lemmas=20, max_categories=10))
    ids = sorted(record["cid"] for record in loose)
    assert ids == ["big", "small"]
    strict = select_categories(_toy_graph(), CategoryRule(min_lemmas=3, max_lemmas=20, max_categories=10, min_members=4))
    assert [record["cid"] for record in strict] == ["big"]
    # The default min_members (1) is the v1 rule: identical output to an explicit 1.
    explicit = select_categories(_toy_graph(), CategoryRule(min_lemmas=3, max_lemmas=20, max_categories=10, min_members=1))
    assert records_to_jsonl(loose) == records_to_jsonl(explicit)


def test_v2_lexicon_matches_meta_and_size():
    meta = json.loads(V2_META_PATH.read_text())
    assert meta["sha256"] == hashlib.sha256(V2_LEXICON_PATH.read_bytes()).hexdigest()
    lexicon = load_natural_lexicon(V2_LEXICON_PATH)
    assert meta["n_categories"] == len(lexicon.categories)
    assert len(lexicon.categories) >= 400
    assert meta["rule"]["min_members"] == 12
    for category in lexicon.categories.values():
        assert len(category.members) >= 12


def test_v2_categories_are_member_disjoint():
    owner: dict[str, str] = {}
    for record in _records(V2_LEXICON_PATH):
        for surface in record_surfaces(record):
            assert surface not in owner, (surface, owner.get(surface), record["cid"])
            owner[surface] = record["cid"]


def test_v1_file_untouched_and_contained_in_v2():
    v1_meta = json.loads((REPO_ROOT / "data" / "lexicons" / "oewn_categories.meta.json").read_text())
    assert v1_meta["sha256"] == "b334705d112445b74ebf1ff74be5979070417fa93e3708d115e6fe7a28d08320"
    assert hashlib.sha256(DEFAULT_LEXICON_PATH.read_bytes()).hexdigest() == v1_meta["sha256"]
    v2 = {}
    for record in _records(V2_LEXICON_PATH):
        v2[record["cid"]] = record
    for record in _records(DEFAULT_LEXICON_PATH):
        assert v2[record["cid"]] == record


@pytest.mark.skipif(not WN_DB.exists(), reason="OEWN not downloaded; run `make lexicon`")
def test_v2_build_is_deterministic_and_matches_committed_files():
    spec = importlib.util.spec_from_file_location("build_lexicon", REPO_ROOT / "scripts" / "build_lexicon.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_lexicon"] = module
    spec.loader.exec_module(module)
    lexicon_id = module._ensure_lexicon()
    graph = module._graph(lexicon_id)
    # The v1 rule (CategoryRule defaults, now with min_members = 1) still rebuilds the v1 file.
    v1_text = records_to_jsonl(select_categories(graph, CategoryRule()))
    assert v1_text == DEFAULT_LEXICON_PATH.read_text(encoding="utf-8")
    outputs = module.build_v2(lexicon_id, graph)
    assert len(outputs) == 4
    for path, text in outputs.items():
        assert path.read_text(encoding="utf-8") == text, path.name


# ---------------------------------------------------------------------------- pools


@pytest.fixture(scope="module")
def pools():
    return json.loads(V2_POOLS_PATH.read_text())


def _v1_surfaces() -> frozenset[str]:
    out: set[str] = set()
    for record in _records(DEFAULT_LEXICON_PATH):
        for surface in record_surfaces(record):
            out.add(surface)
    return frozenset(out)


def test_pools_disjoint_cover_and_hashes(pools):
    dev = set(pools["dev"])
    confirmatory = set(pools["confirmatory"])
    assert not dev & confirmatory
    all_ids = set(load_natural_lexicon(V2_LEXICON_PATH).categories)
    assert dev | confirmatory == all_ids
    assert pools["dev"] == sorted(pools["dev"]) and pools["confirmatory"] == sorted(pools["confirmatory"])
    assert ids_sha256(pools["dev"]) == pools["dev_sha256"]
    assert ids_sha256(pools["confirmatory"]) == pools["confirmatory_sha256"]
    assert pools["lexicon_sha256"] == hashlib.sha256(V2_LEXICON_PATH.read_bytes()).hexdigest()
    manifest = json.loads(V2_POOLS_MANIFEST_PATH.read_text())
    assert manifest["n_dev"] == len(dev) and manifest["n_confirmatory"] == len(confirmatory)
    assert manifest["dev_sha256"] == pools["dev_sha256"]
    assert manifest["confirmatory_sha256"] == pools["confirmatory_sha256"]
    assert manifest["pools_file_sha256"] == hashlib.sha256(V2_POOLS_PATH.read_bytes()).hexdigest()
    assert len(confirmatory) >= 200


def test_no_confirmatory_category_overlaps_v1(pools):
    v1_surfaces = _v1_surfaces()
    v1_ids = set()
    for record in _records(DEFAULT_LEXICON_PATH):
        v1_ids.add(record["cid"])
    confirmatory = set(pools["confirmatory"])
    for record in _records(V2_LEXICON_PATH):
        if record["cid"] in confirmatory:
            assert not record_surfaces(record) & v1_surfaces, record["cid"]
            assert record["cid"] not in v1_ids
    assert v1_ids <= set(pools["dev"])


def test_partition_pools_deterministic_and_order_free(pools):
    records = _records(V2_LEXICON_PATH)
    first = partition_pools(records, _v1_surfaces())
    reversed_input = partition_pools(list(reversed(records)), _v1_surfaces())
    assert first == reversed_input
    assert first["dev"] == pools["dev"] and first["confirmatory"] == pools["confirmatory"]
    other_seed = partition_pools(records, _v1_surfaces(), seed=1)
    assert other_seed["confirmatory"] != first["confirmatory"]
    assert other_seed["burned"] == first["burned"]


def test_tampered_pool_file_fails_loudly(tmp_path, pools):
    body = dict(pools)
    body["confirmatory"] = list(pools["confirmatory"][1:])
    bad = tmp_path / "v2_pools.json"
    bad.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="sha256"):
        load_category_pools(bad, V2_LEXICON_PATH)
    lexicon_copy = tmp_path / "lexicon.jsonl"
    shutil.copy(V2_LEXICON_PATH, lexicon_copy)
    with open(lexicon_copy, "a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="lexicon sha256"):
        load_category_pools(V2_POOLS_PATH, lexicon_copy)


@pytest.mark.parametrize("name", ["f1_fuzzy", "f1_strict", "f2_aliases", "f3_mixed", "f3_misspec"])
def test_category_pool_filters_universe_and_environments(name, pools):
    # Agent E2 review 3.2: never build environments (or answer pools) from SEALED confirmatory
    # categories in tests. Content checks use dev categories; the confirmatory-pool family is
    # only checked to refuse dev ids.
    dev_family = _family(name, lexicon="v2", category_pool="dev")
    conf_family = _family(name, lexicon="v2", category_pool="confirmatory")
    all_family = _family(name, lexicon="v2")
    assert set(dev_family.universe(0)) == set(pools["dev"])
    dev_ids = pools["dev"][:3]
    env = _env(dev_family, dev_ids, seed=1)
    assert len(env.contexts()) == 3
    assert env._hidden_spec()["category_pool"] == "dev"
    with pytest.raises(KeyError):
        _env(dev_family, pools["confirmatory"][:1], seed=1)
    with pytest.raises(KeyError):
        _env(conf_family, pools["dev"][:2], seed=1)
    # The same category gives the same environment content with or without pool filtering.
    unfiltered = _env(all_family, dev_ids, seed=1)
    for ctx in env.contexts():
        assert env._answer_pool(ctx.question_id) == unfiltered._answer_pool(ctx.question_id)


def test_invalid_natural_options_raise():
    with pytest.raises(ValueError):
        _family("f1_fuzzy", category_pool="dev")  # pools exist only for v2 and v3
    with pytest.raises(ValueError):
        _family("f1_fuzzy", lexicon="v4")
    with pytest.raises(ValueError):
        _family("f1_fuzzy", lexicon="v2", category_pool="test")
    with pytest.raises(ValueError):
        _family("f1_fuzzy", lexicon="v2", lexicon_path=str(DEFAULT_LEXICON_PATH))


# ---------------------------------------------------------------------------- salted ids


def test_salted_question_ids_stable_opaque_and_content_preserving(pools):
    cids = pools["dev"][:5]  # dev categories only (review E2 3.2)
    fuzzy = _family("f1_fuzzy", lexicon="v2", category_pool="dev", salt_question_ids=True)
    mixed = _family("f3_mixed", lexicon="v2", salt_question_ids=True)
    plain = _family("f1_fuzzy", lexicon="v2", category_pool="dev")
    a = _env(fuzzy, cids, seed=1)
    b = _env(fuzzy, cids[::-1], seed=99, split="test")
    c = _env(mixed, cids, seed=7)
    unsalted = _env(plain, cids, seed=1)
    ids_a = [ctx.question_id for ctx in a.contexts()]
    ids_b = sorted(ctx.question_id for ctx in b.contexts())
    ids_c = [ctx.question_id for ctx in c.contexts()]
    assert sorted(ids_a) == ids_b
    assert ids_a == ids_c
    expected = [salted_question_id(cid) for cid in cids]
    assert ids_a == expected
    mapping = a._hidden_spec()["question_ids"]
    for qid, cid in zip(ids_a, cids, strict=True):
        assert qid != cid
        assert "oewn" not in qid and cid.split("-")[1] not in qid
        assert len(qid) == 17 and qid.startswith("q")
        int(qid[1:], 16)
        assert mapping[qid] == cid
    # Salting changes ids only: pools (texts, rewards) are identical to the unsalted environment.
    for salted_ctx, plain_ctx in zip(a.contexts(), unsalted.contexts(), strict=True):
        assert salted_ctx.question_text == plain_ctx.question_text
        salted_pool = a._answer_pool(salted_ctx.question_id)
        plain_pool = unsalted._answer_pool(plain_ctx.question_id)
        assert len(salted_pool) == len(plain_pool)
        for s_rec, p_rec in zip(salted_pool, plain_pool, strict=True):
            assert s_rec.canonical_text == p_rec.canonical_text
            assert s_rec.raw_reward == p_rec.raw_reward
            assert s_rec.canonical_id.startswith(salted_ctx.question_id + "/")
            assert plain_ctx.question_id not in s_rec.canonical_id
        truth = a._resolve(salted_ctx.question_id, salted_pool[0].canonical_text)
        assert truth is not None and truth.canonical_id.startswith(salted_ctx.question_id)


def test_salted_ids_available_on_v1_lexicon():
    family = _family("f1_fuzzy", salt_question_ids=True)
    cids = sorted(family.universe(0))[:4]
    env = _env(family, cids, seed=2)
    for ctx in env.contexts():
        assert ctx.question_id not in cids
    assert set(env._hidden_spec()["question_ids"].values()) == set(cids)


# ---------------------------------------------------------------------------- f4 redesign


def _lengths(world) -> list[list[int]]:
    out = []
    for category in world.categories.values():
        row = []
        for member in category.members:
            row.append(len(member.canonical))
        out.append(row)
    return out


def test_overwrite_preserves_length():
    word = "abcdefg"
    for morpheme in ("xy", "xyz", "wxyz"):
        for position in range(len(word) - len(morpheme) + 1):
            out = _overwrite(word, morpheme, position)
            assert len(out) == len(word)
            assert out[position : position + len(morpheme)] == morpheme


@pytest.mark.parametrize("base_language", ["english", "random"])
def test_replace_matched_preserves_length_member_by_member(base_language):
    null = sample_synthetic_world(4, n_categories=12, p_shared=0.0, dose_mode="replace", match_lengths=True, base_language=base_language)
    dosed = sample_synthetic_world(4, n_categories=12, p_shared=0.4, dose_mode="replace", match_lengths=True, base_language=base_language)
    assert _lengths(null) == _lengths(dosed)
    n_planted = 0
    n_window = 0
    n_plain = 0
    n_identical = 0
    for cid, category in dosed.categories.items():
        base = null.categories[cid].members
        for i, member in enumerate(category.members):
            morpheme = dosed.hidden["planted"][cid][i]
            if morpheme:
                assert morpheme in member.canonical
            if len(member.canonical) < 6:
                continue  # short members collide often, which breaks the base-word coupling
            if not morpheme:
                n_plain += 1
                n_identical += int(member.canonical == base[i].canonical)
                continue
            n_planted += 1
            diff = []
            for k in range(len(member.canonical)):
                if member.canonical[k] != base[i].canonical[k]:
                    diff.append(k)
            if not diff or diff[-1] - diff[0] < len(morpheme):
                n_window += 1  # differs from the p = 0 word only inside one morpheme window
    assert n_planted > 50
    assert n_window / n_planted > 0.95
    assert n_identical / n_plain > 0.98


def test_replace_unmatched_plants_without_lengthening():
    lengths: dict[str, list[float]] = {"insert": [], "replace": []}
    for mode in ("insert", "replace"):
        for p_shared in (0.0, 0.4):
            world = sample_synthetic_world(5, n_categories=15, p_shared=p_shared, dose_mode=mode)
            flat = []
            for row in _lengths(world):
                flat.extend(row)
            lengths[mode].append(float(np.mean(flat)))
            for cid, category in world.categories.items():
                for i, member in enumerate(category.members):
                    morpheme = world.hidden["planted"][cid][i] if mode == "replace" else ""
                    if morpheme:
                        assert morpheme in member.canonical
                    assert 3 <= len(member.canonical) <= (12 if mode == "replace" else 16)
    insert_shift = lengths["insert"][1] - lengths["insert"][0]
    replace_shift = lengths["replace"][1] - lengths["replace"][0]
    assert insert_shift > 0.8
    assert abs(replace_shift) < 0.4


@pytest.mark.parametrize(
    "options",
    [
        {"dose_mode": "insert", "match_lengths": True},
        {"dose_mode": "replace", "match_lengths": True},
        {"dose_mode": "replace", "match_lengths": True, "base_language": "random"},
    ],
)
def test_match_lengths_equal_across_doses(options):
    worlds = []
    for p_shared in (0.0, 0.15, 0.4):
        worlds.append(sample_synthetic_world(9, n_categories=12, p_shared=p_shared, **options))
    reference = _lengths(worlds[0])
    for world in worlds[1:]:
        assert _lengths(world) == reference
        assert list(world.categories) == list(worlds[0].categories)
    # Coupled planting: members planted at the low dose stay planted at the high dose.
    low = worlds[1].hidden["has_morpheme"]
    high = worlds[2].hidden["has_morpheme"]
    kept = 0
    total = 0
    for cid in low:
        for flag_low, flag_high in zip(low[cid], high[cid], strict=True):
            if flag_low:
                total += 1
                kept += int(flag_high)
    assert total > 50 and kept / total > 0.95
    # Without matching, insertion changes the length distribution (the session-1 confound).
    unmatched_low = sample_synthetic_world(9, n_categories=12, p_shared=0.0)
    unmatched_high = sample_synthetic_world(9, n_categories=12, p_shared=0.4)
    assert _lengths(unmatched_low) != _lengths(unmatched_high)


def test_length_law_matches_sample_word():
    base, _ = base_bigram_model()
    model = _category_model(make_rng(3, "model"), base, 30.0)
    law = _length_law(model, 3, 12)
    rng = make_rng(3, "rejection")
    counts = np.zeros(10)
    for _ in range(6000):
        counts[len(_sample_word(rng, model, 3, 12)) - 3] += 1
    assert 0.5 * float(np.abs(counts / counts.sum() - law).sum()) < 0.04


@pytest.mark.parametrize("length", [3, 5, 12])
def test_exact_length_sampler_matches_brute_force_marginal(length):
    """First-letter marginal of the sampler vs P(w1 | len) from explicit matrix powers."""
    base, _ = base_bigram_model()
    model = _category_model(make_rng(3, "model"), base, 30.0)
    letters = model[:26, :26]
    tail = model[:26, 26] if length < 12 else np.ones(26)  # length 12 = truncated (open end)
    reach = np.linalg.matrix_power(letters, length - 1) @ tail
    exact = model[26, :26] * reach
    exact = exact / exact.sum()
    closed, opened = _conditional_cdfs(model, 12)
    tables = closed if length < 12 else opened
    rng = make_rng(3, "exact", length)
    counts = np.zeros(26)
    n = 20000
    for _ in range(n):
        word = _sample_word_of_length(rng, tables, length)
        assert len(word) == length
        counts[ALPHABET.index(word[0])] += 1
    assert 0.5 * float(np.abs(counts / n - exact).sum()) < 0.03


def _letter_kl_to_english(world) -> float:
    counts = np.zeros(26)
    for category in world.categories.values():
        for member in category.members:
            for char in member.canonical:
                counts[ALPHABET.index(char)] += 1
    q = counts / counts.sum()
    reference = np.array([ENGLISH_LETTER_FREQ[c] for c in ALPHABET])
    reference = reference / reference.sum()
    total = 0.0
    for i in range(26):
        if q[i] > 0:
            total += q[i] * np.log(q[i] / reference[i])
    return float(total)


def test_random_base_differs_from_english():
    english_kl = []
    random_kl = []
    random_banks = set()
    for seed in range(5):
        english = sample_synthetic_world(seed, n_categories=10, p_shared=0.0, dose_mode="replace", match_lengths=True)
        other = sample_synthetic_world(seed, n_categories=10, p_shared=0.0, dose_mode="replace", match_lengths=True, base_language="random")
        english_kl.append(_letter_kl_to_english(english))
        random_kl.append(_letter_kl_to_english(other))
        random_banks.add(tuple(other.hidden["letter_distribution"]))
        assert other.hidden["base_language"] == "random"
    assert max(english_kl) < 0.1
    assert min(random_kl) > 0.3
    assert len(random_banks) == 5  # a fresh letter distribution per world seed


def test_v2_worlds_deterministic_and_labeled():
    a = sample_synthetic_world(2, n_categories=5, p_shared=0.4, dose_mode="replace", match_lengths=True, base_language="random")
    b = sample_synthetic_world(2, n_categories=5, p_shared=0.4, dose_mode="replace", match_lengths=True, base_language="random")
    assert a == b
    assert a.source == "synthetic:2:replace:matched:random"
    assert a.is_synthetic
    with pytest.raises(ValueError):
        sample_synthetic_world(2, n_categories=2, dose_mode="splice")
    with pytest.raises(ValueError):
        sample_synthetic_world(2, n_categories=2, base_language="klingon")


def test_f4_family_options_reach_the_world_and_hidden_spec():
    family = _family("f4_latent", dose_mode="replace", match_lengths=True, base_language="random", n_categories=8)
    cids = sorted(family.universe(3))[:4]
    env = family.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
    world = env._hidden_spec()["world"]
    assert world["dose_mode"] == "replace" and world["match_lengths"] is True and world["base_language"] == "random"
    assert env._hidden_spec()["lexicon"] == "synthetic:3:replace:matched:random"
    default = _family("f4_latent", n_categories=8)
    default_env = default.make_environment(env_id="x", split="train", category_ids=cids, instance_seed=1, world_seed=3)
    assert "dose_mode" not in default_env._hidden_spec()["world"]
    with pytest.raises(ValueError):
        _family("f4_latent", dose_mode="splice")
    with pytest.raises(ValueError):
        _family("f4_latent", base_language="klingon")
