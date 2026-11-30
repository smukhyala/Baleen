"""Benchmark v3: a fresh sealed category set sharing nothing with v1 or v2.

The v1 and v2 lexicon files (v2 includes the sealed v2 confirmatory pool) are read here ONLY as
set membership. Overlaps are counted into plain integers before asserting, so a failure can never
print a v2 string. No environment is built from any v2 or v3 confirmatory category.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys

import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments.lexicon import (
    DEFAULT_LEXICON_PATH,
    LEXICON_PATHS,
    POOLS_PATHS,
    REPO_ROOT,
    V2_LEXICON_PATH,
    V2_POOL_SEED,
    V2_POOLS_MANIFEST_PATH,
    V2_POOLS_PATH,
    V3_CONFIRMATORY_FRACTION,
    V3_LEXICON_PATH,
    V3_POOL_SEED,
    V3_POOLS_LABEL,
    V3_POOLS_MANIFEST_PATH,
    V3_POOLS_PATH,
    V3_RULE,
    CategoryRule,
    FreshRule,
    LemmaGraph,
    ids_sha256,
    load_category_pools,
    load_natural_lexicon,
    partition_pools,
    pools_lexicon_path,
    record_surfaces,
    select_fresh_categories,
)
from baleen.evaluation.registration import load_burned_seeds

LEXICON_DIR = REPO_ROOT / "data" / "lexicons"
V3_META_PATH = LEXICON_DIR / "oewn_categories_v3.meta.json"
WN_DB = REPO_ROOT / "data" / "external" / "wn" / "wn.db"

# Pinned: any change to the v1 or v2 artifacts must fail here (they are registered inputs).
V1_SHA256 = "b334705d112445b74ebf1ff74be5979070417fa93e3708d115e6fe7a28d08320"
V2_LEXICON_SHA256 = "d73122c31a52c841503d73532fc7031a17a4a2b4a6046e8b9e2fe1134551bc59"
V2_POOLS_FILE_SHA256 = "d12927578398b0f3e5ec0a677d9a5a3c0424e5ad06041c0662c349c5cf67430e"
# Pinned v3 artifacts (sealed for future confirmatory use).
V3_LEXICON_SHA256 = "2e71b5b2585f6f462d8d6ffa6ead679222992a58142b81a6988f3ab923ba0f9b"
V3_POOLS_FILE_SHA256 = "80e58667d594aa952b3de166c677ca398c12fff16c5823dc1561dd7f02d56d66"


def _records(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def burn_sets() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    surfaces: set[str] = set()
    questions: set[str] = set()
    cids: set[str] = set()
    for path in (DEFAULT_LEXICON_PATH, V2_LEXICON_PATH):
        for record in _records(path):
            for surface in record_surfaces(record):
                surfaces.add(surface)
            questions.add(record["question_text"])
            cids.add(record["cid"])
    return frozenset(surfaces), frozenset(questions), frozenset(cids)


@pytest.fixture(scope="module")
def pools() -> dict:
    return json.loads(V3_POOLS_PATH.read_text())


# ---------------------------------------------------------------------------- selection rule


def _toy_graph() -> LemmaGraph:
    lemmas = {
        "a": ("Alpha",),
        "b": ("Beta",),
        "x1": ("ddd",),
        "x2": ("eee", "eeex"),
        "x3": ("fff",),
        "x4": ("ggg",),
        "t1": ("hhh",),
        "t2": ("iii",),
        "t3": ("jjj",),
    }
    children = {"a": ("x1", "x2", "x3", "x4"), "b": ("t1", "t2", "t3")}
    for key in lemmas:
        children.setdefault(key, ())
    return LemmaGraph(lemmas=lemmas, children=children, lexfiles={k: "noun.test" for k in lemmas})


TOY_RULE = CategoryRule(min_lemmas=3, max_lemmas=20, max_categories=10, min_members=3)


def test_category_burn_excludes_whole_candidates():
    out = select_fresh_categories(_toy_graph(), TOY_RULE, FreshRule(), frozenset({"eeex"}), frozenset())
    assert [record["cid"] for record in out] == ["b"]


def test_member_burn_drops_members_then_applies_the_floor():
    report: dict[str, int] = {}
    fresh = FreshRule(member_burn=True)
    out = select_fresh_categories(_toy_graph(), TOY_RULE, fresh, frozenset({"EEEX"}), frozenset(), report=report)
    assert [record["cid"] for record in out] == ["a", "b"]
    canonicals = [member["canonical"] for member in out[0]["members"]]
    assert canonicals == ["ddd", "fff", "ggg"]  # the whole synset with a burned alias is dropped
    assert report == {"skipped_question": 0, "natural_members": 7, "dropped_members": 1, "pruned_categories": 1}
    strict = CategoryRule(min_lemmas=3, max_lemmas=20, max_categories=10, min_members=4)
    assert select_fresh_categories(_toy_graph(), strict, fresh, frozenset({"eee"}), frozenset()) == []


def test_question_burn_template_and_suffix():
    out = select_fresh_categories(_toy_graph(), TOY_RULE, FreshRule(), frozenset(), frozenset({"Name a kind of beta"}))
    assert [record["cid"] for record in out] == ["a"]
    parts = FreshRule(question_template="Name a part of {head}", cid_suffix="#part")
    out = select_fresh_categories(_toy_graph(), TOY_RULE, parts, frozenset(), frozenset())
    assert out[0]["cid"] == "a#part" and out[0]["question_text"] == "Name a part of alpha"


# ---------------------------------------------------------------------------- v1 and v2 unchanged


def test_v1_and_v2_artifacts_unchanged():
    assert _sha(DEFAULT_LEXICON_PATH) == V1_SHA256
    assert _sha(V2_LEXICON_PATH) == V2_LEXICON_SHA256
    assert _sha(V2_POOLS_PATH) == V2_POOLS_FILE_SHA256
    assert json.loads(V2_POOLS_MANIFEST_PATH.read_text())["pools_file_sha256"] == V2_POOLS_FILE_SHA256
    assert LEXICON_PATHS["v1"] == DEFAULT_LEXICON_PATH and LEXICON_PATHS["v2"] == V2_LEXICON_PATH
    assert POOLS_PATHS["v2"] == V2_POOLS_PATH
    # The default loader still reads the v2 pools against the v2 lexicon.
    assert pools_lexicon_path(V2_POOLS_PATH) == V2_LEXICON_PATH
    default = load_category_pools()
    explicit = load_category_pools(V2_POOLS_PATH, V2_LEXICON_PATH)
    assert default == explicit
    v3_manifest = json.loads(V3_POOLS_MANIFEST_PATH.read_text())
    assert v3_manifest["v1_lexicon_sha256"] == V1_SHA256
    assert v3_manifest["v2_lexicon_sha256"] == V2_LEXICON_SHA256
    assert v3_manifest["v2_pools_file_sha256"] == V2_POOLS_FILE_SHA256


# ---------------------------------------------------------------------------- lexicon v3


def test_v3_lexicon_matches_meta_and_floor():
    assert _sha(V3_LEXICON_PATH) == V3_LEXICON_SHA256
    meta = json.loads(V3_META_PATH.read_text())
    assert meta["version"] == "v3" and meta["sha256"] == V3_LEXICON_SHA256
    assert meta["rule"]["min_members"] == V3_RULE.min_members == 10
    lexicon = load_natural_lexicon(V3_LEXICON_PATH)
    assert meta["n_categories"] == len(lexicon.categories) == 393
    for category in lexicon.categories.values():
        assert len(category.members) >= 10


def test_v3_categories_are_member_disjoint():
    owner: dict[str, str] = {}
    n_collisions = 0
    for record in _records(V3_LEXICON_PATH):
        for surface in record_surfaces(record):
            if surface in owner:
                n_collisions += 1
            owner[surface] = record["cid"]
    assert n_collisions == 0


def test_v3_shares_nothing_with_v1_or_v2(burn_sets):
    surfaces, questions, cids = burn_sets
    n_surface = 0
    n_question = 0
    n_id = 0
    for record in _records(V3_LEXICON_PATH):
        if record_surfaces(record) & surfaces:
            n_surface += 1
        if record["question_text"] in questions:
            n_question += 1
        if record["cid"] in cids:
            n_id += 1
    assert n_surface == 0
    assert n_question == 0
    assert n_id == 0
    check = json.loads(V3_POOLS_MANIFEST_PATH.read_text())["exclusion_check"]
    assert check["v3_categories_sharing_a_surface_with_v1_v2"] == 0
    assert check["n_burned_surfaces"] == len(surfaces)


# ---------------------------------------------------------------------------- pools v3


def test_v3_pools_disjoint_cover_and_hashes(pools):
    assert _sha(V3_POOLS_PATH) == V3_POOLS_FILE_SHA256
    dev = set(pools["dev"])
    confirmatory = set(pools["confirmatory"])
    assert not dev & confirmatory
    assert dev | confirmatory == set(load_natural_lexicon(V3_LEXICON_PATH).categories)
    assert pools["dev"] == sorted(pools["dev"]) and pools["confirmatory"] == sorted(pools["confirmatory"])
    assert ids_sha256(pools["dev"]) == pools["dev_sha256"]
    assert ids_sha256(pools["confirmatory"]) == pools["confirmatory_sha256"]
    assert pools["lexicon"] == V3_LEXICON_PATH.name and pools["lexicon_sha256"] == V3_LEXICON_SHA256
    manifest = json.loads(V3_POOLS_MANIFEST_PATH.read_text())
    assert manifest["n_dev"] == len(dev) and manifest["n_confirmatory"] == len(confirmatory)
    assert manifest["n_burned"] == 0
    assert manifest["dev_sha256"] == pools["dev_sha256"]
    assert manifest["confirmatory_sha256"] == pools["confirmatory_sha256"]
    assert manifest["pools_file_sha256"] == V3_POOLS_FILE_SHA256
    assert manifest["seed"] == V3_POOL_SEED and manifest["confirmatory_fraction"] == V3_CONFIRMATORY_FRACTION
    assert len(confirmatory) >= 228 and len(dev) >= 150


def test_v3_pools_disjoint_from_v2_pools(pools):
    v2 = json.loads(V2_POOLS_PATH.read_text())
    v2_ids = set(v2["dev"]) | set(v2["confirmatory"])
    n_shared = len((set(pools["dev"]) | set(pools["confirmatory"])) & v2_ids)
    assert n_shared == 0


def test_v3_seed_is_new_and_now_burned():
    assert V3_POOL_SEED != V2_POOL_SEED
    assert V3_POOL_SEED in load_burned_seeds()  # regenerated by scripts/burned_seeds.py


def test_v3_partition_deterministic_and_order_free(pools, burn_sets):
    records = _records(V3_LEXICON_PATH)
    surfaces = burn_sets[0]
    kwargs = {"seed": V3_POOL_SEED, "confirmatory_fraction": V3_CONFIRMATORY_FRACTION, "label": V3_POOLS_LABEL}
    first = partition_pools(records, surfaces, **kwargs)
    again = partition_pools(list(reversed(records)), surfaces, **kwargs)
    assert first == again
    assert first["dev"] == pools["dev"] and first["confirmatory"] == pools["confirmatory"]
    assert first["burned"] == []
    # The rng label and the seed both matter: v3 is not the v2 stream with a new seed.
    v2_label = partition_pools(records, surfaces, seed=V3_POOL_SEED, confirmatory_fraction=V3_CONFIRMATORY_FRACTION)
    assert v2_label["confirmatory"] != first["confirmatory"]
    other_seed = partition_pools(records, surfaces, seed=V3_POOL_SEED + 1, confirmatory_fraction=V3_CONFIRMATORY_FRACTION, label=V3_POOLS_LABEL)
    assert other_seed["confirmatory"] != first["confirmatory"]


def test_v3_verified_pools_format(tmp_path, pools):
    from baleen.evaluation.runner import load_verified_pools

    assert pools_lexicon_path(V3_POOLS_PATH) == V3_LEXICON_PATH
    loaded = load_category_pools(V3_POOLS_PATH)  # the lexicon is resolved from the pools file
    assert loaded["dev"] == frozenset(pools["dev"])
    assert loaded["confirmatory"] == frozenset(pools["confirmatory"])
    body = load_verified_pools(V3_POOLS_PATH)  # the run path verifies v3 like v2
    assert len(body["dev"]) == 157 and len(body["confirmatory"]) == 236
    tampered = dict(pools)
    tampered["confirmatory"] = list(pools["confirmatory"][1:])
    bad = tmp_path / "v3_pools.json"
    bad.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="sha256"):
        load_category_pools(bad)
    with pytest.raises(ValueError):
        load_verified_pools(bad)
    with pytest.raises(ValueError, match="lexicon sha256"):
        load_category_pools(V3_POOLS_PATH, V2_LEXICON_PATH)
    lexicon_copy = tmp_path / "lexicon.jsonl"
    shutil.copy(V3_LEXICON_PATH, lexicon_copy)
    with open(lexicon_copy, "a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="lexicon sha256"):
        load_category_pools(V3_POOLS_PATH, lexicon_copy)


def test_v3_family_is_opt_in_and_pool_filtered(pools):
    # Never build an environment from a v3 confirmatory category: content checks use dev ids,
    # and the confirmatory-pool family is only checked to refuse dev ids.
    dev_family = FAMILIES.build(ComponentSpec(name="f1_fuzzy", params={"lexicon": "v3", "category_pool": "dev"}))
    conf_family = FAMILIES.build(ComponentSpec(name="f1_fuzzy", params={"lexicon": "v3", "category_pool": "confirmatory"}))
    assert set(dev_family.universe(0)) == set(pools["dev"])
    dev_ids = pools["dev"][:3]
    env = dev_family.make_environment(env_id="e1", split="train", category_ids=dev_ids, instance_seed=1, world_seed=0)
    assert len(env.contexts()) == 3
    assert env._hidden_spec()["lexicon_version"] == "v3"
    assert env._hidden_spec()["category_pool"] == "dev"
    with pytest.raises(KeyError):
        conf_family.make_environment(env_id="e2", split="train", category_ids=pools["dev"][:2], instance_seed=1, world_seed=0)
    v1_family = FAMILIES.build(ComponentSpec(name="f1_fuzzy", params={}))
    assert set(v1_family.universe(0)) == set(load_natural_lexicon(DEFAULT_LEXICON_PATH).categories)
    with pytest.raises(ValueError):
        FAMILIES.build(ComponentSpec(name="f1_fuzzy", params={"lexicon": "v3", "lexicon_path": str(V3_LEXICON_PATH)}))


@pytest.mark.skipif(not WN_DB.exists(), reason="OEWN not downloaded; run `make lexicon`")
def test_v3_build_is_deterministic_and_matches_committed_files():
    spec = importlib.util.spec_from_file_location("build_lexicon", REPO_ROOT / "scripts" / "build_lexicon.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_lexicon"] = module
    spec.loader.exec_module(module)
    lexicon_id = module._ensure_lexicon()
    outputs = module.build_v3(lexicon_id, module._graph(lexicon_id))
    assert len(outputs) == 4
    for path, text in outputs.items():
        assert path.read_text(encoding="utf-8") == text, path.name


def test_v3_sealed_path_and_stripped_copies_need_hash_fields(tmp_path, monkeypatch):
    """Round-2 review N8, extended to v3 and to copies: a pools file that is (or copies) a sealed
    file must carry its hash fields, so a stripped copy cannot skip verification."""
    from baleen.evaluation import runner

    stripped = json.loads(V3_POOLS_PATH.read_text())
    for key in ("dev_sha256", "confirmatory_sha256", "lexicon_sha256"):
        stripped.pop(key)
    fake = tmp_path / "v3_pools.json"
    fake.write_text(json.dumps(stripped))
    monkeypatch.setattr(runner, "V3_POOLS_PATH", fake)
    with pytest.raises(ValueError, match="hash fields"):
        runner.load_verified_pools(fake)
    monkeypatch.undo()
    elsewhere = tmp_path / "renamed.json"
    elsewhere.write_text(json.dumps({"dev": stripped["dev"][:2], "confirmatory": stripped["confirmatory"][:3]}))
    with pytest.raises(ValueError, match="hash fields"):
        runner.load_verified_pools(elsewhere)
