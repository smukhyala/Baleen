"""Tests for the Krillion archive lexicon and families (environments/krillion_archive.py).

Toy archives only: the real archive is gitignored and never needed by the test suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from baleen.core.registry import FAMILIES
from baleen.core.types import ComponentSpec
from baleen.environments import krillion_archive as ka
from baleen.matching.grid import hypothesis_grid

TOY_DIVES = [
    {
        "date": "2026-07-16",
        "prompts": [
            {
                "id": "p1",
                "text": "Name an animal whose name starts with K",
                "answers": [
                    {"answer": "Kouprey", "tier": "krillion", "score": 100},
                    {"answer": "Kagu", "tier": "deepcut", "score": 85},
                    {"answer": "Kangaroo rat", "tier": "deepcut", "score": 85},
                    {"answer": "King crab", "tier": "rare", "score": 60},
                    {"answer": "Koala", "tier": "plankton", "score": 10},
                    {"answer": "koala", "tier": "schooler", "score": 30},
                ],
            }
        ],
    },
    {
        "date": "2026-07-17",
        "prompts": [
            {
                "id": "p1",
                "text": "Name a country in Africa",
                "answers": [
                    {"answer": "Côte d'Ivoire", "tier": "deepcut", "score": 85},
                    {"answer": "Kenya", "tier": "plankton", "score": 10},
                    {"answer": "東京", "tier": "rare", "score": 60},
                ],
            },
            {
                "id": "p2",
                "text": "Name a sport",
                "answers": [
                    {"answer": "Fieldball (Butte school sport)", "tier": "deepcut", "score": 85},
                    {"answer": "Hockey5s", "tier": "rare", "score": 61},
                ],
            },
        ],
    },
]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Fútbol múltiple", "futbol multiple"),
        ("Ba' game", "ba game"),
        ("Côte d'Ivoire", "cote divoire"),
        ("Country-ball", "country ball"),
        ("Fieldball (Butte school sport)", "fieldball"),
        ("  Hockey5s ", "hockey5s"),
        ("Straße", "strasse"),
        ("Ærø", "aero"),
        ("(only a parenthetical)", None),
        ("!!!", None),
        ("東京", None),
    ],
)
def test_normalize_answer(raw, expected):
    assert ka.normalize_answer(raw) == expected


def test_build_records_ids_dates_and_merges():
    records, stats = ka.build_records(TOY_DIVES)
    ids = [r["cid"] for r in records]
    assert ids == ["kr2026-07-16-p1", "kr2026-07-17-p1", "kr2026-07-17-p2"]
    first = records[0]
    assert first["date"] == "2026-07-16"
    assert first["question_text"] == "Name an animal whose name starts with K"
    members = {m[0]: m[2] for m in first["members"]}
    assert members["koala"] == 30  # "Koala" 10 and "koala" 30 merge; the higher score wins
    assert members["kouprey"] == 100
    assert len(first["members"]) == 5
    assert stats["merged"] == 1
    assert stats["dropped_unnormalizable"] == 1  # 東京
    assert stats["score_tier_mismatch"] == 1  # Hockey5s: rare is 60, archive says 61
    assert stats["n_raw"] == 11


def _family(name: str, path: Path):
    return FAMILIES.build(ComponentSpec(name=name, params={"lexicon_path": str(path)}))


def _write_toy(tmp_path: Path) -> Path:
    records, _ = ka.build_records(TOY_DIVES)
    path = tmp_path / "lexicon.jsonl"
    ka.write_records(records, path)
    return path


def test_family_rewards_are_tier_scores_over_ten(tmp_path):
    path = _write_toy(tmp_path)
    family = _family(ka.FUZZY_NAME, path)
    env = family.make_environment(
        env_id="e0", split="train", category_ids=["kr2026-07-16-p1"], instance_seed=1, world_seed=0
    )
    pool = env._answer_pool("kr2026-07-16-p1")
    rewards = {record.canonical_text: record.raw_reward for record in pool}
    assert rewards == {"kouprey": 10.0, "kagu": 8.5, "kangaroo rat": 8.5, "king crab": 6.0, "koala": 3.0}
    hit = env._resolve("kr2026-07-16-p1", "kagx")
    assert hit is not None and hit.canonical_text == "kagu" and hit.raw_reward == 8.5
    assert env._resolve("kr2026-07-16-p1", "zzzzzzzz") is None
    assert env._hidden_spec()["reward_rule"] == ka.TIER_REWARD_RULE


def test_family_universe_and_dates(tmp_path):
    path = _write_toy(tmp_path)
    family = _family(ka.FUZZY_NAME, path)
    universe = family.universe(0)
    assert sorted(universe) == ["kr2026-07-16-p1", "kr2026-07-17-p1", "kr2026-07-17-p2"]
    assert "cote divoire" in universe["kr2026-07-17-p1"]
    assert family.category_dates(0) == {
        "kr2026-07-16-p1": "2026-07-16",
        "kr2026-07-17-p1": "2026-07-17",
        "kr2026-07-17-p2": "2026-07-17",
    }


def test_full_pool_by_default(tmp_path):
    path = _write_toy(tmp_path)
    family = _family(ka.FUZZY_NAME, path)
    env = family.make_environment(
        env_id="e0", split="train", category_ids=["kr2026-07-16-p1"], instance_seed=99, world_seed=0
    )
    assert len(env._answer_pool("kr2026-07-16-p1")) == 5


def test_mixed_family_draws_matcher_from_h54(tmp_path):
    path = _write_toy(tmp_path)
    family = _family(ka.MIXED_NAME, path)
    grid_labels = set()
    for spec in hypothesis_grid():
        grid_labels.add(spec.label())
    drawn = set()
    for seed in range(12):
        env = family.make_environment(
            env_id=f"e{seed}", split="train", category_ids=["kr2026-07-17-p2"], instance_seed=seed, world_seed=0
        )
        spec = env._matcher_spec
        assert spec.label() in grid_labels
        drawn.add(spec.label())
    assert len(drawn) > 1


def test_default_lexicon_is_verified_against_committed_manifest(tmp_path):
    path = _write_toy(tmp_path)
    manifest = tmp_path / "manifest.json"
    ka.write_manifest(path, manifest, {"note": "toy"})
    ka.verify_lexicon(path, manifest)  # passes
    body = json.loads(manifest.read_text())
    body["lexicon_sha256"] = "0" * 64
    manifest.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="sha256"):
        ka.verify_lexicon(path, manifest)


def test_missing_default_lexicon_explains_how_to_build(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_krillion_archive"):
        ka.load_archive(tmp_path / "absent.jsonl")


def _toy_archive_dir(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    (root / "pages").mkdir(parents=True)
    page = {"date": "2026-07-16", "prompts": TOY_DIVES[0]["prompts"]}
    (root / "pages" / "2026-07-16.json").write_text(json.dumps(page))
    folder = root / "v2" / "2026-07-17"
    folder.mkdir(parents=True)
    p1 = TOY_DIVES[1]["prompts"][0]
    p2 = TOY_DIVES[1]["prompts"][1]
    manifest = {
        "date": "2026-07-17",
        "prompts": [
            {"id": "p1", "text": p1["text"], "total": 3, "chunks": [{"file": "p1-a.json", "count": 2}, {"file": "p1-b.json", "count": 1}]},
            {"id": "p2", "text": p2["text"], "total": 2, "chunks": [{"file": "p2-a.json", "count": 2}]},
        ],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "p1-a.json").write_text(json.dumps([{"id": "p1", "answers": p1["answers"][:2]}]))
    (folder / "p1-b.json").write_text(json.dumps([{"id": "p1", "answers": p1["answers"][2:]}]))
    (folder / "p2-a.json").write_text(json.dumps([{"id": "p2", "answers": p2["answers"]}]))
    log = {"dates": ["2026-07-16", "2026-07-17"], "sources": {"2026-07-16": "page", "2026-07-17": "chunks"}, "files": {}}
    (root / "fetch_log.json").write_text(json.dumps(log))
    return root


def test_assemble_dives_reads_pages_and_chunks(tmp_path):
    root = _toy_archive_dir(tmp_path)
    dives = ka.assemble_dives(root)
    assert [d["date"] for d in dives] == ["2026-07-16", "2026-07-17"]
    assert dives[1]["prompts"][0]["answers"] == TOY_DIVES[1]["prompts"][0]["answers"]
    records, _ = ka.build_records(dives)
    expected, _ = ka.build_records(TOY_DIVES)
    assert records == expected


def test_assemble_dives_refuses_incomplete_chunks(tmp_path):
    root = _toy_archive_dir(tmp_path)
    (root / "v2" / "2026-07-17" / "p1-b.json").write_text(json.dumps([{"id": "p1", "answers": []}]))
    with pytest.raises(ValueError, match="count"):
        ka.assemble_dives(root)


# ---------------------------------------------------------------------------- alias overlay

TOY_REVEALS = [
    {
        "date": "2026-07-16",
        "prompts": [
            {
                "id": "p1",
                "text": "Name an animal whose name starts with K",
                "answers": [
                    {"answer": "Kagu", "aliases": ["Kagoo", "kagu", "Ka-gu!"]},
                    {"answer": "Koala", "aliases": ["Koala bear", "King crab"]},
                    {"answer": "Kiwi", "aliases": ["kiwi bird"]},
                    {"answer": "Kouprey", "aliases": []},
                ],
            }
        ],
    }
]


def test_build_alias_records_normalizes_dedups_and_counts(tmp_path):
    archive = ka.load_archive(_write_toy(tmp_path))
    records, stats = ka.build_alias_records(TOY_REVEALS, archive)
    assert [r["cid"] for r in records] == ["kr2026-07-16-p1"]
    aliases = dict((canonical, list(values)) for canonical, values in records[0]["aliases"])
    assert aliases["kagu"] == ["kagoo", "ka gu"]  # "kagu" equals the canonical and is dropped
    assert aliases["koala"] == ["koala bear", "king crab"]  # an alias may equal another answer's canonical
    assert "kouprey" not in aliases  # no aliases -> no entry
    assert stats["answers_not_in_archive"] == 1  # Kiwi is not in the toy archive
    assert stats["n_aliases"] == 4


def test_build_alias_records_refuses_a_question_text_mismatch(tmp_path):
    archive = ka.load_archive(_write_toy(tmp_path))
    bad = json.loads(json.dumps(TOY_REVEALS))
    bad[0]["prompts"][0]["text"] = "Name something else"
    with pytest.raises(ValueError, match="question text"):
        ka.build_alias_records(bad, archive)


def test_family_with_aliases_resolves_alias_hits_to_the_canonical(tmp_path):
    lexicon = _write_toy(tmp_path)
    records, _ = ka.build_alias_records(TOY_REVEALS, ka.load_archive(lexicon))
    alias_path = tmp_path / "aliases.jsonl"
    ka.write_records(records, alias_path)
    strict = {"metric": "levenshtein", "threshold": "strict", "normalizers": ["case", "whitespace"], "collision": "nearest_then_frequent"}
    plain = FAMILIES.build(ComponentSpec(name=ka.FUZZY_NAME, params={"lexicon_path": str(lexicon), "matcher": strict}))
    aliased = FAMILIES.build(
        ComponentSpec(
            name=ka.FUZZY_NAME,
            params={"lexicon_path": str(lexicon), "aliases": True, "alias_path": str(alias_path), "matcher": strict},
        )
    )
    cid = "kr2026-07-16-p1"
    env_plain = plain.make_environment(env_id="a", split="train", category_ids=[cid], instance_seed=0, world_seed=0)
    env_alias = aliased.make_environment(env_id="b", split="train", category_ids=[cid], instance_seed=0, world_seed=0)
    assert env_plain._resolve(cid, "koala bear") is None
    hit = env_alias._resolve(cid, "koala bear")
    assert hit is not None and hit.canonical_text == "koala" and hit.surface == "koala bear" and hit.raw_reward == 3.0
    assert "koala bear" in aliased.universe(0)[cid]
    assert env_alias._hidden_spec()["archive"]["aliases_sha256"] == ka.file_sha256(alias_path)
    assert "aliases_sha256" not in env_plain._hidden_spec()["archive"]


def test_tiered_family_uses_the_length_tiered_rule(tmp_path):
    path = _write_toy(tmp_path)
    family = FAMILIES.build(ComponentSpec(name=ka.TIERED_NAME, params={"lexicon_path": str(path)}))
    cid = "kr2026-07-16-p1"
    env = family.make_environment(env_id="t0", split="train", category_ids=[cid], instance_seed=0, world_seed=0)
    # 4 typed letters: no typo allowed, so "kagx" misses "kagu" (the F1 matcher would accept it)
    assert env._resolve(cid, "kagx") is None
    assert env._resolve(cid, "kagu").canonical_text == "kagu"
    # 5 letters: one typo, and a trailing "s" is dropped
    hit = env._resolve(cid, "kagus")
    assert hit is not None and hit.canonical_text == "kagu" and hit.raw_reward == 8.5 and hit.distance == 0.0
    assert env._resolve(cid, "koalx").canonical_text == "koala"
    # 8+ letters: two typos; spaces are ignored
    assert env._resolve(cid, "kangarooxat").canonical_text == "kangaroo rat"
    spec = env._hidden_spec()["matcher"]
    assert spec == {"metric": "levenshtein", "drop_s": "both", "collision": "nearest_then_frequent"}
    assert env._matcher_spec.label() == "tiered/levenshtein/drop_s=both/nearest_then_frequent"


def test_tiered_family_accepts_variant_params(tmp_path):
    path = _write_toy(tmp_path)
    family = FAMILIES.build(
        ComponentSpec(name=ka.TIERED_NAME, params={"lexicon_path": str(path), "tiered": {"drop_s": "input", "metric": "osa"}})
    )
    env = family.make_environment(env_id="t1", split="train", category_ids=["kr2026-07-16-p1"], instance_seed=0, world_seed=0)
    assert env._matcher_spec.label() == "tiered/osa/drop_s=input/nearest_then_frequent"
    with pytest.raises(ValueError):
        FAMILIES.build(ComponentSpec(name=ka.TIERED_NAME, params={"lexicon_path": str(path), "tiered": {"bogus": 1}}))
