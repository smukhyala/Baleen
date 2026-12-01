"""End-to-end: a Krillion-archive family under split_mode temporal, on a toy archive."""

from __future__ import annotations

import json

import polars as pl
import pytest

from baleen.environments import krillion_archive as ka
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import run_experiment

WORDS = ["kagu", "kudu", "kite", "koala", "krill", "kiwi", "kea", "kob", "kiang", "kinkajou", "koel", "krait"]
TIERS = ["krillion", "deepcut", "rare", "schooler", "plankton"]


def _toy_dives() -> list[dict]:
    dives = []
    for day in range(1, 9):
        prompts = []
        for p in range(1, 4):
            answers = []
            for i, word in enumerate(WORDS):
                tier = TIERS[(i + day + p) % len(TIERS)]
                answers.append({"answer": f"{word}{'s' * (p - 1)}", "tier": tier, "score": ka.TIER_SCORES[tier]})
            prompts.append({"id": f"p{p}", "text": f"Name thing {p}", "answers": answers})
        dives.append({"date": f"2026-08-{day:02d}", "prompts": prompts})
    return dives


def _config(lexicon: str, **overrides) -> ExperimentConfig:
    data = {
        "name": "temporal_toy",
        "root_seed": 11,
        "test_seed": 1111,
        "family": {"name": ka.FUZZY_NAME, "params": {"lexicon_path": lexicon}},
        "partitions": 2,
        "n_envs": {"train": 1, "val": 1, "test": 2},
        "questions_per_env": 3,
        "split_mode": "temporal",
        "temporal_split": {"val_from": "2026-08-05", "test_from": "2026-08-07"},
        "test_categories_per_partition": 3,
        "discovery": {
            "methods": [{"name": "random_search", "params": {"generator": {"name": "freq_weighted", "params": {}}}, "label": "rand"}],
            "budgets": [40],
            "seeds": 1,
        },
        "regime": "static",
        "K": [1, 3],
        "n_workers": 1,
        "bootstrap_n": 50,
    }
    for key, value in overrides.items():
        data[key] = value
    return ExperimentConfig(**data)


@pytest.fixture()
def toy_lexicon(tmp_path):
    records, _ = ka.build_records(_toy_dives())
    path = tmp_path / "lexicon.jsonl"
    ka.write_records(records, path)
    return str(path)


def test_temporal_run_uses_only_later_dates_for_test(tmp_path, toy_lexicon):
    out = tmp_path / "out"
    run_experiment(_config(toy_lexicon), out)
    splits = json.loads((out / "splits.json").read_text())
    test_ids: set[str] = set()
    for entry in splits.values() if type(splits) is dict else splits:
        assignment = entry["assignment"] if "assignment" in entry else entry["split"]["assignment"]
        for cid, split in assignment.items():
            date = cid[2:12]
            if split == "test":
                assert date >= "2026-08-07"
                test_ids.add(cid)
            elif split == "val":
                assert "2026-08-05" <= date < "2026-08-07"
            else:
                assert date < "2026-08-05"
    assert len(test_ids) == 6  # two disjoint slices of 3
    episodes = pl.read_csv(out / "episodes.csv")
    assert episodes.height > 0
    rewards = pl.read_parquet(out / "raw" / "truth.parquet")
    allowed = {0.0, 1.0, 1.5, 3.0, 6.0, 8.5, 10.0}
    for column in rewards.columns:
        if "reward" in column:
            for value in rewards[column].drop_nulls().to_list():
                assert float(value) in allowed


def test_temporal_config_validation(toy_lexicon):
    with pytest.raises(ValueError, match="go together"):
        _config(toy_lexicon, temporal_split=None)
    with pytest.raises(ValueError, match="test_categories_per_partition"):
        _config(toy_lexicon, test_categories_per_partition=None)
    with pytest.raises(ValueError, match="before"):
        _config(toy_lexicon, temporal_split={"val_from": "2026-08-07", "test_from": "2026-08-05"})


def test_temporal_fields_are_hash_neutral_by_default():
    base = {
        "name": "h",
        "root_seed": 1,
        "test_seed": 2,
        "family": {"name": "f1_fuzzy", "params": {}},
        "n_envs": {"train": 1, "test": 1},
        "discovery": {"methods": [{"name": "random_search"}], "budgets": [10]},
        "regime": "static",
        "K": [1],
    }
    data = ExperimentConfig(**base).model_dump(mode="json", exclude={"n_workers"})
    assert "temporal_split" in data  # the field exists...
    hashed = ExperimentConfig(**base).config_hash()
    del data["temporal_split"]
    for key in ("reward_model_phases", "near_duplicate_against", "split_mode", "category_pools",
                "test_categories_per_partition", "seed_scope", "pool_diversity_ngram", "deployment_rule"):
        data.pop(key, None)
    import hashlib

    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    assert hashed == hashlib.sha256(payload.encode("utf-8")).hexdigest()  # ...but stays out of the hash
