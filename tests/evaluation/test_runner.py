"""Experiment runner: budgets, regimes, determinism, matched environments, leakage, manifest."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

import evaluation.runner_plugins as runner_plugins
from baleen.core.access import BudgetExceeded
from baleen.data.store import load_evaluations
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import (
    UnitKey,
    build_split_environments,
    environment_fingerprint,
    git_state,
    run_adaptive_test,
    run_discovery_unit,
    run_experiment,
    run_static_test,
)

CSV_OUTPUTS = ("episodes.csv", "summary.csv", "discovery.csv", "environments.csv")


def _config(**overrides) -> ExperimentConfig:
    data = {
        "name": "runner_test",
        "root_seed": 7,
        "test_seed": 70007,
        "family": {"name": "test.fake_family", "params": {"n_categories": 14}},
        "partitions": 2,
        "n_envs": {"train": 2, "val": 1, "test": 2},
        "discovery": {
            "methods": [
                {"name": "test.fake_discovery", "label": "fake_a"},
                {"name": "test.fake_discovery", "params": {"prefixes": "hijk"}, "label": "fake_b"},
            ],
            "budgets": [20, 40],
            "seeds": 2,
        },
        "reward_model": {"name": "test.fake_reward"},
        "regime": "static",
        "K": [0, 1, 3],
        "n_workers": 1,
        "load_plugins": False,
        "plugin_modules": ["evaluation.runner_plugins"],
        "bootstrap_n": 200,
    }
    for key, value in overrides.items():
        data[key] = value
    return ExperimentConfig(**data)


def _read(path: Path) -> pl.DataFrame:
    return pl.read_csv(path)


def test_equal_query_counts_across_methods(tmp_path):
    run_experiment(_config(), tmp_path / "out")
    obs = pl.read_parquet(tmp_path / "out" / "raw" / "observations.parquet")
    counts = (
        obs.filter(pl.col("phase").is_in(["discovery", "rerank"]))
        .group_by("unit_id")
        .agg(pl.len().alias("queries"))
    )
    discovery = _read(tmp_path / "out" / "discovery.csv").unique("unit_id").select(
        ["unit_id", "variant", "partition", "method", "D", "discovery_seed", "queries_metered", "within_budget"]
    )
    joined = discovery.join(counts, on="unit_id", how="left")
    assert joined.height == 16
    for row in joined.iter_rows(named=True):
        assert row["queries"] == row["queries_metered"]
        assert row["queries"] <= row["D"]
        assert row["within_budget"] is True
    per_cell = joined.group_by(["variant", "partition", "D", "discovery_seed"]).agg(
        pl.col("queries").n_unique().alias("distinct_counts"), pl.col("method").n_unique().alias("methods")
    )
    for row in per_cell.iter_rows(named=True):
        assert row["methods"] == 2
        assert row["distinct_counts"] == 1


def test_overspending_method_raises_budget_exceeded(tmp_path):
    methods = [{"name": "test.fake_discovery", "params": {"overspend": 1}, "label": "greedy_overspender"}]
    cfg = _config(discovery={"methods": methods, "budgets": [10], "seeds": 1}, partitions=1)
    with pytest.raises(BudgetExceeded):
        run_experiment(cfg, tmp_path / "out")


def test_k0_and_k_gt_pool(tmp_path):
    fixed = {"methods": [{"name": "test.fixed_pool"}], "budgets": [0], "seeds": 1}
    run_experiment(_config(discovery=fixed, K=[0, 2, 5], partitions=1), tmp_path / "static")
    static = _read(tmp_path / "static" / "episodes.csv")
    k0 = static.filter(pl.col("K") == 0)
    assert k0.height > 0
    assert k0["n_submissions"].to_list() == [0] * k0.height
    assert k0["episode_score"].to_list() == [0.0] * k0.height
    k5 = static.filter(pl.col("K") == 5)
    assert set(k5["n_submissions"].to_list()) == {3}
    assert set(k5["pool_size"].to_list()) == {3}

    run_experiment(
        _config(
            discovery=fixed,
            K=[0, 5],
            partitions=1,
            regime="adaptive",
            policies=[{"name": "test.fake_policy"}],
        ),
        tmp_path / "adaptive",
    )
    adaptive = _read(tmp_path / "adaptive" / "episodes.csv")
    assert set(adaptive.filter(pl.col("K") == 0)["n_submissions"].to_list()) == {0}
    assert set(adaptive.filter(pl.col("K") == 5)["n_submissions"].to_list()) == {3}
    obs = pl.read_parquet(tmp_path / "adaptive" / "raw" / "observations.parquet")
    per_episode = obs.filter(pl.col("phase") == "test").group_by("episode_id").agg(pl.len().alias("n"))
    assert per_episode["n"].max() <= 3


def test_k_above_game_cap_is_capped(tmp_path):
    fixed = {"methods": [{"name": "test.fixed_pool"}], "budgets": [0], "seeds": 1}
    family = {"name": "test.fake_family", "params": {"n_categories": 14, "submissions_per_question": 2}}
    run_experiment(_config(discovery=fixed, K=[5], partitions=1, family=family), tmp_path / "out")
    episodes = _read(tmp_path / "out" / "episodes.csv")
    assert set(episodes["n_submissions"].to_list()) == {2}
    assert set(episodes["K_effective"].to_list()) == {2}


def test_run_reproducible_byte_identical_csv(tmp_path):
    run_experiment(_config(), tmp_path / "a")
    run_experiment(_config(), tmp_path / "b")
    for name in CSV_OUTPUTS:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    obs_a = pl.read_parquet(tmp_path / "a" / "raw" / "observations.parquet").drop("timestamp")
    obs_b = pl.read_parquet(tmp_path / "b" / "raw" / "observations.parquet").drop("timestamp")
    assert obs_a.equals(obs_b)


def test_workers_1_vs_4_identical(tmp_path):
    adaptive = {"regime": "adaptive", "policies": [{"name": "test.fake_policy"}], "K": [1, 3]}
    run_experiment(_config(n_workers=1, **adaptive), tmp_path / "w1")
    run_experiment(_config(n_workers=4, **adaptive), tmp_path / "w4")
    for name in CSV_OUTPUTS:
        assert (tmp_path / "w1" / name).read_bytes() == (tmp_path / "w4" / name).read_bytes(), name
    obs_1 = pl.read_parquet(tmp_path / "w1" / "raw" / "observations.parquet").drop("timestamp")
    obs_4 = pl.read_parquet(tmp_path / "w4" / "raw" / "observations.parquet").drop("timestamp")
    assert obs_1.equals(obs_4)
    truth_1 = pl.read_parquet(tmp_path / "w1" / "raw" / "truth.parquet")
    truth_4 = pl.read_parquet(tmp_path / "w4" / "raw" / "truth.parquet")
    assert truth_1.equals(truth_4)


def test_test_split_never_in_training_evaluations(tmp_path):
    runner_plugins.FIT_LOG.clear()
    manifest = run_experiment(_config(reward_model={"name": "test.spy_reward"}), tmp_path / "out")
    environments = _read(tmp_path / "out" / "environments.csv")
    train_envs = set(environments.filter(pl.col("split") == "train")["env_id"].to_list())
    test_envs = set(environments.filter(pl.col("split") == "test")["env_id"].to_list())
    assert runner_plugins.FIT_LOG, "spy reward model was never fit"
    for evaluation in runner_plugins.FIT_LOG:
        assert evaluation.env_id in train_envs
        assert evaluation.env_id not in test_envs
        assert evaluation.phase == "discovery"

    raw = tmp_path / "out" / "raw"
    for evaluation in load_evaluations(raw, split="train"):
        assert evaluation.env_id not in test_envs
    obs = pl.read_parquet(raw / "observations.parquet")
    training = obs.filter(pl.col("phase").is_in(["discovery", "rerank"]))
    assert set(training["split"].unique().to_list()) <= {"train", "val"}
    assert set(obs.filter(pl.col("phase") == "test")["split"].unique().to_list()) == {"test"}
    # Within each unit, no test question (category) ever appears in train/val.
    for unit_id in obs["unit_id"].unique().to_list():
        unit = obs.filter(pl.col("unit_id") == unit_id)
        test_questions = set(unit.filter(pl.col("split") == "test")["question_id"].to_list())
        train_questions = set(unit.filter(pl.col("split") != "test")["question_id"].to_list())
        assert test_questions & train_questions == set()
    assert manifest.validation.errors == 0


def test_matched_envs_across_methods(tmp_path):
    run_experiment(_config(), tmp_path / "out")
    episodes = _read(tmp_path / "out" / "episodes.csv")
    keyed = episodes.select(["method", "variant", "partition", "D", "discovery_seed", "K", "env_id", "question_id", "oracle_upper"])
    fake_a = keyed.filter(pl.col("method") == "fake_a").drop("method").sort(keyed.columns[1:])
    fake_b = keyed.filter(pl.col("method") == "fake_b").drop("method").sort(keyed.columns[1:])
    assert fake_a.height > 0
    assert fake_a.equals(fake_b)

    cfg = _config()
    other_methods = _config(discovery={"methods": [{"name": "test.fixed_pool"}], "budgets": [5], "seeds": 1})
    for p in range(cfg.partitions):
        first = build_split_environments(cfg, 0, p)
        second = build_split_environments(other_methods, 0, p)
        for env_a, env_b in zip(first.all_envs(), second.all_envs(), strict=True):
            assert environment_fingerprint(env_a) == environment_fingerprint(env_b)


def test_test_seed_only_affects_test_envs():
    base = build_split_environments(_config(), 0, 0)
    reseeded = build_split_environments(_config(test_seed=99999), 0, 0)
    for env_a, env_b in zip([*base.train, *base.val], [*reseeded.train, *reseeded.val], strict=True):
        assert environment_fingerprint(env_a) == environment_fingerprint(env_b)
    test_a = []
    for env in base.test:
        test_a.append(environment_fingerprint(env))
    test_b = []
    for env in reseeded.test:
        test_b.append(environment_fingerprint(env))
    assert test_a != test_b
    assert base.split.sha256 == reseeded.split.sha256


def test_split_categories_disjoint_across_envs():
    envs = build_split_environments(_config(), 0, 1)
    seen: dict[str, str] = {}
    for env in envs.all_envs():
        for category in envs.categories[env.env_id]:
            if category in seen:
                assert seen[category] == env.split
            seen[category] = env.split


def test_building_blocks_compose(tmp_path):
    from baleen.data.recorder import RunRecorder
    from baleen.evaluation.config import LabeledSpec

    cfg = _config()
    envs = build_split_environments(cfg, 0, 0)
    method = LabeledSpec(name="test.fake_discovery", label="fake_a")
    unit = UnitKey.for_unit(cfg, variant_index=0, partition=0, method_index=0, budget=20, discovery_seed=0)
    recorder = RunRecorder(run_id=cfg.name, unit_id=unit.unit_id)
    outcome = run_discovery_unit(cfg, envs, method, 20, 0, recorder=recorder)
    assert outcome.queries_metered == 20
    static = run_static_test(cfg, envs, outcome.result.pool, unit=unit, recorder=recorder)
    assert len(static.rows) == len(envs.test) * 2 * len(cfg.K)
    policy = LabeledSpec(name="test.fake_policy")
    rows = run_adaptive_test(cfg, envs, outcome.result.pool, None, policy, 3, unit=unit, recorder=recorder)
    assert len(rows) == len(envs.test) * 2
    for row in rows:
        assert row.n_submissions <= 3


def test_adaptive_question_order_matched_across_methods(tmp_path):
    adaptive = {"regime": "adaptive", "policies": [{"name": "test.fake_policy"}], "K": [2]}
    run_experiment(_config(**adaptive), tmp_path / "out")
    episodes = _read(tmp_path / "out" / "episodes.csv")
    orders = episodes.select(["method", "partition", "D", "discovery_seed", "env_id", "question_id", "question_order"])
    a = orders.filter(pl.col("method") == "fake_a").drop("method").sort(orders.columns[1:])
    b = orders.filter(pl.col("method") == "fake_b").drop("method").sort(orders.columns[1:])
    assert a.equals(b)


def test_outputs_and_manifest_fields(tmp_path):
    out = tmp_path / "out"
    manifest = run_experiment(_config(), out)
    for name in (*CSV_OUTPUTS, "config.yaml", "manifest.json", "splits.json", "observations_summary.csv"):
        assert (out / name).exists(), name
    assert (out / "raw" / "observations.parquet").exists()
    assert (out / "raw" / "truth.parquet").exists()
    assert not (out / "raw" / "units").exists()
    payload = json.loads((out / "manifest.json").read_text())
    for key in ("git", "config_hash", "packages", "seeds", "started_at", "finished_at", "validation", "splits"):
        assert key in payload, key
    assert payload["seeds"]["root_seed"] == 7
    assert payload["seeds"]["test_seed"] == 70007
    assert payload["config_hash"] == _config().config_hash()
    assert payload["n_units"] == 16
    assert manifest.validation.errors == 0
    assert ExperimentConfig.from_yaml(out / "config.yaml") == _config()
    summary = _read(out / "summary.csv")
    for column in ("episode_score_mean", "episode_score_lo", "episode_score_hi", "n_envs"):
        assert column in summary.columns
    assert summary.height == 2 * 2 * 3  # methods x D x K


def test_existing_results_not_overwritten(tmp_path):
    run_experiment(_config(partitions=1), tmp_path / "out")
    with pytest.raises(FileExistsError):
        run_experiment(_config(partitions=1), tmp_path / "out")
    run_experiment(_config(partitions=1), tmp_path / "out", overwrite=True)


def test_manifest_records_dirty_flag(tmp_path):
    calls: list[list[str]] = []

    def dirty_runner(args: list[str]) -> tuple[int, str]:
        calls.append(args)
        if args[0] == "rev-parse":
            return 0, "abc123\n"
        return 0, " M src/baleen/evaluation/runner.py\n"

    state = git_state(tmp_path, runner=dirty_runner)
    assert state.sha == "abc123"
    assert state.dirty is True
    assert state.dirty_paths == ["M src/baleen/evaluation/runner.py"]
    status_call = calls[1]
    assert status_call[:2] == ["status", "--porcelain"]
    assert status_call[-4:] == ["--", "src", "configs", "scripts"]

    def clean_runner(args: list[str]) -> tuple[int, str]:
        if args[0] == "rev-parse":
            return 0, "abc123\n"
        return 0, ""

    assert git_state(tmp_path, runner=clean_runner).dirty is False

    def no_git(args: list[str]) -> tuple[int, str]:
        return 128, ""

    missing = git_state(tmp_path, runner=no_git)
    assert missing.available is False
    assert missing.dirty is None

    manifest = run_experiment(_config(partitions=1), tmp_path / "out")
    payload = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert payload["git"]["dirty"] == manifest.git.dirty
    assert type(payload["git"]["dirty"]) is bool


def test_nan_pool_stats_written_as_nan_not_zero(tmp_path):
    # Zero-query pools (fixed_known, random_unranked) report NaN train stats and queries_used=0.
    fixed = {"methods": [{"name": "test.fixed_pool"}], "budgets": [10], "seeds": 1}
    run_experiment(_config(discovery=fixed, partitions=1), tmp_path / "out")
    text = (tmp_path / "out" / "discovery.csv").read_text()
    discovery = pl.read_csv(tmp_path / "out" / "discovery.csv")
    for value in discovery["train_mean"].to_list():
        assert value is None or value != value  # NaN or empty, never 0
    for value in discovery["train_accept_rate"].to_list():
        assert value is None or value != value
    assert "NaN" in text
    assert discovery["val_mean"].null_count() == discovery.height
    assert set(discovery["queries_metered"].to_list()) == {0}
    assert set(discovery["within_budget"].to_list()) == {True}
    assert discovery["string"].to_list() == ["dab", "eab", "fab"]


def test_near_duplicate_test_members_excluded_only_from_test_envs():
    envs = build_split_environments(_config(), 0, 0)
    expected: set[str] = set()
    for members in envs.split.dropped_test_members.values():
        for member in members:
            expected.add(member)
    assert expected, "fixture should produce cross-split near-duplicates"
    for env in envs.train:
        assert env.excluded_members == frozenset()
    for env in envs.val:
        assert env.excluded_members == frozenset()
    for env in envs.test:
        assert env.excluded_members == frozenset(expected)
        for context in env.contexts():
            for record in env._answer_pool(context.question_id):
                assert record.canonical_text not in expected


def test_training_evaluations_respect_phases_and_splits():
    from dataclasses import replace

    from baleen.evaluation.runner import LeakageError, training_evaluations

    cfg = _config()
    envs = build_split_environments(cfg, 0, 0)
    outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[0], 40, 0)
    train_ids = {env.env_id for env in envs.train}
    val_ids = {env.env_id for env in envs.val}
    default = training_evaluations(outcome, envs)
    assert default and all(e.phase == "discovery" and e.env_id in train_ids for e in default)
    both = training_evaluations(outcome, envs, ("discovery", "rerank"))
    reranked = [e for e in both if e.phase == "rerank"]
    assert reranked and all(e.env_id in val_ids for e in reranked)
    assert len(both) == len(default) + len(reranked)
    # Any evaluation that claims a test environment must abort model fitting.
    poisoned = replace(outcome.result.evaluations[0], env_id=envs.test[0].env_id)
    bad_result = replace(outcome.result, evaluations=[poisoned, *outcome.result.evaluations])
    with pytest.raises(LeakageError):
        training_evaluations(replace(outcome, result=bad_result), envs, ("discovery", "rerank"))


def test_near_duplicate_exclusion_against_val_is_opt_in():
    default = build_split_environments(_config(), 0, 0)
    both = build_split_environments(_config(near_duplicate_against=["train", "val"]), 0, 0)
    dropped_default = set()
    for members in default.split.dropped_test_members.values():
        dropped_default.update(members)
    dropped_both = set()
    for members in both.split.dropped_test_members.values():
        dropped_both.update(members)
    assert dropped_default <= dropped_both
    assert default.split.categories("test") == both.split.categories("test")


def test_pooled_split_mode_gives_independent_test_partitions(tmp_path):
    import json as _json

    from baleen.core.registry import FAMILIES
    from baleen.core.types import ComponentSpec

    family = FAMILIES.build(ComponentSpec(name="test.fake_family", params={"n_categories": 14}))
    ids = sorted(family.universe(0))
    pools = tmp_path / "pools.json"
    pools.write_text(_json.dumps({"dev": ids[:8], "confirmatory": ids[8:]}))
    cfg = _config(split_mode="pooled", category_pools=str(pools), test_categories_per_partition=3, near_duplicate_against=["train", "val"])
    seen: set[str] = set()
    for p in range(2):
        envs = build_split_environments(cfg, 0, p)
        test = set(envs.split.categories("test"))
        assert test <= set(ids[8:]) and len(test) == 3
        assert test.isdisjoint(seen)
        seen |= test
        assert set(envs.split.categories("train")) | set(envs.split.categories("val")) <= set(ids[:8])


def test_pooled_split_mode_requires_pools():
    with pytest.raises(ValueError):
        _config(split_mode="pooled")


def test_seed_scope_partition_shares_worlds_and_instances_across_variants():
    grid = [{"hidden_fraction": 0.75}, {"hidden_fraction": 0.5}]
    independent = _config(family_grid=grid)
    shared = _config(family_grid=grid, seed_scope="partition")
    a0, a1 = build_split_environments(independent, 0, 0), build_split_environments(independent, 1, 0)
    b0, b1 = build_split_environments(shared, 0, 0), build_split_environments(shared, 1, 0)
    assert a0.world_seed != a1.world_seed
    assert b0.world_seed == b1.world_seed
    assert b0.split.assignment == b1.split.assignment
    assert list(b0.instance_seeds.values()) == list(b1.instance_seeds.values())
    assert list(a0.instance_seeds.values()) != list(a1.instance_seeds.values())


def test_pooled_split_verifies_sealed_pools_and_refuses_overlap(tmp_path):
    """Agent E2 review 5.1/3.4: the run path must verify the sealed pools file and refuse overlaps."""
    import json

    import pytest

    from baleen.environments.lexicon import V2_POOLS_PATH
    from baleen.evaluation.runner import load_verified_pools

    body = load_verified_pools(V2_POOLS_PATH)  # the real sealed file passes its hash checks
    assert len(body["dev"]) == 211 and len(body["confirmatory"]) == 228
    tampered = json.loads(V2_POOLS_PATH.read_text())
    tampered["confirmatory"] = sorted(tampered["confirmatory"])[1:]
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError):
        load_verified_pools(path)
    overlapping = {"dev": ["a", "b"], "confirmatory": ["b", "c"]}
    path2 = tmp_path / "overlap.json"
    path2.write_text(json.dumps(overlapping))
    with pytest.raises(ValueError):
        load_verified_pools(path2)



def test_sealed_pools_path_without_hash_fields_is_refused(tmp_path, monkeypatch):
    """Round-2 review N8: the sealed path must carry its hash fields (no stripped copy)."""
    import json

    import pytest

    from baleen.environments import lexicon
    from baleen.evaluation import runner

    stripped = json.loads(lexicon.V2_POOLS_PATH.read_text())
    for key in ("dev_sha256", "confirmatory_sha256", "lexicon_sha256"):
        stripped.pop(key)
    fake = tmp_path / "v2_pools.json"
    fake.write_text(json.dumps(stripped))
    monkeypatch.setattr(runner, "V2_POOLS_PATH", fake)
    with pytest.raises(ValueError, match="hash fields"):
        runner.load_verified_pools(fake)
