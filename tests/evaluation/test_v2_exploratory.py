"""scripts/v2_exploratory.py: the EXPLORATORY X1-X6 analyses of the v2 confirmatory runs.

Everything here runs on synthetic fixtures, except one check that rebuilds two partitions of the
committed DRY-RUN f3 config (dev categories only) to confirm the X4 matcher recovery.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from baleen.core.registry import FAMILIES
from baleen.core.seeding import make_rng
from baleen.environments.families import salted_question_id
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.confirmatory import PRIMARY, evaluate_contrast
from baleen.plugins import load_all

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "v2_exploratory.py"
DRYRUN_F3 = REPO_ROOT / "results" / "dryrun_v2" / "confirm_dryrun2_f3"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("v2_exploratory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------- frame-level fixtures


def _episode_rows(assignment: dict[int, list[str]], envs: int, seeds: int, value_of, *, salted: bool = True, D: int = 8000, K: int = 5) -> list[dict]:
    """Rows with episode_score = value_of(arm, partition, env_index, category, seed)."""
    rows = []
    for partition in sorted(assignment):
        for e in range(envs):
            env_id = f"v0-p{partition}-test-{e:03d}"
            for cid in assignment[partition]:
                qid = salted_question_id(cid) if salted else cid
                for arm in ("random_freq", "E_fs"):
                    for seed in range(seeds):
                        rows.append({
                            "partition": partition,
                            "env_id": env_id,
                            "question_id": qid,
                            "method": arm,
                            "discovery_seed": seed,
                            "D": D,
                            "K": K,
                            "episode_score": float(value_of(arm, partition, e, cid, seed)),
                        })
    return rows


def _environment_rows(assignment: dict[int, list[str]], envs: int) -> pl.DataFrame:
    rows = []
    for partition in sorted(assignment):
        for e in range(envs):
            rows.append({
                "variant_index": 0,
                "partition": partition,
                "split": "test",
                "env_id": f"v0-p{partition}-test-{e:03d}",
                "instance_seed": str(1000 + 10 * partition + e),
                "category_ids": ";".join(assignment[partition]),
            })
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------- X1


OFFSETS = (-0.3, -0.1, 0.1, 0.3)


def _planted(effect: float):
    def value(arm, partition, env_index, cid, seed):
        if arm == "random_freq":
            return 1.0 + 0.05 * seed
        return 1.0 + 0.05 * seed + effect + OFFSETS[partition]

    return value


def test_x1_recovers_a_planted_effect_and_a_known_between_partition_sd(mod):
    assignment = {0: ["c0", "c1"], 1: ["c2", "c3"], 2: ["c4", "c5"], 3: ["c6", "c7"]}
    episodes = pl.DataFrame(_episode_rows(assignment, envs=3, seeds=2, value_of=_planted(0.5)))
    per = mod.partition_means(episodes)
    assert per["partition"].to_list() == [0, 1, 2, 3]
    assert per["n_envs"].to_list() == [3, 3, 3, 3]
    for i, value in enumerate(per["contrast_mean"].to_list()):
        assert value == pytest.approx(0.5 + OFFSETS[i], abs=1e-12)
    table = mod.calibration(per, n_seeds=2, registered_mean=0.5, registered_code_mean=0.5)
    values = dict(zip(table["quantity"].to_list(), table["value"].to_list(), strict=True))
    comparisons = dict(zip(table["quantity"].to_list(), table["comparison"].to_list(), strict=True))
    expected_sd = float(np.std(np.array(OFFSETS), ddof=1))
    assert values["overall mean (mean of partition means)"] == pytest.approx(0.5, abs=1e-12)
    assert values["between-partition SD (ddof 1)"] == pytest.approx(expected_sd, abs=1e-12)
    assert comparisons["registered analysis mean (analysis/primary.csv)"] == "match"
    assert comparisons["between-partition SD (ddof 1)"] == "above band"  # 0.258 > 0.210
    assert comparisons["overall mean vs planning effect"] == "+0.350"
    assert values["partitions positive"] == 4.0


def test_x1_flags_a_mismatch_with_the_registered_mean(mod):
    assignment = {0: ["c0"], 1: ["c1"]}
    per = mod.partition_means(pl.DataFrame(_episode_rows(assignment, envs=2, seeds=1, value_of=_planted(0.2))))
    assert float(per["contrast_mean"].mean()) == pytest.approx(0.0, abs=1e-12)  # offsets -0.3, -0.1 cancel 0.2
    table = mod.calibration(per, n_seeds=1, registered_mean=0.9, registered_code_mean=0.7)
    comparisons = dict(zip(table["quantity"].to_list(), table["comparison"].to_list(), strict=True))
    assert comparisons["registered analysis mean (analysis/primary.csv)"] == "MISMATCH"
    assert comparisons["registered code mean (cluster_level_test)"] == "MISMATCH"


def test_x1_sd_band_constants_reproduce_the_registered_prediction(mod):
    lo, hi = mod.predicted_sd_band(16)
    assert round(lo, 3) == 0.185 and round(hi, 3) == 0.210
    assert mod.PREDICTED_SD_BAND == (0.185, 0.210)


def test_x1_registered_mean_is_read_from_primary_csv(mod):
    primary = pl.DataFrame({
        "role": ["primary", "guard (K=20)"],
        "contrast": [PRIMARY.name, PRIMARY.name],
        "K": [5, 20],
        "D": [8000, 8000],
        "mean": [0.25, -1.0],
    })
    assert mod.registered_primary_mean(primary) == 0.25
    with pytest.raises(ValueError, match="primary rows"):
        mod.registered_primary_mean(primary.filter(pl.col("K") == 20))


# ---------------------------------------------------------------------------- X3


def test_x3_reads_every_cell_in_arm_order_and_refuses_gaps(mod):
    rows = []
    for arm in ("random_freq", "E_fs"):
        for D in (2000, 8000):
            for K in (5, 20):
                rows.append({"method": arm, "D": D, "K": K, "regime": "static", "n_units": 4, "n_partitions": 2, "n_envs": 4, "n_episodes": 8, "episode_score_mean": D / 1000 + K, "episode_score_lo": 0.0, "episode_score_hi": 99.0})
    summary = pl.DataFrame(rows)
    table = mod.kd_profile(summary, ["E_fs", "random_freq"])
    assert table.height == 8
    assert table["method"].to_list()[:4] == ["E_fs"] * 4
    assert table.filter((pl.col("method") == "E_fs") & (pl.col("D") == 2000) & (pl.col("K") == 20))["episode_score_mean"][0] == 22.0
    with pytest.raises(ValueError, match="expected 1"):
        mod.kd_profile(summary.filter(~((pl.col("method") == "E_fs") & (pl.col("K") == 20) & (pl.col("D") == 8000))), ["E_fs"])


# ---------------------------------------------------------------------------- X4


def test_x4_groups_the_contrast_by_matcher_factor(mod):
    assignment = {0: ["c0", "c1"], 1: ["c2", "c3"], 2: ["c4", "c5"]}
    metric_of = {}
    for partition in assignment:
        for e in range(4):
            metric_of[(partition, e)] = "levenshtein" if e < 2 else ("osa" if e == 2 else "partial")

    def value(arm, partition, env_index, cid, seed):
        if arm == "random_freq":
            return 2.0
        return 3.0 if metric_of[(partition, env_index)] == "levenshtein" else 2.0

    episodes = pl.DataFrame(_episode_rows(assignment, envs=4, seeds=2, value_of=value))
    spec_rows = []
    for (partition, e), metric in sorted(metric_of.items()):
        spec_rows.append({"partition": partition, "env_id": f"v0-p{partition}-test-{e:03d}", "metric": metric, "threshold": "loose" if partition == 0 else "strict", "normalizers": "none"})
    table = mod.heterogeneity(episodes, pl.DataFrame(spec_rows), n_boot=200, seed=mod.X4_SEED)
    by = {}
    for row in table.iter_rows(named=True):
        by[(row["factor"], row["level"])] = row
    assert by[("all", "all")]["n_envs"] == 12 and by[("all", "all")]["mean"] == pytest.approx(0.5)
    assert by[("metric", "levenshtein")]["n_envs"] == 6 and by[("metric", "levenshtein")]["mean"] == pytest.approx(1.0)
    assert by[("metric", "osa")]["n_envs"] == 3 and by[("metric", "osa")]["mean"] == pytest.approx(0.0)
    assert by[("threshold", "loose")]["n_partitions"] == 1 and by[("threshold", "loose")]["n_envs"] == 4
    assert by[("normalizers", "none")]["n_envs"] == 12
    for row in table.iter_rows(named=True):
        assert row["boot_lo"] - 1e-12 <= row["mean"] <= row["boot_hi"] + 1e-12
        assert row["note"] == "descriptive; no multiplicity correction"


def test_x4_refuses_environments_without_a_spec(mod):
    assignment = {0: ["c0"], 1: ["c1"]}
    episodes = pl.DataFrame(_episode_rows(assignment, envs=2, seeds=1, value_of=_planted(0.1)))
    specs = pl.DataFrame({"partition": [0], "env_id": ["v0-p0-test-000"], "metric": ["osa"], "threshold": ["loose"], "normalizers": ["none"]})
    with pytest.raises(ValueError, match="no recovered matcher spec"):
        mod.heterogeneity(episodes, specs, n_boot=10, seed=1)


def _config_dict(name: str, family: str, *, budgets=(2000, 8000), arms=("random_freq", "E_fs"), partitions: int = 2, test_envs: int = 2, seeds: int = 2) -> dict:
    methods = []
    for arm in arms:
        methods.append({"name": "random_search", "params": {}, "label": arm})
    params: dict = {}
    if family != "f4_latent":
        params = {"lexicon": "v2", "category_pool": "all", "salt_question_ids": True}
    return {
        "name": name,
        "root_seed": 11,
        "test_seed": 12,
        "family": {"name": family, "params": params},
        "partitions": partitions,
        "n_envs": {"train": 1, "val": 1, "test": test_envs},
        "discovery": {"methods": methods, "budgets": list(budgets), "seeds": seeds},
        "regime": "static",
        "K": [5, 20],
    }


def test_x4_recovered_specs_equal_built_environments_synthetic_family(mod):
    """f4_latent builds without any lexicon file, so make_environment is the independent reference."""
    load_all()
    config = ExperimentConfig.model_validate(_config_dict("synthetic_f4", "f4_latent"))
    family = FAMILIES.build(config.variant_family(0))
    world_seed = 77
    categories = sorted(family.universe(world_seed))[:1]
    rows = []
    built = {}
    for i in range(12):
        instance_seed = 5000 + 7919 * i
        env_id = f"v0-p0-test-{i:03d}"
        env = family.make_environment(env_id=env_id, split="test", category_ids=categories, instance_seed=instance_seed, world_seed=world_seed)
        built[env_id] = env._hidden_spec()["matcher"]
        rows.append({"variant_index": 0, "partition": 0, "split": "test", "env_id": env_id, "instance_seed": str(instance_seed)})
    rows.append({"variant_index": 0, "partition": 0, "split": "train", "env_id": "v0-p0-train-000", "instance_seed": "1"})
    specs = mod.recover_matcher_specs(config, pl.DataFrame(rows))
    assert specs.height == 12
    labels = set()
    for row in specs.iter_rows(named=True):
        hidden = built[row["env_id"]]
        normalizers = "+".join(hidden["normalizers"]) if hidden["normalizers"] else "none"
        assert (row["metric"], row["threshold"], row["normalizers"], row["collision"]) == (hidden["metric"], hidden["threshold"], normalizers, hidden["collision"])
        labels.add(row["spec_label"])
    assert len(labels) > 1  # the draw really varies by instance seed


@pytest.mark.skipif(not (DRYRUN_F3 / "environments.csv").exists(), reason="committed dry-run outputs absent")
def test_x4_recovered_specs_equal_built_dryrun_environments(mod, monkeypatch):
    """Rebuild two partitions of the committed DRY-RUN f3 config (dev categories) and compare."""
    from baleen.evaluation.runner import build_split_environments, environment_fingerprint

    monkeypatch.chdir(REPO_ROOT)  # the config's category_pools path is repo-relative
    config = ExperimentConfig.from_yaml(DRYRUN_F3 / "config.yaml")
    assert config.category_pools == "results/dryrun_v2/pools_sealed_format.json"
    environments = pl.read_csv(DRYRUN_F3 / "environments.csv", schema_overrides={"instance_seed": pl.String, "world_seed": pl.String})
    specs = mod.recover_matcher_specs(config, environments)
    by_env = {}
    for row in specs.iter_rows(named=True):
        by_env[row["env_id"]] = row
    fingerprints = dict(zip(environments["env_id"].to_list(), environments["fingerprint"].to_list(), strict=True))
    checked = 0
    for partition in (0, config.partitions - 1):
        built = build_split_environments(config, 0, partition)
        for env in built.test:
            assert environment_fingerprint(env) == fingerprints[env.env_id]  # the run's own environment
            hidden = env._hidden_spec()["matcher"]
            row = by_env[env.env_id]
            normalizers = "+".join(hidden["normalizers"]) if hidden["normalizers"] else "none"
            assert (row["metric"], row["threshold"], row["normalizers"], row["collision"]) == (hidden["metric"], hidden["threshold"], normalizers, hidden["collision"])
            checked += 1
    assert checked == 2 * config.n_envs.test


# ---------------------------------------------------------------------------- X5


def _discovery(units: dict[tuple[str, int, int], list[str]], D: int = 8000) -> pl.DataFrame:
    rows = []
    for (method, partition, seed), strings in sorted(units.items()):
        for rank, s in enumerate(strings):
            rows.append({"method": method, "partition": partition, "discovery_seed": seed, "D": D, "unit_id": f"base|p{partition}|{method}|D{D}|s{seed}", "rank": rank, "string": s})
    return pl.DataFrame(rows)


def test_x5_dedups_lineages_and_finds_an_enriched_suffix(mod):
    efs = ["bonos", "bonas", "kaling", "tuning", "rasing", "poling"]  # bonos/bonas: one edit-1 family
    rnd = ["qzx", "wvut", "plmk", "xrta", "bcdf", "ghjk"]
    discovery = _discovery({("E_fs", 0, 0): efs, ("E_fs", 1, 0): ["miring", "loving"], ("random_freq", 0, 0): rnd, ("random_freq", 1, 0): ["zzzz", "yyyy"]})
    discovery = pl.concat([discovery, _discovery({("E_fs", 0, 0): ["ignored"]}, D=2000)])
    tables = mod.structure_comparison(discovery, top_n=20)
    summary = {}
    for row in tables["summary"].iter_rows(named=True):
        summary[row["method"]] = row
    assert summary["E_fs"]["n_deployed"] == 8 and summary["E_fs"]["n_representatives"] == 7
    assert summary["random_freq"]["n_representatives"] == 8
    affix = tables["affix"].filter((pl.col("found_method") == "E_fs") & (pl.col("kind") == "suffix") & (pl.col("gram") == "ing"))
    assert affix.height == 1 and affix["found_count"][0] == 6 and affix["ref_count"][0] == 0
    reverse = tables["affix"].filter(pl.col("found_method") == "random_freq")
    assert reverse.filter(pl.col("gram") == "ing").height == 0
    lengths = tables["lengths"].filter((pl.col("method") == "E_fs") & (pl.col("length") == 6))
    assert lengths["n_deployed"][0] == 6
    cv = tables["cv"]
    assert set(cv["found_method"].unique().to_list()) == {"E_fs", "random_freq"}


def test_x5_top_n_cuts_at_the_deployed_rank(mod):
    discovery = _discovery({("E_fs", 0, 0): ["aaa", "bbbbb", "ccccccc"], ("random_freq", 0, 0): ["ddd", "eeeee", "fffffff"]})
    top = mod.deployed_top(discovery, "E_fs", top_n=2)
    assert top["string"].to_list() == ["aaa", "bbbbb"]


# ---------------------------------------------------------------------------- X6


def test_x6_pairs_by_category_across_different_partitions(mod):
    base = {"a": 0.1, "b": -0.2, "c": 0.4, "d": 0.0, "e": 0.3, "f": -0.1}
    delta = {"a": 0.5, "b": 0.0, "c": -0.3, "d": 0.2, "e": 0.1, "f": 0.0}
    f3_assign = {0: ["a", "b"], 1: ["c", "d"], 2: ["e", "f"]}
    f1_assign = {0: ["d", "f"], 1: ["a", "e"], 2: ["b", "c"]}

    def f3_value(arm, partition, env_index, cid, seed):
        return 1.0 + (base[cid] if arm == "E_fs" else 0.0) + 0.01 * env_index

    def f1_value(arm, partition, env_index, cid, seed):
        return 1.0 + (base[cid] + delta[cid] if arm == "E_fs" else 0.0) + 0.01 * seed

    f3_ep = pl.DataFrame(_episode_rows(f3_assign, envs=3, seeds=2, value_of=f3_value))
    f1_ep = pl.DataFrame(_episode_rows(f1_assign, envs=2, seeds=3, value_of=f1_value))
    f3_ctx = mod.question_categories(_environment_rows(f3_assign, 3), salted=True)
    f1_ctx = mod.question_categories(_environment_rows(f1_assign, 2), salted=True)
    f3_cat = mod.category_contrasts(f3_ep, f3_ctx)
    f1_cat = mod.category_contrasts(f1_ep, f1_ctx)
    categories, summary = mod.paired_by_category(f3_cat, f1_cat, n_boot=500, seed=mod.X6_SEED)
    assert categories.height == 6
    for row in categories.iter_rows(named=True):
        assert row["f3_question_id"] == row["f1_question_id"]
    by_qid = {}
    for row in categories.iter_rows(named=True):
        by_qid[row["f3_question_id"]] = row
    for cid in base:
        row = by_qid[salted_question_id(cid)]
        assert row["f3_contrast"] == pytest.approx(base[cid], abs=1e-12)
        assert row["f1_minus_f3"] == pytest.approx(delta[cid], abs=1e-12)
    expected = sum(delta.values()) / len(delta)
    assert summary["n_categories"][0] == 6
    assert summary["f1_minus_f3_mean"][0] == pytest.approx(expected, abs=1e-12)
    assert summary["boot_lo"][0] <= expected <= summary["boot_hi"][0]
    # The category mean equals the registered estimator on a balanced run.
    assert summary["f3_mean"][0] == pytest.approx(float(mod.partition_means(f3_ep)["contrast_mean"].mean()), abs=1e-12)
    check = mod.join_check({"f3:x": (f3_ep, f3_ctx, f3_cat), "f1:y": (f1_ep, f1_ctx, f1_cat)})
    values = dict(zip(check["quantity"].to_list(), check["value"].to_list(), strict=True))
    assert values["categories in both runs"] == 6
    assert values["common categories with the same question_id in both runs"] == 6


def test_x6_overlap_counts_partial_overlap_and_unsalted_ids(mod):
    f3_assign = {0: ["a", "b"], 1: ["c", "d"]}
    f1_assign = {0: ["c", "x"], 1: ["a", "y"]}

    def value(arm, partition, env_index, cid, seed):
        return 1.0 if arm == "E_fs" else 0.0

    f3_ep = pl.DataFrame(_episode_rows(f3_assign, envs=1, seeds=1, value_of=value, salted=True))
    f1_ep = pl.DataFrame(_episode_rows(f1_assign, envs=1, seeds=1, value_of=value, salted=False))
    f3_ctx = mod.question_categories(_environment_rows(f3_assign, 1), salted=True)
    f1_ctx = mod.question_categories(_environment_rows(f1_assign, 1), salted=False)
    f3_cat = mod.category_contrasts(f3_ep, f3_ctx)
    f1_cat = mod.category_contrasts(f1_ep, f1_ctx)
    categories, summary = mod.paired_by_category(f3_cat, f1_cat, n_boot=50, seed=1)
    assert categories.height == 2 and summary["n_categories"][0] == 2  # joined by category id, not question id
    check = mod.join_check({"f3:x": (f3_ep, f3_ctx, f3_cat), "f1:y": (f1_ep, f1_ctx, f1_cat)})
    values = dict(zip(check["quantity"].to_list(), check["value"].to_list(), strict=True))
    assert values["categories in both runs"] == 2
    assert values["common categories with the same question_id in both runs"] == 0
    assert values["categories only in f1:y"] == 2 and values["categories only in f3:x"] == 2


def test_x6_refuses_questions_without_a_category(mod):
    assignment = {0: ["a"]}
    episodes = pl.DataFrame(_episode_rows(assignment, envs=1, seeds=1, value_of=_planted(0.0), salted=True))
    contexts = mod.question_categories(_environment_rows({0: ["zzz"]}, 1), salted=True)
    with pytest.raises(ValueError, match="no category"):
        mod.category_contrasts(episodes, contexts)


# ---------------------------------------------------------------------------- run-directory fixture


def _write_run(root: Path, name: str, family: str, *, budgets, assignment: dict[int, list[str]], arms=("random_freq", "E_fs"), test_envs: int = 2, seeds: int = 2, decision: bool = True) -> Path:
    """A small but coherent run directory: episodes agree with the raw observations, so the
    unmodified answer-aware script reproduces the runner's K = 5 scores exactly."""
    run = root / name
    (run / "raw").mkdir(parents=True)
    config = _config_dict(name, family, budgets=budgets, arms=arms, partitions=len(assignment), test_envs=test_envs, seeds=seeds)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    environments = _environment_rows(assignment, test_envs)
    environments.with_columns(pl.lit("base").alias("variant"), pl.lit(len(assignment[0])).alias("n_questions")).write_csv(run / "environments.csv")
    episode_rows = []
    discovery_rows = []
    obs_rows = []
    truth_rows = []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for partition in sorted(assignment):
        for m, arm in enumerate(arms):
            for D in budgets:
                for seed in range(seeds):
                    unit_id = f"base|p{partition}|{arm}|D{D}|s{seed}"
                    rng = make_rng(3, "fixture", partition, arm, D, seed)
                    strings = []
                    for _i in range(7):
                        length = int(rng.integers(3, 8))
                        chars = []
                        for _j in range(length):
                            chars.append(letters[int(rng.integers(0, 26))])
                        strings.append("".join(chars))
                    for rank, s in enumerate(strings):
                        discovery_rows.append({"experiment": name, "partition": partition, "method": arm, "D": D, "discovery_seed": seed, "unit_id": unit_id, "rank": rank, "string": s})
                        for v in range(2):
                            hit = bool(rng.random() < 0.5)
                            answer = int(rng.integers(0, 3))
                            obs_rows.append({"observation_id": f"{unit_id}/r/{rank}/{v}", "unit_id": unit_id, "env_id": f"v0-p{partition}-val-000", "question_id": f"vq{v}", "phase": "rerank", "query_index": rank, "input_string": s, "accepted": hit, "answer_id": f"aid{answer}" if hit else None, "reward": float(answer + 1) if hit else 0.0})
                    accept = 0.3 + 0.3 * m
                    for e in range(test_envs):
                        env_id = f"v0-p{partition}-test-{e:03d}"
                        for cid in assignment[partition]:
                            qid = salted_question_id(cid)
                            outcomes = []
                            for rank, s in enumerate(strings):
                                hit = bool(rng.random() < accept)
                                answer = int(rng.integers(0, 4))
                                oid = f"{unit_id}/t/{env_id}/{qid}/{rank}"
                                obs_rows.append({"observation_id": oid, "unit_id": unit_id, "env_id": env_id, "question_id": qid, "phase": "test", "query_index": rank, "input_string": s, "accepted": hit, "answer_id": f"t{answer}" if hit else None, "reward": float(answer + 1) if hit else 0.0})
                                truth_rows.append({"observation_id": oid, "canonical_id": f"{qid}/ans{answer}" if hit else None, "raw_reward": float(answer + 1) if hit else None})
                                outcomes.append((hit, answer))
                            for K in (5, 20):
                                seen = set()
                                score = 0.0
                                for hit, answer in outcomes[:K]:
                                    if hit and answer not in seen:
                                        seen.add(answer)
                                        score += float(answer + 1)
                                episode_rows.append({"experiment": name, "variant": "base", "partition": partition, "method": arm, "D": D, "discovery_seed": seed, "unit_id": unit_id, "regime": "static", "policy": "static", "K": K, "env_id": env_id, "question_id": qid, "episode_score": score})
    episodes = pl.DataFrame(episode_rows)
    episodes.write_csv(run / "episodes.csv")
    pl.DataFrame(discovery_rows).write_csv(run / "discovery.csv")
    obs_schema = {"observation_id": pl.String, "unit_id": pl.String, "env_id": pl.String, "question_id": pl.String, "phase": pl.String, "query_index": pl.Int64, "input_string": pl.String, "accepted": pl.Boolean, "answer_id": pl.String, "reward": pl.Float64}
    pl.DataFrame(obs_rows, schema=obs_schema).write_parquet(run / "raw" / "observations.parquet")
    pl.DataFrame(truth_rows, schema={"observation_id": pl.String, "canonical_id": pl.String, "raw_reward": pl.Float64}).write_parquet(run / "raw" / "truth.parquet")
    summary = episodes.group_by(["experiment", "method", "D", "regime", "policy", "K"], maintain_order=True).agg(
        pl.col("unit_id").n_unique().alias("n_units"),
        pl.col("partition").n_unique().alias("n_partitions"),
        pl.col("env_id").n_unique().alias("n_envs"),
        pl.len().alias("n_episodes"),
        pl.col("episode_score").mean().alias("episode_score_mean"),
        (pl.col("episode_score").mean() - 0.1).alias("episode_score_lo"),
        (pl.col("episode_score").mean() + 0.1).alias("episode_score_hi"),
    )
    summary.sort(["method", "D", "K"]).write_csv(run / "summary.csv")
    if decision:
        (run / "analysis").mkdir()
        result = evaluate_contrast(episodes, PRIMARY, K=5, D=8000, seed=12, n_boot=50)
        pl.DataFrame([{"role": "primary", "contrast": result.name, "K": 5, "D": 8000, "mean": round(result.mean, 12)}]).write_csv(run / "analysis" / "primary.csv")
        (run / "analysis" / "decision.md").write_text("# synthetic decision\n")
    digests = {}
    for relative in ("config.yaml", "episodes.csv", "environments.csv", "summary.csv", "discovery.csv"):
        digests[relative] = hashlib.sha256((run / relative).read_bytes()).hexdigest()
    (run / "manifest.json").write_text(json.dumps({"output_sha256": digests}))
    return run


@pytest.fixture
def runs(tmp_path):
    f3 = _write_run(tmp_path / "in", "synthetic_f3", "f3_mixed", budgets=(2000, 8000), assignment={0: ["a", "b"], 1: ["c", "d"], 2: ["e", "f"]})
    f1 = _write_run(tmp_path / "in", "synthetic_f1", "f1_fuzzy", budgets=(8000,), assignment={0: ["e", "c"], 1: ["a", "f"], 2: ["d", "b"]}, decision=False)
    return f3, f1


def _digests(directory: Path) -> dict[str, str]:
    out = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def test_end_to_end_is_deterministic_labelled_and_self_contained(mod, runs, tmp_path, monkeypatch):
    f3, f1 = runs
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "out1"
    second = tmp_path / "out2"
    argv = ["--f3", str(f3), "--f1", str(f1), "--n-boot", "200"]
    written = mod.main([*argv, "--out", str(first)])
    mod.main([*argv, "--out", str(second)])
    one = _digests(first)
    two = _digests(second)
    assert one == two
    assert sorted(one) == sorted(written)
    for name in ("x1_calibration.csv", "x2_answer_aware.csv", "x3_kd_profile.csv", "x4_heterogeneity.csv", "x5_summary.csv", "x6_paired.csv", "README.md"):
        assert name in one
    for name in one:
        if name.endswith(".csv"):
            frame = pl.read_csv(first / name, infer_schema_length=0)
            assert frame.height > 0
            assert frame["label"].unique().to_list() == ["EXPLORATORY"]
    assert "EXPLORATORY" in (first / "README.md").read_text()
    assert not (tmp_path / "results").exists()  # the answer-aware script's relative output stayed under --out
    assert not (first / "_x2_work").exists()
    x2 = pl.read_csv(first / "x2_answer_aware.csv")
    assert x2["baseline_mismatches"].to_list() == [0, 0] and x2["baseline_check"].to_list() == ["pass", "pass"]
    calibration = pl.read_csv(first / "x1_calibration.csv")
    match = calibration.filter(pl.col("quantity") == "registered analysis mean (analysis/primary.csv)")["comparison"][0]
    assert match == "match"
    x5 = pl.read_csv(first / "x5_summary.csv")
    assert x5["deployed_order_check"].to_list() == ["pass", "pass"] and x5["order_mismatches"].to_list() == [0, 0]
    x6 = pl.read_csv(first / "x6_join_check.csv")
    values = dict(zip(x6["quantity"].to_list(), x6["value"].to_list(), strict=True))
    assert values["categories in both runs"] == 6


def test_only_runs_the_selected_analyses(mod, runs, tmp_path):
    f3, _f1 = runs
    written = mod.main(["--f3", str(f3), "--out", str(tmp_path / "o"), "--only", "x1,X3"])
    assert written == ["x1_partition_means.csv", "x1_calibration.csv", "x3_kd_profile.csv", "README.md"]
    with pytest.raises(SystemExit, match="unknown analysis"):
        mod.main(["--f3", str(f3), "--out", str(tmp_path / "o"), "--only", "X7"])


# ---------------------------------------------------------------------------- missing and tampered inputs


def test_missing_inputs_raise_clear_errors(mod, runs, tmp_path):
    f3, f1 = runs
    out = tmp_path / "o"
    with pytest.raises(mod.MissingInputError, match="config.yaml"):
        mod.main(["--f3", str(tmp_path / "nowhere"), "--out", str(out), "--only", "X1"])
    with pytest.raises(mod.MissingInputError, match="--f1"):
        mod.main(["--f3", str(f3), "--out", str(out), "--only", "X6"])
    with pytest.raises(mod.MissingInputError, match="decision.md"):
        mod.main(["--f3", str(f1), "--out", str(out), "--only", "X1"])  # f1 has no analysis/decision.md
    (f3 / "raw" / "observations.parquet").unlink()
    with pytest.raises(mod.MissingInputError, match="observations.parquet"):
        mod.main(["--f3", str(f3), "--out", str(out), "--only", "X2"])
    (f3 / "summary.csv").unlink()
    with pytest.raises(mod.MissingInputError, match="X3 needs .*summary.csv"):
        mod.main(["--f3", str(f3), "--out", str(out), "--only", "X3"])


def test_a_file_that_disagrees_with_its_manifest_anchor_is_refused(mod, runs, tmp_path):
    f3, _f1 = runs
    text = (f3 / "episodes.csv").read_text()
    (f3 / "episodes.csv").write_text(text.replace(",0.0\n", ",9.0\n", 1))
    with pytest.raises(ValueError, match="sha256"):
        mod.main(["--f3", str(f3), "--out", str(tmp_path / "o"), "--only", "X1"])


def test_seed_constants_are_burned_after_use(mod):
    # Before X1-X6 ran (2026-11-29) this asserted the two seeds were fresh. They were used once on
    # the confirmatory runs on 2026-11-30, so they must now be in the burned list.
    burned: dict[int, str] = {}
    for line in (REPO_ROOT / "data" / "burned_seeds.txt").read_text().splitlines():
        token = line.split("#")[0].strip()
        if token:
            burned[int(token)] = line
    for seed in (mod.X4_SEED, mod.X6_SEED):
        assert seed in burned
        assert "scripts/v2_exploratory.py" in burned[seed]
