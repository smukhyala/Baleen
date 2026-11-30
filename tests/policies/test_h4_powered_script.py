"""scripts/h4_powered.py: frozen policies, dev-only/seed guards, variance components and power."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import polars as pl
import pytest
import yaml
from scipy import stats

from baleen.evaluation.stats import cluster_level_test

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "h4_powered.py"


def _script():
    spec = importlib.util.spec_from_file_location("h4_powered", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


h4 = _script()


@pytest.fixture
def at_repo(monkeypatch):
    monkeypatch.chdir(REPO)


# ---------------------------------------------------------------------------- variance components


def test_variance_components_match_hand_computed_moments():
    comp = h4.variance_components({"a": [1.0, 3.0], "b": [5.0, 7.0]})
    assert comp.n_partitions == 2 and comp.n_seeds == 2
    assert comp.mean == pytest.approx(4.0)
    assert comp.within_var == pytest.approx(2.0)  # each partition: var([1, 3]) = 2
    assert comp.partition_mean_var == pytest.approx(8.0)  # var([2, 6])
    assert comp.between_var == pytest.approx(7.0)  # 8 - 2 / 2
    assert comp.f_stat == pytest.approx(8.0)  # 2 * 8 / 2
    assert comp.f_p == pytest.approx(float(stats.f.sf(8.0, 1, 2)))


def test_between_variance_is_truncated_at_zero_but_raw_is_kept():
    comp = h4.variance_components({"a": [0.0, 2.0], "b": [2.0, 0.0], "c": [1.0, 1.0]})
    assert comp.partition_mean_var == pytest.approx(0.0)
    assert comp.between_var == 0.0
    assert comp.between_var_raw < 0.0


def test_variance_components_agree_with_one_way_anova():
    table = {"p0": [0.1, 0.4, -0.2, 0.3], "p1": [0.9, 0.5, 0.7, 1.1], "p2": [-0.3, 0.0, 0.2, -0.1]}
    comp = h4.variance_components(table)
    groups = [table[key] for key in sorted(table)]
    f_stat, f_p = stats.f_oneway(*groups)
    assert comp.f_stat == pytest.approx(float(f_stat))
    assert comp.f_p == pytest.approx(float(f_p))


def test_variance_components_reject_unbalanced_or_tiny_tables():
    with pytest.raises(ValueError, match="unbalanced"):
        h4.variance_components({"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match=">= 2"):
        h4.variance_components({"a": [1.0, 2.0]})


# ---------------------------------------------------------------------------- power


def test_cluster_sd_scales_seed_noise_only():
    assert h4.cluster_sd(0.04, 0.32, 16) == pytest.approx(math.sqrt(0.04 + 0.02))
    assert h4.cluster_sd(0.0, 0.32, 2) == pytest.approx(0.4)


def test_power_is_alpha_at_zero_effect_and_grows_with_partitions():
    assert h4.power(20, 0.0, 0.3, 0.05) == pytest.approx(0.05, abs=1e-9)
    previous = 0.0
    for n in (8, 16, 32, 64):
        value = h4.power(n, 0.1, 0.3, 0.05)
        assert value > previous
        previous = value
    assert math.isnan(h4.power(1, 0.1, 0.3, 0.05))
    # scipy's nct.cdf is NaN for this far lower tail; power must stay finite (and ~1)
    assert h4.power(500, 0.05, 0.12, 0.05) == pytest.approx(1.0)
    assert h4.power(20, -0.1, 0.3, 0.05) == pytest.approx(h4.power(20, 0.1, 0.3, 0.05))


def test_required_partitions_is_the_first_n_reaching_the_target():
    needed = h4.required_partitions(0.1, 0.3, 0.05)
    assert needed is not None
    assert h4.power(needed, 0.1, 0.3, 0.05) >= 0.8
    assert h4.power(needed - 1, 0.1, 0.3, 0.05) < 0.8
    assert h4.required_partitions(0.0, 0.3, 0.05) is None
    assert h4.required_partitions(0.001, 1.0, 0.05) is None  # beyond MAX_REQUIRED_PARTITIONS
    for effect, sd, alpha in ((0.05, 0.12, 0.05), (0.08, 0.4, 0.05 / 3), (0.3, 0.2, 0.05)):
        linear = None
        n = 3
        while linear is None and n <= h4.MAX_REQUIRED_PARTITIONS:
            if h4.power(n, effect, sd, alpha) >= 0.8:
                linear = n
            n += 1
        assert h4.required_partitions(effect, sd, alpha) == linear


def test_t_interval_matches_scipy():
    values = [0.12, -0.05, 0.3, 0.08, 0.2]
    mean, sd, lo, hi = h4.t_interval(values)
    reference = stats.t.interval(0.95, len(values) - 1, loc=sum(values) / len(values), scale=stats.sem(values))
    assert mean == pytest.approx(sum(values) / len(values))
    assert sd == pytest.approx(stats.tstd(values))
    assert (lo, hi) == pytest.approx(reference)


# ---------------------------------------------------------------------------- frozen design and guards


def test_frozen_policies_are_c3s_selection(at_repo):
    c3 = yaml.safe_load(h4.C3_HELDOUT.read_text())
    selected = pl.read_csv(h4.C3_SELECTED, infer_schema_length=None)
    h4.verify_frozen_policies(c3, selected)
    for entry in c3["policies"]:
        if entry["label"] == "thompson_rank_tuned":
            entry["params"]["noise_std"] = 1.0
    with pytest.raises(ValueError, match="thompson_rank_tuned"):
        h4.verify_frozen_policies(c3, selected)


def test_frozen_policies_must_match_tuning_selected_csv(at_repo):
    c3 = yaml.safe_load(h4.C3_HELDOUT.read_text())
    selected = pl.read_csv(h4.C3_SELECTED, infer_schema_length=None).with_columns(
        pl.when(pl.col("label") == "ucb_rank_tuned").then(0.3).otherwise(pl.col("beta")).alias("beta")
    )
    with pytest.raises(ValueError, match="ucb_rank_tuned: beta"):
        h4.verify_frozen_policies(c3, selected)


def test_family_labels_cover_c3s_six_tuned_policies():
    labels = []
    for _name, _params, label in h4.POLICIES:
        labels.append(label)
    assert set(h4.C3_FAMILY) <= set(labels)
    assert h4.FIXED in labels and h4.IDENTITY_CHECK in labels
    assert set(h4.PRIMARY_FAMILY).isdisjoint(h4.SECONDARY_FAMILY)


def test_seed_guard():
    burned = {778011: "configs/h4_powered/size_matched_r1.yaml", 777111: "configs/h4v2/heldout_size_matched_r1.yaml", 778500: "results/other/run"}
    h4.check_seeds("x", 778011, 778111, burned)  # burned only by this study's own config: a rerun
    with pytest.raises(ValueError, match="already burned"):
        h4.check_seeds("x", 778500, 778111, burned)
    with pytest.raises(ValueError, match="outside"):
        h4.check_seeds("x", 777111, 778111, burned)
    with pytest.raises(ValueError, match="equal"):
        h4.check_seeds("x", 778111, 778111, burned)


def test_design_seeds_are_new_and_distinct():
    seen = set()
    for replicate in h4.PRIMARY_REPLICATES + h4.SECONDARY_REPLICATES:
        root, test = h4.SEEDS[replicate]
        for seed in (root, test):
            assert h4.SEED_RANGE[0] <= seed <= h4.SEED_RANGE[1]
            assert seed not in seen
            seen.add(seed)


def test_dev_only_guard():
    good = {"name": "h4p_x", "category_pools": "results/pilot_v2/pools/size_matched_r1.json", "family": {"params": {"category_pool": "dev"}}}
    h4.check_dev_only(good)
    sealed = dict(good, category_pools="data/lexicons/v2_pools.json")
    with pytest.raises(ValueError, match="pseudo-pool"):
        h4.check_dev_only(sealed)
    with pytest.raises(ValueError, match="category_pool"):
        h4.check_dev_only(dict(good, family={"params": {"category_pool": "confirmatory"}}))
    with pytest.raises(ValueError, match="confirm_"):
        h4.check_dev_only(dict(good, name="confirm_h4"))


def test_committed_configs_are_the_generated_design(at_repo):
    for replicate in h4.PRIMARY_REPLICATES + h4.SECONDARY_REPLICATES:
        on_disk = yaml.safe_load((h4.CONFIG_DIR / f"{replicate}.yaml").read_text())
        derived = h4.derive_config(replicate)
        assert on_disk == derived
        assert on_disk["discovery"]["seeds"] == 16
        assert on_disk["regime"] == "adaptive" and on_disk["reward_model"] is None
        assert (on_disk["root_seed"], on_disk["test_seed"]) == h4.SEEDS[replicate]
        assert on_disk["category_pools"] == f"results/pilot_v2/pools/{replicate}.json"
        assert not on_disk["name"].startswith("confirm_")


# ---------------------------------------------------------------------------- analysis on a synthetic frame


def _frame(frozen_offset: float = 0.0) -> pl.DataFrame:
    rows = []
    for partition in range(3):
        for seed in range(2):
            for env in range(2):
                for question in range(2):
                    base = 1.0 + 0.1 * partition + 0.05 * seed + 0.01 * env + 0.001 * question
                    scores = {
                        h4.FIXED: base,
                        h4.IDENTITY_CHECK: base + frozen_offset,
                        "greedy_rank_tuned": base + 0.2 * (partition - 0.5) + 0.03 * seed,
                    }
                    for policy, score in scores.items():
                        rows.append(
                            {
                                "replicate": "r",
                                "partition": partition,
                                "discovery_seed": seed,
                                "env_id": f"e{env}",
                                "question_id": f"q{question}",
                                "policy": policy,
                                "K": 5,
                                "episode_score": score,
                                "n_submissions": 5,
                                "cluster": f"r:p{partition}",
                            }
                        )
    return pl.DataFrame(rows)


def test_partition_seed_diffs_average_to_the_cluster_level_test_mean():
    frame = _frame()
    diffs = h4.partition_seed_diffs(frame, "greedy_rank_tuned", 5)
    assert diffs.height == 6 and int(diffs["n_episodes"].min()) == 4
    table = h4.seed_table(diffs)
    means = []
    for cluster in sorted(table):
        means.append(sum(table[cluster]) / len(table[cluster]))
    test = cluster_level_test(frame, "episode_score", "greedy_rank_tuned", h4.FIXED, group_col="policy", clusters=("cluster", "env_id"))
    assert sum(means) / len(means) == pytest.approx(test.mean)
    first = h4.seed_table(diffs, max_seed=1)
    for cluster in first:
        assert len(first[cluster]) == 1


def test_identity_check_detects_a_frozen_policy_that_differs():
    config = {"partitions": 3, "discovery": {"seeds": 2}, "n_envs": {"test": 2}, "test_categories_per_partition": 2, "category_pools": "results/pilot_v2/pools/x.json", "family": {"params": {"category_pool": "dev"}}}
    manifest = {
        "validation": {"errors": 0, "duplicate_observation_ids": 0},
        "budget": {"all_within_budget": True},
        "n_units": 6,
        "seeds": {"root_seed": h4.SEEDS["size_matched_r1"][0], "test_seed": h4.SEEDS["size_matched_r1"][1]},
    }
    original_policies = h4.POLICIES
    original_k = h4.K_VALUES
    h4.POLICIES = ((None, {}, h4.FIXED), (None, {}, h4.IDENTITY_CHECK), (None, {}, "greedy_rank_tuned"))
    h4.K_VALUES = (5,)
    try:
        ok_rows = h4.integrity_rows("size_matched_r1", _frame(), manifest, config)
        bad_rows = h4.integrity_rows("size_matched_r1", _frame(frozen_offset=0.5), manifest, config)
    finally:
        h4.POLICIES = original_policies
        h4.K_VALUES = original_k
    for row in ok_rows:
        assert row["ok"], row
    failed = []
    for row in bad_rows:
        if not row["ok"]:
            failed.append(row["check"])
    assert failed == [f"{h4.IDENTITY_CHECK} == {h4.FIXED} (every episode)"]


def test_scopes_put_the_pooled_primary_scope_first():
    scopes = h4.scopes_for(["size_matched_r1", "size_matched_r2", "random_r0"])
    names = []
    for name, _members in scopes:
        names.append(name)
    assert names == ["pooled_size_matched", "size_matched_r1", "size_matched_r2", "pooled_random", "random_r0"]
    assert scopes[0][1] == ["size_matched_r1", "size_matched_r2"]
