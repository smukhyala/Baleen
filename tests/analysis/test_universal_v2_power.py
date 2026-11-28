"""Tests for the v2 power helpers (``min_accepted_for_claim``, ``universal_v2_power``).

They must agree exactly with the decision rule of ``universal_claim_table_v2``.
"""

import numpy as np
import pytest
from scipy import stats

from baleen.analysis.structure import (
    clopper_pearson_lower,
    min_accepted_for_claim,
    universal_claim_table_v2,
    universal_v2_power,
)


def test_b3_example_has_no_power():
    # n = 6 categories, m = 20 strings: the best lower bound is 0.0025 ** (1/6) = 0.368.
    level = 0.05 / 20
    assert clopper_pearson_lower(6, 6, level) == pytest.approx(0.0025 ** (1 / 6))
    assert min_accepted_for_claim(6, 0.44, level) is None
    assert universal_v2_power(0.9, 6, 0.44, level) == 0.0


def test_min_accepted_is_the_first_k_that_clears_the_threshold():
    rng = np.random.default_rng(7)
    for _ in range(200):
        n = int(rng.integers(1, 120))
        threshold = float(rng.uniform(0.01, 0.9))
        level = float(rng.choice([0.05, 0.01, 0.0025]))
        k_min = min_accepted_for_claim(n, threshold, level)
        if k_min is None:
            assert clopper_pearson_lower(n, n, level) <= threshold
            continue
        assert clopper_pearson_lower(k_min, n, level) > threshold
        if k_min > 0:
            assert clopper_pearson_lower(k_min - 1, n, level) <= threshold


def test_power_equals_brute_force_sum():
    for n, p, threshold, level in [(40, 0.45, 0.25, 0.0025), (12, 0.6, 0.2, 0.01), (225, 0.3, 0.22, 0.05 / 20)]:
        total = 0.0
        for k in range(n + 1):
            if clopper_pearson_lower(k, n, level) > threshold:
                total += float(stats.binom.pmf(k, n, p))
        assert universal_v2_power(p, n, threshold, level) == pytest.approx(total, abs=1e-12)


def test_power_is_monotone_in_p_and_n():
    level = 0.05 / 5
    previous = -1.0
    for p in np.linspace(0.0, 1.0, 21):
        power = universal_v2_power(float(p), 40, 0.25, level)
        assert power >= previous - 1e-12
        previous = power
    assert universal_v2_power(0.45, 225, 0.25, level) > universal_v2_power(0.45, 40, 0.25, level)


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        min_accepted_for_claim(-1, 0.2, 0.05)
    with pytest.raises(ValueError):
        min_accepted_for_claim(5, 0.2, 0.0)
    with pytest.raises(ValueError):
        universal_v2_power(1.5, 5, 0.2, 0.05)


def test_agrees_with_the_v2_table_at_a_fixed_threshold():
    # A reference that is never accepted makes ref_threshold 0, so threshold = min_threshold.
    n = 30
    categories = []
    for c in range(n):
        categories.append(f"c{c:02d}")
    floor = 0.2
    found = {}
    for k in range(n + 1):
        name = "s" + "a" * (k % 3 + 3) + chr(ord("a") + k % 26) + chr(ord("a") + k // 26)
        per_category = {}
        for i, category in enumerate(categories):
            per_category[category] = [i < k] * 3
        found[name] = per_category
    reference = {}
    for length in (6, 7, 8):
        for r in range(25):
            per_category = {}
            for category in categories:
                per_category[category] = [False] * 3
            reference["r" + "b" * (length - 3) + chr(ord("a") + r % 26) + chr(ord("a") + r // 26)] = per_category
    table = universal_claim_table_v2(found, reference, min_threshold=floor, min_ref=20)
    m = table.height
    level = 0.05 / m
    k_min = min_accepted_for_claim(n, floor, level)
    assert k_min is not None
    for k, universal in zip(table["k"].to_list(), table["universal"].to_list(), strict=True):
        assert universal == (k >= k_min)


def _power_script():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "universal_v2_power.py"
    spec = importlib.util.spec_from_file_location("universal_v2_power_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["universal_v2_power_script"] = module
    spec.loader.exec_module(module)
    return module


def test_oracle_tested_set_sizes_and_determinism():
    from baleen.core.seeding import make_rng

    script = _power_script()
    morphemes = ["ab", "cde", "fgh", "ijkl", "mno", "pqr", "stu", "vwx", "cde"]
    long_ones = ["cde", "fgh", "ijkl", "mno", "pqr", "stu", "vwx"]
    tested5, focus5 = script.oracle_tested_set(morphemes, 5, make_rng(1, "t"))
    again5, _ = script.oracle_tested_set(morphemes, 5, make_rng(1, "t"))
    assert tested5 == again5
    assert len(tested5) == 5 and tested5 == focus5
    for s in focus5:
        assert s in long_ones
    tested20, focus20 = script.oracle_tested_set(morphemes, 20, make_rng(2, "t"))
    assert sorted(focus20) == sorted(long_ones)
    assert len(tested20) == 20 and len(set(tested20)) == 20
    for s in tested20[len(focus20):]:
        assert s not in long_ones and 3 <= len(s) <= 4


def test_power_script_constants_are_the_predeclared_ones():
    script = _power_script()
    assert script.C_VALUES == (6, 12, 20, 40, 80)
    assert script.M_VALUES == (5, 20)
    assert script.N_INSTANCES == 5
    for seed in (script.F4_ROOT, script.F4_TEST, script.NAT_ROOT, script.NAT_TEST, script.POWER_SEED):
        assert seed not in (20261127, 31415926)  # session-1 seeds are never reused
    assert "v2_pools.json" not in script.NAT_POOLS  # never the sealed pools file
