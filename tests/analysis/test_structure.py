import math

import numpy as np
import polars as pl
import pytest

from baleen.analysis.structure import (
    clopper_pearson_lower,
    cv_pattern,
    cv_pattern_distribution,
    edit_neighborhood_density,
    holm_adjust,
    mutation_landscape,
    neighborhood_density_test,
    suffix_prefix_enrichment,
    transfer_breadth,
    transfer_matrix,
    universal_claim_table,
    universal_claim_test,
)
from baleen.generators.candidate import ALPHABET


def _random_strings(rng: np.random.Generator, n: int, min_len: int = 3, max_len: int = 8) -> list[str]:
    out = []
    for _ in range(n):
        length = int(rng.integers(min_len, max_len + 1))
        s = ""
        for _ in range(length):
            s += ALPHABET[int(rng.integers(0, 26))]
        out.append(s)
    return out


# --- enrichment ---------------------------------------------------------------------


def test_suffix_enrichment_detects_planted_suffix():
    rng = np.random.default_rng(0)
    found = []
    for s in _random_strings(rng, 40, 3, 6):
        found.append(s + "os")
    ref = _random_strings(rng, 2000, 5, 8)
    table = suffix_prefix_enrichment(found, ref, n=(1, 2, 3))
    assert set(table.columns) >= {
        "kind", "n", "gram", "found_count", "found_total", "ref_count", "ref_total",
        "found_rate", "ref_rate", "enrichment", "p_value", "p_holm",
    }
    os_row = table.filter((pl.col("kind") == "suffix") & (pl.col("gram") == "os"))
    assert os_row.height == 1
    assert os_row["found_count"][0] == 40
    assert os_row["p_holm"][0] < 1e-6
    assert os_row["enrichment"][0] > 50
    s_row = table.filter((pl.col("kind") == "suffix") & (pl.col("gram") == "s"))
    assert s_row["p_holm"][0] < 1e-6


def test_enrichment_is_not_significant_on_random_vs_random():
    rng = np.random.default_rng(1)
    found = _random_strings(rng, 100)
    ref = _random_strings(rng, 3000)
    table = suffix_prefix_enrichment(found, ref)
    assert table.filter(pl.col("p_holm") < 0.05).height == 0


def test_cv_pattern():
    assert cv_pattern("bonos") == "CVCVC"
    assert cv_pattern("aey") == "VVC"


def test_cv_pattern_distribution():
    rng = np.random.default_rng(2)
    found = ["bonos", "sonos", "ronos", "tanas", "kilos", "mapus"] * 5
    ref = _random_strings(rng, 2000, 5, 5)
    table = cv_pattern_distribution(found, ref)
    row = table.filter(pl.col("pattern") == "CVCVC")
    assert row["found_count"][0] == 30
    assert row["found_rate"][0] == pytest.approx(1.0)
    assert row["p_holm"][0] < 1e-6
    total = 0.0
    for v in table["found_rate"].to_list():
        total += v
    assert total == pytest.approx(1.0)


# --- neighborhoods ------------------------------------------------------------------


def test_edit_neighborhood_density():
    table = edit_neighborhood_density(["bonos", "sonos", "ronos", "zzzzz", "bonos"], radius=1)
    counts = dict(zip(table["string"].to_list(), table["n_neighbors"].to_list(), strict=True))
    assert counts == {"bonos": 2, "sonos": 2, "ronos": 2, "zzzzz": 0}


def test_neighborhood_density_test_detects_clusters_and_not_random():
    rng = np.random.default_rng(3)
    ref = _random_strings(rng, 3000, 5, 5)
    clustered = []
    for base in ("bonos", "kilat", "murex"):
        for pos in range(5):
            for letter in "aeiou":
                clustered.append(base[:pos] + letter + base[pos + 1 :])
    clustered = list(dict.fromkeys(clustered))
    result = neighborhood_density_test(clustered, ref, radius=1, n_resamples=200, rng=np.random.default_rng(4))
    assert result["observed_mean"] > result["null_mean"]
    assert result["p_value"] < 0.01
    random_found = _random_strings(rng, 60, 5, 5)
    null = neighborhood_density_test(random_found, ref, radius=1, n_resamples=200, rng=np.random.default_rng(5))
    assert null["p_value"] > 0.01


# --- mutation landscape -------------------------------------------------------------


def test_mutation_landscape_covers_every_substitution():
    calls = []

    def eval_fn(strings):
        calls.append(len(strings))
        out = []
        for s in strings:
            out.append(float(s.count("o")))
        return out

    table = mutation_landscape("bonos", eval_fn)
    assert calls == [5 * 25 + 1]  # each distinct string is evaluated once
    assert table.height == 5 * 26
    assert set(table.columns) >= {"position", "original", "letter", "string", "value", "delta", "is_original"}
    originals = table.filter(pl.col("is_original"))
    assert originals.height == 5
    for v in originals["delta"].to_list():
        assert v == 0.0
    row = table.filter((pl.col("position") == 1) & (pl.col("letter") == "z"))
    assert row["string"][0] == "bznos"
    assert row["delta"][0] == pytest.approx(-1.0)


def test_mutation_landscape_rejects_misaligned_eval_fn():
    with pytest.raises(ValueError):
        mutation_landscape("abc", lambda strings: [0.0])


# --- transfer matrix ----------------------------------------------------------------


def test_transfer_matrix_and_breadth():
    results = pl.DataFrame(
        {
            "string": ["aaa", "aaa", "aaa", "bbb", "bbb", "ccc"],
            "category": ["fruit", "fruit", "color", "fruit", "color", "color"],
            "value": [2.0, 4.0, 0.0, None, 5.0, 1.0],
        }
    )
    matrix = transfer_matrix(["bbb", "aaa", "zzz"], results)
    assert matrix.columns == ["string", "color", "fruit"]
    assert matrix["string"].to_list() == ["bbb", "aaa", "zzz"]
    assert matrix["fruit"].to_list() == [None, 3.0, None]
    assert matrix["color"].to_list() == [5.0, 0.0, None]
    breadth = transfer_breadth(matrix, threshold=0.0)
    assert breadth["n_categories"].to_list() == [1, 2, 0]
    assert breadth["n_above"].to_list() == [1, 1, 0]


# --- universal-claim test -----------------------------------------------------------


def test_clopper_pearson_lower_and_holm():
    assert clopper_pearson_lower(0, 10, 0.05) == 0.0
    assert clopper_pearson_lower(10, 10, 0.05) == pytest.approx(0.05 ** (1 / 10))
    lower = clopper_pearson_lower(5, 10, 0.05)
    assert 0.0 < lower < 0.5
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert list(adjusted) == pytest.approx([0.03, 0.06, 0.06])


def _simulate(
    rng: np.random.Generator,
    n_pool: int,
    n_ref_per_len: int,
    n_cat: int,
    rate_fn,
) -> tuple[dict[str, list[bool]], dict[str, list[bool]]]:
    pool: dict[str, list[bool]] = {}
    for s in _random_strings(rng, n_pool):
        p = rate_fn(rng)
        pool[s] = list(rng.random(n_cat) < p)
    ref: dict[str, list[bool]] = {}
    for length in range(3, 9):
        for s in _random_strings(rng, n_ref_per_len, length, length):
            p = rate_fn(rng)
            ref[s] = list(rng.random(n_cat) < p)
    return pool, ref


def test_universal_claim_null_false_positive_rate():
    # Structure-free: every string (pool and reference) has the same acceptance rate.
    false_claims = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        pool, ref = _simulate(rng, 64, 100, 16, lambda r: 0.15)
        if universal_claim_test(pool, ref, alpha=0.05) != []:
            false_claims += 1
    assert false_claims / 200 <= 0.05


def test_universal_claim_null_false_positive_rate_heterogeneous():
    # Pool strings come from the same rate distribution as random strings (no discovery).
    false_claims = 0
    for seed in range(200):
        rng = np.random.default_rng(1000 + seed)
        pool, ref = _simulate(rng, 64, 100, 16, lambda r: float(r.beta(1.0, 8.0)))
        if universal_claim_test(pool, ref, alpha=0.05) != []:
            false_claims += 1
    assert false_claims / 200 <= 0.05


def test_universal_claim_detects_planted_universal_strings():
    rng = np.random.default_rng(7)
    pool, ref = _simulate(rng, 61, 100, 24, lambda r: 0.1)
    planted = ["bonos", "sonos", "ronos"]
    for s in planted:
        pool[s] = list(rng.random(24) < 0.95)
    claimed = universal_claim_test(pool, ref, alpha=0.05)
    assert set(claimed) == set(planted)
    table = universal_claim_table(pool, ref, alpha=0.05)
    assert table.height == 64
    row = table.filter(pl.col("string") == "bonos")
    assert row["universal"][0]
    assert row["lower"][0] > row["threshold"][0]


def test_universal_claim_excludes_masked_and_unmatched_lengths():
    ref: dict[str, list[bool | None]] = {}
    rng = np.random.default_rng(8)
    for s in _random_strings(rng, 50, 5, 5):
        ref[s] = [False] * 10
    pool: dict[str, list[bool | None]] = {
        "abcde": [True] * 10 + [None] * 5,
        "abcdefg": [True] * 10,
    }
    table = universal_claim_table(pool, ref, alpha=0.05)
    row = table.filter(pl.col("string") == "abcde")
    assert row["n"][0] == 10 and row["k"][0] == 10
    assert row["universal"][0]
    unmatched = table.filter(pl.col("string") == "abcdefg")
    assert not unmatched["universal"][0]
    assert unmatched["threshold"][0] is None
    assert universal_claim_test(pool, ref) == ["abcde"]


def test_universal_claim_empty_inputs_are_valid():
    assert universal_claim_test({}, {}) == []
    table = universal_claim_table({}, {})
    assert table.height == 0
    assert math.isfinite(clopper_pearson_lower(3, 5, 0.01))


def test_holm_counts_unseen_hypotheses():
    assert list(holm_adjust([0.001], n_hypotheses=100)) == pytest.approx([0.1])
    assert list(holm_adjust([0.001, 0.002], n_hypotheses=1)) == pytest.approx([0.002, 0.002])


def test_enrichment_and_cv_null_false_positive_rate():
    # Random found strings vs an independent random reference: any Holm-significant row is a
    # false positive. The family-wise rate must stay <= 5% even though tested grams are
    # selected from the data.
    affix_hits = 0
    cv_hits = 0
    for seed in range(60):
        rng = np.random.default_rng(500 + seed)
        found = _random_strings(rng, 128)
        ref = _random_strings(rng, 2000)
        if suffix_prefix_enrichment(found, ref).filter(pl.col("p_holm") < 0.05).height > 0:
            affix_hits += 1
        if cv_pattern_distribution(found, ref).filter(pl.col("p_holm") < 0.05).height > 0:
            cv_hits += 1
    assert affix_hits / 60 <= 0.05
    assert cv_hits / 60 <= 0.05
