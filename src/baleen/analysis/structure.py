"""Structure analysis of discovered strings (spec section 7.4, hypothesis H1).

Every function here is pure: it takes strings and observed outcomes and never touches an
environment. Anything that needs fresh queries (e.g. a mutation landscape) receives an
``eval_fn`` callable from the caller, who decides what "value" means (e.g. truth-table
expected reward on validation questions).

Similarity is not meaning (spec 7.4): every enrichment and density statistic is compared
against a length-matched random reference, with a significance test, so a family of
similar-looking strings is reported only when it is unlikely under random generation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import polars as pl
from scipy import stats

from baleen.generators.candidate import ALPHABET
from baleen.generators.distance import edit_distance_matrix

VOWELS = frozenset("aeiou")


# --- small statistics helpers -------------------------------------------------------


def holm_adjust(p_values: Sequence[float], n_hypotheses: int | None = None) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order.

    ``n_hypotheses`` (default: ``len(p_values)``) is the size of the full hypothesis family.
    Pass it when only a data-selected subset was actually computed (the rest count as p = 1),
    otherwise the selection makes the correction anti-conservative.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    total = n if n_hypotheses is None else max(int(n_hypotheses), n)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(n)
    running = 0.0
    for rank in range(n):
        i = int(order[rank])
        value = min(1.0, (total - rank) * p[i])
        running = max(running, value)
        adjusted[i] = running
    return adjusted


def clopper_pearson_lower(k: int, n: int, alpha: float) -> float:
    """One-sided (1 - alpha) Clopper-Pearson lower confidence bound for a binomial rate."""
    if n <= 0 or k <= 0:
        return 0.0
    return float(stats.beta.ppf(alpha, k, n - k + 1))


def _fisher_greater_p(found_count: int, found_total: int, ref_count: int, ref_total: int) -> float:
    """One-sided Fisher exact test: is the found rate greater than the reference rate?

    Unlike a binomial test against a plug-in reference rate, this accounts for sampling noise
    in the reference set as well.
    """
    table = [
        [found_count, found_total - found_count],
        [ref_count, ref_total - ref_count],
    ]
    return float(stats.fisher_exact(table, alternative="greater").pvalue)


def _smoothed_rate(count: int, total: int) -> float:
    """Jeffreys-style smoothing so a reference rate is never exactly 0 or 1."""
    return (count + 0.5) / (total + 1.0)


# --- prefix / suffix enrichment -----------------------------------------------------


def _affix_counts(strings: Sequence[str], kind: str, n: int) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    total = 0
    for s in strings:
        if len(s) < n:
            continue
        total += 1
        gram = s[:n] if kind == "prefix" else s[len(s) - n :]
        counts[gram] = counts.get(gram, 0) + 1
    return counts, total


def suffix_prefix_enrichment(
    found: Sequence[str],
    random_ref: Sequence[str],
    n: Sequence[int] = (1, 2, 3),
    min_found: int = 2,
) -> pl.DataFrame:
    """Prefix and suffix n-grams over-represented in ``found`` relative to ``random_ref``.

    For each kind (prefix, suffix), each n, and each gram seen at least ``min_found`` times
    among the found strings of length >= n, a one-sided Fisher exact test asks whether the
    gram is over-represented relative to the reference (``ref_rate`` is smoothed and used
    for the ``enrichment`` ratio only). Because the tested grams are
    selected from the data, ``p_holm`` is Holm-adjusted over the FULL hypothesis space
    (every possible gram: 2 kinds x sum of 26**n), not just the rows shown.
    ``random_ref`` should be length-matched to ``found``.
    """
    rows: dict[str, list] = {
        "kind": [],
        "n": [],
        "gram": [],
        "found_count": [],
        "found_total": [],
        "ref_count": [],
        "ref_total": [],
    }
    for kind in ("prefix", "suffix"):
        for size in n:
            found_counts, found_total = _affix_counts(found, kind, size)
            ref_counts, ref_total = _affix_counts(random_ref, kind, size)
            for gram in sorted(found_counts):
                if found_counts[gram] < min_found:
                    continue
                rows["kind"].append(kind)
                rows["n"].append(int(size))
                rows["gram"].append(gram)
                rows["found_count"].append(found_counts[gram])
                rows["found_total"].append(found_total)
                rows["ref_count"].append(ref_counts.get(gram, 0))
                rows["ref_total"].append(ref_total)
    n_hypotheses = 0
    for size in n:
        n_hypotheses += 2 * len(ALPHABET) ** int(size)
    table = pl.DataFrame(rows, schema=_ENRICHMENT_SCHEMA)
    return _with_rate_tests(table, n_hypotheses, sort_by=["p_value", "kind", "n", "gram"])


_ENRICHMENT_SCHEMA = {
    "kind": pl.String,
    "n": pl.Int64,
    "gram": pl.String,
    "found_count": pl.Int64,
    "found_total": pl.Int64,
    "ref_count": pl.Int64,
    "ref_total": pl.Int64,
}


def _with_rate_tests(table: pl.DataFrame, n_hypotheses: int, sort_by: list[str]) -> pl.DataFrame:
    found_count = table["found_count"].to_numpy().astype(float)
    found_total = table["found_total"].to_numpy().astype(float)
    ref_count = table["ref_count"].to_numpy()
    ref_total = table["ref_total"].to_numpy()
    found_rate = np.zeros(len(found_count))
    ref_rate = np.zeros(len(found_count))
    for i in range(len(found_count)):
        if found_total[i] > 0:
            found_rate[i] = found_count[i] / found_total[i]
        ref_rate[i] = _smoothed_rate(int(ref_count[i]), int(ref_total[i]))
    p_value = np.ones(len(found_count))
    for i in range(len(found_count)):
        p_value[i] = _fisher_greater_p(
            int(found_count[i]), int(found_total[i]), int(ref_count[i]), int(ref_total[i])
        )
    table = table.with_columns(
        pl.Series("found_rate", found_rate, dtype=pl.Float64),
        pl.Series("ref_rate", ref_rate, dtype=pl.Float64),
        pl.Series("enrichment", found_rate / ref_rate, dtype=pl.Float64),
        pl.Series("p_value", p_value, dtype=pl.Float64),
        pl.Series("p_holm", holm_adjust(p_value, n_hypotheses), dtype=pl.Float64),
    )
    return table.sort(sort_by)


# --- consonant / vowel patterns -----------------------------------------------------


def cv_pattern(s: str) -> str:
    """Map vowels (a, e, i, o, u) to V and every other letter (including y) to C."""
    out = []
    for ch in s:
        out.append("V" if ch in VOWELS else "C")
    return "".join(out)


def cv_pattern_distribution(found: Sequence[str], random_ref: Sequence[str]) -> pl.DataFrame:
    """Distribution of CV patterns in ``found`` vs ``random_ref``, with enrichment tests.

    Rows cover every pattern seen in either set. ``p_value`` is a one-sided Fisher exact test
    of over-representation in ``found`` vs ``random_ref``; ``p_holm`` is Holm-adjusted over
    every possible pattern of the lengths present (sum of 2**L).
    """
    found_counts: dict[str, int] = {}
    for s in found:
        pattern = cv_pattern(s)
        found_counts[pattern] = found_counts.get(pattern, 0) + 1
    ref_counts: dict[str, int] = {}
    for s in random_ref:
        pattern = cv_pattern(s)
        ref_counts[pattern] = ref_counts.get(pattern, 0) + 1
    patterns = sorted(set(found_counts) | set(ref_counts))
    rows: dict[str, list] = {"pattern": [], "found_count": [], "found_total": [], "ref_count": [], "ref_total": []}
    for pattern in patterns:
        rows["pattern"].append(pattern)
        rows["found_count"].append(found_counts.get(pattern, 0))
        rows["found_total"].append(len(found))
        rows["ref_count"].append(ref_counts.get(pattern, 0))
        rows["ref_total"].append(len(random_ref))
    schema = {
        "pattern": pl.String,
        "found_count": pl.Int64,
        "found_total": pl.Int64,
        "ref_count": pl.Int64,
        "ref_total": pl.Int64,
    }
    lengths: set[int] = set()
    for pattern in patterns:
        lengths.add(len(pattern))
    n_hypotheses = 0
    for length in lengths:
        n_hypotheses += 2**length
    table = _with_rate_tests(pl.DataFrame(rows, schema=schema), n_hypotheses, sort_by=["pattern"])
    return table.sort(["found_count", "pattern"], descending=[True, False])


# --- edit-distance neighborhoods ----------------------------------------------------


def _unique(strings: Sequence[str]) -> list[str]:
    out = []
    seen: set[str] = set()
    for s in strings:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _neighbor_counts(strings: Sequence[str], radius: int) -> np.ndarray:
    if len(strings) == 0:
        return np.zeros(0, dtype=np.int64)
    distances = edit_distance_matrix(strings, strings)
    return (distances <= radius).sum(axis=1).astype(np.int64) - 1


def edit_neighborhood_density(strings: Sequence[str], radius: int = 1) -> pl.DataFrame:
    """For each distinct string, how many OTHER strings in the set lie within ``radius`` edits."""
    unique = _unique(strings)
    return pl.DataFrame(
        {"string": unique, "n_neighbors": _neighbor_counts(unique, radius)},
        schema={"string": pl.String, "n_neighbors": pl.Int64},
    )


def neighborhood_density_test(
    found: Sequence[str],
    random_ref: Sequence[str],
    radius: int = 1,
    n_resamples: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Is ``found`` denser in edit space than length-matched random sets of the same size?

    The null distribution comes from ``n_resamples`` draws of length-matched subsets of
    ``random_ref`` (sampled without replacement, per length). Returns the observed and null
    mean neighbor counts and a one-sided permutation p-value ``(1 + #null >= obs) / (1 + B)``.
    """
    if rng is None:
        raise ValueError("pass an explicit rng (all randomness must be seeded)")
    unique = _unique(found)
    observed = float(np.mean(_neighbor_counts(unique, radius))) if unique else 0.0
    by_length: dict[int, list[str]] = {}
    for s in _unique(random_ref):
        by_length.setdefault(len(s), []).append(s)
    needed: dict[int, int] = {}
    for s in unique:
        needed[len(s)] = needed.get(len(s), 0) + 1
    for length in sorted(needed):
        available = len(by_length.get(length, []))
        if available < needed[length]:
            raise ValueError(f"random_ref has {available} strings of length {length}; need {needed[length]}")
    null = np.zeros(n_resamples)
    for b in range(n_resamples):
        sample: list[str] = []
        for length in sorted(needed):
            pool = by_length[length]
            picks = rng.choice(len(pool), size=needed[length], replace=False)
            for i in picks:
                sample.append(pool[int(i)])
        null[b] = float(np.mean(_neighbor_counts(sample, radius))) if sample else 0.0
    exceed = int((null >= observed).sum())
    return {
        "observed_mean": observed,
        "null_mean": float(null.mean()) if n_resamples > 0 else math.nan,
        "null_q95": float(np.quantile(null, 0.95)) if n_resamples > 0 else math.nan,
        "p_value": (1.0 + exceed) / (1.0 + n_resamples),
        "n_strings": float(len(unique)),
    }


# --- mutation landscape -------------------------------------------------------------


def mutation_landscape(
    string: str,
    eval_fn: Callable[[list[str]], Sequence[float]],
    alphabet: str = ALPHABET,
) -> pl.DataFrame:
    """The value of every single-character substitution of ``string``.

    ``eval_fn`` receives a list of distinct strings (the original plus every substitution)
    in one call and must return one value per string, in order. The result has one row per
    (position, letter); the row whose letter equals the original character is the original
    string itself, with ``delta == 0``.
    """
    variants: list[str] = [string]
    index: dict[str, int] = {string: 0}
    for pos in range(len(string)):
        for letter in alphabet:
            variant = string[:pos] + letter + string[pos + 1 :]
            if variant not in index:
                index[variant] = len(variants)
                variants.append(variant)
    values = list(eval_fn(variants))
    if len(values) != len(variants):
        raise ValueError(f"eval_fn returned {len(values)} values for {len(variants)} strings")
    base = float(values[0])
    rows: dict[str, list] = {
        "position": [],
        "original": [],
        "letter": [],
        "string": [],
        "value": [],
        "delta": [],
        "is_original": [],
    }
    for pos in range(len(string)):
        for letter in alphabet:
            variant = string[:pos] + letter + string[pos + 1 :]
            value = float(values[index[variant]])
            rows["position"].append(pos)
            rows["original"].append(string[pos])
            rows["letter"].append(letter)
            rows["string"].append(variant)
            rows["value"].append(value)
            rows["delta"].append(value - base)
            rows["is_original"].append(letter == string[pos])
    return pl.DataFrame(rows)


# --- cross-category transfer --------------------------------------------------------


def transfer_matrix(
    pool: Sequence[str],
    results: pl.DataFrame,
    string_col: str = "string",
    category_col: str = "category",
    value_col: str = "value",
) -> pl.DataFrame:
    """Wide matrix: one row per pool string (pool order), one column per category (sorted).

    Each cell is the mean of non-null ``value_col`` for that (string, category); null when
    there is no observation. Null values (e.g. masked rewards) are excluded, never zeroed.
    """
    sums: dict[tuple[str, str], float] = {}
    counts: dict[tuple[str, str], int] = {}
    categories: set[str] = set()
    in_pool = set(pool)
    strings = results[string_col].to_list()
    cats = results[category_col].to_list()
    values = results[value_col].to_list()
    for s, c, v in zip(strings, cats, values, strict=True):
        if s not in in_pool:
            continue
        categories.add(str(c))
        if v is None:
            continue
        value = float(v)
        if math.isnan(value):
            continue
        key = (s, str(c))
        sums[key] = sums.get(key, 0.0) + value
        counts[key] = counts.get(key, 0) + 1
    columns: dict[str, list] = {"string": list(pool)}
    schema: dict[str, pl.DataType] = {"string": pl.String()}
    for category in sorted(categories):
        column: list[float | None] = []
        for s in pool:
            key = (s, category)
            if key in counts:
                column.append(sums[key] / counts[key])
            else:
                column.append(None)
        columns[category] = column
        schema[category] = pl.Float64()
    return pl.DataFrame(columns, schema=schema)


def transfer_breadth(matrix: pl.DataFrame, threshold: float = 0.0) -> pl.DataFrame:
    """Per string: categories with data, and categories whose mean exceeds ``threshold``."""
    categories = []
    for name in matrix.columns:
        if name != "string":
            categories.append(name)
    n_categories = []
    n_above = []
    for i in range(matrix.height):
        with_data = 0
        above = 0
        for category in categories:
            value = matrix[category][i]
            if value is None:
                continue
            with_data += 1
            if value > threshold:
                above += 1
        n_categories.append(with_data)
        n_above.append(above)
    return pl.DataFrame(
        {"string": matrix["string"].to_list(), "n_categories": n_categories, "n_above": n_above},
        schema={"string": pl.String, "n_categories": pl.Int64, "n_above": pl.Int64},
    )


# --- universal-claim test -----------------------------------------------------------


def _rate(outcomes: Sequence[bool | None]) -> tuple[int, int]:
    k = 0
    n = 0
    for outcome in outcomes:
        if outcome is None:
            continue
        n += 1
        if outcome:
            k += 1
    return k, n


def universal_claim_table(
    val_results: Mapping[str, Sequence[bool | None]],
    random_ref: Mapping[str, Sequence[bool | None]],
    alpha: float = 0.05,
    ref_quantile: float = 0.95,
    min_ref: int = 20,
) -> pl.DataFrame:
    """Per-string details of the universal-string criterion (pre-registered in Task 6).

    ``val_results`` and ``random_ref`` map a string to its acceptance outcome on each held-out
    category (one entry per category, ``None`` = unobserved and excluded). Both should be
    measured on the same categories.

    A string is universal iff the one-sided Clopper-Pearson lower bound of its cross-category
    acceptance rate exceeds the ``ref_quantile`` quantile (``method="higher"``, i.e. an
    observed rate) of the rates of reference strings with the same length. The bound uses
    level ``alpha / m`` (Bonferroni), where m is the number of strings that have a usable
    length-matched reference (at least ``min_ref`` strings), so the family-wise false-claim
    rate is controlled at ``alpha``. Strings without a usable reference cannot be claimed.
    """
    ref_rates: dict[int, list[float]] = {}
    for s, outcomes in random_ref.items():
        k, n = _rate(outcomes)
        if n > 0:
            ref_rates.setdefault(len(s), []).append(k / n)
    thresholds: dict[int, float] = {}
    for length, rates in ref_rates.items():
        if len(rates) >= min_ref:
            thresholds[length] = float(np.quantile(np.asarray(rates), ref_quantile, method="higher"))

    names = sorted(val_results)
    m = 0
    for s in names:
        if len(s) in thresholds:
            m += 1
    level = alpha / max(m, 1)

    rows: dict[str, list] = {
        "string": [],
        "length": [],
        "k": [],
        "n": [],
        "rate": [],
        "lower": [],
        "threshold": [],
        "n_ref": [],
        "universal": [],
    }
    for s in names:
        k, n = _rate(val_results[s])
        lower = clopper_pearson_lower(k, n, level)
        threshold = thresholds.get(len(s))
        rows["string"].append(s)
        rows["length"].append(len(s))
        rows["k"].append(k)
        rows["n"].append(n)
        rows["rate"].append(k / n if n > 0 else None)
        rows["lower"].append(lower)
        rows["threshold"].append(threshold)
        rows["n_ref"].append(len(ref_rates.get(len(s), [])))
        rows["universal"].append(threshold is not None and n > 0 and lower > threshold)
    schema = {
        "string": pl.String,
        "length": pl.Int64,
        "k": pl.Int64,
        "n": pl.Int64,
        "rate": pl.Float64,
        "lower": pl.Float64,
        "threshold": pl.Float64,
        "n_ref": pl.Int64,
        "universal": pl.Boolean,
    }
    table = pl.DataFrame(rows, schema=schema)
    return table.sort(["lower", "string"], descending=[True, False])


def universal_claim_test(
    val_results: Mapping[str, Sequence[bool | None]],
    random_ref: Mapping[str, Sequence[bool | None]],
    alpha: float = 0.05,
    ref_quantile: float = 0.95,
    min_ref: int = 20,
) -> list[str]:
    """Strings meeting the universal criterion, best lower bound first. Empty is a valid result."""
    table = universal_claim_table(val_results, random_ref, alpha, ref_quantile, min_ref)
    out = []
    for s, universal in zip(table["string"].to_list(), table["universal"].to_list(), strict=True):
        if universal:
            out.append(s)
    return out
