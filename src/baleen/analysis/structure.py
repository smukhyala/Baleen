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


# --- universal-claim test, v2 (review M5) -------------------------------------------
#
# v1 (above) is kept unchanged because session-1 results depend on it. It failed its null
# controls: it counted instances of one category as independent trials, compared against
# UNIFORM random strings (so English-like letters alone produced claims), and its threshold
# could be 0 (so a single acceptance qualified).

CategoryOutcomes = Mapping[str, Sequence[bool | None]]
"""One string's per-instance acceptance outcomes, keyed by category id (``None`` = unobserved)."""

OutcomeFn = Callable[[list[str]], Mapping[str, CategoryOutcomes]]
"""Evaluator-supplied scorer: distinct strings -> ``CategoryOutcomes`` per string."""


def letter_distribution(strings: Sequence[str], pseudocount: float = 0.5) -> np.ndarray:
    """Smoothed a-z letter distribution of ``strings``, in ``ALPHABET`` order.

    Every letter gets ``pseudocount`` (default 0.5, Jeffreys) added before normalizing, so a
    letter absent from ``strings`` keeps a small positive probability.
    """
    if pseudocount < 0.0:
        raise ValueError(f"pseudocount must be >= 0, got {pseudocount}")
    index: dict[str, int] = {}
    for i, letter in enumerate(ALPHABET):
        index[letter] = i
    counts = np.full(len(ALPHABET), float(pseudocount))
    for s in strings:
        for ch in s:
            if ch not in index:
                raise ValueError(f"letter {ch!r} of {s!r} is outside {ALPHABET}")
            counts[index[ch]] += 1.0
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("no letters and pseudocount 0: the letter distribution is undefined")
    return counts / total


def frequency_matched_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    per_string: int = 20,
    pseudocount: float = 0.5,
) -> list[str]:
    """Length-matched reference strings with letters i.i.d. from ``strings``' own distribution.

    For each input string (in sorted order, so the output does not depend on input order),
    ``per_string`` strings of the same length are drawn, each letter independently from
    ``letter_distribution(strings, pseudocount)``. Duplicates are kept: each draw is one
    reference observation. Against this reference, a pure unigram letter-frequency advantage
    (e.g. English-like letters) is not evidence of universality.
    """
    if rng is None:
        raise ValueError("pass an explicit rng (all randomness must be seeded)")
    if per_string < 1:
        raise ValueError(f"per_string must be >= 1, got {per_string}")
    probs = letter_distribution(strings, pseudocount)
    out: list[str] = []
    for s in sorted(strings):
        for _ in range(per_string):
            picks = rng.choice(len(ALPHABET), size=len(s), p=probs)
            chars = []
            for i in picks:
                chars.append(ALPHABET[int(i)])
            out.append("".join(chars))
    return out


def category_acceptance(
    instance_outcomes: Sequence[bool | None], share_cut: float = 0.5
) -> tuple[float | None, bool | None]:
    """``(share, outcome)`` of one string in one category.

    ``share`` is the fraction of observed instances (``None`` excluded) that accept the
    string; ``outcome`` is ``share > share_cut`` (default: strict majority, so a tie is not an
    acceptance). Both are ``None`` when no instance was observed.
    """
    accepted = 0
    observed = 0
    for outcome in instance_outcomes:
        if outcome is None:
            continue
        observed += 1
        if outcome:
            accepted += 1
    if observed == 0:
        return None, None
    share = accepted / observed
    return share, share > share_cut


def _category_counts(per_category: CategoryOutcomes, share_cut: float) -> tuple[int, int, float | None]:
    """``(k, n, mean_share)``: categories accepted, categories observed, mean per-category share."""
    k = 0
    n = 0
    share_sum = 0.0
    for category in sorted(per_category):
        share, outcome = category_acceptance(per_category[category], share_cut)
        if outcome is None or share is None:
            continue
        n += 1
        share_sum += share
        if outcome:
            k += 1
    mean_share = share_sum / n if n > 0 else None
    return k, n, mean_share


def _observed_categories(found: Mapping[str, CategoryOutcomes], share_cut: float) -> int:
    categories: set[str] = set()
    for s in found:
        per_category = found[s]
        for category in per_category:
            _share, outcome = category_acceptance(per_category[category], share_cut)
            if outcome is not None:
                categories.add(str(category))
    return len(categories)


def _reference_items(
    found: Mapping[str, CategoryOutcomes],
    reference: Mapping[str, CategoryOutcomes] | None,
    outcome_fn: OutcomeFn | None,
    rng: np.random.Generator | None,
    per_string: int,
    pseudocount: float,
    reference_model: str = "unigram",
    reference_corpus: Sequence[str] | None = None,
) -> list[tuple[str, CategoryOutcomes]]:
    """Reference observations as (string, outcomes) pairs; generated ones count per draw."""
    items: list[tuple[str, CategoryOutcomes]] = []
    if reference is not None:
        for s in sorted(reference):
            items.append((s, reference[s]))
        return items
    if len(found) == 0:
        return items
    if outcome_fn is None or rng is None:
        raise ValueError("without a caller-supplied reference, pass outcome_fn and rng to score a frequency-matched one")
    if reference_model in CORPUS_REFERENCE_MODELS:
        strings = corpus_ngram_reference(
            sorted(found), rng, reference_corpus, per_string=per_string, order=CORPUS_ORDERS[reference_model], pseudocount=pseudocount
        )
    else:
        strings = _REFERENCE_SAMPLERS[reference_model](sorted(found), rng, per_string, pseudocount)
    distinct = _unique(strings)
    scored = outcome_fn(distinct)
    for s in strings:
        if s not in scored:
            raise ValueError(f"outcome_fn returned no outcomes for reference string {s!r}")
        items.append((s, scored[s]))
    return items


_V2_SCHEMA = {
    "string": pl.String,
    "length": pl.Int64,
    "k": pl.Int64,
    "n": pl.Int64,
    "rate": pl.Float64,
    "mean_share": pl.Float64,
    "lower": pl.Float64,
    "ref_threshold": pl.Float64,
    "floor": pl.Float64,
    "threshold": pl.Float64,
    "n_ref": pl.Int64,
    "level": pl.Float64,
    "p_value": pl.Float64,
    "universal": pl.Boolean,
}


def universal_claim_table_v2(
    found: Mapping[str, CategoryOutcomes],
    reference: Mapping[str, CategoryOutcomes] | None = None,
    *,
    outcome_fn: OutcomeFn | None = None,
    rng: np.random.Generator | None = None,
    alpha: float = 0.05,
    ref_quantile: float = 0.95,
    min_ref: int = 20,
    min_threshold: float | None = None,
    share_cut: float = 0.5,
    per_string: int = 20,
    pseudocount: float = 0.5,
    reference_model: str = "unigram",
    reference_corpus: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Per-string details of the v2 universal-string criterion (review M5).

    **Inputs.** ``found`` maps each tested string to its ``CategoryOutcomes``: category id ->
    acceptance on each instance of that category (``None`` = unobserved, excluded).

    **Per-category counting.** A string's outcome in category c is 1 iff the share of c's
    observed instances accepting it exceeds ``share_cut`` (default 0.5, a strict majority).
    ``k`` is the number of categories accepted and ``n`` the number of categories observed.
    Instances never count as separate trials.

    **Reference.** By default the reference is ``frequency_matched_reference(found)``:
    ``per_string`` length-matched strings per found string, with letters i.i.d. from the found
    strings' own letter distribution. ``outcome_fn`` (with ``rng``) scores them on the same
    categories and instances. Pass ``reference`` instead to supply your own (then ``outcome_fn``
    and ``rng`` are ignored). Reference strings use the same per-category rule.
    ``reference_model="bigram"`` (opt-in; the default ``"unigram"`` is the behaviour above,
    unchanged) draws the generated reference from ``bigram_matched_reference`` instead: a smoothed
    letter-bigram Markov model with start/end states fitted to the found strings, sampled at
    exactly each found string's length. It also absorbs letter-PAIR advantages (e.g. English
    bigrams), not only single-letter frequencies.
    ``reference_model="bigram_loo"`` (opt-in) fits each found string's reference on the OTHER
    found strings only (``bigram_loo_reference``), so a short string cannot be copied by its own
    model; ``"bigram_lofo"`` also leaves out found strings within ``LOFO_RADIUS`` edits of it;
    ``"bigram_lolo"`` also leaves out every found string of the same length (no same-length copies).
    ``reference_model`` in ``CORPUS_REFERENCE_MODELS`` (opt-in, Agent B6: ``"corpus_unigram"``,
    ``"corpus_bigram"``, ``"corpus_trigram"``) fits the model on ``reference_corpus`` instead, an
    INDEPENDENT corpus the caller supplies (e.g. strings discovered in other worlds), never on the
    found strings: they contribute only their lengths (``corpus_ngram_reference``). The corpus is
    required for these models and rejected for every other model.

    **Threshold.** For a string of length L, ``ref_threshold`` is the ``ref_quantile`` quantile
    (``method="higher"``, an observed rate) of the per-category rates ``k/n`` of the reference
    strings of length L, if at least ``min_ref`` of them have data. The effective ``threshold``
    is ``max(ref_threshold, floor)``. ``floor`` is ``min_threshold`` when given (must be in
    (0, 1]), else ``1/C``, where C is the number of distinct categories observed for any found
    string. The floor stops the threshold collapsing to 0, where one acceptance would qualify.
    Strings without a usable length-matched reference cannot be claimed.

    **Decision.** With m the number of strings that have a threshold and ``n > 0``, a string is
    ``universal`` iff the one-sided Clopper-Pearson lower bound of ``k/n`` at level ``alpha/m``
    (Bonferroni over strings) exceeds its threshold. ``p_value`` is the exact binomial tail
    ``P(X >= k)`` for ``X ~ Binomial(n, threshold)``; the decision is equivalent to
    ``p_value < level`` up to floating-point ties.

    **Error control.** Let ``p_s`` be the probability that string s is accepted (per-category
    outcome 1) in a category drawn from the category population. The stated null for s is
    ``H0_s: p_s <= threshold_s``.
    - The guarantee assumes that, given the string, its per-category outcomes are independent
      Bernoulli(``p_s``) draws. Categories must be independent draws, and no instance-level
      randomness may be shared across categories (e.g. one matcher draw serving every category
      of an environment).
    - If each threshold is held fixed, the exact Clopper-Pearson bound gives
      ``P(lower_s > threshold_s) <= alpha/m`` for each true null. Bonferroni then bounds the
      family-wise false-claim rate by ``alpha``, under any dependence between strings.
    - The guarantee is conditional on the thresholds. It does not average over the reference's
      own sampling noise.
    - The guarantee is relative to the reference. A string that truly beats the
      frequency-matched reference for reasons beyond unigram letter frequencies (e.g. English
      bigram structure) is a correct rejection of ``H0_s`` even in a world with no planted
      structure. Whether a null world produces claims is an empirical question, settled by
      ``scripts/calibrate_universal_v2.py``.

    Output: one row per found string, sorted by ``lower`` (descending), then ``string``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0.0 < ref_quantile <= 1.0:
        raise ValueError(f"ref_quantile must be in (0, 1], got {ref_quantile}")
    if min_threshold is not None and not 0.0 < min_threshold <= 1.0:
        raise ValueError(f"min_threshold must be in (0, 1] (a positive floor), got {min_threshold}")
    if reference_model not in REFERENCE_MODELS and reference_model not in CORPUS_REFERENCE_MODELS:
        raise ValueError(f"reference_model must be one of {REFERENCE_MODELS + CORPUS_REFERENCE_MODELS}, got {reference_model!r}")
    if reference_model in CORPUS_REFERENCE_MODELS and reference_corpus is None:
        raise ValueError(f"reference_model={reference_model!r} needs reference_corpus (an independent corpus of strings)")
    if reference_model not in CORPUS_REFERENCE_MODELS and reference_corpus is not None:
        raise ValueError(f"reference_corpus is used only by {CORPUS_REFERENCE_MODELS}, not by reference_model={reference_model!r}")

    n_categories = _observed_categories(found, share_cut)
    if min_threshold is not None:
        floor = float(min_threshold)
    elif n_categories > 0:
        floor = 1.0 / n_categories
    else:
        floor = 1.0

    ref_rates: dict[int, list[float]] = {}
    for s, per_category in _reference_items(found, reference, outcome_fn, rng, per_string, pseudocount, reference_model, reference_corpus):
        k, n, _share = _category_counts(per_category, share_cut)
        if n > 0:
            ref_rates.setdefault(len(s), []).append(k / n)
    ref_thresholds: dict[int, float] = {}
    for length in sorted(ref_rates):
        rates = ref_rates[length]
        if len(rates) >= min_ref:
            ref_thresholds[length] = float(np.quantile(np.asarray(rates), ref_quantile, method="higher"))

    names = sorted(found)
    counts: dict[str, tuple[int, int, float | None]] = {}
    m = 0
    for s in names:
        counts[s] = _category_counts(found[s], share_cut)
        if len(s) in ref_thresholds and counts[s][1] > 0:
            m += 1
    level = alpha / max(m, 1)

    rows: dict[str, list] = {}
    for column in _V2_SCHEMA:
        rows[column] = []
    for s in names:
        k, n, mean_share = counts[s]
        ref_threshold = ref_thresholds.get(len(s))
        threshold: float | None = None
        if ref_threshold is not None:
            threshold = max(ref_threshold, floor)
        lower = clopper_pearson_lower(k, n, level)
        p_value: float | None = None
        if threshold is not None and n > 0:
            p_value = float(stats.binom.sf(k - 1, n, threshold))
        rows["string"].append(s)
        rows["length"].append(len(s))
        rows["k"].append(k)
        rows["n"].append(n)
        rows["rate"].append(k / n if n > 0 else None)
        rows["mean_share"].append(mean_share)
        rows["lower"].append(lower)
        rows["ref_threshold"].append(ref_threshold)
        rows["floor"].append(floor)
        rows["threshold"].append(threshold)
        rows["n_ref"].append(len(ref_rates.get(len(s), [])))
        rows["level"].append(level)
        rows["p_value"].append(p_value)
        rows["universal"].append(threshold is not None and n > 0 and lower > threshold)
    table = pl.DataFrame(rows, schema=_V2_SCHEMA)
    return table.sort(["lower", "string"], descending=[True, False])


def universal_claim_test_v2(
    found: Mapping[str, CategoryOutcomes],
    reference: Mapping[str, CategoryOutcomes] | None = None,
    *,
    outcome_fn: OutcomeFn | None = None,
    rng: np.random.Generator | None = None,
    alpha: float = 0.05,
    ref_quantile: float = 0.95,
    min_ref: int = 20,
    min_threshold: float | None = None,
    share_cut: float = 0.5,
    per_string: int = 20,
    pseudocount: float = 0.5,
    reference_model: str = "unigram",
    reference_corpus: Sequence[str] | None = None,
) -> list[str]:
    """Strings meeting the v2 criterion (``universal_claim_table_v2``), best lower bound first.

    An empty list is a valid, expected result: most settings should produce no claims.
    """
    table = universal_claim_table_v2(
        found,
        reference,
        outcome_fn=outcome_fn,
        rng=rng,
        alpha=alpha,
        ref_quantile=ref_quantile,
        min_ref=min_ref,
        min_threshold=min_threshold,
        share_cut=share_cut,
        per_string=per_string,
        pseudocount=pseudocount,
        reference_model=reference_model,
        reference_corpus=reference_corpus,
    )
    out = []
    for s, universal in zip(table["string"].to_list(), table["universal"].to_list(), strict=True):
        if universal:
            out.append(s)
    return out


# --- v2 power helpers (Agent B4; additive, the v2 criterion above is unchanged) -----------


def min_accepted_for_claim(n: int, threshold: float, level: float) -> int | None:
    """Smallest ``k`` in ``0..n`` whose Clopper-Pearson lower bound at ``level`` exceeds ``threshold``.

    This is the v2 decision rule for one string with ``n`` observed categories and a fixed
    threshold: the string is claimed iff ``k >= min_accepted_for_claim(n, threshold, level)``.
    Returns ``None`` when even ``k = n`` cannot be claimed (the design has no power at all).
    The lower bound increases with ``k``, so the search stops at the first success.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    for k in range(n + 1):
        if clopper_pearson_lower(k, n, level) > threshold:
            return k
    return None


def universal_v2_power(p: float, n: int, threshold: float, level: float) -> float:
    """Exact probability that one string is claimed by the v2 rule, for a FIXED threshold.

    The string's per-category outcomes are i.i.d. Bernoulli(``p``) over ``n`` independent
    categories (the v2 model), and it is claimed iff ``k >= min_accepted_for_claim``. So the
    power is ``P(Binomial(n, p) >= k_min)``, or 0 when no ``k`` can be claimed. ``level`` is the
    per-string test level (``alpha / m`` under Bonferroni). The threshold's own sampling noise
    (the reference quantile) is ignored, as in the v2 guarantee.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    k_min = min_accepted_for_claim(n, threshold, level)
    if k_min is None:
        return 0.0
    return float(stats.binom.sf(k_min - 1, n, p))


# --- bigram-matched reference (Agent B4; opt-in ``reference_model="bigram"``) --------------

_BIGRAM_START = len(ALPHABET)  # row index of the start state
_BIGRAM_END = len(ALPHABET)  # column index of the end state


def bigram_transitions(strings: Sequence[str], pseudocount: float = 0.5, prior_strength: float = 1.0) -> np.ndarray:
    """Smoothed letter-bigram Markov model of ``strings`` with start and end states.

    Shape ``(27, 27)``. Rows are the 26 letters of ``ALPHABET`` then START; columns are the 26
    letters then END. Each string contributes START -> first letter, every adjacent pair, and
    last letter -> END.

    Smoothing backs off to the strings' own unigram model, so a pair never observed falls back
    to single-letter frequencies instead of to uniform letters:
    - backoff ``b`` over the 27 next symbols: every letter occurrence plus one END per string,
      each symbol given ``pseudocount`` (default 0.5, as in ``letter_distribution``);
    - letter row x: ``P(y | x) = (n(x, y) + prior_strength * b(y)) / (n(x) + prior_strength)``;
    - START row: the same over letters only (``b`` restricted to letters and renormalized), so
      START -> END is 0 (the empty string is impossible).
    ``prior_strength = 0`` gives the maximum-likelihood chain; a row never visited then stays
    all zero (it is unreachable).
    """
    if pseudocount < 0.0:
        raise ValueError(f"pseudocount must be >= 0, got {pseudocount}")
    if prior_strength < 0.0:
        raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
    index: dict[str, int] = {}
    for i, letter in enumerate(ALPHABET):
        index[letter] = i
    size = len(ALPHABET) + 1
    counts = np.zeros((size, size))
    symbols = np.full(size, float(pseudocount))  # backoff counts: 26 letters then END
    for s in strings:
        if len(s) == 0:
            raise ValueError("empty strings have no bigram structure")
        previous = _BIGRAM_START
        for ch in s:
            if ch not in index:
                raise ValueError(f"letter {ch!r} of {s!r} is outside {ALPHABET}")
            counts[previous, index[ch]] += 1.0
            symbols[index[ch]] += 1.0
            previous = index[ch]
        counts[previous, _BIGRAM_END] += 1.0
        symbols[_BIGRAM_END] += 1.0
    if float(symbols[: len(ALPHABET)].sum()) <= 0.0:
        raise ValueError("no strings and pseudocount 0: the bigram model is undefined")
    backoff = symbols / float(symbols.sum())
    start_backoff = np.zeros(size)
    start_backoff[: len(ALPHABET)] = symbols[: len(ALPHABET)] / float(symbols[: len(ALPHABET)].sum())
    out = np.zeros((size, size))
    for row in range(size):
        prior = start_backoff if row == _BIGRAM_START else backoff
        smoothed = counts[row] + prior_strength * prior
        total = float(smoothed.sum())
        if total > 0.0:
            out[row] = smoothed / total
    return out


def _backward_weights(transitions: np.ndarray, length: int) -> list[np.ndarray]:
    """``weights[i][x]`` is proportional to P(the walk ends exactly after position ``length - 1`` | letter x at i)."""
    letters = transitions[: len(ALPHABET), : len(ALPHABET)]
    weights: list[np.ndarray] = [np.zeros(len(ALPHABET))] * length
    last = transitions[: len(ALPHABET), _BIGRAM_END].copy()
    weights[length - 1] = last
    for i in range(length - 2, -1, -1):
        step = letters @ weights[i + 1]
        total = float(step.sum())
        if total > 0.0:
            step = step / total  # rescaled against underflow; only proportions matter
        weights[i] = step
    return weights


def bigram_matched_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    per_string: int = 20,
    pseudocount: float = 0.5,
    prior_strength: float = 1.0,
) -> list[str]:
    """Length-matched reference strings from the bigram model of ``strings`` themselves.

    The bigram analogue of ``frequency_matched_reference``: the model is
    ``bigram_transitions(strings, pseudocount, prior_strength)`` (pairs smoothed toward the
    strings' own unigram model; the v2 criterion uses the defaults 0.5 and 1.0), and for each input string (in sorted order)
    ``per_string`` strings of exactly its length are drawn from that Markov chain conditioned on
    ending at that length (exact backward conditioning, so first letters, letter pairs and last
    letters all follow the fitted model). Duplicates are kept: each draw is one reference
    observation. Against this reference, an advantage carried by single letters OR adjacent
    letter pairs is not evidence of universality.
    """
    if rng is None:
        raise ValueError("pass an explicit rng (all randomness must be seeded)")
    if per_string < 1:
        raise ValueError(f"per_string must be >= 1, got {per_string}")
    transitions = bigram_transitions(strings, pseudocount, prior_strength)
    weights_by_length: dict[int, list[np.ndarray]] = {}
    out: list[str] = []
    for s in sorted(strings):
        length = len(s)
        if length not in weights_by_length:
            weights_by_length[length] = _backward_weights(transitions, length)
        weights = weights_by_length[length]
        for _ in range(per_string):
            chars = []
            previous = _BIGRAM_START
            for position in range(length):
                probs = transitions[previous, : len(ALPHABET)] * weights[position]
                total = float(probs.sum())
                if total <= 0.0:
                    raise ValueError(f"the bigram model cannot produce a string of length {length}")
                pick = int(rng.choice(len(ALPHABET), p=probs / total))
                chars.append(ALPHABET[pick])
                previous = pick
            out.append("".join(chars))
    return out


# --- leave-one-out bigram reference (Agent B5; opt-in ``reference_model="bigram_loo"``) -----

LOFO_RADIUS = 2
"""Edit radius of ``reference_model="bigram_lofo"``: a string's family is every tested string within it."""


def _draw_bigram_string(transitions: np.ndarray, weights: list[np.ndarray], length: int, rng: np.random.Generator) -> str:
    """One string of exactly ``length`` from the chain ``transitions`` (backward-conditioned)."""
    chars = []
    previous = _BIGRAM_START
    for position in range(length):
        probs = transitions[previous, : len(ALPHABET)] * weights[position]
        total = float(probs.sum())
        if total <= 0.0:
            raise ValueError(f"the bigram model cannot produce a string of length {length}")
        pick = int(rng.choice(len(ALPHABET), p=probs / total))
        chars.append(ALPHABET[pick])
        previous = pick
    return "".join(chars)


def bigram_loo_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    per_string: int = 20,
    pseudocount: float = 0.5,
    prior_strength: float = 1.0,
    family_radius: int | None = None,
    leave_length_out: bool = False,
) -> list[str]:
    """Leave-one-out ``bigram_matched_reference``: no string's reference is fitted on itself.

    For each distinct input string s (in sorted order), the bigram model is
    ``bigram_transitions(others, pseudocount, prior_strength)``, fitted on the OTHER input strings
    only, and ``per_string`` strings of exactly ``len(s)`` are drawn from it (the same exact
    backward conditioning and unigram-backoff smoothing as ``bigram_matched_reference``). So a
    3-4 letter tested string cannot be reproduced from its own 2-3 letter pairs; the reference
    still absorbs letter-pair structure shared ACROSS the tested strings.

    ``family_radius`` (``None`` = leave-one-out) also leaves out every input string within that
    many edits of s (leave-one-family-out, ``reference_model="bigram_lofo"`` uses
    ``LOFO_RADIUS``), so near-variants of s (e.g. one morpheme in several discovered strings) do
    not leak its pairs either.

    Known limitation: the v2 threshold pools ALL reference draws of a length, so with LOO/LOFO a
    tested string is still copied by the draws of OTHER same-length strings, whose models contain
    it. ``leave_length_out=True`` (``reference_model="bigram_lolo"``, B5 post-hoc) closes that
    route: every draw of length L is fitted only on tested strings of other lengths (and, with
    ``family_radius``, outside the string's family). When nothing is left, the model is the smoothed backoff alone
    (uniform letters and END, since ``pseudocount > 0``). Duplicates in the output are kept.
    """
    if rng is None:
        raise ValueError("pass an explicit rng (all randomness must be seeded)")
    if per_string < 1:
        raise ValueError(f"per_string must be >= 1, got {per_string}")
    if family_radius is not None and family_radius < 0:
        raise ValueError(f"family_radius must be >= 0 or None, got {family_radius}")
    ordered = sorted(strings)
    distinct = _unique(ordered)
    distances: np.ndarray | None = None
    if family_radius is not None and len(distinct) > 0:
        distances = edit_distance_matrix(distinct, distinct)
    position: dict[str, int] = {}
    for i, s in enumerate(distinct):
        position[s] = i
    out: list[str] = []
    for s in ordered:
        i = position[s]
        others: list[str] = []
        for j, t in enumerate(distinct):
            if j == i:
                continue
            if leave_length_out and len(t) == len(s):
                continue
            if distances is not None and int(distances[i, j]) <= family_radius:
                continue
            others.append(t)
        transitions = bigram_transitions(others, pseudocount, prior_strength)
        weights = _backward_weights(transitions, len(s))
        for _ in range(per_string):
            out.append(_draw_bigram_string(transitions, weights, len(s), rng))
    return out


def bigram_lofo_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    per_string: int = 20,
    pseudocount: float = 0.5,
) -> list[str]:
    """``bigram_loo_reference`` with ``family_radius=LOFO_RADIUS`` (leave-one-family-out)."""
    return bigram_loo_reference(strings, rng, per_string, pseudocount, family_radius=LOFO_RADIUS)


def bigram_lolo_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    per_string: int = 20,
    pseudocount: float = 0.5,
) -> list[str]:
    """Leave-length-and-family-out: ``bigram_loo_reference`` fitted on other-length strings outside ``LOFO_RADIUS``."""
    return bigram_loo_reference(strings, rng, per_string, pseudocount, family_radius=LOFO_RADIUS, leave_length_out=True)


_REFERENCE_SAMPLERS: dict[str, Callable[..., list[str]]] = {
    "unigram": frequency_matched_reference,
    "bigram": bigram_matched_reference,
    "bigram_loo": bigram_loo_reference,
    "bigram_lofo": bigram_lofo_reference,
    "bigram_lolo": bigram_lolo_reference,
}
REFERENCE_MODELS: tuple[str, ...] = ("unigram", "bigram", "bigram_loo", "bigram_lofo", "bigram_lolo")
"""Generated-reference models of the v2 criterion; ``"unigram"`` is the default."""


# --- independent-corpus n-gram reference (Agent B6; opt-in ``reference_model="corpus_*"``) --


def trigram_transitions(strings: Sequence[str], pseudocount: float = 0.5, prior_strength: float = 1.0) -> np.ndarray:
    """Smoothed letter-trigram Markov model of ``strings`` with start and end padding.

    Shape ``(27, 27, 27)``: ``out[a, b, c] = P(next = c | the two previous symbols are a, b)``.
    The axes ``a`` and ``b`` are the 26 letters of ``ALPHABET`` then START; ``c`` is the 26
    letters then END. Each string is padded with two STARTs, so its first letter is drawn from
    the context (START, START) and its second from (START, first letter).

    Smoothing backs off to the strings' own bigram model, as the bigram backs off to unigrams:
    ``P(c | a, b) = (n(a, b, c) + prior_strength * P2(c | b)) / (n(a, b) + prior_strength)``,
    where ``P2 = bigram_transitions(strings, pseudocount, prior_strength)``. So an unseen
    context falls back to the bigram row of its last symbol, and the context (START, START)
    can never emit END (the empty string is impossible). ``prior_strength = 0`` gives the
    maximum-likelihood chain; a context never visited then stays all zero (it is unreachable).
    """
    bigram = bigram_transitions(strings, pseudocount, prior_strength)
    index: dict[str, int] = {}
    for i, letter in enumerate(ALPHABET):
        index[letter] = i
    size = len(ALPHABET) + 1
    counts = np.zeros((size, size, size))
    for s in strings:
        a = _BIGRAM_START
        b = _BIGRAM_START
        for ch in s:
            c = index[ch]  # bigram_transitions has already rejected letters outside ALPHABET
            counts[a, b, c] += 1.0
            a = b
            b = c
        counts[a, b, _BIGRAM_END] += 1.0
    out = np.zeros((size, size, size))
    for a in range(size):
        for b in range(size):
            smoothed = counts[a, b] + prior_strength * bigram[b]
            total = float(smoothed.sum())
            if total > 0.0:
                out[a, b] = smoothed / total
    return out


def _trigram_backward_weights(transitions: np.ndarray, length: int) -> list[np.ndarray]:
    """``weights[i][a, b]`` is proportional to P(the walk ends exactly after ``length - 1`` | x_{i-1} = a, x_i = b).

    ``a`` runs over the 26 letters then START (position ``i = 0`` has ``a = START``); ``b`` over the
    26 letters. Each array is rescaled by a constant against underflow; only proportions within
    a row matter to the sampler.
    """
    letters = len(ALPHABET)
    weights: list[np.ndarray] = [np.zeros((letters + 1, letters))] * length
    weights[length - 1] = transitions[:, :letters, _BIGRAM_END].copy()
    for i in range(length - 2, -1, -1):
        following = weights[i + 1][:letters, :]  # rows: x_i (a letter), columns: x_{i+1}
        step = np.einsum("abc,bc->ab", transitions[:, :letters, :letters], following)
        total = float(step.sum())
        if total > 0.0:
            step = step / total
        weights[i] = step
    return weights


def _draw_trigram_string(transitions: np.ndarray, weights: list[np.ndarray], length: int, rng: np.random.Generator) -> str:
    """One string of exactly ``length`` from the trigram chain ``transitions`` (backward-conditioned)."""
    chars = []
    before = _BIGRAM_START
    previous = _BIGRAM_START
    for position in range(length):
        probs = transitions[before, previous, : len(ALPHABET)] * weights[position][previous]
        total = float(probs.sum())
        if total <= 0.0:
            raise ValueError(f"the trigram model cannot produce a string of length {length}")
        pick = int(rng.choice(len(ALPHABET), p=probs / total))
        chars.append(ALPHABET[pick])
        before = previous
        previous = pick
    return "".join(chars)


def corpus_ngram_reference(
    strings: Sequence[str],
    rng: np.random.Generator,
    corpus: Sequence[str] | None,
    per_string: int = 20,
    order: int = 2,
    pseudocount: float = 0.5,
    prior_strength: float = 1.0,
) -> list[str]:
    """Length-matched reference strings from an n-gram model fitted on an INDEPENDENT ``corpus``.

    The model never sees ``strings`` (the tested set): they contribute only their lengths. For
    each input string (in sorted order, as in ``frequency_matched_reference``), ``per_string``
    strings of exactly its length are drawn from a model fitted on ``corpus`` alone:
    - ``order=1``: letters i.i.d. from ``letter_distribution(corpus, pseudocount)``;
    - ``order=2``: the chain ``bigram_transitions(corpus, pseudocount, prior_strength)``;
    - ``order=3``: the chain ``trigram_transitions(corpus, pseudocount, prior_strength)``.
    Chains are sampled conditioned on ending at exactly that length (exact backward
    conditioning, as in ``bigram_matched_reference``). Duplicates are kept: each draw is one
    reference observation.

    So the draws are a function of the corpus, the sorted tested strings' lengths and ``rng``
    only. Two tested sets whose sorted members have the same lengths get identical draws. The
    caller is responsible for the corpus being independent of the tested set (e.g. strings
    discovered in other worlds or other partitions). A tested string that also occurs in the
    corpus can still be reproduced, as any common string can.
    """
    if rng is None:
        raise ValueError("pass an explicit rng (all randomness must be seeded)")
    if per_string < 1:
        raise ValueError(f"per_string must be >= 1, got {per_string}")
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2 or 3, got {order}")
    if corpus is None or len(corpus) == 0:
        raise ValueError("an empty corpus is not a reference; pass the independent corpus strings")
    ordered = sorted(strings)
    out: list[str] = []
    if order == 1:
        probs = letter_distribution(corpus, pseudocount)
        for s in ordered:
            for _ in range(per_string):
                picks = rng.choice(len(ALPHABET), size=len(s), p=probs)
                chars = []
                for i in picks:
                    chars.append(ALPHABET[int(i)])
                out.append("".join(chars))
        return out
    if order == 2:
        transitions = bigram_transitions(corpus, pseudocount, prior_strength)
    else:
        transitions = trigram_transitions(corpus, pseudocount, prior_strength)
    weights_by_length: dict[int, list[np.ndarray]] = {}
    for s in ordered:
        length = len(s)
        if length == 0:
            raise ValueError("empty tested strings have no length-matched reference")
        if length not in weights_by_length:
            if order == 2:
                weights_by_length[length] = _backward_weights(transitions, length)
            else:
                weights_by_length[length] = _trigram_backward_weights(transitions, length)
        weights = weights_by_length[length]
        for _ in range(per_string):
            if order == 2:
                out.append(_draw_bigram_string(transitions, weights, length, rng))
            else:
                out.append(_draw_trigram_string(transitions, weights, length, rng))
    return out


CORPUS_ORDERS: dict[str, int] = {"corpus_unigram": 1, "corpus_bigram": 2, "corpus_trigram": 3}
CORPUS_REFERENCE_MODELS: tuple[str, ...] = ("corpus_unigram", "corpus_bigram", "corpus_trigram")
"""Independent-corpus reference models of the v2 criterion (opt-in; need ``reference_corpus``)."""
