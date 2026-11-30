"""The pre-registered v2 confirmatory analysis (docs/preregistration_v2.md).

It is written and tested BEFORE any confirmatory data exists, so that the registered analysis is
code. It reads only an episodes frame: truth-table metrics computed by the runner.

**Contrasts.** A contrast is a weighted sum of arms. Each leaf (partition, env_id) averages
every arm's episode_score over its discovery seeds and questions. The positive- and
negative-weight parts are then built per leaf, and `cluster_level_test` /
`cluster_bootstrap_test` test (positive part) − (negative part):
- they pair at the leaf;
- they average per partition;
- the t-test and sign-flip run on the partition means, and the hierarchical bootstrap resamples
  partitions, then environments.

**Primary.**
- E_fs − random_freq at K = 5, D = 8000, two-sided, α = 0.05.
- supported: p < α and mean > 0
- contradicted: p < α and mean < 0
- otherwise inconclusive

**Guard.** The same contrast at K = 20. A significantly negative result must be reported as
K-dependence.

**Secondaries.** These are Holm-adjusted as one family, and never adjust the primary:
- the 2×2 initialization and surrogate main effects and their interaction (K = 5, D = 8000);
- the primary contrast at D = 2000;
- optionally, the primary contrast on extra families (e.g. f1_fuzzy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import polars as pl

from baleen.evaluation.stats import cluster_bootstrap_test, cluster_level_test, holm

# Registration pins (E2 review 4.3; round-2 review N5, N7, N8). These are EMPTY until the completion
# commit (see the protocol in docs/preregistration_v2.md), which sets:
# - REGISTERED_ROLES: the config hash for each role;
# - REGISTRATION_COMMIT: the sha of the registration commit.
# A run is CONFIRMATORY only if all of these hold:
# - its name starts with "confirm_";
# - it uses the sealed pools file, and that file's recorded digest equals SEALED_POOLS_SHA256;
# - its manifest config hash equals the registered hash for its role.
REGISTERED_ROLES: dict[str, str] = {"primary": "88a6f654eec29d488eafb9157bfdd2cbc2f48042249fbfb83e8335baa7e5b4dd", "f1_fuzzy": "b9b6b166d83290c7d4daf7ec3c1578c4722ce3e6368d46ac302231a33db6f2cf"}
REGISTRATION_COMMIT = "057b084f6fa4a2407711c19421577012b516dd4c"
SEALED_POOLS_PATH = "data/lexicons/v2_pools.json"
SEALED_POOLS_SHA256 = "d12927578398b0f3e5ec0a677d9a5a3c0424e5ad06041c0662c349c5cf67430e"
PRIMARY_ROLE = "primary"
# The registered secondary family set (review 4.2): a confirmatory analysis must include exactly these.
REGISTERED_EXTRA_FAMILIES: tuple[str, ...] = ("f1_fuzzy",)
# Paths that the completion commit may change relative to the registration commit (round-2 N7).
COMPLETION_PATHS: frozenset[str] = frozenset({
    "configs/confirm_v2_f3.yaml",
    "configs/confirm_v2_f1.yaml",
    "src/baleen/evaluation/confirmatory.py",
})


def run_status(
    name: str,
    category_pools: str | None,
    config_hash: str | None,
    *,
    pools_sha256: str | None = None,
    role: str = PRIMARY_ROLE,
    registered: dict[str, str] | None = None,
) -> str:
    """``rehearsal`` for pilot runs; ``confirmatory`` only for a registered sealed-pool run; else ``unregistered``."""
    if registered is None:
        registered = REGISTERED_ROLES
    if name.startswith("pilot_"):
        return "rehearsal"
    if not name.startswith("confirm_"):
        return "unregistered"
    if category_pools != SEALED_POOLS_PATH or pools_sha256 != SEALED_POOLS_SHA256:
        return "unregistered"
    if config_hash is None or registered.get(role) != config_hash:
        return "unregistered"
    return "confirmatory"


ALPHA = 0.05
PRIMARY_K = 5
GUARD_K = 20
PRIMARY_D = 8000
SECONDARY_D = 2000
LEAF = ("partition", "env_id")


@dataclass(frozen=True)
class Contrast:
    name: str
    weights: tuple[tuple[str, float], ...]

    def arms(self) -> list[str]:
        out = []
        for arm, _weight in self.weights:
            out.append(arm)
        return out


PRIMARY = Contrast("E_fs - random_freq", (("E_fs", 1.0), ("random_freq", -1.0)))
INIT_MAIN = Contrast("init main effect", (("E_fu", 0.5), ("E_fs", 0.5), ("E_uu", -0.5), ("E_us", -0.5)))
SURROGATE_MAIN = Contrast("surrogate main effect", (("E_us", 0.5), ("E_fs", 0.5), ("E_uu", -0.5), ("E_fu", -0.5)))
INTERACTION = Contrast("interaction", (("E_fs", 1.0), ("E_uu", 1.0), ("E_fu", -1.0), ("E_us", -1.0)))


@dataclass(frozen=True)
class GridSpec:
    """The registered run grid; the analysis refuses any run that deviates from it."""

    partitions: int
    test_envs: int
    arms: tuple[str, ...]
    seeds: int
    budgets: tuple[int, ...]
    ks: tuple[int, ...]
    # The exact (partition, env_id, question_id) test contexts of the run, taken from its hashed
    # environments.csv (round-2 review N1). None skips this check.
    contexts: frozenset[tuple[int, str, str]] | None = None
    experiment: str | None = None


KEY = ("partition", "env_id", "question_id", "method", "discovery_seed", "D", "K")
SINGLE_VALUED = ("experiment", "variant", "regime", "policy")


def _sorted_unique(df: pl.DataFrame, column: str) -> list:
    return sorted(df[column].unique().to_list())


def check_complete(df: pl.DataFrame, expected: GridSpec | None = None) -> None:
    """Raise ValueError unless ``df`` is one complete, uncorrupted run (Agent E2 review 4.1).

    Data-only checks (always): no null or NaN scores; one row per key; a single variant, regime
    and policy; contiguous partitions 0..P-1; and a balanced grid, so every
    (partition, env, question) has every (arm, seed, D, K) cell exactly once. With ``expected``
    (the registered grid), the partitions, test environments per partition, arms, seeds, budgets
    and K values must also match it exactly.
    """
    for column in KEY:
        if column not in df.columns:
            raise ValueError(f"incomplete run: column {column} is missing")
    scores = df["episode_score"]
    if scores.null_count() > 0 or scores.is_nan().sum() > 0:
        raise ValueError(f"incomplete run: {scores.null_count()} null and {int(scores.is_nan().sum())} NaN episode scores")
    if df.select(list(KEY)).is_duplicated().any():
        raise ValueError("corrupt run: duplicated rows for the same (partition, env, question, arm, seed, D, K)")
    for column in SINGLE_VALUED:
        if column in df.columns and df[column].n_unique() > 1:
            raise ValueError(f"mixed run: {df[column].n_unique()} distinct values of {column}")
    if "unit_id" in df.columns and "variant" in df.columns:
        expected_unit = pl.concat_str(
            [pl.col("variant"), pl.lit("|p"), pl.col("partition").cast(pl.Utf8), pl.lit("|"), pl.col("method"), pl.lit("|D"), pl.col("D").cast(pl.Utf8), pl.lit("|s"), pl.col("discovery_seed").cast(pl.Utf8)]
        )
        relabelled = df.filter(pl.col("unit_id") != expected_unit).height
        if relabelled > 0:
            raise ValueError(f"corrupt run: {relabelled} rows whose unit_id disagrees with their (variant, partition, method, D, seed)")
    partitions = _sorted_unique(df, "partition")
    if partitions != list(range(len(partitions))):
        raise ValueError(f"incomplete run: partitions are not contiguous from 0 ({partitions[:5]}...)")
    n_cells = 1
    for column in ("method", "discovery_seed", "D", "K"):
        n_cells *= df[column].n_unique()
    per_question = df.group_by(["partition", "env_id", "question_id"]).agg(pl.len().alias("n"))
    short = per_question.filter(pl.col("n") != n_cells)
    if short.height > 0:
        raise ValueError(f"incomplete run: {short.height} questions lack some (arm, seed, D, K) cells (expected {n_cells} each)")
    if expected is not None:
        if partitions != list(range(expected.partitions)):
            raise ValueError(f"incomplete run: {len(partitions)} partitions, registered {expected.partitions}")
        envs = df.group_by("partition").agg(pl.col("env_id").n_unique().alias("n"))
        if envs.filter(pl.col("n") != expected.test_envs).height > 0:
            raise ValueError(f"incomplete run: some partitions lack test environments (registered {expected.test_envs})")
        if _sorted_unique(df, "method") != sorted(expected.arms):
            raise ValueError(f"incomplete run: arms {_sorted_unique(df, 'method')}, registered {sorted(expected.arms)}")
        if _sorted_unique(df, "discovery_seed") != list(range(expected.seeds)):
            raise ValueError(f"incomplete run: discovery seeds differ from the registered 0..{expected.seeds - 1}")
        if _sorted_unique(df, "D") != sorted(expected.budgets):
            raise ValueError(f"incomplete run: budgets {_sorted_unique(df, 'D')}, registered {sorted(expected.budgets)}")
        if _sorted_unique(df, "K") != sorted(expected.ks):
            raise ValueError(f"incomplete run: K values {_sorted_unique(df, 'K')}, registered {sorted(expected.ks)}")
        if expected.experiment is not None and "experiment" in df.columns and _sorted_unique(df, "experiment") != [expected.experiment]:
            raise ValueError(f"mixed run: experiment {_sorted_unique(df, 'experiment')}, expected {expected.experiment}")
        if expected.contexts is not None:
            observed = set()
            for row in df.select(["partition", "env_id", "question_id"]).unique().iter_rows():
                observed.add((int(row[0]), str(row[1]), str(row[2])))
            missing = expected.contexts - observed
            extra = observed - expected.contexts
            if missing or extra:
                raise ValueError(f"incomplete run: {len(missing)} registered test contexts missing and {len(extra)} unexpected contexts present")


@dataclass(frozen=True)
class ContrastResult:
    name: str
    K: int
    D: int
    mean: float
    t_p: float
    signflip_p: float
    boot_mean: float
    boot_lo: float
    boot_hi: float
    n_clusters: int
    n_positive: int


@dataclass(frozen=True)
class ConfirmatoryReport:
    primary: ContrastResult
    primary_decision: str
    guard: ContrastResult
    guard_triggered: bool
    secondary: list[tuple[ContrastResult, float]]  # (result, Holm-adjusted t p)


def decide(result: ContrastResult, alpha: float = ALPHA) -> str:
    """The pre-registered decision rule on the two-sided t-test p-value."""
    if math.isnan(result.t_p) or result.t_p >= alpha:
        return "inconclusive"
    if result.mean > 0:
        return "supported"
    if result.mean < 0:
        return "contradicted"
    return "inconclusive"


def contrast_leaves(df: pl.DataFrame, contrast: Contrast, *, K: int, D: int) -> pl.DataFrame:
    """One row per (leaf, part), where part "pos" or "neg" is the weighted arm mean of that sign.

    Raises ValueError if any leaf lacks an arm, so an incomplete run is never silently analysed.
    """
    arms = contrast.arms()
    subset = df.filter((pl.col("K") == K) & (pl.col("D") == D) & pl.col("method").is_in(arms))
    if subset.height == 0:
        raise ValueError(f"no episodes for {contrast.name} at K={K}, D={D}")
    # Fix the summation order (sort by keys AND value) so the result is invariant to row order.
    ordered = subset.select([*LEAF, "method", "episode_score"]).sort([*LEAF, "method", "episode_score"])
    means = ordered.group_by([*LEAF, "method"], maintain_order=True).agg(pl.col("episode_score").mean()).sort([*LEAF, "method"])
    wide = means.pivot(on="method", index=list(LEAF), values="episode_score").sort(list(LEAF))
    for arm in arms:
        if arm not in wide.columns:
            raise ValueError(f"incomplete run: arm {arm} is missing at K={K}, D={D}")
        if wide[arm].null_count() > 0:
            raise ValueError(f"incomplete run: arm {arm} is missing in {wide[arm].null_count()} leaves at K={K}, D={D}")
    pos = pl.lit(0.0)
    neg = pl.lit(0.0)
    for arm, weight in contrast.weights:
        if weight > 0:
            pos = pos + pl.col(arm) * weight
        else:
            neg = neg + pl.col(arm) * (-weight)
    parts = wide.select([*LEAF, pos.alias("pos"), neg.alias("neg")])
    long = parts.unpivot(index=list(LEAF), on=["pos", "neg"], variable_name="method", value_name="episode_score")
    return long.sort([*LEAF, "method"])


def evaluate_contrast(df: pl.DataFrame, contrast: Contrast, *, K: int, D: int, seed: int, n_boot: int) -> ContrastResult:
    leaves = contrast_leaves(df, contrast, K=K, D=D)
    test = cluster_level_test(leaves, "episode_score", "pos", "neg", clusters=LEAF, seed=seed)
    boot = cluster_bootstrap_test(leaves, "episode_score", "pos", "neg", clusters=LEAF, n=n_boot, seed=seed)
    return ContrastResult(
        name=contrast.name,
        K=K,
        D=D,
        mean=test.mean,
        t_p=test.t_p,
        signflip_p=test.signflip_p,
        boot_mean=boot.mean,
        boot_lo=boot.lo,
        boot_hi=boot.hi,
        n_clusters=test.n_clusters,
        n_positive=test.n_positive,
    )


def analyze(
    df: pl.DataFrame,
    *,
    seed: int,
    n_boot: int = 10_000,
    extra_families: dict[str, pl.DataFrame] | None = None,
    expected: GridSpec | None = None,
    expected_extra: dict[str, GridSpec] | None = None,
    missing_families: tuple[str, ...] = (),
) -> ConfirmatoryReport:
    """The full pre-registered analysis of one primary-family run (plus optional extra families).

    Every input run is first checked with ``check_complete`` (against its registered grid when
    given) and the analysis refuses incomplete or corrupt runs.
    """
    check_complete(df, expected)
    if extra_families is not None:
        for family in sorted(extra_families):
            grid = None
            if expected_extra is not None:
                grid = expected_extra.get(family)
            check_complete(extra_families[family], grid)
    primary = evaluate_contrast(df, PRIMARY, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
    guard = evaluate_contrast(df, PRIMARY, K=GUARD_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
    secondary_results = []
    for contrast in (INIT_MAIN, SURROGATE_MAIN, INTERACTION):
        secondary_results.append(evaluate_contrast(df, contrast, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot))
    secondary_results.append(evaluate_contrast(df, PRIMARY, K=PRIMARY_K, D=SECONDARY_D, seed=seed, n_boot=n_boot))
    if extra_families is not None:
        for family in sorted(extra_families):
            result = evaluate_contrast(extra_families[family], PRIMARY, K=PRIMARY_K, D=PRIMARY_D, seed=seed, n_boot=n_boot)
            secondary_results.append(replace(result, name=f"{family}: {result.name}"))
    for family in sorted(missing_families):
        # Protocol step 7: a registered secondary run that failed enters the Holm family with p = 1.
        secondary_results.append(ContrastResult(f"{family}: {PRIMARY.name} (RUN FAILED; p = 1 by protocol)", PRIMARY_K, PRIMARY_D, math.nan, 1.0, 1.0, math.nan, math.nan, math.nan, 0, 0))
    pvals = []
    for result in secondary_results:
        pvals.append(1.0 if math.isnan(result.t_p) else result.t_p)
    adjusted = holm(pvals)
    secondary = []
    for i, result in enumerate(secondary_results):
        secondary.append((result, adjusted[i]))
    guard_triggered = (not math.isnan(guard.t_p)) and guard.t_p < ALPHA and guard.mean < 0
    return ConfirmatoryReport(
        primary=primary,
        primary_decision=decide(primary),
        guard=guard,
        guard_triggered=guard_triggered,
        secondary=secondary,
    )
