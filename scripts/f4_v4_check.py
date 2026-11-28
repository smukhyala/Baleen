"""Evaluator-side environment-design check for f4 v4 (``junction="conditioned"``).

A copy of ``scripts/f4_v3_check.py`` (not edited there) with the comparison axis changed from
``morpheme_source`` to ``junction``: every world here uses ``dose_mode=replace``,
``match_lengths=true`` and ``morpheme_source=bigram``; ``junction`` is ``none`` (the f4 v3
world) or ``conditioned`` (the two flank letters of the morpheme window are Gibbs-resampled
from the category chain given their neighbours; ``environments/synthetic.py``). Question: does
the planted dose now vary only shared structure? Wanted: English-likeness and baseline
acceptance flat across doses within noise, while the planted structure stays exploitable.

Additions to the v3 measurements: ``planted_junction`` transitions are split into
``planted_junction_letter`` (flank letter <-> morpheme edge, the ones the option resamples)
and ``planted_junction_boundary`` (START -> morpheme or morpheme -> END, which no flank letter
can fix); coupling diagnostics against the same world at ``p_shared = 0``:
``unplanted_same_as_p0`` (share of unplanted members with the identical word) and
``planted_local_change`` (share of planted members that differ from their p = 0 word only
inside the window and its two flank positions).

This reads hidden world internals (``Lexicon.hidden``, ``_resolve``, ``_hidden_spec``). It is
environment-design analysis and never agent input. Synthetic data only; nothing here says
anything about the real game.

Design (seeds 880441/880442 fixed before the first run; new and unused elsewhere; every stream
is ``baleen.core.seeding``):

- Worlds, splits and environment instances come from the runner's own
  ``build_split_environments`` with ``seed_scope: partition``, as in
  ``configs/pilot_v2_secondary/f4_redesigned.yaml``: world ``w`` is shared across the three
  doses AND across ``junction`` (``none`` is the f4 v3 world, kept as the before/after
  comparison). So every dose and junction comparison is paired by world. At ``p_shared = 0``
  the two junction variants are identical (nothing is planted).
- (a) English-likeness: the scoring approach of ``scripts/f4_dose_diagnostic.py`` (add-one
  letter bigram with start and end, mean log-probability per transition), copied, but fitted
  to the natural v2 lexicon's DEV pool only (``load_pooled_lexicon("dev")``): no sealed
  confirmatory category is used.
  Every member of the world is scored; planted vs. unplanted vs. all. Also the morphemes'
  internal letter pairs (``morpheme_pair_logp``, no start or end), and the planted members'
  transitions split into inside the morpheme window, the two splice junctions, and outside
  (``transition_logp_*``, pooled per world), to locate any remaining gap.
- (b) Acceptance on the 10 train environments of each world: ``QUERIES_PER_ENV`` queries per
  environment and probe, each a probe string sent to a uniformly drawn question of the
  environment, judged by the hidden matcher (as ``baleen.environments.calibration``). Probes:
  ``uniform`` and ``freq_weighted`` (the registered generators, length 3-8), plus
  ``english_bigram``: strings from the dev-pool letter bigram (start row, then letter rows,
  END removed, length uniform 3-8), a stand-in for an English-prior proposer. The same strings
  and questions are used at every dose and source (common random numbers).
- (c) Oracle value: every planted morpheme submitted to every question of the 10 train
  environments; mean raw reward per (string, question), rejections scoring 0, as in
  ``scripts/f4_planted_reference.py``. Compared with ``RANDOM_PER_MORPHEME`` length-matched
  strings per morpheme, with uniform letters and with ``freq_weighted`` letters. Reported for
  all morphemes and for those of length >= 3.
- (d) Near-duplicate exclusion: the share of test-category members dropped by the runner's
  split (``near_duplicate_against: [train, val]``, as in the pilot config), and against train
  only (as in the ``synthetic.py`` docstring table).

Statistics: one value per world; mean, standard error over worlds, and the paired
difference to ``p_shared = 0`` with a t 95% interval (df = worlds - 1).

Output: ``results/f4_v4_check/{per_world,summary,check_table}.csv`` and ``manifest.json``.
Run: ``.venv/bin/python scripts/f4_v4_check.py``
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.core.seeding import derive_seed, make_rng  # noqa: E402
from baleen.data.splits import component_category_split  # noqa: E402
from baleen.environments.lexicon import load_pooled_lexicon  # noqa: E402
from baleen.environments.synthetic import sample_synthetic_world  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import build_split_environments, default_repo_root, git_state  # noqa: E402
from baleen.generators.random import FreqWeightedGenerator, UniformGenerator, letter_probabilities  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

OUT = Path("results/f4_v4_check")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
ROOT_SEED = 880441
TEST_SEED = 880442
PARTITIONS = 20
DOSES: tuple[float, ...] = (0.0, 0.15, 0.4)
SOURCES: tuple[str, ...] = ("none", "conditioned")  # the junction variants
N_TRAIN_ENVS = 10
QUERIES_PER_ENV = 4000
RANDOM_PER_MORPHEME = 10
PROBE_MIN_LEN = 3
PROBE_MAX_LEN = 8
N_WORKERS = 3  # plus the parent: at most 4 processes
SHARED_SEED_KEY = "shared-across-variants"  # runner.seed_key under seed_scope: partition
WORLD_OPTIONS: dict[str, Any] = {"dose_mode": "replace", "match_lengths": True, "morpheme_source": "bigram"}
# The f4_latent family defaults that sample_synthetic_world must reproduce.
N_CATEGORIES = 40
RHO = 0.5
MEMBERS_RANGE = (60, 160)


# ---------------------------------------------------------------- (a) English-likeness model
# Copied from scripts/f4_dose_diagnostic.py (not edited there), fitted to the dev pool only.


def letters_only(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch in ALPHABET:
            out.append(ch)
    return "".join(out)


def fit_bigram() -> dict[str, dict[str, float]]:
    states = ["^", *ALPHABET]
    targets = [*ALPHABET, "$"]
    counts: dict[str, dict[str, float]] = {}
    for s in states:
        counts[s] = {}
        for t in targets:
            counts[s][t] = 1.0
    lexicon = load_pooled_lexicon("dev")
    for cid in sorted(lexicon.categories):
        for member in lexicon.categories[cid].members:
            word = letters_only(member.canonical)
            if not word:
                continue
            prev = "^"
            for ch in word:
                counts[prev][ch] += 1.0
                prev = ch
            counts[prev]["$"] += 1.0
    logp: dict[str, dict[str, float]] = {}
    for s in states:
        total = sum(counts[s].values())
        logp[s] = {}
        for t in targets:
            logp[s][t] = math.log(counts[s][t] / total)
    return logp


def score(word: str, logp: dict[str, dict[str, float]]) -> float:
    prev = "^"
    total = 0.0
    n = 0
    for ch in word:
        total += logp[prev][ch]
        prev = ch
        n += 1
    total += logp[prev]["$"]
    return total / (n + 1)


def junction_decomposition(world: Any, logp: dict[str, dict[str, float]]) -> dict[str, list[float]]:
    """Per-transition log-probabilities (start and end included), pooled by transition class.

    ``unplanted``: every transition of an unplanted member. For a planted member the morpheme
    window is located with ``str.find`` (its first occurrence; in replace mode an earlier chance
    copy is rare) and each transition is ``planted_inside`` (both letters in the window),
    ``planted_junction`` (entering or leaving the window, START and END included) or
    ``planted_outside``.
    """
    out: dict[str, list[float]] = {
        "unplanted": [],
        "planted_inside": [],
        "planted_junction": [],
        "planted_junction_letter": [],
        "planted_junction_boundary": [],
        "planted_outside": [],
    }
    for cid in sorted(world.categories):
        planted = world.hidden["planted"][cid]
        for j, member in enumerate(world.categories[cid].members):
            word = member.canonical
            states = ["^", *word]
            targets = [*word, "$"]
            morpheme = planted[j]
            start = word.find(morpheme) if morpheme else -1
            stop = start + len(morpheme)
            for k in range(len(targets)):
                value = logp[states[k]][targets[k]]
                if not morpheme:
                    out["unplanted"].append(value)
                elif start < k < stop:
                    out["planted_inside"].append(value)
                elif k == start or k == stop:
                    out["planted_junction"].append(value)
                    if (k == 0) or (k == len(word)):
                        out["planted_junction_boundary"].append(value)
                    else:
                        out["planted_junction_letter"].append(value)
                else:
                    out["planted_outside"].append(value)
    return out


def pair_score(morpheme: str, logp: dict[str, dict[str, float]]) -> float:
    """Mean log-probability of the internal letter pairs of an infix (no start, no end)."""
    total = 0.0
    for k in range(len(morpheme) - 1):
        total += logp[morpheme[k]][morpheme[k + 1]]
    return total / max(len(morpheme) - 1, 1)


# ---------------------------------------------------------------- probes


class EnglishBigramProbe:
    """Strings from the dev-pool letter bigram: start row, then letter rows, END removed."""

    def __init__(self, logp: dict[str, dict[str, float]]) -> None:
        rows = []
        for state in ["^", *ALPHABET]:
            row = []
            for ch in ALPHABET:
                row.append(math.exp(logp[state][ch]))
            values = np.array(row, dtype=np.float64)
            rows.append(np.cumsum(values / values.sum()))
        self.cdf = np.vstack(rows)  # row 0 = start, row 1 + i = after letter i

    def strings(self, n: int, rng: np.random.Generator) -> list[str]:
        lengths = rng.integers(PROBE_MIN_LEN, PROBE_MAX_LEN + 1, size=n)
        uniforms = rng.random((n, PROBE_MAX_LEN))
        out = []
        for i in range(n):
            letters = []
            state = 0
            for k in range(int(lengths[i])):
                index = int(np.searchsorted(self.cdf[state], uniforms[i, k], side="right"))
                if index > 25:
                    index = 25
                letters.append(ALPHABET[index])
                state = 1 + index
            out.append("".join(letters))
        return out


class GeneratorProbe:
    def __init__(self, generator: Any) -> None:
        self.generator = generator

    def strings(self, n: int, rng: np.random.Generator) -> list[str]:
        out = []
        for candidate in self.generator.propose(n, rng):
            out.append(candidate.string)
        return out


def length_matched(morpheme: str, rng: np.random.Generator, probs: np.ndarray | None) -> str:
    letters = []
    for _ in range(len(morpheme)):
        if probs is None:
            letters.append(ALPHABET[int(rng.integers(0, 26))])
        else:
            letters.append(ALPHABET[int(rng.choice(26, p=probs))])
    return "".join(letters)


# ---------------------------------------------------------------- per-world measurement


def make_config(source: str) -> ExperimentConfig:
    grid = []
    for p in DOSES:
        grid.append({"p_shared": p})
    params = dict(WORLD_OPTIONS)
    params["junction"] = source
    return ExperimentConfig.model_validate(
        {
            "name": f"f4_v4_check_{source}",
            "root_seed": ROOT_SEED,
            "test_seed": TEST_SEED,
            "family": {"name": "f4_latent", "params": params},
            "family_grid": grid,
            "seed_scope": "partition",
            "partitions": PARTITIONS,
            "n_envs": {"train": N_TRAIN_ENVS, "val": 1, "test": 1},
            "near_duplicate_against": ["train", "val"],
            "discovery": {
                "methods": [{"name": "random_search", "params": {"generator": {"name": "freq_weighted", "params": {}}}}],
                "budgets": [1],
                "seeds": 1,
            },
            "regime": "static",
            "K": [5],
        }
    )


def reward_of(env: Any, question_id: str, text: str) -> float | None:
    truth = env._resolve(question_id, text)
    if truth is None:
        return None
    return float(truth.raw_reward)


def mean_reward_per_question(strings: list[str], envs: list[Any]) -> tuple[float, float]:
    """(mean raw reward per (string, question), acceptance rate) over the environments."""
    total = 0.0
    accepted = 0
    count = 0
    for env in envs:
        for context in env.contexts():
            for text in strings:
                reward = reward_of(env, context.question_id, text)
                count += 1
                if reward is not None:
                    total += reward
                    accepted += 1
    if count == 0:
        return float("nan"), float("nan")
    return total / count, accepted / count


def dropped_share(split: Any, universe: dict[str, frozenset[str]]) -> float:
    members = 0
    dropped = 0
    for cid in split.categories("test"):
        members += len(universe[cid])
        dropped += len(split.dropped_test_members.get(cid, []))
    return dropped / members


def coupling(world: Any, p0_world: Any) -> tuple[int, int, int, int]:
    """(unplanted identical to p = 0, planted changed only in window +- 1, n unplanted, n planted)."""
    same = 0
    local = 0
    n_unplanted = 0
    n_planted = 0
    for cid in sorted(world.categories):
        planted = world.hidden["planted"][cid]
        members = world.categories[cid].members
        before = p0_world.categories[cid].members
        for j in range(len(members)):
            word = members[j].canonical
            old = before[j].canonical
            morpheme = planted[j]
            if not morpheme:
                n_unplanted += 1
                if word == old:
                    same += 1
                continue
            n_planted += 1
            if len(word) != len(old):
                continue
            changed = []
            for k in range(len(word)):
                if word[k] != old[k]:
                    changed.append(k)
            ok = False
            start = 0
            while start + len(morpheme) <= len(word):  # any window holding the morpheme
                if word[start : start + len(morpheme)] == morpheme:
                    inside = True
                    for k in changed:
                        if k < start - 1 or k > start + len(morpheme):
                            inside = False
                    if inside:
                        ok = True
                start += 1
            if ok:
                local += 1
    return same, local, n_unplanted, n_planted


def measure(task: tuple[int, str]) -> list[dict[str, Any]]:
    partition, source = task
    load_all()
    cfg = make_config(source)
    logp = fit_bigram()
    probes: dict[str, Any] = {
        "uniform": GeneratorProbe(UniformGenerator(min_len=PROBE_MIN_LEN, max_len=PROBE_MAX_LEN)),
        "freq_weighted": GeneratorProbe(FreqWeightedGenerator(min_len=PROBE_MIN_LEN, max_len=PROBE_MAX_LEN)),
        "english_bigram": EnglishBigramProbe(logp),
    }
    freq = letter_probabilities()
    rows: list[dict[str, Any]] = []

    def emit(p: float, metric: str, value: float) -> None:
        rows.append({"partition": partition, "junction": source, "p_shared": p, "metric": metric, "value": float(value)})

    p0_world: Any = None
    for variant_index, p in enumerate(DOSES):
        envs = build_split_environments(cfg, variant_index, partition)
        world = sample_synthetic_world(
            envs.world_seed,
            n_categories=N_CATEGORIES,
            p_shared=p,
            rho=RHO,
            members_range=MEMBERS_RANGE,
            junction=source,
            **WORLD_OPTIONS,
        )
        if p == 0.0:
            p0_world = world
        bank = list(world.hidden["morphemes"])
        if bank != list(envs.train[0]._hidden_spec()["world"]["morphemes"]):
            raise RuntimeError("world rebuilt here differs from the family's world")

        # (a) English-likeness of planted vs. unplanted members, and of the morphemes.
        planted_scores = []
        unplanted_scores = []
        lengths = []
        for cid in sorted(world.categories):
            flags = world.hidden["has_morpheme"][cid]
            for j, member in enumerate(world.categories[cid].members):
                value = score(member.canonical, logp)
                lengths.append(len(member.canonical))
                if flags[j]:
                    planted_scores.append(value)
                else:
                    unplanted_scores.append(value)
        all_scores = planted_scores + unplanted_scores
        transitions = junction_decomposition(world, logp)
        for name in sorted(transitions):
            if transitions[name]:
                emit(p, f"transition_logp_{name}", float(np.mean(transitions[name])))
        emit(p, "logp_all", float(np.mean(all_scores)))
        emit(p, "logp_unplanted", float(np.mean(unplanted_scores)))
        if planted_scores:
            emit(p, "logp_planted", float(np.mean(planted_scores)))
        emit(p, "planted_share", len(planted_scores) / len(all_scores))
        emit(p, "mean_length", float(np.mean(lengths)))
        pair_scores = []
        for morpheme in bank:
            pair_scores.append(pair_score(morpheme, logp))
        emit(p, "morpheme_pair_logp", float(np.mean(pair_scores)))
        same, local, n_unplanted, n_planted = coupling(world, p0_world)
        if n_unplanted:
            emit(p, "unplanted_same_as_p0", same / n_unplanted)
        if n_planted:
            emit(p, "planted_local_change", local / n_planted)

        # (b) Baseline acceptance on train environments (common random numbers across doses).
        for probe_name in sorted(probes):
            accepted = 0
            reward_sum = 0.0
            queries = 0
            for e, env in enumerate(envs.train):
                rng = make_rng(ROOT_SEED, "f4_v4_check", "acceptance", probe_name, partition, e)
                strings = probes[probe_name].strings(QUERIES_PER_ENV, rng)
                contexts = env.contexts()
                picks = rng.integers(0, len(contexts), size=QUERIES_PER_ENV)
                for q in range(QUERIES_PER_ENV):
                    reward = reward_of(env, contexts[int(picks[q])].question_id, strings[q])
                    queries += 1
                    if reward is not None:
                        accepted += 1
                        reward_sum += reward
            emit(p, f"accept_{probe_name}", accepted / queries)
            emit(p, f"reward_per_query_{probe_name}", reward_sum / queries)

        # (c) Oracle value of the planted morphemes vs. length-matched random strings.
        rng = make_rng(ROOT_SEED, "f4_v4_check", "oracle_random", partition)
        for subset_name in ("all", "len3plus"):
            chosen = []
            for morpheme in bank:
                if subset_name == "all" or len(morpheme) >= 3:
                    chosen.append(morpheme)
            uniform_strings = []
            freq_strings = []
            for morpheme in chosen:
                for _ in range(RANDOM_PER_MORPHEME):
                    uniform_strings.append(length_matched(morpheme, rng, None))
                    freq_strings.append(length_matched(morpheme, rng, freq))
            value, rate = mean_reward_per_question(chosen, envs.train)
            emit(p, f"oracle_{subset_name}_morpheme_reward", value)
            emit(p, f"oracle_{subset_name}_morpheme_accept", rate)
            value, rate = mean_reward_per_question(uniform_strings, envs.train)
            emit(p, f"oracle_{subset_name}_random_uniform_reward", value)
            value, rate = mean_reward_per_question(freq_strings, envs.train)
            emit(p, f"oracle_{subset_name}_random_freq_reward", value)

        # (d) Near-duplicate exclusion of test-category members.
        family_universe: dict[str, frozenset[str]] = {}
        for cid in sorted(world.categories):
            family_universe[cid] = world.surfaces(cid)
        emit(p, "excluded_share_train_val", dropped_share(envs.split, family_universe))
        train_only = component_category_split(
            family_universe,
            cfg.split_fractions,
            seed=derive_seed(ROOT_SEED, "split", SHARED_SEED_KEY, partition),
            against=("train",),
        )
        if train_only.assignment != envs.split.assignment:
            raise RuntimeError("train-only split assignment differs from the runner's")
        emit(p, "excluded_share_train", dropped_share(train_only, family_universe))
    return rows


# ---------------------------------------------------------------- summary


def summarize(per_world: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for source in SOURCES:
        metrics = sorted(per_world.filter(pl.col("junction") == source)["metric"].unique().to_list())
        for metric in metrics:
            sub = per_world.filter((pl.col("junction") == source) & (pl.col("metric") == metric))
            base: dict[int, float] = {}
            for row in sub.filter(pl.col("p_shared") == 0.0).iter_rows(named=True):
                base[int(row["partition"])] = float(row["value"])
            for p in DOSES:
                values: dict[int, float] = {}
                for row in sub.filter(pl.col("p_shared") == p).iter_rows(named=True):
                    values[int(row["partition"])] = float(row["value"])
                if not values:
                    continue
                keys = sorted(values)
                ordered = []
                for k in keys:
                    ordered.append(values[k])
                array = np.array(ordered, dtype=np.float64)
                n = len(array)
                record: dict[str, Any] = {
                    "junction": source,
                    "metric": metric,
                    "p_shared": p,
                    "n_worlds": n,
                    "mean": float(array.mean()),
                    "se": float(array.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
                    "diff_vs_p0": None,
                    "diff_se": None,
                    "diff_ci_lo": None,
                    "diff_ci_hi": None,
                }
                paired = []
                for k in keys:
                    if k in base:
                        paired.append(values[k] - base[k])
                if p != 0.0 and len(paired) > 1:
                    diffs = np.array(paired, dtype=np.float64)
                    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
                    t = float(stats.t.ppf(0.975, len(diffs) - 1))
                    record["diff_vs_p0"] = float(diffs.mean())
                    record["diff_se"] = se
                    record["diff_ci_lo"] = float(diffs.mean()) - t * se
                    record["diff_ci_hi"] = float(diffs.mean()) + t * se
                rows.append(record)
    return pl.DataFrame(rows, infer_schema_length=None)


CHECK_METRICS: tuple[str, ...] = (
    "logp_all",
    "logp_unplanted",
    "logp_planted",
    "morpheme_pair_logp",
    "transition_logp_unplanted",
    "transition_logp_planted_inside",
    "transition_logp_planted_junction",
    "transition_logp_planted_junction_letter",
    "transition_logp_planted_junction_boundary",
    "transition_logp_planted_outside",
    "planted_share",
    "unplanted_same_as_p0",
    "planted_local_change",
    "accept_uniform",
    "accept_freq_weighted",
    "accept_english_bigram",
    "oracle_len3plus_morpheme_reward",
    "oracle_len3plus_random_uniform_reward",
    "oracle_len3plus_random_freq_reward",
    "oracle_all_morpheme_reward",
    "oracle_all_random_freq_reward",
    "excluded_share_train_val",
    "excluded_share_train",
)


def check_table(summary: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for metric in CHECK_METRICS:
        record: dict[str, Any] = {"metric": metric}
        for source in SOURCES:
            for p in DOSES:
                sub = summary.filter(
                    (pl.col("junction") == source) & (pl.col("metric") == metric) & (pl.col("p_shared") == p)
                )
                tag = f"{source}_p{p}"
                if sub.height == 0:
                    record[tag] = None
                    record[f"{tag}_diff_ci"] = None
                    continue
                row = sub.row(0, named=True)
                record[tag] = round(float(row["mean"]), 4)
                if row["diff_vs_p0"] is None:
                    record[f"{tag}_diff_ci"] = None
                else:
                    record[f"{tag}_diff_ci"] = (
                        f"{row['diff_vs_p0']:+.4f} [{row['diff_ci_lo']:+.4f}, {row['diff_ci_hi']:+.4f}]"
                    )
        rows.append(record)
    table = pl.DataFrame(rows, infer_schema_length=None)
    keep = ["metric"]
    for source in SOURCES:
        for p in DOSES:
            keep.append(f"{source}_p{p}")
            if p != 0.0:
                keep.append(f"{source}_p{p}_diff_ci")
    return table.select(keep)


def main() -> None:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for partition in range(PARTITIONS):
        for source in SOURCES:
            tasks.append((partition, source))
    context = multiprocessing.get_context("spawn")
    with context.Pool(N_WORKERS) as pool:
        results = pool.map(measure, tasks, chunksize=1)
    rows = []
    for result in results:
        for row in result:
            rows.append(row)
    per_world = pl.DataFrame(rows).sort(["junction", "metric", "p_shared", "partition"])
    per_world.with_columns(pl.col("value").round(12)).write_csv(OUT / "per_world.csv")
    summary = summarize(per_world)
    summary.with_columns(pl.col(pl.Float64).round(12)).write_csv(OUT / "summary.csv")
    table = check_table(summary)
    table.write_csv(OUT / "check_table.csv")
    state = git_state(default_repo_root())
    manifest = {
        "script": "scripts/f4_v4_check.py",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "root_seed": ROOT_SEED,
        "test_seed": TEST_SEED,
        "partitions": PARTITIONS,
        "doses": list(DOSES),
        "junctions": list(SOURCES),
        "world_options": WORLD_OPTIONS,
        "n_train_envs": N_TRAIN_ENVS,
        "queries_per_env": QUERIES_PER_ENV,
        "random_per_morpheme": RANDOM_PER_MORPHEME,
        "english_model": "add-one letter bigram on the canonicals of load_pooled_lexicon('dev'); no confirmatory category is used",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with pl.Config(tbl_cols=20, tbl_width_chars=260, tbl_rows=40, fmt_str_lengths=40):
        print(table)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--time-one":  # timing probe: one task, nothing written
        t0 = time.time()
        measure((0, "conditioned"))
        print(f"one task {time.time() - t0:.1f}s")
    else:
        main()
