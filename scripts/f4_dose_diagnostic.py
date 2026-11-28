"""Evaluator-side diagnostic: why does planting LOWER acceptance in the redesigned f4?

This reads synthetic world internals (``Lexicon.hidden``). It is environment-design analysis,
never agent input. The hypothesis under test: the planted morphemes are sampled letter by letter
from unigram frequencies, so they carry un-English letter PAIRS. That makes planted members
harder to hit for strings drawn from an English letter prior.

The test:
1. Fit an add-one letter-bigram model, with start and end states, to the canonical strings of
   the v2 DEV pool only. The sealed confirmatory pool is never read (review E2 3.2).
2. Score every member of 20 worlds at p_shared 0 and 0.4, with both the redesigned-f4 options
   (``dose_mode=replace``, ``match_lengths``) and the session-1 options (insert), as mean log-probability per transition.
3. Compare planted vs. unplanted members, and p = 0.4 vs. p = 0 overall.

Output: results/pilot_v2/f4_english_likeness.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.core.seeding import derive_seed  # noqa: E402
from baleen.environments.lexicon import load_pooled_lexicon  # noqa: E402
from baleen.environments.synthetic import sample_synthetic_world  # noqa: E402

LEXICON = Path("data/lexicons/oewn_categories_v2.jsonl")
OUT = Path("results/pilot_v2/f4_english_likeness.csv")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
WORLDS = 20
SEED = 424243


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
    # DEV pool only (Agent E2 review 3.2): sealed confirmatory members are never read here.
    dev = load_pooled_lexicon("dev")
    for cid in sorted(dev.categories):
        for member in dev.categories[cid].members:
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


def main() -> None:
    logp = fit_bigram()
    rows = []
    for i in range(WORLDS):
        world_seed = derive_seed(SEED, "f4_diag", i)
        for mode, options in (("redesigned", {"dose_mode": "replace", "match_lengths": True}), ("session1", {})):
            for p_shared in (0.0, 0.4):
                world = sample_synthetic_world(world_seed, p_shared=p_shared, **options)
                flags = world.hidden["has_morpheme"]
                for cid, category in world.categories.items():
                    for j, member in enumerate(category.members):
                        word = member.canonical
                        rows.append({
                            "world_options": mode,
                            "world": i,
                            "p_shared": p_shared,
                            "planted": bool(flags[cid][j]),
                            "length": len(word),
                            "bigram_logp_per_transition": score(word, logp),
                        })
    df = pl.DataFrame(rows)
    summary = df.group_by(["world_options", "p_shared", "planted"], maintain_order=True).agg(
        pl.len().alias("members"),
        pl.col("bigram_logp_per_transition").mean().alias("mean_logp"),
        pl.col("length").mean().alias("mean_length"),
    ).sort(["world_options", "p_shared", "planted"])
    overall = df.group_by(["world_options", "p_shared"], maintain_order=True).agg(
        pl.len().alias("members"),
        pl.col("bigram_logp_per_transition").mean().alias("mean_logp"),
        pl.col("length").mean().alias("mean_length"),
    ).sort(["world_options", "p_shared"]).with_columns(pl.lit(None, dtype=pl.Boolean).alias("planted")).select(summary.columns)
    out = pl.concat([summary, overall]).with_columns(pl.col(pl.Float64).round(12))
    out.write_csv(OUT)
    print(out)


if __name__ == "__main__":
    main()
