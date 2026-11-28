"""How much reward would answer-aware deduplication recover in the static regime? (offline, exploratory)

The question: given a unit's deployed top-20 strings, how much better is choosing K = 5 of them
while knowing which validation answers each string hits? The real game reveals the
autocorrected answer of every guess, so a string's validation answer ids are legitimate
black-box feedback. Here the ids are opaque and salted per environment. Every reranked
candidate was scored on the SAME validation contexts (``generators/loop.py``), so collisions
between candidates can be seen.

Selection rules for K picks out of the deployed top-20. All use validation information only.
- ``baseline``: the first K in deployed order. This is exactly the static runner.
- ``valsum``: greedy by summed validation reward, without deduplication. It is a control that
  isolates the effect of re-ranking alone.
- ``aware``: the same greedy, except that a context counts a string's reward only if its
  answer id is not already covered by an earlier pick in that context. It never generates a
  string from an answer. It only chooses which pool string to submit, like the sanctioned
  ``sysid_dedup`` pattern.
- ``oracle``: the analysis-only upper bound from the test truth. It is the sum of the top-K
  distinct answers' rewards among the 20, since each string hits at most one answer.

**Test evaluation.** The static runner submits the same 20 strings in order to every test
question, and the truth table gives each one's canonical answer and reward. A chosen set
scores the sum over its distinct accepted canonical answers. Order is irrelevant under static
submission, apart from duplicate crediting, which this rule handles.

**Validity check.** ``baseline`` must reproduce the runner's K = 5 episode_score exactly on
every test question. The mismatch count is recorded in the summary.

Usage: python scripts/answer_aware_selection.py <run_dir> <label>
Output: results/answer_aware/<label>_{units,summary}.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

OUT = Path("results/answer_aware")
K = 5
RULES = ("baseline", "valsum", "aware", "oracle")


def greedy(order: list[str], val: dict[str, list[tuple[str, bool, str | None, float]]], k: int, dedup: bool) -> list[str]:
    """Greedy pick of k strings from ``order`` by validation gain; ties go to the earlier string."""
    covered: dict[str, set[str]] = {}
    chosen: list[str] = []
    remaining = list(order)
    while len(chosen) < k and remaining:
        best = None
        best_gain = -1.0
        for s in remaining:
            gain = 0.0
            for context, accepted, answer_id, reward in val.get(s, []):
                if not accepted or answer_id is None:
                    continue
                if dedup and answer_id in covered.get(context, set()):
                    continue
                gain += reward
            if gain > best_gain:
                best = s
                best_gain = gain
        chosen.append(best)
        remaining.remove(best)
        for context, accepted, answer_id, _reward in val.get(best, []):
            if accepted and answer_id is not None:
                covered.setdefault(context, set()).add(answer_id)
    return chosen


def set_score(strings: list[str], outcome: dict[str, tuple[str | None, float]]) -> float:
    seen: set[str] = set()
    total = 0.0
    for s in strings:
        canonical, reward = outcome[s]
        if canonical is None or canonical in seen:
            continue
        seen.add(canonical)
        total += reward
    return total


def oracle_score(outcome: dict[str, tuple[str | None, float]], k: int) -> float:
    best: dict[str, float] = {}
    for canonical, reward in outcome.values():
        if canonical is None:
            continue
        if reward > best.get(canonical, -1.0):
            best[canonical] = reward
    values = sorted(best.values(), reverse=True)
    return float(sum(values[:k]))


def describe(values: list[float]) -> dict[str, float | int | None]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {
        "clusters": n,
        "effect": round(mean, 12),
        "sd": round(sd, 12),
        "t_p": round(float(stats.ttest_1samp(values, 0.0).pvalue), 12) if sd > 0 else None,
        "clusters_positive": sum(1 for v in values if v > 0),
    }


def main() -> None:
    run = Path(sys.argv[1])
    label = sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    obs = pl.scan_parquet(run / "raw" / "observations.parquet").filter(pl.col("phase").is_in(["rerank", "test"]))
    obs = obs.select(["observation_id", "unit_id", "env_id", "question_id", "phase", "query_index", "input_string", "accepted", "answer_id", "reward"]).collect()
    truth = pl.scan_parquet(run / "raw" / "truth.parquet").select(["observation_id", "canonical_id", "raw_reward"]).collect()
    test = obs.filter(pl.col("phase") == "test").join(truth, on="observation_id", how="left").sort(["unit_id", "env_id", "question_id", "query_index"])
    rerank = obs.filter(pl.col("phase") == "rerank").sort(["unit_id", "input_string", "env_id", "question_id"])
    episodes = pl.read_csv(run / "episodes.csv", infer_schema_length=20000).filter(pl.col("K") == K)
    unit_meta: dict[str, dict] = {}
    for row in episodes.select(["unit_id", "variant", "method", "partition", "D", "discovery_seed"]).unique().iter_rows(named=True):
        unit_meta[row["unit_id"]] = row
    runner_k5: dict[tuple[str, str, str], float] = {}
    for row in episodes.select(["unit_id", "env_id", "question_id", "episode_score"]).iter_rows(named=True):
        runner_k5[(row["unit_id"], row["env_id"], row["question_id"])] = float(row["episode_score"])

    val_by_unit: dict[str, dict[str, list[tuple[str, bool, str | None, float]]]] = {}
    for row in rerank.iter_rows(named=True):
        unit = val_by_unit.setdefault(row["unit_id"], {})
        context = f"{row['env_id']}/{row['question_id']}"
        if row["reward"] is None:
            continue  # masked rewards are skipped, never imputed (CLAUDE.md; review E2 6.3)
        unit.setdefault(row["input_string"], []).append((context, bool(row["accepted"]), row["answer_id"], float(row["reward"])))

    questions: dict[str, dict[tuple[str, str], list[tuple[str, str | None, float]]]] = {}
    for row in test.iter_rows(named=True):
        q = questions.setdefault(row["unit_id"], {})
        canonical = row["canonical_id"] if row["accepted"] else None
        reward = 0.0 if row["raw_reward"] is None else float(row["raw_reward"])
        q.setdefault((row["env_id"], row["question_id"]), []).append((row["input_string"], canonical, reward))

    unit_rows = []
    mismatches = 0
    checked = 0
    for unit_id in sorted(questions):
        meta = unit_meta[unit_id]
        per_question = questions[unit_id]
        first = per_question[sorted(per_question)[0]]
        order = []
        for s, _c, _r in first:
            order.append(s)
        val = val_by_unit.get(unit_id, {})
        picks = {
            "baseline": order[:K],
            "valsum": greedy(order, val, K, dedup=False),
            "aware": greedy(order, val, K, dedup=True),
        }
        totals = {rule: 0.0 for rule in RULES}
        n_q = 0
        for key in sorted(per_question):
            outcome: dict[str, tuple[str | None, float]] = {}
            for s, canonical, reward in per_question[key]:
                outcome[s] = (canonical, reward)
            for rule in ("baseline", "valsum", "aware"):
                totals[rule] += set_score(picks[rule], outcome)
            totals["oracle"] += oracle_score(outcome, K)
            baseline = set_score(picks["baseline"], outcome)
            checked += 1
            if abs(baseline - runner_k5[(unit_id, key[0], key[1])]) > 1e-9:
                mismatches += 1
            n_q += 1
        coverage = 0
        for s in order:
            if s in val:
                coverage += 1
        unit_rows.append({
            "unit_id": unit_id,
            "variant": meta["variant"],
            "method": meta["method"],
            "D": int(meta["D"]),
            "partition": int(meta["partition"]),
            "discovery_seed": int(meta["discovery_seed"]),
            "deployed_with_val_records": coverage,
            "aware_changed_picks": int(sorted(picks["aware"]) != sorted(picks["baseline"])),
            **{f"score_{rule}": totals[rule] / n_q for rule in RULES},
        })
    units = pl.DataFrame(unit_rows)
    units.with_columns(pl.col(pl.Float64).round(12)).write_csv(OUT / f"{label}_units.csv")

    summary = []
    for (variant, method, budget), group in units.sort(["variant", "method", "D", "partition", "discovery_seed"]).group_by(["variant", "method", "D"], maintain_order=True):
        per_partition = group.group_by("partition", maintain_order=True).agg(
            pl.col("score_baseline").mean(), pl.col("score_valsum").mean(), pl.col("score_aware").mean(), pl.col("score_oracle").mean()
        ).sort("partition")
        base_level = per_partition["score_baseline"].mean()
        for name, a, b in (("aware - baseline", "score_aware", "score_baseline"), ("valsum - baseline", "score_valsum", "score_baseline"), ("aware - valsum", "score_aware", "score_valsum"), ("oracle - baseline", "score_oracle", "score_baseline")):
            diffs = (per_partition[a] - per_partition[b]).to_list()
            summary.append({"variant": variant, "method": method, "D": budget, "contrast": name, "baseline_level": round(float(base_level), 12), **describe(diffs)})
        summary.append({"variant": variant, "method": method, "D": budget, "contrast": "share of units where aware changed the picks", "baseline_level": None, "clusters": group.height, "effect": round(float(group["aware_changed_picks"].mean()), 12), "sd": None, "t_p": None, "clusters_positive": None})
    out = pl.DataFrame(summary).with_columns(pl.lit(checked).alias("baseline_questions_checked"), pl.lit(mismatches).alias("baseline_mismatches"))
    out.write_csv(OUT / f"{label}_summary.csv")
    with pl.Config(tbl_rows=80, tbl_width_chars=200, fmt_str_lengths=50):
        print(out.select(["variant", "method", "D", "contrast", "baseline_level", "effect", "t_p", "clusters_positive"]))
    print(f"baseline reproduction: {checked} test questions checked, {mismatches} mismatches")


if __name__ == "__main__":
    main()
