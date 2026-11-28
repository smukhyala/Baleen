"""Does search exploit English-like shared structure? (f4 v3 dose pilot; synthetic; exploratory)

Run ``configs/pilot_v2_secondary/f4_v3_dose.yaml`` first. The doses are paired
(``seed_scope: partition``): p_shared 0 and 0.4 share each world's morpheme bank, category split
and instances. So p = 0 is a same-bank chance control.

1. **Scores.** Per partition, the mean episode_score of each method at each dose, at K = 5 and
   K = 20. Reported:
   - each method's dose effect (p 0.4 − p 0), paired by partition;
   - the change in each search-vs-prior gap: (E − random_freq) at 0.4 minus the same gap at 0.

2. **Containment** (evaluator-side). This reads the hidden morpheme bank via ``_hidden_spec``,
   which is analysis only and never reaches an agent. For every unit, take its top-5 deployed
   strings, read from the test-phase observation log as the first five submissions of its first
   test episode. Compute the share that contains a bank morpheme of length >= 3.
   - Exploitation would show up as containment rising with dose, and more for search than for
     random_freq.

Output: results/pilot_v2_secondary/f4_v3_dose_{scores,containment}.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import build_split_environments  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

CFG = Path("configs/pilot_v2_secondary/f4_v3_dose.yaml")
RUN = Path("results/pilot_v2_secondary/f4_v3_dose")
OUT = Path("results/pilot_v2_secondary")
METHODS = ("random_freq", "E_uu", "E_fs")
TOP = 5


def describe(values: list[float]) -> dict[str, float | int]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return {
        "clusters": n,
        "effect": round(mean, 12),
        "sd": round(sd, 12),
        "t_p": round(float(stats.ttest_1samp(values, 0.0).pvalue), 12) if sd > 0 else None,
        "clusters_positive": sum(1 for v in values if v > 0),
    }


def per_partition(frame: pl.DataFrame, value: str) -> dict[tuple[str, str, int], float]:
    ordered = frame.sort(["variant", "method", "partition", value])
    means = ordered.group_by(["variant", "method", "partition"], maintain_order=True).agg(pl.col(value).mean())
    out = {}
    for row in means.iter_rows(named=True):
        out[(row["variant"], row["method"], int(row["partition"]))] = float(row[value])
    return out


def dose_rows(table: dict[tuple[str, str, int], float], low: str, high: str, partitions: list[int], label: str, K: int | None) -> list[dict]:
    rows = []
    for method in METHODS:
        diffs = []
        for p in partitions:
            diffs.append(table[(high, method, p)] - table[(low, method, p)])
        rows.append({"measure": label, "K": K, "quantity": f"{method}: dose effect ({high} - {low})", **describe(diffs)})
    for method in ("E_uu", "E_fs"):
        for variant in (low, high):
            diffs = []
            for p in partitions:
                diffs.append(table[(variant, method, p)] - table[(variant, "random_freq", p)])
            rows.append({"measure": label, "K": K, "quantity": f"{method} - random_freq at {variant}", **describe(diffs)})
        diffs = []
        for p in partitions:
            gap_high = table[(high, method, p)] - table[(high, "random_freq", p)]
            gap_low = table[(low, method, p)] - table[(low, "random_freq", p)]
            diffs.append(gap_high - gap_low)
        rows.append({"measure": label, "K": K, "quantity": f"{method} - random_freq: dose change", **describe(diffs)})
    return rows


def main() -> None:
    load_all()
    cfg = ExperimentConfig.from_yaml(CFG)
    labels = cfg.variant_labels()
    low, high = labels[0], labels[-1]
    episodes = pl.read_csv(RUN / "episodes.csv", infer_schema_length=20000)
    partitions = sorted(episodes["partition"].unique().to_list())
    score_rows = []
    for K in (5, 20):
        table = per_partition(episodes.filter((pl.col("K") == K) & (pl.col("D") == 8000)), "episode_score")
        score_rows.extend(dose_rows(table, low, high, partitions, "episode_score", K))
    scores = pl.DataFrame(score_rows)
    scores.write_csv(OUT / "f4_v3_dose_scores.csv")
    mechanism = (
        episodes.filter(pl.col("D") == 8000)
        .sort(["variant", "method", "K", "unit_id", "env_id", "question_id"])
        .group_by(["variant", "method", "K"], maintain_order=True)
        .agg(
            pl.col("episode_score").mean().alias("score"),
            pl.col("acceptance_rate").mean().alias("acceptance_rate"),
            (pl.col("n_distinct_answers") / pl.col("n_submissions")).mean().alias("distinct_per_submission"),
            pl.col("best_reward").mean().alias("best_reward"),
            pl.col("oracle_upper").mean().alias("oracle_upper"),
        )
        .sort(["K", "method", "variant"])
        .with_columns(pl.col(pl.Float64).round(12))
    )
    mechanism = mechanism.with_columns((pl.col("distinct_per_submission") / pl.col("acceptance_rate")).round(12).alias("distinct_share_of_accepted"))
    mechanism.write_csv(OUT / "f4_v3_dose_mechanism.csv")

    banks: dict[tuple[int, int], list[str]] = {}
    for variant_index in range(len(labels)):
        for p in partitions:
            envs = build_split_environments(cfg, variant_index, p)
            bank = []
            for m in envs.test[0]._hidden_spec()["world"]["morphemes"]:
                if len(m) >= 3:
                    bank.append(m)
            banks[(variant_index, p)] = bank
    shared_bank = True
    for p in partitions:
        if banks[(0, p)] != banks[(len(labels) - 1, p)]:
            shared_bank = False
    obs = (
        pl.scan_parquet(RUN / "raw" / "observations.parquet")
        .filter((pl.col("phase") == "test") & (pl.col("query_index") < TOP))
        .select(["unit_id", "episode_id", "query_index", "input_string"])
        .collect()
        .sort(["unit_id", "episode_id", "query_index"])
    )
    first_episode = obs.group_by("unit_id", maintain_order=True).agg(pl.col("episode_id").first().alias("first"))
    top = obs.join(first_episode, on="unit_id").filter(pl.col("episode_id") == pl.col("first")).sort(["unit_id", "query_index"])
    units = episodes.select(["unit_id", "variant", "variant_index", "method", "partition", "discovery_seed"]).unique().sort("unit_id")
    unit_meta = {}
    for row in units.iter_rows(named=True):
        unit_meta[row["unit_id"]] = row
    contain_rows = []
    for unit_id, group in top.group_by("unit_id", maintain_order=True):
        meta = unit_meta[unit_id[0]]
        bank = banks[(int(meta["variant_index"]), int(meta["partition"]))]
        strings = group["input_string"].to_list()
        hits = 0
        for s in strings:
            for m in bank:
                if m in s:
                    hits += 1
                    break
        contain_rows.append({
            "variant": meta["variant"],
            "method": meta["method"],
            "partition": int(meta["partition"]),
            "discovery_seed": int(meta["discovery_seed"]),
            "share_containing_morpheme": hits / max(len(strings), 1),
        })
    contain = pl.DataFrame(contain_rows)
    table = per_partition(contain, "share_containing_morpheme")
    contain_summary = pl.DataFrame(dose_rows(table, low, high, partitions, f"top{TOP} morpheme containment", None))
    level_rows = []
    for variant in (low, high):
        for method in METHODS:
            values = []
            for p in partitions:
                values.append(table[(variant, method, p)])
            level_rows.append({"measure": f"top{TOP} morpheme containment", "K": None, "quantity": f"{method} level at {variant}", **describe(values)})
    contain_out = pl.concat([pl.DataFrame(level_rows), contain_summary], how="diagonal")
    contain_out = contain_out.with_columns(pl.lit(shared_bank).alias("bank_shared_across_doses"))
    contain_out.write_csv(OUT / "f4_v3_dose_containment.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, fmt_str_lengths=50):
        print(scores)
        print(contain_out)


if __name__ == "__main__":
    main()
