"""Does the online answer-aware deployment rule reproduce the offline counterfactual exactly?

The original ``size_matched_r0`` run uses deployment order. ``size_matched_r0_aware`` uses
``deployment_rule: answer_aware`` with identical seeds, so discovery is identical.
``scripts/answer_aware_selection.py`` computes, offline, the K = 5 score the answer-aware rule
would have obtained on the original run. Checks:
1. Per unit, the online K = 5 mean episode score equals the offline ``score_aware``.
2. The online K = 20 episode scores equal the original run's K = 20 scores, per question.
   Reordering inside the top 20 does not change the submitted set.
3. The online K = 5 gain over the original, per partition, compared with the offline estimate.

Output: results/answer_aware/online_check.csv

Usage: python scripts/answer_aware_online_check.py
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

ORIGINAL = Path("results/pilot_v2/size_matched_r0")
ONLINE = Path("results/pilot_v2_radius/size_matched_r0_aware")
OUT = Path("results/answer_aware")


def main() -> None:
    subprocess.run([sys.executable, "scripts/answer_aware_selection.py", str(ORIGINAL), "size_matched_r0"], check=True, capture_output=True)
    offline = pl.read_csv(OUT / "size_matched_r0_units.csv").select(["unit_id", "score_aware", "score_baseline"])
    online = pl.read_csv(ONLINE / "episodes.csv", infer_schema_length=20000)
    original = pl.read_csv(ORIGINAL / "episodes.csv", infer_schema_length=20000)
    online_k5 = online.filter(pl.col("K") == 5).sort(["unit_id", "env_id", "question_id"]).group_by("unit_id", maintain_order=True).agg(pl.col("episode_score").mean().alias("online_k5"))
    joined = offline.join(online_k5, on="unit_id", how="inner")
    k5_mismatch = joined.filter((pl.col("online_k5") - pl.col("score_aware")).abs() > 1e-9).height
    keys = ["unit_id", "env_id", "question_id"]
    k20 = online.filter(pl.col("K") == 20).select([*keys, pl.col("episode_score").alias("online")]).join(
        original.filter(pl.col("K") == 20).select([*keys, pl.col("episode_score").alias("original")]), on=keys, how="inner"
    )
    k20_mismatch = k20.filter(pl.col("online") != pl.col("original")).height
    rows = [
        {"check": "units compared at K=5", "value": float(joined.height)},
        {"check": "K=5 units where online != offline aware", "value": float(k5_mismatch)},
        {"check": "K=20 questions compared", "value": float(k20.height)},
        {"check": "K=20 questions where online != original", "value": float(k20_mismatch)},
        {"check": "mean online K=5 gain over deployment order (all arms, D)", "value": round(float((joined["online_k5"] - joined["score_baseline"]).mean()), 12)},
    ]
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "online_check.csv")
    with pl.Config(fmt_str_lengths=70, tbl_width_chars=120):
        print(out)
    n_units_offline = offline.height
    n_units_online = online_k5.height
    n_k20_online = online.filter(pl.col("K") == 20).height
    n_k20_original = original.filter(pl.col("K") == 20).height
    complete = joined.height == n_units_offline == n_units_online and k20.height == n_k20_online == n_k20_original
    if k5_mismatch or k20_mismatch or joined.height == 0 or not complete:
        raise SystemExit("online/offline check FAILED")
    print("online answer-aware rule reproduces the offline counterfactual exactly")


if __name__ == "__main__":
    main()
