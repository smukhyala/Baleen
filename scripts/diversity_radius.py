"""Do wider or substring-aware deployment-diversity rules turn found structure into reward? (exploratory)

``pool_diversity_radius`` reorders the deployed pool after discovery. Strings within that edit
distance of an already-picked string are pushed to the end. Seeds do not depend on the config
name, so the radius variants (``configs/pilot_v2_radius/``) share discovery exactly with their
radius-1 originals. The script checks this on ``discovery.csv``. Every contrast is therefore
paired on identical pools, and only the deployment order differs.

Settings:
- f3_mixed v2 (dev pool), ``size_matched_r0``: E_fs − random_freq at K = 5 and 20.
- f4 v3 dose pilot: E_fs − random_freq at p_shared 0 and 0.4, plus its dose change.

For each setting it reports each rule's contrast and that rule minus radius 1, paired by
partition. The rules are radius 0/1/2/3, and radius 1 plus shared-n-gram deferral
(``pool_diversity_ngram`` 3 or 4).

Output: results/pilot_v2_radius/radius_contrasts.csv and discovery_identity.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

OUT = Path("results/pilot_v2_radius")
SETTINGS = {
    "f3_size_matched_r0": {
        "radius1": Path("results/pilot_v2/size_matched_r0"),
        "radius0": OUT / "size_matched_r0_rad0",
        "radius2": OUT / "size_matched_r0_rad2",
        "radius3": OUT / "size_matched_r0_rad3",
        "radius1+ngram3": OUT / "size_matched_r0_ng3",
        "radius1+ngram4": OUT / "size_matched_r0_ng4",
    },
    "f4_v3_dose": {
        "radius1": Path("results/pilot_v2_secondary/f4_v3_dose"),
        "radius0": OUT / "f4_v3_dose_rad0",
        "radius2": OUT / "f4_v3_dose_rad2",
        "radius3": OUT / "f4_v3_dose_rad3",
        "radius1+ngram3": OUT / "f4_v3_dose_ng3",
        "radius1+ngram4": OUT / "f4_v3_dose_ng4",
    },
}
RULES = ("radius0", "radius1", "radius2", "radius3", "radius1+ngram3", "radius1+ngram4")
BASE = "radius1"


def describe(values: list[float]) -> dict[str, float | int | None]:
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


def gaps(path: Path, K: int) -> dict[tuple[str, int], float]:
    """(variant, partition) -> mean E_fs - random_freq at D = 8000."""
    df = pl.read_csv(path / "episodes.csv", infer_schema_length=20000).filter((pl.col("K") == K) & (pl.col("D") == 8000) & pl.col("method").is_in(["E_fs", "random_freq"]))
    ordered = df.sort(["variant", "partition", "method", "episode_score"])
    means = ordered.group_by(["variant", "partition", "method"], maintain_order=True).agg(pl.col("episode_score").mean())
    by_key: dict[tuple[str, int, str], float] = {}
    for row in means.iter_rows(named=True):
        by_key[(row["variant"], int(row["partition"]), row["method"])] = float(row["episode_score"])
    out = {}
    for (variant, partition, method), value in by_key.items():
        if method == "E_fs":
            out[(variant, partition)] = value - by_key[(variant, partition, "random_freq")]
    return out


UNIT_COLUMNS = ["unit_id", "queries_metered", "n_evaluations", "n_discovery_evaluations", "n_rerank_evaluations", "pool_size"]
STRING_COLUMNS = ["unit_id", "cid", "string", "origin", "n_train", "train_mean", "n_val", "val_mean", "selection_score"]


def discovery_identical(a: Path, b: Path) -> bool:
    """Same discovery: unit-level pool facts, and identical statistics for every shared string.

    ``discovery.csv`` stores only the top deployed entries per unit, AFTER diversification, so
    the stored string sets legitimately differ between radii. This compares:
    - per-unit query counts and pool sizes (all units);
    - per-string discovery statistics on the (unit, cid) pairs that both runs stored.
    """
    left = pl.read_csv(a / "discovery.csv", infer_schema_length=20000)
    right = pl.read_csv(b / "discovery.csv", infer_schema_length=20000)
    left_units = left.select(UNIT_COLUMNS).unique().sort("unit_id")
    right_units = right.select(UNIT_COLUMNS).unique().sort("unit_id")
    if not left_units.equals(right_units):
        return False
    shared = left.select(STRING_COLUMNS).join(right.select(STRING_COLUMNS), on=["unit_id", "cid"], how="inner", suffix="_b")
    if shared.height == 0:
        return False
    for column in STRING_COLUMNS[2:]:
        if not shared[column].equals(shared[f"{column}_b"]):
            return False
    return True


def main() -> None:
    rows = []
    identity = []
    for setting, paths in SETTINGS.items():
        for rule in RULES:
            if rule == BASE:
                continue
            identity.append({"setting": setting, "deployment": rule, "discovery_identical_to_radius1": discovery_identical(paths[BASE], paths[rule])})
        for K in (5, 20):
            by_rule = {}
            for rule in RULES:
                by_rule[rule] = gaps(paths[rule], K)
            variants = sorted({variant for variant, _p in by_rule[BASE]})
            partitions = sorted({p for _v, p in by_rule[BASE]})
            for variant in variants:
                for rule in RULES:
                    values = []
                    for p in partitions:
                        values.append(by_rule[rule][(variant, p)])
                    rows.append({"setting": setting, "variant": variant, "K": K, "deployment": rule, "quantity": "E_fs - random_freq", **describe(values)})
                    if rule != BASE:
                        diffs = []
                        for p in partitions:
                            diffs.append(by_rule[rule][(variant, p)] - by_rule[BASE][(variant, p)])
                        rows.append({"setting": setting, "variant": variant, "K": K, "deployment": rule, "quantity": "gap change vs radius1", **describe(diffs)})
            if len(variants) == 2:
                low, high = variants[0], variants[1]
                for rule in RULES:
                    values = []
                    for p in partitions:
                        values.append(by_rule[rule][(high, p)] - by_rule[rule][(low, p)])
                    rows.append({"setting": setting, "variant": f"{high} - {low}", "K": K, "deployment": rule, "quantity": "gap dose change", **describe(values)})
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "radius_contrasts.csv")
    pl.DataFrame(identity).write_csv(OUT / "discovery_identity.csv")
    with pl.Config(tbl_rows=80, tbl_width_chars=200, fmt_str_lengths=40):
        print(pl.DataFrame(identity))
        print(out)


if __name__ == "__main__":
    main()
