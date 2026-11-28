"""Exp-4b (exploratory): the universal-string criterion on HELD-OUT TEST categories.

Exp-4 applied the pre-registered criterion on fresh instances of the VALIDATION categories.
Reranking already selected the pools on those categories, which biases the claim rate upward.
Here the same top strings (results/exp04_structure/top_strings.csv) and a fresh length-matched
uniform random reference are scored on the Exp-1 TEST environments (held-out categories, near-
duplicate members excluded). Nothing was selected on these categories.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.analysis.structure import universal_claim_table  # noqa: E402
from baleen.core.seeding import make_rng  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import build_split_environments, default_repo_root, git_state  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

OUT = Path("results/exp04_structure")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
SETTINGS = {
    "f1_fuzzy": ("configs/exp01_f1_fuzzy.yaml", 0),
    "f1_strict": ("configs/exp01_f1_strict.yaml", 0),
    "f2_aliases": ("configs/exp01_f2_aliases.yaml", 0),
    "f3_mixed": ("configs/exp01_f3_mixed.yaml", 0),
    "f4_p0": ("configs/exp01_f4_latent.yaml", 0),
    "f4_p015": ("configs/exp01_f4_latent.yaml", 1),
    "f4_p04": ("configs/exp01_f4_latent.yaml", 2),
}
N_TEST_ENVS = 5


def outcomes(strings: list[str], envs: list) -> dict[str, list[bool]]:
    table: dict[str, list[bool]] = {}
    for s in strings:
        row = []
        for env in envs:
            for context in env.contexts():
                row.append(env._resolve(context.question_id, s) is not None)
        table[s] = row
    return table


def main() -> None:
    load_all()
    top = pl.read_csv(OUT / "top_strings.csv")
    rows = []
    details = []
    for setting, (path, variant_index) in SETTINGS.items():
        cfg = ExperimentConfig.from_yaml(Path(path))
        partitions = sorted(top.filter(pl.col("setting") == setting)["partition"].unique().to_list())
        for partition in partitions:
            envs = build_split_environments(cfg, variant_index, partition)
            test_envs = envs.test[:N_TEST_ENVS]
            rng = make_rng(cfg.root_seed, "exp04b_reference", setting, partition)
            reference = []
            for length in range(3, 9):
                for _ in range(200):
                    chars = []
                    for _ in range(length):
                        chars.append(ALPHABET[int(rng.integers(0, 26))])
                    reference.append("".join(chars))
            ref = outcomes(reference, test_envs)
            seeds = sorted(top.filter((pl.col("setting") == setting) & (pl.col("partition") == partition))["seed"].unique().to_list())
            for seed in seeds:
                for method in ("random_uniform", "evolution"):
                    strings = top.filter((pl.col("setting") == setting) & (pl.col("partition") == partition) & (pl.col("seed") == seed) & (pl.col("method") == method)).sort("rank")["string"].to_list()
                    table = universal_claim_table(outcomes(strings, test_envs), ref)
                    n_universal = int(table["universal"].sum())
                    rows.append({"setting": setting, "partition": partition, "seed": seed, "method": method, "n_tested": table.height, "n_universal": n_universal, "any_universal": n_universal > 0})
                    details.append(table.with_columns(pl.lit(setting).alias("setting"), pl.lit(partition).alias("partition"), pl.lit(seed).alias("seed"), pl.lit(method).alias("method")))
        print(f"{setting} done", flush=True)
    claims = pl.DataFrame(rows)
    claims.write_csv(OUT / "universal_claims_test_categories.csv")
    pl.concat(details, how="diagonal_relaxed").write_csv(OUT / "universal_claim_details_test_categories.csv")
    summary = claims.group_by(["setting", "method"]).agg(
        pl.col("any_universal").mean().alias("claim_rate"), pl.col("any_universal").sum().alias("n_claimed"), pl.len().alias("n")
    ).sort(["setting", "method"])
    summary.write_csv(OUT / "universal_claims_test_categories_summary.csv")
    state = git_state(default_repo_root())
    manifest = {"script": "universal_on_test.py", "git_sha": state.sha, "dirty": state.dirty, "n_test_envs": N_TEST_ENVS}
    (OUT / "universal_claims_test_categories.manifest.json").write_text(json.dumps(manifest, indent=2))
    with pl.Config(tbl_rows=30):
        print(summary)


if __name__ == "__main__":
    main()
