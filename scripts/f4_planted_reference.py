"""Exp-4c (evaluator-side reference, review M4): is the planted f4 structure found at all?

For each f4 world (first 10 partitions) and dose p_shared ∈ {0, 0.15, 0.4}:

1. **Oracle reference.** Mean truth reward per test question of the planted morphemes
   (length >= 3) submitted as strings, vs. length-matched uniform random strings. This uses
   HIDDEN world parameters and is an analysis-only upper reference that no agent could use.
2. **Containment.** The share of discovered top strings (Exp-4 ``top_strings.csv``) that
   contain a planted morpheme of length >= 3, vs. the same share for length-matched uniform
   strings (chance).
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from baleen.core.seeding import make_rng  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import build_split_environments, default_repo_root, git_state  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
OUT = Path("results/exp04_structure")
SETTINGS = [("f4_p0", 0), ("f4_p015", 1), ("f4_p04", 2)]
N_WORLDS = 10
N_TEST_ENVS = 5


def random_like(s: str, rng: np.random.Generator) -> str:
    chars = []
    for _ in range(len(s)):
        chars.append(ALPHABET[int(rng.integers(0, 26))])
    return "".join(chars)


def mean_reward(strings: list[str], envs: list) -> float:
    total = 0.0
    count = 0
    for s in strings:
        for env in envs:
            for context in env.contexts():
                truth = env._resolve(context.question_id, s)
                total += 0.0 if truth is None else float(truth.raw_reward)
                count += 1
    return total / max(count, 1)


def contains_any(s: str, morphemes: list[str]) -> bool:
    for m in morphemes:
        if m in s:
            return True
    return False


def main() -> None:
    load_all()
    cfg = ExperimentConfig.from_yaml(Path("configs/exp01_f4_latent.yaml"))
    top = pl.read_csv(OUT / "top_strings.csv")
    rows = []
    for setting, variant_index in SETTINGS:
        for world in range(N_WORLDS):
            envs = build_split_environments(cfg, variant_index, world)
            morphemes = []
            for m in envs.test[0]._hidden_spec()["world"]["morphemes"]:
                if len(m) >= 3:
                    morphemes.append(m)
            rng = make_rng(cfg.root_seed, "f4_planted_reference", setting, world)
            randoms = []
            for m in morphemes:
                for _ in range(10):
                    randoms.append(random_like(m, rng))
            test_envs = envs.test[:N_TEST_ENVS]
            found = top.filter((pl.col("setting") == setting) & (pl.col("partition") == world))
            for method in ("random_uniform", "evolution"):
                strings = found.filter(pl.col("method") == method)["string"].to_list()
                hits = 0
                chance_hits = 0
                for s in strings:
                    if contains_any(s, morphemes):
                        hits += 1
                    if contains_any(random_like(s, rng), morphemes):
                        chance_hits += 1
                rows.append({
                    "setting": setting,
                    "world": world,
                    "method": method,
                    "n_morphemes_len3plus": len(morphemes),
                    "n_top_strings": len(strings),
                    "share_containing_morpheme": hits / max(len(strings), 1),
                    "share_chance": chance_hits / max(len(strings), 1),
                    "morpheme_reward_per_question": mean_reward(morphemes, test_envs) if method == "evolution" else None,
                    "random_reward_per_question": mean_reward(randoms, test_envs) if method == "evolution" else None,
                })
        print(f"{setting} done", flush=True)
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "f4_planted_reference.csv")
    summary = df.group_by(["setting", "method"]).agg(
        pl.col("share_containing_morpheme").mean(),
        pl.col("share_chance").mean(),
        pl.col("morpheme_reward_per_question").mean(),
        pl.col("random_reward_per_question").mean(),
        pl.len().alias("n_worlds"),
    ).sort(["setting", "method"])
    summary.write_csv(OUT / "f4_planted_reference_summary.csv")
    state = git_state(default_repo_root())
    (OUT / "f4_planted_reference.manifest.json").write_text(json.dumps({"script": "f4_planted_reference.py", "git_sha": state.sha, "dirty": state.dirty, "n_worlds": N_WORLDS}, indent=2))
    with pl.Config(tbl_cols=10, tbl_width_chars=180):
        print(summary)


if __name__ == "__main__":
    main()
