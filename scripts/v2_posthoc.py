"""POST-HOC contrasts on the v2 confirmatory f3 run, prompted by the independent audit (2026-11-30).

The audit (docs/review_v2_confirmatory.md, findings M1 and m2) found two gaps in the written
summaries:
- they omitted the K = 20, D = 2000 cell of the primary contrast;
- they gave no simple effects behind the negative interaction.

This script computes those cells with the same leaf and cluster code as the registered analysis
(``contrast_leaves`` and ``cluster_level_test``; t-test on the 38 partition means). Every row is
labelled POST-HOC. The cells were chosen after the data were seen, so none of them is
confirmatory and none can change the registered decision.

    PYTHONPATH=src python scripts/v2_posthoc.py

Inputs: results/confirm_v2_f3/episodes.csv (gitignored), verified against the manifest's sha256 anchor.
Output: results/v2_posthoc/contrasts.csv.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402

from baleen.evaluation.confirmatory import LEAF, Contrast, contrast_leaves  # noqa: E402
from baleen.evaluation.stats import cluster_level_test  # noqa: E402

RUN = Path("results/confirm_v2_f3")
OUT = Path("results/v2_posthoc/contrasts.csv")
LABEL = "POST-HOC"

# (contrast name, positive arm, negative arm, K, D, why it is here)
CELLS: list[tuple[str, str, str, int, int, str]] = [
    ("E_fs - random_freq", "E_fs", "random_freq", 5, 8000, "the registered primary cell, for reference"),
    ("E_fs - random_freq", "E_fs", "random_freq", 5, 2000, "registered secondary cell, for reference"),
    ("E_fs - random_freq", "E_fs", "random_freq", 20, 8000, "the registered guard cell, for reference"),
    ("E_fs - random_freq", "E_fs", "random_freq", 20, 2000, "audit M1: the unreported fourth K x D cell"),
    ("E_fu - random_freq", "E_fu", "random_freq", 5, 8000, "audit m2: evolution without surrogate vs the prior"),
    ("E_fs - E_fu", "E_fs", "E_fu", 5, 8000, "audit m2: surrogate given frequency init"),
    ("E_us - E_uu", "E_us", "E_uu", 5, 8000, "audit m2: surrogate given uniform init"),
]


def verified_episodes() -> pl.DataFrame:
    manifest = json.loads((RUN / "manifest.json").read_text())
    recorded = manifest["output_sha256"]["episodes.csv"]
    path = RUN / "episodes.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != recorded:
        raise SystemExit(f"{path} does not match its manifest sha256 anchor")
    return pl.read_csv(path, infer_schema_length=100000)


def main() -> None:
    episodes = verified_episodes()
    rows = []
    for name, positive, negative, k, d, why in CELLS:
        contrast = Contrast(name, ((positive, 1.0), (negative, -1.0)))
        leaves = contrast_leaves(episodes, contrast, K=k, D=d)
        result = cluster_level_test(leaves, "episode_score", "pos", "neg", clusters=LEAF)
        rows.append({
            "label": LABEL,
            "contrast": name,
            "K": k,
            "D": d,
            "mean": round(result.mean, 12),
            "t_p": float(f"{result.t_p:.12g}"),
            "clusters": result.n_clusters,
            "clusters_positive": result.n_positive,
            "why": why,
            "run": RUN.name,
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(OUT)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
