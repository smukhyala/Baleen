"""Exp-2c (exploratory): offline reward-model comparison on held-out test environments.

Replaces the HGB arm of Exp-2. The adaptive HGB runs made ~18k ensemble predictions per unit
and could not finish in the session. This answers spec §8.1 ("evaluate logistic regression,
gradient-boosted trees ...") directly, without bandit priors (also a cleaner H3 test).

Per (family, partition):
1. Discover an evolution pool on TRAIN (D = 2000, discovery seed 0).
2. Fit each model on discovery + rerank evaluations, i.e. the same information
   `fixed_ranking` uses.
3. Score every pool string on every question of the first 5 test environments, using truth on
   the evaluator side.
   - **Acceptance prediction:** AUC, log-loss, ECE of `p_accept`.
   - **Ranking:** mean true reward of each model's top-5 strings per question, against the
     validation `fixed_ranking` top-5 and the oracle top-5.

Outputs: results/exp02c_models/{per_partition.csv,summary.csv,contrasts.csv,manifest.json}.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # byte-stable aggregation (review R2-N5)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

from baleen.core.registry import REWARD_MODELS  # noqa: E402
from baleen.core.types import ComponentSpec  # noqa: E402
from baleen.evaluation.config import ExperimentConfig  # noqa: E402
from baleen.evaluation.runner import (  # noqa: E402
    build_split_environments,
    default_repo_root,
    git_state,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool  # noqa: E402
from baleen.evaluation.stats import cluster_level_test, holm  # noqa: E402
from baleen.models.calibration import ece  # noqa: E402
from baleen.plugins import load_all  # noqa: E402

OUT = Path("results/exp02c_models")
SETTINGS = [
    ("f1_fuzzy", "configs/exp01_f1_fuzzy.yaml", 0, 6),
    ("f3_mixed", "configs/exp01_f3_mixed.yaml", 0, 6),
    ("f4_p04", "configs/exp01_f4_latent.yaml", 2, 10),
]
MODELS = {
    "logreg": {"name": "logreg", "params": {}},
    "logreg_nocontext": {"name": "logreg", "params": {"use_context": False}},
    "hgb": {"name": "hgb", "params": {}},
    "ensemble_logreg": {"name": "ensemble", "params": {"base": {"name": "logreg", "params": {}}, "n_members": 10, "seed": 0}},
}
TOP = 5
N_TEST_ENVS = 5


def main() -> None:
    load_all()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for setting, path, variant_index, partitions in SETTINGS:
        cfg = ExperimentConfig.from_yaml(Path(path))
        evo_index = None
        for index, method in enumerate(cfg.discovery.methods):
            if method.display == "evolution":
                evo_index = index
        for partition in range(partitions):
            envs = build_split_environments(cfg, variant_index, partition)
            outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[evo_index], 2000, 0)
            pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
            strings = [entry.candidate.string for entry in pool]
            train_evals = [e for e in outcome.result.evaluations if e.phase in ("discovery", "rerank")]
            fitted = {}
            for label, spec in MODELS.items():
                model = REWARD_MODELS.build(ComponentSpec(**spec))
                model.fit(train_evals)
                fitted[label] = model
            for env in envs.test[:N_TEST_ENVS]:
                for context in env.contexts():
                    truth_accept = np.zeros(len(strings))
                    truth_reward = np.zeros(len(strings))
                    for i, s in enumerate(strings):
                        truth = env._resolve(context.question_id, s)
                        if truth is not None:
                            truth_accept[i] = 1.0
                            truth_reward[i] = float(truth.raw_reward)
                    base = {"setting": setting, "partition": partition, "env_id": env.env_id, "question_id": context.question_id}
                    oracle_top = float(np.sort(truth_reward)[::-1][:TOP].mean())
                    fixed_top = float(truth_reward[:TOP].mean())
                    rows.append({**base, "method": "fixed_ranking", "top5_reward": fixed_top, "oracle_top5": oracle_top, "auc": None, "log_loss": None, "ece": None})
                    for label, model in fitted.items():
                        pred = model.predict(strings, context)
                        order = np.argsort(-pred.expected, kind="stable")
                        top_reward = float(truth_reward[order[:TOP]].mean())
                        p = np.clip(pred.p_accept, 1e-6, 1 - 1e-6)
                        auc = None
                        if 0 < truth_accept.sum() < len(truth_accept):
                            auc = float(roc_auc_score(truth_accept, p))
                        rows.append({
                            **base,
                            "method": label,
                            "top5_reward": top_reward,
                            "oracle_top5": oracle_top,
                            "auc": auc,
                            "log_loss": float(log_loss(truth_accept, p, labels=[0, 1])),
                            "ece": float(ece(p, truth_accept, bins=10)),
                        })
            print(f"{setting} partition {partition} done", flush=True)
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "per_question.csv")
    summary = df.group_by(["setting", "method"]).agg(
        pl.col("top5_reward").mean(), pl.col("oracle_top5").mean(), pl.col("auc").mean(), pl.col("log_loss").mean(), pl.col("ece").mean(), pl.len().alias("n_questions")
    ).sort(["setting", "method"])
    summary.write_csv(OUT / "summary.csv")
    contrasts = []
    for setting in df["setting"].unique().sort().to_list():
        sub = df.filter(pl.col("setting") == setting)
        for a, b in (("logreg", "fixed_ranking"), ("hgb", "fixed_ranking"), ("ensemble_logreg", "fixed_ranking"), ("hgb", "logreg"), ("logreg", "logreg_nocontext")):
            result = cluster_level_test(sub, "top5_reward", a, b)
            contrasts.append({"setting": setting, "a": a, "b": b, "diff": result.mean, "p_cluster_t": result.t_p, "p_signflip": result.signflip_p, "n_clusters_pos": result.n_positive, "n_clusters": result.n_clusters})
    cdf = pl.DataFrame(contrasts)
    cdf = cdf.with_columns(pl.Series("p_holm", holm(cdf["p_cluster_t"].fill_nan(1.0).to_list())))
    cdf.write_csv(OUT / "contrasts.csv")
    state = git_state(default_repo_root())
    (OUT / "manifest.json").write_text(json.dumps({"script": "model_comparison.py", "git_sha": state.sha, "dirty": state.dirty, "models": list(MODELS), "top": TOP}, indent=2))
    with pl.Config(tbl_rows=40, tbl_width_chars=160):
        print(summary)
        print(cdf)


if __name__ == "__main__":
    main()
