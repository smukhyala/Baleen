"""Exp-3: system-identification recovery on held-out TEST environments.

Protocol per test environment:

1. **Pool from training.** Discover an evolution pool on the TRAIN split, using the
   pre-registered evolution config and D = 2000 (``run_discovery_unit``).
2. **Anchors.** In seeded question order, the agent submits pool strings in deployment order
   until one is accepted. That costs queries, which are reported, and yields the agent's own
   accepted inputs. Four anchors are collected: three for the trial, one held out.
3. **Trial.** ``run_sysid_trial`` with each probe strategy (eig, random, battery), up to
   M_MAX probes. Strategies see identical anchors.
4. **Scoring, evaluator side.** Ground truth enters only here, never in ``identification/``:
   - each posterior snapshot is scored against the true matcher spec (``score_posterior``);
   - acceptance and correction predictions (reject / same answer / other answer) are scored
     on the held-out anchor's diagnostic probes (``predict_outcomes`` vs. ``env._resolve``).

Outputs: ``results/exp03_sysid/{steps,heldout,trials}.csv`` and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from baleen.core.access import open_episode
from baleen.core.interfaces import NullRecorder
from baleen.core.registry import PROBE_STRATEGIES
from baleen.core.seeding import make_rng
from baleen.core.types import ComponentSpec
from baleen.evaluation.config import ExperimentConfig
from baleen.evaluation.runner import (
    build_split_environments,
    default_repo_root,
    git_state,
    question_order,
    run_discovery_unit,
)
from baleen.evaluation.selection import diversify_pool
from baleen.identification.experiment import run_sysid_trial
from baleen.identification.hypotheses import ReferenceAnchor, equivalence_classes
from baleen.identification.inference import predict_outcomes, score_posterior, score_predictions
from baleen.identification.probes import diagnostic_probes
from baleen.matching.matcher import MatcherSpec
from baleen.plugins import load_all

ROOT_SEED = 20261127
TEST_SEED = 31415926
D = 2000
M_MAX = 30
N_TRIAL_ANCHORS = 3
MAX_ANCHOR_TRIES = 40  # pool strings tried per question while searching for an anchor
STRATEGIES = ["eig", "random", "battery"]
FAMILIES = [
    ("f3_mixed", "f3_mixed", {}),
    ("f3_misspec", "f3_misspec", {}),
    ("f4_latent", "f4_latent", {"p_shared": 0.4}),
]
EVOLUTION = {"name": "evolution", "params": {"pop": 16, "offspring": 32, "immigrants": 0.25}, "label": "evolution"}
OUTCOME_IDS = {"reject": 0, "same_as_anchor": 1, "other": 2}


def make_cfg(label: str, family: str, params: dict, n_test: int) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": f"exp03_{label}",
            "root_seed": ROOT_SEED,
            "test_seed": TEST_SEED,
            "family": {"name": family, "params": params},
            "n_envs": {"train": 10, "val": 5, "test": n_test},
            "discovery": {"methods": [EVOLUTION], "budgets": [D], "seeds": 1},
            "regime": "static",
            "K": [1],
            "pool_diversity_radius": 1,
        }
    )


def find_anchors(env, contexts, pool_strings, cfg, partition):
    """The agent's own accepted inputs: submit pool strings until one is accepted per question."""
    anchors = []
    cost = 0
    for context in contexts:
        if len(anchors) == N_TRIAL_ANCHORS + 1:
            break
        handle = open_episode(
            env,
            context.question_id,
            MAX_ANCHOR_TRIES,
            NullRecorder(),
            make_rng(TEST_SEED, "anchor", partition, env.env_id, context.question_id),
            episode_id=f"anchor/{env.env_id}/{context.question_id}",
            phase="probe",
        )
        for string in pool_strings:
            if handle.done:
                break
            feedback = handle.submit(string, origin="anchor_search")
            cost += 1
            if feedback.accepted:
                anchors.append((context, string, feedback.answer_text, feedback.answer_id))
                break
    return anchors, cost


def truth_outcome(env, context, x: str, anchor_canonical: str) -> int:
    truth = env._resolve(context.question_id, x)
    if truth is None:
        return OUTCOME_IDS["reject"]
    if truth.canonical_id == anchor_canonical:
        return OUTCOME_IDS["same_as_anchor"]
    return OUTCOME_IDS["other"]


def run_env(label, cfg, envs, env, pool_strings, partition):
    contexts = question_order(cfg, envs, env)
    anchors, anchor_cost = find_anchors(env, contexts, pool_strings, cfg, partition)
    true_spec = MatcherSpec(**env._hidden_spec()["matcher"])
    base = {
        "family": label,
        "partition": partition,
        "env_id": env.env_id,
        "anchor_cost": anchor_cost,
        "n_anchors": len(anchors),
        # recorded for EVERY env (review M9) so the anchor-selection effect is measurable
        "true_metric": true_spec.metric,
        "true_threshold": true_spec.threshold,
        "true_normalizers": "+".join(true_spec.normalizers),
        "true_collision": true_spec.collision,
    }
    if len(anchors) < N_TRIAL_ANCHORS + 1:
        return [], [], [dict(base, status="insufficient_anchors")]
    trial_anchors = anchors[:N_TRIAL_ANCHORS]
    held_context, held_string, held_answer, _ = anchors[N_TRIAL_ANCHORS]
    held_truth = env._resolve(held_context.question_id, held_string)
    held_probes = []
    held_labels = []
    for probe in diagnostic_probes(held_string):
        held_probes.append(probe.string)
        held_labels.append(truth_outcome(env, held_context, probe.string, held_truth.canonical_id))
    held_labels_arr = np.asarray(held_labels)

    trials = {}
    for strategy_name in STRATEGIES:
        strategy = PROBE_STRATEGIES.build(ComponentSpec(name=strategy_name))

        def open_fn(context, _strategy=strategy_name):
            return open_episode(
                env,
                context.question_id,
                M_MAX + 1,
                NullRecorder(),
                make_rng(TEST_SEED, "sysid", partition, env.env_id, context.question_id, _strategy),
                episode_id=f"sysid/{_strategy}/{env.env_id}/{context.question_id}",
                phase="probe",
            )

        contexts_t = [a[0] for a in trial_anchors]
        strings_t = [a[1] for a in trial_anchors]
        trials[strategy_name] = run_sysid_trial(
            open_fn, contexts_t, strings_t, strategy, M_MAX, make_rng(TEST_SEED, "strategy", partition, env.env_id, strategy_name)
        )

    # One scoring target for all strategies (review m7): equivalence classes from the UNION of
    # the answers each strategy revealed for each anchor.
    # Keyed by anchor POSITION (one question each), never by string: the same pool string can
    # be the anchor of two different questions.
    union: dict[int, set[str]] = {}
    for trial in trials.values():
        final_known = trial.steps[-1].known
        for index in range(len(trial.anchors)):
            if trial.anchor_answers[index] is not None:
                union.setdefault(index, set()).update(final_known[index])
    references = []
    for index in sorted(union):
        anchor = trials[STRATEGIES[0]].anchors[index]
        references.append(ReferenceAnchor(anchor=anchor, known_answers=tuple(sorted(union[index]))))
    hypotheses = trials[STRATEGIES[0]].hypotheses
    classes = equivalence_classes(hypotheses, references)

    step_rows, heldout_rows, trial_rows = [], [], []
    for strategy_name in STRATEGIES:
        trial = trials[strategy_name]
        reached = None
        for step in trial.steps:
            scored = score_posterior(step.posterior, trial.hypotheses, true_spec, classes)
            if reached is None and scored["mass_true_class"] >= 0.9:
                reached = step.n_probes
            row = dict(base, strategy=strategy_name, n_probes=step.n_probes, n_queries=step.n_queries + anchor_cost)
            for key, value in scored.items():
                row[key] = value
            step_rows.append(row)
            predicted = predict_outcomes(step.posterior, trial.hypotheses, held_probes, (held_answer,), held_answer)
            metrics = score_predictions(predicted, held_labels_arr)
            heldout_rows.append(dict(base, strategy=strategy_name, n_probes=step.n_probes, n_heldout=len(held_probes), **metrics))
        trial_rows.append(
            dict(
                base,
                status="ok",
                strategy=strategy_name,
                probes_to_090=reached,
                n_probes_used=trial.steps[-1].n_probes,
                n_classes=len(classes),
            )
        )
    return step_rows, heldout_rows, trial_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partitions", type=int, default=3)
    parser.add_argument("--n-test", type=int, default=10)
    parser.add_argument("--out", default="results/exp03_sysid")
    parser.add_argument("--split", choices=["test", "val"], default="test", help="val = pre-registration dry run")
    args = parser.parse_args()
    load_all()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    steps, heldout, trials = [], [], []
    for label, family, params in FAMILIES:
        cfg = make_cfg(label, family, params, args.n_test)
        for partition in range(args.partitions):
            envs = build_split_environments(cfg, 0, partition)
            outcome = run_discovery_unit(cfg, envs, cfg.discovery.methods[0], D, 0)
            pool = diversify_pool(outcome.result.pool, cfg.pool_diversity_radius)
            pool_strings = [entry.candidate.string for entry in pool]
            targets = envs.test if args.split == "test" else envs.val
            for env in targets:
                s, h, t = run_env(label, cfg, envs, env, pool_strings, partition)
                steps.extend(s)
                heldout.extend(h)
                trials.extend(t)
            print(f"{label} partition {partition} done", file=sys.stderr, flush=True)
    pl.DataFrame(steps).write_csv(out / "steps.csv")
    pl.DataFrame(heldout).write_csv(out / "heldout.csv")
    pl.DataFrame(trials).write_csv(out / "trials.csv")
    state = git_state(default_repo_root())
    manifest = {
        "experiment": "exp03_sysid",
        "git_sha": state.sha,
        "dirty": state.dirty,
        "root_seed": ROOT_SEED,
        "test_seed": TEST_SEED,
        "D": D,
        "m_max": M_MAX,
        "strategies": STRATEGIES,
        "families": [f[0] for f in FAMILIES],
        "partitions": args.partitions,
        "n_test": args.n_test,
        "split": args.split,
        "seconds": round(time.time() - started, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
