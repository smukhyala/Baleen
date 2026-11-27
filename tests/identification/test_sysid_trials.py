"""System-identification trials on real environments (tests may build environments directly).

Statistical criteria are pre-specified in the session plan (Task 4) and are not weakened here.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import baleen.environments.families  # noqa: F401  (registers the families)
from baleen.core.access import open_episode
from baleen.core.registry import FAMILIES, PROBE_STRATEGIES
from baleen.core.types import ComponentSpec
from baleen.identification.experiment import run_sysid_trial
from baleen.identification.hypotheses import equivalence_classes
from baleen.identification.inference import score_posterior
from baleen.identification.probes import diagnostic_probes
from baleen.matching.matcher import MatcherSpec
from fakes import ListRecorder

LETTERS = "abcdefghijklmnopqrstuvwxyz"
N_SEEDS = 20
M_MAX = 30


def _env(name: str, seed: int):
    family = FAMILIES.build(ComponentSpec(name=name))
    cids = sorted(family.universe(0))
    return family.make_environment(env_id=f"{name}-{seed}", split="train", category_ids=cids, instance_seed=seed, world_seed=0)


def _anchors(env, seed: int, n_anchors: int = 3, max_tries: int = 400_000):
    """The agent's own accepted inputs: uniform random strings that happened to be accepted."""
    rng = np.random.default_rng(10_000 + seed)
    contexts = env.contexts()
    used: set[str] = set()
    out = []
    tries = 0
    while len(out) < n_anchors and tries < max_tries:
        tries += 1
        ctx = contexts[int(rng.integers(0, len(contexts)))]
        if ctx.question_id in used:
            continue
        length = int(rng.integers(3, 9))
        chars = []
        for _ in range(length):
            chars.append(LETTERS[int(rng.integers(0, 26))])
        x = "".join(chars)
        if env._resolve(ctx.question_id, x) is not None:
            out.append((ctx, x))
            used.add(ctx.question_id)
    assert len(out) == n_anchors, f"found only {len(out)} anchors"
    return out


def _trial(env, anchors, strategy: str, seed: int, taint: bool = False):
    recorder = ListRecorder()

    def open_fn(context):
        return open_episode(
            env,
            context.question_id,
            20,
            recorder,
            np.random.default_rng(seed),
            episode_id=f"sysid-{context.question_id}",
            phase="probe",
            taint=taint,
        )

    contexts = []
    strings = []
    for ctx, x in anchors:
        contexts.append(ctx)
        strings.append(x)
    built = PROBE_STRATEGIES.build(ComponentSpec(name=strategy))
    trial = run_sysid_trial(open_fn, contexts, strings, built, M_MAX, np.random.default_rng(seed))
    return trial, recorder


def _true_class_curve(env, trial) -> list[float]:
    true_spec = MatcherSpec(**env._hidden_spec()["matcher"])
    classes = equivalence_classes(trial.hypotheses, trial.reference_anchors())
    curve = []
    for step in trial.steps:
        curve.append(score_posterior(step.posterior, trial.hypotheses, true_spec, classes)["mass_true_class"])
    return curve


_CACHE: dict[tuple[str, int, str], tuple[list[float], object]] = {}


def _run(name: str, seed: int, strategy: str):
    key = (name, seed, strategy)
    if key not in _CACHE:
        env = _env(name, seed)
        anchors = _anchors(env, seed)
        trial, _ = _trial(env, anchors, strategy, seed)
        _CACHE[key] = (_true_class_curve(env, trial), trial)
    return _CACHE[key]


def _reached(curve: list[float], trial, threshold: float = 0.9) -> int | None:
    for value, step in zip(curve, trial.steps, strict=True):
        if step.n_probes <= M_MAX and value >= threshold:
            return step.n_probes
    return None


def test_trial_snapshots_are_well_formed():
    curve, trial = _run("f3_mixed", 0, "eig")
    assert trial.steps[0].n_probes == 0
    assert trial.steps[0].n_queries == len(trial.anchors)
    previous = -1
    for step in trial.steps:
        assert step.posterior.shape == (54,)
        assert step.posterior.sum() == pytest.approx(1.0)
        assert step.map_index == int(np.argmax(step.posterior))
        assert step.n_probes > previous
        previous = step.n_probes
    assert trial.steps[-1].n_probes <= M_MAX
    assert len(curve) == len(trial.steps)


def test_probes_never_derived_from_answer_text():
    params = list(inspect.signature(diagnostic_probes).parameters)
    assert params == ["anchor"]
    env = _env("f3_mixed", 3)
    anchors = _anchors(env, 3)
    clean, clean_rec = _trial(env, anchors, "eig", 3, taint=False)
    dirty, dirty_rec = _trial(env, anchors, "eig", 3, taint=True)
    assert clean.candidates == dirty.candidates
    allowed = set()
    for _, x in anchors:
        allowed.add(x)
        for probe in diagnostic_probes(x):
            allowed.add(probe.string)
    texts_differ = False
    for clean_row, dirty_row in zip(clean_rec.rows, dirty_rec.rows, strict=False):
        if clean_row[1].answer_text != dirty_row[1].answer_text:
            texts_differ = True
    assert texts_differ, "taint had no effect"
    for recorder in (clean_rec, dirty_rec):
        for _, feedback, _, _ in recorder.rows:
            assert feedback.input_string in allowed


@pytest.mark.slow
def test_posterior_concentrates_on_true_spec_wellspecified():
    reached = []
    finals = []
    for seed in range(N_SEEDS):
        curve, trial = _run("f3_mixed", seed, "eig")
        reached.append(_reached(curve, trial))
        finals.append(curve[-1])
    successes = 0
    for value in reached:
        if value is not None:
            successes += 1
    print(f"well-specified EIG: {successes}/{N_SEEDS} reach >=0.9 within {M_MAX} probes; probes needed={reached}")
    print(f"final true-class mass: {np.round(finals, 3).tolist()}")
    assert successes >= 0.8 * N_SEEDS


@pytest.mark.slow
def test_eig_beats_random_on_average():
    eig_auc = []
    random_auc = []
    for seed in range(N_SEEDS):
        eig_curve, _ = _run("f3_mixed", seed, "eig")
        random_curve, _ = _run("f3_mixed", seed, "random")
        eig_auc.append(float(np.mean(eig_curve[1:])))
        random_auc.append(float(np.mean(random_curve[1:])))
    diff = np.array(eig_auc) - np.array(random_auc)
    print(f"mean true-class mass over probes 1..{M_MAX}: eig={np.mean(eig_auc):.3f} random={np.mean(random_auc):.3f} "
          f"paired diff={diff.mean():.3f} (eig better in {int((diff > 0).sum())}/{N_SEEDS})")
    assert np.mean(eig_auc) > np.mean(random_auc)


@pytest.mark.slow
def test_misspecified_does_not_overconcentrate():
    entropies = []
    max_masses = []
    for seed in range(10):
        env = _env("f3_misspec", seed)
        anchors = _anchors(env, seed)
        trial, _ = _trial(env, anchors, "eig", seed)
        final = trial.steps[-1].posterior
        counts = trial.final_inconsistent
        entropy = float(-(final * np.log(final)).sum())
        entropies.append(entropy)
        max_masses.append(float(final.max()))
        assert counts[int(np.argmax(final))] == counts.min(), (seed, counts.min(), counts[int(np.argmax(final))])
        true_spec = MatcherSpec(**env._hidden_spec()["matcher"])
        assert true_spec not in trial.hypotheses
    print(f"misspecified: posterior entropy={np.round(entropies, 3).tolist()} max mass={np.round(max_masses, 3).tolist()}")
