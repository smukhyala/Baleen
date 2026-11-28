"""Dynamic taint test (spec constraint 1).

Every non-system-identification discovery method and policy is run twice on matched seeds:
once with real answer text in the feedback, once with every answer text replaced by
deterministic random letters of equal length (``taint=True``). Because candidate generation
must never depend on answer text, the submitted string sequences must be byte-identical.
Acceptance, salted answer ids and rewards are unchanged by tainting, so any divergence can
only come from code reading ``answer_text``.
"""

from __future__ import annotations

import numpy as np
import pytest

from baleen import plugins
from baleen.core.access import DiscoveryAccess, open_episode
from baleen.core.registry import DISCOVERY, POLICIES, REWARD_MODELS
from baleen.core.types import ComponentSpec
from fakes import FakeEnvironment, ListRecorder

plugins.load_all()

WORDS = [
    "acorn", "amber", "aster", "bison", "cedar", "coral", "crane", "delta", "eagle", "ember",
    "fable", "flint", "grove", "heron", "ivory", "jolly", "koala", "lemon", "lotus", "maple",
    "mango", "noble", "olive", "otter", "pearl", "pecan", "quail", "raven", "robin", "sable",
    "slate", "tango", "tulip", "umber", "viola", "wheat", "yucca", "zebra", "basil", "cocoa",
]


def _pools(offset: int) -> dict[str, list[tuple[str, float]]]:
    pools: dict[str, list[tuple[str, float]]] = {}
    for q in range(4):
        members: list[tuple[str, float]] = []
        for i in range(12):
            word = WORDS[(offset + q * 7 + i * 3) % len(WORDS)]
            members.append((word, float(1 + (i * 7 + q) % 10)))
        pools[f"q{q}"] = members
    return pools


def _envs(split: str, n: int) -> list[FakeEnvironment]:
    envs = []
    for i in range(n):
        envs.append(
            FakeEnvironment(
                env_id=f"taint-{split}-{i}",
                split=split,
                salt=f"taint-salt-{split}-{i}",
                max_edits=2,
                pools=_pools(i * 5 + len(split)),
            )
        )
    return envs


TRAIN = _envs("train", 3)
VAL = _envs("val", 2)
TEST = _envs("test", 2)
BUDGET = 960
SMALL_EVO = {"pop": 16, "offspring": 16}

DISCOVERY_SPECS = {
    "random_search_uniform": ComponentSpec(name="random_search", params={}),
    "random_search_freq": ComponentSpec(
        name="random_search", params={"generator": {"name": "freq_weighted", "params": {}}}
    ),
    "ngram_cem": ComponentSpec(name="ngram_cem", params={}),
    "evolution": ComponentSpec(name="evolution", params=dict(SMALL_EVO)),
    "evolution_no_diversity": ComponentSpec(name="evolution", params={**SMALL_EVO, "diversity": False}),
    "evolution_surrogate": ComponentSpec(
        name="evolution", params={**SMALL_EVO, "surrogate": {"name": "logreg", "params": {}}}
    ),
    # The v2 primary arms (review E2 6.2): frequency-seeded evolution, with and without a surrogate.
    "evolution_freqinit": ComponentSpec(
        name="evolution", params={**SMALL_EVO, "init_generator": {"name": "freq_weighted", "params": {}}}
    ),
    "evolution_freqinit_surrogate": ComponentSpec(
        name="evolution",
        params={**SMALL_EVO, "init_generator": {"name": "freq_weighted", "params": {}}, "surrogate": {"name": "logreg", "params": {}}},
    ),
    "random_unranked": ComponentSpec(name="random_unranked", params={}),
    "fixed_known": ComponentSpec(name="fixed_known", params={}),
}

POLICY_SPECS = {
    "random_pool": ComponentSpec(name="random_pool"),
    "fixed_ranking": ComponentSpec(name="fixed_ranking"),
    "greedy": ComponentSpec(name="greedy"),
    "eps_greedy": ComponentSpec(name="eps_greedy", params={"eps": 0.2}),
    "ucb": ComponentSpec(name="ucb", params={"beta": 1.0}),
    "thompson": ComponentSpec(name="thompson"),
    # Post-session policy option (review E2 6.2).
    "greedy_pool_rank": ComponentSpec(name="greedy", params={"empirical_mean": "pool_rank"}),
    "thompson_pool_rank": ComponentSpec(name="thompson", params={"empirical_mean": "pool_rank"}),
}


def _discover(spec: ComponentSpec, taint: bool):
    recorder = ListRecorder()
    access = DiscoveryAccess(TRAIN, VAL, BUDGET, recorder, np.random.default_rng(11), taint=taint)
    result = DISCOVERY.build(spec).run(access, BUDGET, np.random.default_rng(12))
    submitted = []
    texts = []
    for _, feedback, _, _ in recorder.rows:
        submitted.append(feedback.input_string)
        texts.append(feedback.answer_text)
    pool = []
    for entry in result.pool:
        pool.append(entry.candidate.string)
    return submitted, pool, texts, result


def _deploy(policy_spec: ComponentSpec, pool, model, taint: bool) -> list[str]:
    policy = POLICIES.build(policy_spec)
    submitted: list[str] = []
    env_index = 0
    for env in TEST:
        policy.begin_run(pool, model, np.random.default_rng(21 + env_index))
        for context in env.contexts():
            handle = open_episode(
                env,
                context.question_id,
                5,
                ListRecorder(),
                np.random.default_rng(31 + env_index),
                episode_id=f"taint-{env.env_id}-{context.question_id}",
                taint=taint,
            )
            policy.begin_question(context, handle.budget_remaining)
            while not handle.done:
                action = policy.select()
                if action.kind == "stop":
                    break
                feedback = handle.submit(action.string)
                policy.observe(feedback)
                submitted.append(action.string)
            policy.end_question()
        policy.end_run()
        env_index += 1
    return submitted


@pytest.mark.parametrize("label", sorted(DISCOVERY_SPECS))
def test_discovery_is_taint_invariant(label):
    clean_submitted, clean_pool, clean_texts, _ = _discover(DISCOVERY_SPECS[label], taint=False)
    dirty_submitted, dirty_pool, dirty_texts, _ = _discover(DISCOVERY_SPECS[label], taint=True)
    assert clean_submitted == dirty_submitted
    assert clean_pool == dirty_pool
    if any(text is not None for text in clean_texts):
        assert clean_texts != dirty_texts, "taint had no effect; the test would be vacuous"


def test_discovery_taint_test_is_not_vacuous():
    _, _, texts, result = _discover(DISCOVERY_SPECS["random_search_uniform"], taint=False)
    accepted = 0
    for text in texts:
        if text is not None:
            accepted += 1
    assert accepted > 0, "no acceptances: the taint comparison would be vacuous"
    assert result.queries_used > 0


@pytest.mark.parametrize("label", sorted(POLICY_SPECS))
def test_policies_are_taint_invariant(label):
    _, _, _, result = _discover(DISCOVERY_SPECS["evolution"], taint=False)
    model = REWARD_MODELS.build(
        ComponentSpec(name="ensemble", params={"base": {"name": "logreg", "params": {}}, "n_members": 4})
    )
    model.fit(result.evaluations)
    clean = _deploy(POLICY_SPECS[label], result.pool, model, taint=False)
    dirty = _deploy(POLICY_SPECS[label], result.pool, model, taint=True)
    assert len(clean) > 0
    assert clean == dirty
