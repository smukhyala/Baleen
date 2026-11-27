from __future__ import annotations

import numpy as np
import pytest

from baleen.core.registry import REWARD_MODELS
from baleen.core.types import ComponentSpec, Context, Evaluation
from baleen.models import reward as reward_module  # noqa: F401 - registers logreg/hgb
from baleen.models import uncertainty as uncertainty_module  # noqa: F401 - registers ensemble
from baleen.models.reward import RewardPriors, TwoHeadRewardModel, build_hgb, build_logreg
from fakes import make_test_candidate

CTX_A = Context(env_id="e0", question_id="q0", question_text="Name a fruit")
CTX_B = Context(env_id="e0", question_id="q1", question_text="Name a planet")

MODEL_SPECS = {
    "logreg": ComponentSpec(name="logreg"),
    "hgb": ComponentSpec(name="hgb"),
    "ensemble": ComponentSpec(name="ensemble", params={"n_members": 3}),
    "ensemble_hgb": ComponentSpec(
        name="ensemble", params={"base": {"name": "hgb", "params": {}}, "n_members": 2}
    ),
}


def ev(
    s: str,
    qid: str,
    accepted: bool | None,
    reward: float | None,
    text: str | None = None,
    env: str = "e0",
) -> Evaluation:
    question_text = text if text is not None else f"Question about {qid}"
    return Evaluation(make_test_candidate(s), env, qid, question_text, "discovery", accepted, reward)


def random_string(rng: np.random.Generator, length: int) -> str:
    letters = []
    for _ in range(length):
        letters.append(chr(ord("a") + int(rng.integers(0, 26))))
    return "".join(letters)


def synthetic_rows(n_strings: int = 80, n_questions: int = 6, seed: int = 0) -> list[Evaluation]:
    """Strings ending in 's' are usually accepted with high reward; others rarely, with low reward."""
    rng = np.random.default_rng(seed)
    rows: list[Evaluation] = []
    for i in range(n_strings):
        stem = random_string(rng, int(rng.integers(3, 7)))
        s = stem + ("s" if i % 2 == 0 else "k")
        good = i % 2 == 0
        for q in range(n_questions):
            qid = f"q{q}"
            p = 0.8 if good else 0.1
            accepted = bool(rng.random() < p)
            reward = 0.0
            if accepted:
                reward = float(rng.integers(7, 11)) if good else float(rng.integers(1, 4))
            rows.append(ev(s, qid, accepted, reward))
    return rows


def build(label: str):
    return REWARD_MODELS.build(MODEL_SPECS[label])


# ---------------------------------------------------------------- masked rewards (Review Focus #3)


def test_masked_rewards_excluded_not_zeroed():
    base = synthetic_rows()
    masked = []
    zeroed = []
    for i in range(40):
        s = f"mask{i}s"
        masked.append(ev(s, "q0", True, None))
        zeroed.append(ev(s, "q0", True, 0.0))

    clean = build_logreg()
    clean.fit(base)
    with_masked = build_logreg()
    with_masked.fit(base + masked)
    with_zeroed = build_logreg()
    with_zeroed.fit(base + zeroed)

    assert with_masked.reward_head.fingerprint() == clean.reward_head.fingerprint()
    assert with_masked.high_head.fingerprint() == clean.high_head.fingerprint()
    # accepted-but-masked rows still inform the acceptance head
    assert with_masked.accept_head.fingerprint() != clean.accept_head.fingerprint()
    # imputing 0 would have changed the reward head: the test is not vacuous
    assert with_zeroed.reward_head.fingerprint() != clean.reward_head.fingerprint()

    strings = ["bonos", "zzk", "mask3s"]
    a = clean.predict(strings, CTX_A).r_given_accept
    b = with_masked.predict(strings, CTX_A).r_given_accept
    assert np.array_equal(a, b)


def test_unknown_acceptance_rows_are_skipped_by_every_head():
    base = synthetic_rows()
    unknown = []
    for i in range(30):
        unknown.append(ev(f"unk{i}", "q1", None, None))
        unknown.append(ev(f"unr{i}", "q1", None, 0.0))
    clean = build_logreg()
    clean.fit(base)
    noisy = build_logreg()
    noisy.fit(base + unknown)
    assert noisy.accept_head.fingerprint() == clean.accept_head.fingerprint()
    assert noisy.reward_head.fingerprint() == clean.reward_head.fingerprint()
    assert noisy.high_head.fingerprint() == clean.high_head.fingerprint()


# ---------------------------------------------------------------- combined prediction


@pytest.mark.parametrize("label", sorted(MODEL_SPECS))
def test_expected_is_product(label):
    model = build(label)
    model.fit(synthetic_rows())
    pred = model.predict(["bonos", "sonos", "qqqk", "abcdes", "x"], CTX_A)
    assert np.allclose(pred.expected, pred.p_accept * pred.r_given_accept)
    for arr in (pred.p_accept, pred.r_given_accept, pred.expected, pred.expected_std, pred.p_high):
        assert arr.shape == (5,)
        assert np.all(np.isfinite(arr))
    assert np.all((pred.p_accept >= 0.0) & (pred.p_accept <= 1.0))
    # p_high is the unconditional probability of a high-scoring submission
    assert np.all(pred.p_high <= pred.p_accept + 1e-12)
    assert np.all(pred.expected_std >= 0.0)


@pytest.mark.parametrize("label", ["logreg", "hgb"])
def test_single_models_report_zero_epistemic_std(label):
    model = build(label)
    model.fit(synthetic_rows())
    assert np.all(model.predict(["bonos", "qqk"], CTX_A).expected_std == 0.0)


@pytest.mark.parametrize("label", sorted(MODEL_SPECS))
def test_learns_suffix_signal(label):
    model = build(label)
    model.fit(synthetic_rows(n_strings=120))
    rng = np.random.default_rng(99)
    good = []
    bad = []
    for _ in range(40):
        stem = random_string(rng, 4)
        good.append(stem + "s")
        bad.append(stem + "k")
    pg = model.predict(good, CTX_A)
    pb = model.predict(bad, CTX_A)
    assert pg.p_accept.mean() > pb.p_accept.mean() + 0.2
    assert pg.r_given_accept.mean() > pb.r_given_accept.mean() + 1.0
    assert pg.expected.mean() > pb.expected.mean()


@pytest.mark.parametrize("label", sorted(MODEL_SPECS))
def test_predict_without_context_and_empty_input(label):
    model = build(label)
    model.fit(synthetic_rows())
    pred = model.predict(["bonos", "qqk"], None)
    assert pred.expected.shape == (2,)
    assert np.all(np.isfinite(pred.expected))
    empty = model.predict([], CTX_A)
    assert empty.expected.shape == (0,)
    assert empty.p_high.shape == (0,)


# ---------------------------------------------------------------- context ablation


def _with_texts(rows: list[Evaluation], texts: dict[str, str]) -> list[Evaluation]:
    out = []
    for row in rows:
        out.append(
            Evaluation(
                row.candidate,
                row.env_id,
                row.question_id,
                texts[row.question_id],
                row.phase,
                row.accepted,
                row.reward,
            )
        )
    return out


@pytest.mark.parametrize("factory", [build_logreg, build_hgb])
def test_use_context_false_ignores_question_text(factory):
    rows = synthetic_rows()
    texts_one: dict[str, str] = {}
    texts_two: dict[str, str] = {}
    for q in range(6):
        texts_one[f"q{q}"] = f"Name a fruit number {q}"
        texts_two[f"q{q}"] = f"Completely different wording {q * 13} zebra"
    first = factory(use_context=False)
    first.fit(_with_texts(rows, texts_one))
    second = factory(use_context=False)
    second.fit(_with_texts(rows, texts_two))
    assert first.checkpoint_id() == second.checkpoint_id()
    strings = ["bonos", "qqk", "lemons"]
    pa = first.predict(strings, CTX_A)
    pb = first.predict(strings, CTX_B)
    pn = first.predict(strings, None)
    assert np.array_equal(pa.expected, pb.expected)
    assert np.array_equal(pa.expected, pn.expected)
    assert np.array_equal(pa.expected, second.predict(strings, CTX_B).expected)

    # sanity: with context on, the question text does change the fitted state
    third = factory(use_context=True)
    third.fit(_with_texts(rows, texts_one))
    fourth = factory(use_context=True)
    fourth.fit(_with_texts(rows, texts_two))
    assert third.checkpoint_id() != fourth.checkpoint_id()


def test_use_context_false_never_reads_question_text():
    class Exploding:
        def __getattr__(self, name: str):
            raise AssertionError(f"question_text was read ({name})")

    rows = []
    for row in synthetic_rows(n_strings=20, n_questions=2):
        rows.append(
            Evaluation(row.candidate, row.env_id, row.question_id, Exploding(), row.phase, row.accepted, row.reward)
        )
    model = build_logreg(use_context=False)
    model.fit(rows)
    exploding_context = Context.model_construct(env_id="e0", question_id="q0", question_text=Exploding())
    model.predict(["bonos"], exploding_context)


# ---------------------------------------------------------------- degenerate data


def _degenerate_datasets() -> dict[str, list[Evaluation]]:
    data: dict[str, list[Evaluation]] = {}
    data["empty"] = []
    zero_accept = []
    for i in range(50):
        zero_accept.append(ev(f"rej{i}", f"q{i % 5}", False, 0.0))
    data["zero_acceptances"] = zero_accept
    all_accept = []
    for i in range(30):
        all_accept.append(ev(f"acc{i}", f"q{i % 3}", True, float(1 + i % 10)))
    data["all_accepted"] = all_accept
    no_reward = []
    for i in range(40):
        no_reward.append(ev(f"nr{i}", f"q{i % 4}", i % 2 == 0, None))
    data["no_revealed_rewards"] = no_reward
    one_accept = list(zero_accept)
    one_accept.append(ev("lucky", "q0", True, 9.0))
    data["one_acceptance"] = one_accept
    all_high = []
    for i in range(30):
        all_high.append(ev(f"hi{i}", f"q{i % 3}", i % 3 != 0, 9.0 if i % 3 != 0 else 0.0))
    data["all_high"] = all_high
    unknown_accept = []
    for i in range(20):
        unknown_accept.append(ev(f"u{i}", "q0", None, 0.0))
    data["acceptance_never_revealed"] = unknown_accept
    constant_reward = []
    for i in range(30):
        constant_reward.append(ev(f"c{i}", f"q{i % 3}", i % 2 == 0, 4.0 if i % 2 == 0 else 0.0))
    data["constant_reward"] = constant_reward
    return data


DEGENERATE = _degenerate_datasets()


@pytest.mark.parametrize("label", sorted(MODEL_SPECS))
@pytest.mark.parametrize("case", sorted(DEGENERATE))
def test_degenerate_data_never_crashes(label, case):
    model = build(label)
    model.fit(DEGENERATE[case])
    pred = model.predict(["bonos", "rej3", "acc4", "x"], CTX_A)
    for arr in (pred.p_accept, pred.r_given_accept, pred.expected, pred.expected_std, pred.p_high):
        assert arr.shape == (4,)
        assert np.all(np.isfinite(arr))
    assert np.all((pred.p_accept > 0.0) & (pred.p_accept < 1.0))
    assert np.all(pred.r_given_accept > 0.0)
    assert np.allclose(pred.expected, pred.p_accept * pred.r_given_accept)
    assert model.checkpoint_id() != "unfitted"


def test_degenerate_fallback_constants_logreg():
    priors = RewardPriors()
    k = priors.strength

    empty = build_logreg()
    empty.fit([])
    pred = empty.predict(["bonos"], CTX_A)
    assert pred.p_accept[0] == pytest.approx(priors.accept_rate)
    assert pred.r_given_accept[0] == pytest.approx(priors.reward_mean)
    assert pred.p_high[0] == pytest.approx(priors.accept_rate * priors.high_rate)

    zero = build_logreg()
    zero.fit(DEGENERATE["zero_acceptances"])
    p0 = zero.predict(["bonos"], CTX_A).p_accept[0]
    assert p0 == pytest.approx((0 + k * priors.accept_rate) / (50 + k))

    none_revealed = build_logreg()
    none_revealed.fit(DEGENERATE["no_revealed_rewards"])
    r = none_revealed.predict(["bonos"], CTX_A)
    assert r.r_given_accept[0] == pytest.approx(priors.reward_mean)

    one = build_logreg()
    one.fit(DEGENERATE["one_acceptance"])
    r1 = one.predict(["bonos"], CTX_A).r_given_accept[0]
    assert r1 == pytest.approx((9.0 + k * priors.reward_mean) / (1 + k))

    high = build_logreg()
    high.fit(DEGENERATE["all_high"])
    h = high.predict(["bonos"], CTX_A)
    assert h.p_high[0] / h.p_accept[0] == pytest.approx((20 + k * priors.high_rate) / (20 + k))


# ---------------------------------------------------------------- checkpoints and registry


@pytest.mark.parametrize("label", sorted(MODEL_SPECS))
def test_checkpoint_id_is_stable_and_data_dependent(label):
    unfitted = build(label)
    assert unfitted.checkpoint_id() == "unfitted"
    a = build(label)
    a.fit(synthetic_rows(seed=1))
    b = build(label)
    b.fit(synthetic_rows(seed=1))
    c = build(label)
    c.fit(synthetic_rows(seed=2))
    assert a.checkpoint_id() == b.checkpoint_id()
    assert a.checkpoint_id() != c.checkpoint_id()


def test_registry_builds_with_yaml_params():
    model = REWARD_MODELS.build(
        ComponentSpec(name="logreg", params={"use_context": False, "C": 0.5, "reward_alpha": 2.0})
    )
    assert TwoHeadRewardModel in type(model).__mro__
    assert model.use_context is False
    hgb = REWARD_MODELS.build(ComponentSpec(name="hgb", params={"max_iter": 20, "use_context": False}))
    hgb.fit(synthetic_rows(n_strings=20))
    assert hgb.predict(["bonos"], None).expected.shape == (1,)


def test_refit_replaces_state():
    model = build_logreg()
    model.fit(synthetic_rows(seed=1))
    first = model.checkpoint_id()
    model.fit([])
    assert model.checkpoint_id() != first
    assert model.predict(["bonos"], CTX_A).p_accept[0] == pytest.approx(RewardPriors().accept_rate)


def test_hgb_thread_cap_does_not_change_the_fit():
    rows = synthetic_rows(n_strings=40)
    one = build_hgb(n_threads=1, max_iter=20)
    one.fit(rows)
    many = build_hgb(n_threads=None, max_iter=20)
    many.fit(rows)
    assert one.checkpoint_id() == many.checkpoint_id()
    strings = ["bonos", "qqk"]
    assert np.array_equal(one.predict(strings, CTX_A).expected, many.predict(strings, CTX_A).expected)


def test_surrogate_refits_on_early_degenerate_data():
    """Evolution refits logreg repeatedly; early batches often have zero acceptances."""
    model = REWARD_MODELS.build(ComponentSpec(name="logreg", params={}))
    batch: list[Evaluation] = []
    for step in range(4):
        for i in range(10):
            batch.append(ev(f"s{step}x{i}", f"q{i % 3}", False, 0.0))
        model.fit(batch)
        pred = model.predict(["abc", "s0x1"], None)
        assert np.all(np.isfinite(pred.expected))
        assert np.all(pred.p_accept > 0.0)
    batch.append(ev("hit", "q0", True, 9.0))
    model.fit(batch)
    assert np.all(np.isfinite(model.predict(["hit", "abc"], CTX_A).expected))
