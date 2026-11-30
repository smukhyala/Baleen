"""Tests for scripts/realgame_frozen.py (frozen real-game test v1)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from baleen.core.seeding import make_rng
from baleen.evaluation.registration import sealed_confirmatory_ids
from baleen.evaluation.runner import load_verified_pools

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "realgame_frozen.py"

LIST_A = ["aaa", "bbb", "ccc", "ddd", "eee"]
LIST_B = ["vvv", "www", "xxx", "yyy", "zzz"]
LISTS = {"A": LIST_A, "B": LIST_B}


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("realgame_frozen", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["realgame_frozen"] = module
    spec.loader.exec_module(module)
    return module


def _question(mod, question_no: int, hits: dict[str, tuple[str, str]]) -> list[dict]:
    rows = []
    for guess_no, pair in enumerate(mod.play_order(LIST_A, LIST_B, question_no), start=1):
        answer, points = hits.get(pair[1], ("", ""))
        rows.append({"dive": "", "question_no": str(question_no), "question_text": "", "guess_no": str(guess_no),
                     "string": pair[1], "answer_shown": answer, "points_shown": points})
    return rows


def test_pools_are_dev_only_disjoint_and_verifiable(mod, tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    body = mod.build_pools()
    v2 = json.loads((REPO_ROOT / "data/lexicons/v2_pools.json").read_text())
    assert set(body["dev"]).isdisjoint(body["confirmatory"])
    assert set(body["dev"]) | set(body["confirmatory"]) == set(v2["dev"])
    assert len(body["confirmatory"]) == mod.N_SIM_TEST
    assert not (set(body["dev"]) | set(body["confirmatory"])) & sealed_confirmatory_ids()
    path = tmp_path / "pools.json"
    path.write_text(json.dumps(body))
    load_verified_pools(path)  # hash fields, lexicon digest, sortedness, disjointness
    assert mod.build_pools() == body  # deterministic


def test_committed_pools_file_matches_builder(mod, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    committed = REPO_ROOT / mod.POOLS
    if not committed.exists():
        pytest.skip("pools file not written yet")
    assert json.loads(committed.read_text()) == mod.build_pools()


def test_play_order_interleaves_and_alternates_who_goes_first(mod):
    odd = mod.play_order(LIST_A, LIST_B, 1)
    even = mod.play_order(LIST_A, LIST_B, 2)
    assert [s for _, s in odd] == ["aaa", "vvv", "bbb", "www", "ccc", "xxx", "ddd", "yyy", "eee", "zzz"]
    assert [s for _, s in even] == ["vvv", "aaa", "www", "bbb", "xxx", "ccc", "yyy", "ddd", "zzz", "eee"]
    assert [label for label, _ in odd[:2]] == ["A", "B"]


def test_scores_count_distinct_answers_per_list_including_shared_ones(mod):
    hits = {
        "aaa": ("Krill", "7"),
        "bbb": ("krill ", "7"),  # same answer again within list A: counted once
        "ccc": ("Squid", "3"),
        "vvv": ("krill", "7"),  # list B hits the same answer: counted for B too
        "zzz": ("Clam", "2"),
    }
    scores = mod.score_question(_question(mod, 1, hits), LISTS)
    assert scores == {"A": 10.0, "B": 9.0}


def test_rejected_strings_score_zero(mod):
    scores = mod.score_question(_question(mod, 2, {}), LISTS)
    assert scores == {"A": 0.0, "B": 0.0}


def test_validate_rejects_a_string_out_of_frozen_order(mod):
    rows = _question(mod, 1, {})
    rows[0]["string"] = "zzz"
    with pytest.raises(SystemExit):
        mod.validate_dive(rows, LISTS, "dive.csv")


def test_validate_rejects_answer_without_points(mod):
    rows = _question(mod, 1, {"aaa": ("krill", "")})
    with pytest.raises(SystemExit):
        mod.validate_dive(rows, LISTS, "dive.csv")


def test_select_list_takes_best_validation_seed_lowest_on_ties(mod):
    rows = []
    val_by_seed = {0: 1.0, 1: 3.0, 2: 3.0}
    for seed, val in val_by_seed.items():
        for rank in range(6):
            rows.append({"method": "E_fs", "D": "8000", "rank": str(rank), "discovery_seed": str(seed),
                         "string": f"s{seed}r{rank}", "val_mean": str(val)})
    seed, chosen, scores = mod.select_list(rows, "E_fs")
    assert seed == 1
    assert [r["string"] for r in chosen] == ["s1r0", "s1r1", "s1r2", "s1r3", "s1r4"]
    assert scores == {0: 1.0, 1: 3.0, 2: 3.0}


def test_e_process_false_positive_rate_under_symmetric_null(mod):
    rng = make_rng(0, "test", "realgame_null")
    n_runs = 400
    n_dives = 120
    crossed = 0
    for _ in range(n_runs):
        magnitudes = rng.gamma(2.0, 3.0, size=n_dives)
        signs = rng.choice([-1.0, 1.0], size=n_dives)
        path = mod.e_process(list(magnitudes * signs))
        if max(path) >= 1.0 / mod.ALPHA:
            crossed += 1
    assert crossed / n_runs <= 0.05 + 0.02  # Ville: at most alpha, plus Monte-Carlo slack


def test_e_process_detects_a_strong_consistent_effect(mod):
    rng = make_rng(0, "test", "realgame_alt")
    diffs = list(rng.normal(6.0, 4.0, size=40))
    path = mod.e_process(diffs)
    assert max(path) >= 1.0 / mod.ALPHA
    assert mod.e_process([0.0, 0.0, 0.0]) == [1.0, 1.0, 1.0]  # ties carry no evidence


GOOD_PASTE = """
2026-12-01
Q1 (Name a sea creature): aaa = Krill 7, vvv = krill 7, ccc = Squid 3
Q2: none
Q3: skipped
q4: zzz = sea urchin 2
Q5: None
Q6: bbb = Cod 1
Q7: none
"""


def test_paste_builds_rows_in_frozen_order_with_unlisted_strings_rejected(mod):
    dive, rows = mod.parse_paste(GOOD_PASTE, LISTS)
    assert dive == "2026-12-01"
    played = sorted({int(r["question_no"]) for r in rows})
    assert played == [1, 2, 4, 5, 6, 7]  # Q3 skipped -> no rows
    mod.validate_dive(rows, LISTS, "paste")
    q1 = [r for r in rows if r["question_no"] == "1"]
    assert q1[0]["question_text"] == "Name a sea creature"
    by_string = {r["string"]: (r["answer_shown"], r["points_shown"]) for r in q1}
    assert by_string["aaa"] == ("Krill", "7") and by_string["vvv"] == ("krill", "7")
    assert by_string["bbb"] == ("", "")  # not listed -> rejected
    q4 = {r["string"]: r["answer_shown"] for r in rows if r["question_no"] == "4"}
    assert q4["zzz"] == "sea urchin"  # answers may contain spaces
    scores = mod.score_question(q1, LISTS)
    assert scores == {"A": 10.0, "B": 7.0}


@pytest.mark.parametrize(
    ("paste", "message"),
    [
        ("Q1: none", "dive date"),
        ("2026-12-01\nQ1: none\nQ2: none", "missing"),
        ("2026-12-01\n" + "\n".join(f"Q{i}: none" for i in range(1, 8)) + "\nQ2: none", "twice"),
        ("2026-12-01\nQ1: qqq = Krill 7\n" + "\n".join(f"Q{i}: none" for i in range(2, 8)), "frozen"),
        ("2026-12-01\nQ1: aaa = Krill\n" + "\n".join(f"Q{i}: none" for i in range(2, 8)), "cannot read"),
        ("2026-12-01\nQ9: none", "outside"),
    ],
)
def test_paste_rejects_ambiguous_input(mod, paste, message):
    with pytest.raises(SystemExit, match=message):
        mod.parse_paste(paste, LISTS)
