import random

import pytest

from aicourse.llm import MockLLM
from eval_harness import (Case, biased_pairwise_judge, careful_system, chatty_system, cohens_kappa, contains_answer,
                          contaminated, exact_match, llm_judge, make_cases, make_memorizer, mcnemar_p_value, normalize,
                          paired_difference, position_consistency, run_eval, token_f1, weak_system, wilson_interval)


def test_normalize_follows_the_squad_convention():
    assert normalize("The Red  Ball!") == "red ball"
    assert normalize("an apple, a pear.") == "apple pear"
    assert normalize("theory") == "theory"                          # 'the' only as a whole word


def test_metrics():
    assert exact_match("The ball.", "ball") == 1.0 and exact_match("a red ball", "ball") == 0.0
    assert token_f1("a red ball", "ball") == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert token_f1("", "") == 1.0 and token_f1("cat", "dog") == 0.0
    assert contains_answer("the answer is mia.", "mia") == 1.0
    assert contains_answer("the answer is miami.", "mia") == 0.0   # whole words only


def test_wilson_interval():
    low, high = wilson_interval(94, 100)
    assert low < 0.94 < high and high < 1
    low, high = wilson_interval(100, 100)
    assert high == pytest.approx(1.0) and 0.95 < low < 1            # a perfect score still has uncertainty
    assert wilson_interval(0, 0) == (0.0, 1.0)
    narrow, wide = wilson_interval(800, 1000), wilson_interval(80, 100)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_paired_difference_and_mcnemar():
    a, b = [1.0] * 50 + [0.0] * 50, [1.0] * 70 + [0.0] * 30
    mean, (low, high) = paired_difference(a, b)
    assert mean == pytest.approx(0.2) and low > 0 and high < 0.35
    assert mcnemar_p_value([True] * 10, [True] * 10) == 1.0
    assert mcnemar_p_value([False] * 20, [True] * 20) < 1e-5
    assert mcnemar_p_value([True, False] * 10, [False, True] * 10) == 1.0     # wins and losses cancel
    assert mcnemar_p_value([False] * 2 + [True] * 8, [True] * 10) == pytest.approx(0.5)


def test_cases_are_answerable_and_tagged():
    cases = make_cases(60)
    assert len(cases) == 60 and {c.tags[0] for c in cases} == {"who", "what", "where"}
    assert all(c.answer in c.question.split("\n")[0] for c in cases)
    assert make_cases(60) == cases


def test_harness_scores_known_systems_exactly():
    cases = make_cases(120)
    careful, chatty, weak = (run_eval(n, f, cases) for n, f in
                             (("c", careful_system), ("t", chatty_system), ("w", weak_system)))
    assert careful.mean("exact", "who") == careful.mean("exact", "what") == 1.0
    assert careful.mean("exact", "where") < 1.0
    assert chatty.mean("exact") == 0.0 and chatty.mean("contains") == careful.mean("exact")
    who = sum("who" in c.tags for c in cases) / len(cases)
    assert weak.mean("exact") == pytest.approx(who)


def test_a_crash_counts_as_a_wrong_answer():
    def flaky(question):
        raise RuntimeError("timeout")
    report = run_eval("flaky", flaky, make_cases(10))
    assert report.mean("exact") == 0.0 and len(report.predictions) == 10
    assert len(report.failures(limit=3)) == 3


def test_contamination_check_finds_leaked_questions():
    cases = make_cases(100)
    text = "\n".join(c.question for c in cases[:20]) + "\nunrelated text about something else entirely"
    assert contaminated(cases, text) == {c.id for c in cases[:20]}
    memorizer = run_eval("m", make_memorizer(cases[:20], weak_system), cases)
    assert all(memorizer.scores["exact"][c.id] == 1.0 for c in cases[:20])


def test_llm_judge_parses_verdicts_and_refuses_to_guess():
    case = Case("x", "mia found a ball.\nquestion: what did mia find?", "ball")
    llm = MockLLM(["VERDICT: CORRECT", "verdict: incorrect", "I think it's fine"])
    assert llm_judge(llm, case.question, case.answer, "a ball") == 1.0
    assert "reference answer: ball" in llm.calls[0]["messages"][0]["content"]
    assert llm_judge(llm, case.question, case.answer, "a key") == 0.0
    assert llm_judge(llm, case.question, case.answer, "ball") is None
    assert llm_judge(MockLLM(fail_times=1), case.question, case.answer, "ball") is None


def test_cohens_kappa():
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    # 90% raw agreement when both raters say "yes" 90% of the time is no better than chance.
    a = [1] * 9 + [0]
    assert cohens_kappa(a, [1] * 10) == pytest.approx(0.0)


def test_position_consistency_reveals_order_bias():
    cases = make_cases(150)
    same_length = [(c.question, c.answer, c.answer.upper(), c.answer) for c in cases]
    assert position_consistency(biased_pairwise_judge, same_length) < 0.6
    one_right = [(c.question, c.answer, "no idea", c.answer) for c in cases]
    assert position_consistency(biased_pairwise_judge, one_right) > 0.75
    choice = biased_pairwise_judge("q", "short", "a much longer answer", "zzz", random.Random(0))
    assert choice in (0, 1)
