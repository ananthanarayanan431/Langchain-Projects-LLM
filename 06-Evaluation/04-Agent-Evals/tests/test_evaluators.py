"""Unit tests for the evaluators themselves. An eval with a bug is worse than no eval."""

import pytest

from evaluators import (JudgeScore, contains_all, contains_none, exact_match, get_trajectory,
                        judge_passes, llm_judge, trajectory_match)
from llm_config.testing import FakeToolModel, ai, load_script, tool_call


def test_answer_checks_ignore_case_spacing_and_trailing_punctuation():
    assert exact_match("  Shipped,   arriving soon. ", "shipped, arriving soon")
    assert contains_all("Order A100 has SHIPPED (2 days)", ["shipped", "2 days"])
    assert not contains_all("Order A100 has shipped", ["shipped", "2 days"])
    assert contains_none("No refund possible", ["yes, you can"])
    assert not contains_none("Yes, you can get a refund", ["yes, you can"])


@pytest.mark.parametrize("actual, expected, mode, ok", [
    (["a", "b"], ["a", "b"], "strict", True),
    (["b", "a"], ["a", "b"], "strict", False),
    (["b", "a"], ["a", "b"], "unordered", True),
    (["a", "a", "b"], ["a", "b"], "unordered", False),   # a repeated call is a difference
    (["a"], ["a", "b"], "subset", True),
    (["a", "c"], ["a", "b"], "subset", False),           # 'c' was never allowed
    (["a", "b", "c"], ["a", "b"], "superset", True),
    (["a"], ["a", "b"], "superset", False),              # required 'b' missing
    ([], [], "strict", True),
])
def test_trajectory_modes(actual, expected, mode, ok):
    assert trajectory_match(actual, expected, mode) is ok


def test_trajectory_rejects_unknown_mode():
    with pytest.raises(ValueError):
        trajectory_match([], [], "fuzzy")


def test_get_trajectory_reads_tool_calls_in_order():
    messages = [tool_call("lookup_order", order_id="A1"), tool_call("get_refund_policy"), ai("done")]
    assert get_trajectory(messages) == ["lookup_order", "get_refund_policy"]


def test_llm_judge_returns_a_validated_rubric_score():
    judge = FakeToolModel([tool_call("JudgeScore", reasoning="Facts match.", correctness=5,
                                     helpfulness=4, grounded=True)])
    score = llm_judge(judge, "q", "answer", "reference")
    assert isinstance(score, JudgeScore) and judge_passes(score)


def test_judge_gate_requires_correctness_and_grounding():
    base = dict(reasoning="r", helpfulness=5)
    assert not judge_passes(JudgeScore(correctness=5, grounded=False, **base))   # hallucinated extra fact
    assert not judge_passes(JudgeScore(correctness=3, grounded=True, **base))
    with pytest.raises(ValueError):
        JudgeScore(correctness=9, grounded=True, **base)                         # outside the 1-5 scale


def test_calibration_measures_judge_human_agreement():
    calib = load_script("02_llm_as_judge.py")
    rows = [
        {"id": "a", "question": "q", "answer": "x", "reference": "r", "human_pass": True},
        {"id": "b", "question": "q", "answer": "y", "reference": "r", "human_pass": False},
    ]
    judge = FakeToolModel([  # judge passes both: agrees on 'a', disagrees on 'b' (e.g. verbosity bias)
        tool_call("JudgeScore", reasoning="ok", correctness=5, helpfulness=5, grounded=True),
        tool_call("JudgeScore", reasoning="ok", correctness=4, helpfulness=5, grounded=True),
    ])
    report = calib.calibrate(judge, rows)
    assert report["agreement"] == 0.5
    assert [d["judge"] for d in report["details"]] == [True, True]
