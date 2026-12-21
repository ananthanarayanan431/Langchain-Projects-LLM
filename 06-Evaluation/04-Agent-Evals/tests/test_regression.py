"""Regression gate for CI: fail the build if the golden-set pass rate drops.

Default (offline, free, every commit): replay the recorded model turns through the REAL
agent, tools and evaluators. Catches broken tools, renamed tools, prompt plumbing and
evaluator bugs.

RUN_LIVE_EVALS=1 (nightly, costs tokens): call the real model from LLM_MODEL instead,
which catches regressions from model or prompt changes.
"""

import os

import pytest

import cassette
from agent import build_agent
from evaluators import load_dataset, pass_rate
from llm_config.testing import load_script

step1 = load_script("01_run_evals.py")
CASES = load_dataset()
THRESHOLD = float(os.environ.get("EVAL_PASS_THRESHOLD", "0.8"))
LIVE = os.environ.get("RUN_LIVE_EVALS") == "1"


def agent_for_case_factory():
    if LIVE:
        from llm_config import get_chat_model

        agent = build_agent(get_chat_model())
        return lambda case: agent
    recordings = cassette.load()
    return lambda case: build_agent(cassette.replay_model(recordings[case["id"]]))


@pytest.fixture(scope="module")
def results():
    scored, _ = step1.run_suite(agent_for_case_factory(), CASES)
    return {r["id"]: r for r in scored}


def test_every_golden_case_has_a_recording():
    assert set(cassette.load()) == {c["id"] for c in CASES}


@pytest.mark.parametrize("case_id", [c["id"] for c in CASES])
def test_case(results, case_id):
    """One test per case, so the CI log shows exactly which behaviour regressed."""
    r = results[case_id]
    assert r["passed"], f"{case_id}: checks={r['checks']} tools={r['tools']} answer={r['answer']!r}"


def test_pass_rate_above_threshold(results):
    rate = pass_rate(list(results.values()))
    assert rate >= THRESHOLD, f"pass rate {rate:.0%} < threshold {THRESHOLD:.0%}"


def test_a_regression_is_caught():
    """Sanity check of the gate: an agent that skips the refund policy must fail."""
    bad = [{"content": "", "tool_calls": [{"name": "lookup_order", "args": {"order_id": "B200"}}]},
           {"content": "Yes, within 30 days.", "tool_calls": []}]
    case = next(c for c in CASES if c["id"] == "refund-eligible")
    scored, _ = step1.run_suite(lambda c: build_agent(cassette.replay_model(bad)), [case])
    assert not scored[0]["passed"] and not scored[0]["checks"]["trajectory"]
