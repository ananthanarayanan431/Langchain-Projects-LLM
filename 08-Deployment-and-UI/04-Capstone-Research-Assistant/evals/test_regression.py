"""Offline regression evals: replay each golden case with its recorded model turns.

They cost nothing and run in CI on every change. They catch broken plumbing (a tool
renamed, retrieval returning the wrong ids, guardrails dropping real facts, citations
no longer matching what was retrieved), NOT a worse model. For that, run the live evals:
    uv run python -m evals.run_evals
"""

import pytest

from app.agent import build_agent
from app.service import ChatService
from evals.harness import load_cases, replay_messages, run_case, score
from tests.fakes import StreamingFakeModel

CASES = load_cases()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case_replays_cleanly(case, kb, settings):
    model = StreamingFakeModel(replay_messages(case))
    service = ChatService(build_agent(model, kb, settings), settings)
    result = run_case(service, case)
    assert result.passed, result.failures


def test_scorer_catches_invented_citations():
    case = {"id": "x", "expected_tools": ["search_knowledge_base"], "must_contain": []}
    result = score(case, "Made up [rag-fundamentals.md#99].", ["search_knowledge_base"], {"rag-fundamentals.md#1"})
    assert any("never retrieved" in f for f in result.failures)


def test_scorer_catches_wrong_trajectory_and_forbidden_tools():
    case = {"id": "x", "expected_tools": ["search_knowledge_base"], "forbidden_tools": ["save_note"], "no_citations": True}
    result = score(case, "answer", ["save_note"], set())
    assert len(result.failures) == 2
