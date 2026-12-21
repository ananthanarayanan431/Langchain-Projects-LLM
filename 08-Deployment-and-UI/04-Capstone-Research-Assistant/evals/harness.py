"""Score one golden case against the agent. (Agent evals: 06-Evaluation/04-Agent-Evals.)

Checks, in order of how cheap and reliable they are:
  trajectory   expected tools were called in order; forbidden tools were never called
  content      required phrases appear in the answer
  citations    every cited id was really retrieved (no invented sources), and the
               expected source file is among them; or no citations when none are expected
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.messages import AIMessage

from llm_config.testing import ai, tool_call

GOLDEN_SET = Path(__file__).with_name("golden_set.jsonl")
CITATION = re.compile(r"\[([\w.\-]+\.md#\d+)\]")


def load_cases() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_SET.read_text().splitlines() if line.strip()]


def replay_messages(case: dict) -> list[AIMessage]:
    """The recorded model turns for a case, used to run it offline with a scripted model."""
    turns = []
    for step in case["replay"]:
        turns.append(tool_call(step["tool"], **step["args"]) if "tool" in step else ai(step["answer"]))
    return turns


@dataclass
class CaseResult:
    case_id: str
    answer: str
    tools_called: list[str]
    retrieved_ids: set[str]
    cited_ids: list[str]
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(name in it for name in expected)


def score(case: dict, answer: str, tools_called: list[str], retrieved_ids: set[str]) -> CaseResult:
    cited = CITATION.findall(answer)
    result = CaseResult(case["id"], answer, tools_called, retrieved_ids, cited)
    fail = result.failures.append
    lower = answer.lower()

    if not _is_subsequence(case.get("expected_tools", []), tools_called):
        fail(f"trajectory: expected {case['expected_tools']} in order, got {tools_called}")
    for name in case.get("forbidden_tools", []):
        if name in tools_called:
            fail(f"trajectory: forbidden tool {name} was called")
    for phrase in case.get("must_contain", []):
        if phrase.lower() not in lower:
            fail(f"content: missing '{phrase}'")
    if case.get("must_contain_any") and not any(p.lower() in lower for p in case["must_contain_any"]):
        fail(f"content: none of {case['must_contain_any']}")
    if case.get("no_citations"):
        if cited:
            fail(f"citations: expected none, got {cited}")
    else:
        if not cited:
            fail("citations: answer has no citation")
        invented = [c for c in cited if c not in retrieved_ids]
        if invented:
            fail(f"citations: cited ids that were never retrieved {invented}")
        sources = {c.split("#")[0] for c in cited}
        for src in case.get("expected_sources", []):
            if src not in sources:
                fail(f"citations: expected a citation from {src}, got {sorted(sources)}")
    return result


def run_case(service, case: dict, thread_id: str | None = None) -> CaseResult:
    """Ask the question through the real ChatService and score what came back."""
    thread_id = thread_id or f"eval-{case['id']}"
    events = list(service.chat(thread_id, case["question"]))
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    tools_called = [e["name"] for e in events if e["type"] == "tool_call"]
    # read full tool outputs from the thread (stream events are truncated for the UI)
    messages = service.agent.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    retrieved = set()
    for m in messages:
        if m.type == "tool" and m.name == "search_knowledge_base":
            retrieved.update(re.findall(r"^\[([\w.\-]+\.md#\d+)\]", str(m.content), re.MULTILINE))
    errors = [e["message"] for e in events if e["type"] == "error"]
    result = score(case, answer, tools_called, retrieved)
    result.failures.extend(f"error: {msg}" for msg in errors)
    return result
