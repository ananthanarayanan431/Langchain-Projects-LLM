"""Evaluators for an agent: is the answer right, and did it take the right path to get there?

Deterministic checks (cheap, exact, run on every commit):
  * exact_match / contains_all / contains_none  -> the final answer
  * trajectory_match                             -> the sequence of tools the agent called
Model-graded check (flexible, costs tokens, must be calibrated):
  * llm_judge -> a rubric score from another model
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

TrajectoryMode = Literal["strict", "unordered", "subset", "superset"]


# --- final-answer checks ----------------------------------------------------
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .!")


def exact_match(answer: str, expected: str) -> bool:
    return normalize(answer) == normalize(expected)


def contains_all(answer: str, phrases: list[str]) -> bool:
    return all(normalize(p) in normalize(answer) for p in phrases)


def contains_none(answer: str, phrases: list[str]) -> bool:
    return not any(normalize(p) in normalize(answer) for p in phrases)


# --- trajectory checks --------------------------------------------------------
def get_trajectory(messages) -> list[str]:
    """Tool names in the order the agent called them."""
    return [call["name"] for m in messages for call in (getattr(m, "tool_calls", None) or [])]


def trajectory_match(actual: list[str], expected: list[str], mode: TrajectoryMode = "strict") -> bool:
    """
    strict    same tools, same order, same count       (deterministic workflows)
    unordered same tools and counts, any order         (independent lookups)
    subset    only expected tools were used, maybe fewer (forbid surprise tools)
    superset  every expected tool was used, extras OK  (must-do steps)
    """
    if mode == "strict":
        return actual == expected
    if mode == "unordered":
        return Counter(actual) == Counter(expected)
    if mode == "subset":
        return set(actual) <= set(expected)
    if mode == "superset":
        return set(expected) <= set(actual)
    raise ValueError(f"unknown mode {mode!r}")


# --- LLM-as-judge ----------------------------------------------------------------
class JudgeScore(BaseModel):
    """Rubric scores returned by the judge model."""

    reasoning: str = Field(description="Two sentences explaining the scores. Write this FIRST.")
    correctness: int = Field(ge=1, le=5, description="1 = wrong, 5 = fully matches the reference facts")
    helpfulness: int = Field(ge=1, le=5, description="1 = useless, 5 = directly resolves the request")
    grounded: bool = Field(description="True if every fact in the answer is supported by the reference")


JUDGE_PROMPT = """You are grading a customer-support answer. Be strict and consistent.

Question: {question}
Reference answer (ground truth): {reference}
Answer to grade: {answer}

Rubric:
- correctness: do the facts match the reference? Ignore wording and length.
- helpfulness: does it resolve the request without unnecessary text?
- grounded: false if the answer states ANY fact not supported by the reference.
Score the content, not the style. A longer answer is not a better answer."""


def llm_judge(model, question: str, answer: str, reference: str) -> JudgeScore:
    grader = model.with_structured_output(JudgeScore)
    return grader.invoke(JUDGE_PROMPT.format(question=question, reference=reference, answer=answer))


def judge_passes(score: JudgeScore, min_correctness: int = 4) -> bool:
    return score.correctness >= min_correctness and score.grounded


# --- running a dataset -------------------------------------------------------------
def load_dataset(path: str | Path = "golden/dataset.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_case(agent, case: dict) -> list:
    """Ask the agent the case's question; return the full message list."""
    return agent.invoke({"messages": [{"role": "user", "content": case["question"]}]})["messages"]


def score_case(case: dict, messages) -> dict:
    """Apply every deterministic check to one finished conversation."""
    answer = messages[-1].text
    tools = get_trajectory(messages)
    checks = {
        "answer_contains": contains_all(answer, case.get("must_include", [])),
        "answer_avoids": contains_none(answer, case.get("must_not_include", [])),
        "trajectory": trajectory_match(tools, case["expected_tools"], case.get("trajectory_mode", "strict")),
    }
    return {"id": case["id"], "answer": answer, "tools": tools, "checks": checks, "passed": all(checks.values())}


def evaluate_case(agent, case: dict) -> dict:
    return score_case(case, run_case(agent, case))


def pass_rate(results: list[dict]) -> float:
    return sum(r["passed"] for r in results) / len(results) if results else 0.0
