"""Step 3: run nodes in parallel and merge the results (map-reduce). No LLM needed.

Two ways to go parallel:
  * Static  : several edges leaving one node -> those nodes run in the same step.
  * Dynamic : a router returns a list of `Send(node, payload)`, one per item. The number of
              parallel workers is decided at run time (e.g. one per document or sub-question).
Parallel branches write to the same key, so that key MUST have a reducer (operator.add),
otherwise LangGraph raises an error: it can't know which update should win.

Run:  uv run 03_parallel_fan_out.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


# ---------------------------------------------------------------- static fan-out
class ReviewState(TypedDict):
    code: str
    findings: Annotated[list[str], operator.add]


def style_check(state: ReviewState) -> dict:
    return {"findings": ["style: line too long"] if len(state["code"]) > 40 else []}


def security_check(state: ReviewState) -> dict:
    return {"findings": ["security: eval() is dangerous"] if "eval(" in state["code"] else []}


def summarize(state: ReviewState) -> dict:
    return {"findings": [f"summary: {len(state['findings'])} issue(s) found"]}


def build_static():
    g = StateGraph(ReviewState)
    g.add_node("style_check", style_check)
    g.add_node("security_check", security_check)
    g.add_node("summarize", summarize)
    g.add_edge(START, "style_check")      # both start together ...
    g.add_edge(START, "security_check")
    g.add_edge(["style_check", "security_check"], "summarize")  # ... and summarize waits for both
    g.add_edge("summarize", END)
    return g.compile()


# ---------------------------------------------------------------- dynamic fan-out (Send)
class ResearchState(TypedDict):
    questions: list[str]
    answers: Annotated[list[str], operator.add]


def answer_one(payload: dict) -> dict:
    """A worker gets only its own payload, not the whole state."""
    q = payload["question"]
    return {"answers": [f"{q} -> {len(q)} characters"]}


def fan_out(state: ResearchState) -> list[Send]:
    return [Send("answer_one", {"question": q}) for q in state["questions"]]


def build_dynamic():
    g = StateGraph(ResearchState)
    g.add_node("answer_one", answer_one)
    g.add_conditional_edges(START, fan_out, ["answer_one"])
    g.add_edge("answer_one", END)
    return g.compile()


def main() -> None:
    out = build_static().invoke({"code": "result = eval(user_input)  # quick hack for demo", "findings": []})
    print("Static fan-out findings:", *out["findings"], sep="\n  ")

    out = build_dynamic().invoke({"questions": ["What is RAG?", "Why use LangGraph?", "What is MCP?"], "answers": []})
    print("\nDynamic fan-out (one worker per question):", *out["answers"], sep="\n  ")


if __name__ == "__main__":
    main()
