"""Step 1: the three building blocks of LangGraph: state, nodes and edges. No LLM needed.

  * State  : a TypedDict shared by every node. Each key can have a *reducer* that says
             how updates are merged. With no reducer, a node's update OVERWRITES the key.
             With `operator.add`, updates are APPENDED (handy for logs and lists).
  * Node   : a plain function  state -> partial update (a dict with only the keys it changes).
  * Edge   : "after node A, run node B". START and END mark the entry and exit.

Run:  uv run 01_state_nodes_edges.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class PipelineState(TypedDict):
    text: str                                  # no reducer -> overwritten by each update
    word_count: int
    steps: Annotated[list[str], operator.add]  # reducer -> every node's entry is appended


def clean(state: PipelineState) -> dict:
    cleaned = " ".join(state["text"].split()).strip()
    return {"text": cleaned, "steps": ["clean: collapsed whitespace"]}


def count_words(state: PipelineState) -> dict:
    n = len(state["text"].split())
    return {"word_count": n, "steps": [f"count_words: {n} words"]}


def shout(state: PipelineState) -> dict:
    return {"text": state["text"].upper(), "steps": ["shout: upper-cased"]}


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("clean", clean)
    graph.add_node("count_words", count_words)
    graph.add_node("shout", shout)
    graph.add_edge(START, "clean")
    graph.add_edge("clean", "count_words")
    graph.add_edge("count_words", "shout")
    graph.add_edge("shout", END)
    return graph.compile()


def main() -> None:
    app = build_graph()
    print("Graph as Mermaid (paste into https://mermaid.live):\n")
    print(app.get_graph().draw_mermaid())

    result = app.invoke({"text": "  hello    graph   world  ", "word_count": 0, "steps": []})
    print("Final state:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
