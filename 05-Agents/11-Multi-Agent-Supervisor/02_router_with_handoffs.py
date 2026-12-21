"""Step 2: a router with handoffs, built as an explicit LangGraph graph.

Use this shape when requests clearly belong to one team (support desks, IT helpdesks):
one cheap routing decision, then a focused specialist. Handoffs cover the cases where
triage guessed wrong, and the graph caps them so agents cannot ping-pong forever.

Run:  uv run 02_router_with_handoffs.py "The dashboard is very slow today"
      uv run 02_router_with_handoffs.py "Why is invoice INV-1002 marked overdue?"
"""

import sys

from llm_config import get_chat_model
from router import build_router


def handle(graph, request: str) -> dict:
    final = {}
    for update in graph.stream({"messages": [{"role": "user", "content": request}]}, stream_mode="updates"):
        for node, changes in update.items():
            final.update(changes or {})
            print(f"  [{node}] department={(changes or {}).get('department', '-')}")
    return final


def main() -> None:
    request = " ".join(sys.argv[1:]) or "The dashboard is very slow, and also: is invoice INV-1002 paid?"
    result = handle(build_router(get_chat_model()), request)
    print("\n" + result["messages"][-1].text)


if __name__ == "__main__":
    main()
