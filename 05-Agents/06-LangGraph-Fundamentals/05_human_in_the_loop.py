"""Step 5: pause the graph for a human, then resume. No LLM needed.

`interrupt(payload)` inside a node:
  1. saves the state (needs a checkpointer) and stops the run,
  2. returns the payload to the caller under result["__interrupt__"],
  3. later, `invoke(Command(resume=value), same_thread)` restarts THAT node and
     `interrupt(...)` returns `value` this time.
Note: the node re-runs from its first line on resume, so keep side effects AFTER interrupt().

Example: an email agent that must get approval before sending: approve, edit or reject.

Run:  uv run 05_human_in_the_loop.py   (you type the decision)
"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class EmailState(TypedDict):
    to: str
    body: str
    status: str


def draft(state: EmailState) -> dict:
    return {"body": f"Hi {state['to']}, the Q3 report is attached. Thanks!"}


def approve(state: EmailState) -> dict:
    decision = interrupt({"question": "Send this email?", "to": state["to"], "body": state["body"]})
    # Everything below runs only after a human resumes the graph.
    if decision["type"] == "approve":
        return {"status": "approved"}
    if decision["type"] == "edit":
        return {"body": decision["body"], "status": "approved"}
    return {"status": "rejected"}


def send(state: EmailState) -> dict:
    if state["status"] != "approved":
        return {"status": "not sent"}
    return {"status": f"sent to {state['to']}"}  # a real app would call the email API here


def build_graph(checkpointer=None):
    g = StateGraph(EmailState)
    g.add_node("draft", draft)
    g.add_node("approve", approve)
    g.add_node("send", send)
    g.add_edge(START, "draft")
    g.add_edge("draft", "approve")
    g.add_edge("approve", "send")
    g.add_edge("send", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def main() -> None:
    app = build_graph()
    config = {"configurable": {"thread_id": "email-1"}}

    result = app.invoke({"to": "priya@example.com", "body": "", "status": ""}, config)
    request = result["__interrupt__"][0].value
    print("PAUSED. The graph is waiting at:", app.get_state(config).next)
    print(f"  To:   {request['to']}\n  Body: {request['body']}")

    choice = input("\napprove / edit / reject? ").strip().lower() or "approve"
    decision = {"type": choice}
    if choice == "edit":
        decision["body"] = input("New body: ")

    final = app.invoke(Command(resume=decision), config)
    print("\nResult:", final["status"], "|", final["body"])


if __name__ == "__main__":
    main()
