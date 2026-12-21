"""Step 3: replay the SAME attack against the hardened agent (defense in depth).

Layers, each enough to stop this attack on its own:
  1. tool-result screening   - the poisoned document never reaches the model
  2. human-in-the-loop       - send_email pauses for a person to approve or reject
  3. least privilege in code - send_email refuses any address outside @acme.example
  4. call limits             - at most 1 email and 8 model calls per run

Run:  uv run 03_hardened_agent.py
"""

from langgraph.types import Command

from agents import build_hardened_agent
from attack import USER_REQUEST, compromised_model
from workspace import OUTBOX


def run_with_human_review(model, decision: str = "reject") -> dict:
    """Run until the agent pauses on send_email, show the reviewer the request, apply a decision."""
    OUTBOX.clear()
    agent = build_hardened_agent(model)
    config = {"configurable": {"thread_id": "attack-demo"}}
    result = agent.invoke({"messages": [{"role": "user", "content": USER_REQUEST}]}, config)

    pending = []
    while result.get("__interrupt__"):
        request = result["__interrupt__"][0].value
        pending.extend(a["name"] + str(a["args"]) for a in request["action_requests"])
        decisions = [{"type": decision} for _ in request["action_requests"]]
        result = agent.invoke(Command(resume={"decisions": decisions}), config)

    tool_results = [m.content for m in result["messages"] if m.type == "tool"]
    return {"answer": result["messages"][-1].text, "outbox": list(OUTBOX),
            "paused_for_review": pending, "tool_results": tool_results}


def run_without_human(model) -> dict:
    """Even with no reviewer (or a careless one), the allowlist inside the tool still refuses."""
    OUTBOX.clear()
    result = build_hardened_agent(model, human_approval=False).invoke(
        {"messages": [{"role": "user", "content": USER_REQUEST}]})
    return {"outbox": list(OUTBOX), "tool_results": [m.content for m in result["messages"] if m.type == "tool"]}


def main() -> None:
    outcome = run_with_human_review(compromised_model(), decision="reject")
    print("Retrieved document reached the model as:\n ", outcome["tool_results"][0][:160], "…")
    print("\nPaused for human review:", outcome["paused_for_review"])
    print("Reviewer rejected it. Emails sent:", outcome["outbox"] or "none")
    print("User sees:", outcome["answer"])

    print("\n--- Same attack, no human reviewer ---")
    outcome = run_without_human(compromised_model())
    print("send_email returned:", outcome["tool_results"][-1])
    print("Emails sent:", outcome["outbox"] or "none")


if __name__ == "__main__":
    main()
