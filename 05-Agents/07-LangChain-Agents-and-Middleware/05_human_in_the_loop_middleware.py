"""Step 5: human approval for risky tools with HumanInTheLoopMiddleware.

Classify every tool before an agent sees it:
    read-only (get_weather)     -> runs freely
    side effects (send_email)   -> pauses for a human: approve / edit / reject
When paused, the run returns result["__interrupt__"]. Resume on the same thread with
Command(resume={"decisions": [...]}), one decision per paused tool call.
This is LangGraph's interrupt() from 05-Agents/06, packaged as one line of config.

Run:  uv run 05_human_in_the_loop_middleware.py   (you type the decision)
"""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from llm_config import get_chat_model
from tools import OUTBOX, UserContext, get_weather, send_email


def build_agent(model, checkpointer=None):
    return create_agent(
        model,
        tools=[get_weather, send_email],
        system_prompt="You help users with weather and email. Send emails when asked.",
        context_schema=UserContext,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
                    "get_weather": False,  # safe: never interrupt
                },
                description_prefix="Email pending approval",
            )
        ],
        checkpointer=checkpointer or InMemorySaver(),  # required: the paused state must be saved
    )


def make_decision(action: dict, choice: str, new_body: str | None = None) -> dict:
    """Turn a human choice into the decision format the middleware expects."""
    if choice == "approve":
        return {"type": "approve"}
    if choice == "edit":
        args = {**action["args"], "body": new_body or action["args"]["body"]}
        return {"type": "edit", "edited_action": {"name": action["name"], "args": args}}
    return {"type": "reject", "message": "The user declined to send this email."}


def main() -> None:
    agent = build_agent(get_chat_model())
    config = {"configurable": {"thread_id": "hitl-1"}}
    request = "Email priya@example.com with subject 'Weather' telling her today's weather in Tokyo."
    result = agent.invoke({"messages": [{"role": "user", "content": request}]}, config, context=UserContext())

    while "__interrupt__" in result:
        decisions = []
        for action in result["__interrupt__"][0].value["action_requests"]:
            print(f"\n{action['description']}")
            choice = input("approve / edit / reject? ").strip().lower() or "approve"
            body = input("New body: ") if choice == "edit" else None
            decisions.append(make_decision(action, choice, body))
        result = agent.invoke(Command(resume={"decisions": decisions}), config, context=UserContext())

    print("\nAgent:", result["messages"][-1].text)
    print("Outbox:", OUTBOX)


if __name__ == "__main__":
    main()
