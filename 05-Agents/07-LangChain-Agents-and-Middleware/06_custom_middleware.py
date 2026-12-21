"""Step 6: write your own middleware with decorators.

    @before_model    runs before every model call     -> logging, trimming, guardrails
    @wrap_tool_call  wraps every tool call            -> timing, caching, blocking, auditing
    @dynamic_prompt  builds the system prompt per call -> personalise by user/role/context

Each decorator turns a plain function into middleware you add to `middleware=[...]`.

Run:  uv run 06_custom_middleware.py
"""

import time

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain_core.messages import ToolMessage

from llm_config import get_chat_model
from tools import UserContext, get_weather, search_docs, send_email

AUDIT_LOG: list[str] = []
BLOCKED_TOOLS = {"send_email"}  # e.g. students may not send email


@before_model
def log_model_call(state, runtime) -> None:
    """Record how big the context is before each model call. Return None = change nothing."""
    AUDIT_LOG.append(f"model call with {len(state['messages'])} messages")
    return None


@wrap_tool_call
def time_and_guard_tools(request, handler):
    """Block forbidden tools; time the rest. `handler(request)` runs the real tool."""
    name = request.tool_call["name"]
    if name in BLOCKED_TOOLS:
        AUDIT_LOG.append(f"blocked {name}")
        return ToolMessage(content=f"Error: '{name}' is not allowed for this user.",
                           tool_call_id=request.tool_call["id"])
    start = time.perf_counter()
    result = handler(request)
    AUDIT_LOG.append(f"tool {name} took {(time.perf_counter() - start) * 1000:.1f} ms")
    return result


@dynamic_prompt
def prompt_for_role(request: ModelRequest) -> str:
    """Pick the system prompt from the runtime context on every model call."""
    ctx: UserContext = request.runtime.context
    if ctx and ctx.role == "teacher":
        return f"You assist {ctx.user_name}, a teacher. Be detailed and suggest exercises."
    return f"You assist {ctx.user_name if ctx else 'a learner'}, a student. Explain simply, in 2 sentences."


def build_agent(model):
    return create_agent(
        model,
        tools=[get_weather, search_docs, send_email],
        context_schema=UserContext,
        middleware=[log_model_call, time_and_guard_tools, prompt_for_role],
    )


def main() -> None:
    agent = build_agent(get_chat_model())
    question = "What do my notes say about LangGraph? Then email the summary to me@example.com."
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          context=UserContext(user_name="Ravi", role="student"))
    print("Answer:", result["messages"][-1].text)
    print("\nAudit log:", *AUDIT_LOG, sep="\n  ")


if __name__ == "__main__":
    main()
