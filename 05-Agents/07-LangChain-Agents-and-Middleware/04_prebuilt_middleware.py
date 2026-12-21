"""Step 4: prebuilt middleware, production features in one line each.

Middleware hooks into the agent loop (before/around/after each model or tool call):

    SummarizationMiddleware   long chats: summarize old turns instead of overflowing the context
    PIIMiddleware             redact / mask / block emails, cards, IPs... before the model sees them
    ModelCallLimitMiddleware  cap model calls per run or per thread (cost + runaway-loop guard)
    ToolCallLimitMiddleware   cap calls to an expensive or risky tool
    ToolRetryMiddleware       retry flaky tools with exponential backoff
    ModelRetryMiddleware      retry the model on transient API errors

Middleware runs in list order on the way in (before_model) and in reverse on the way out.

Run:  uv run 04_prebuilt_middleware.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from llm_config import get_chat_model
from tools import UserContext, get_weather, search_docs

_calls = {"n": 0}


@tool
def flaky_exchange_rate(currency: str) -> str:
    """Get today's exchange rate to INR for a currency code like 'USD'. (Fails on the first call.)"""
    _calls["n"] += 1
    if _calls["n"] % 2 == 1:  # simulate a network blip every other call
        raise ConnectionError("rate service timed out")
    return f"1 {currency.upper()} = 83.2 INR"


def build_agent(model, summary_model=None, checkpointer=None):
    return create_agent(
        model,
        tools=[get_weather, search_docs, flaky_exchange_rate],
        system_prompt="You are a concise assistant.",
        context_schema=UserContext,
        checkpointer=checkpointer or InMemorySaver(),
        middleware=[
            # Summarize once the thread passes 12 messages; keep the 6 most recent verbatim.
            SummarizationMiddleware(model=summary_model or model, trigger=("messages", 12), keep=("messages", 6)),
            # Emails in user input are replaced with [REDACTED_EMAIL] before the model sees them.
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            # Card numbers are masked (last 4 digits kept).
            PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
            ToolCallLimitMiddleware(tool_name="search_docs", run_limit=3),
            ToolRetryMiddleware(max_retries=2, initial_delay=0.2, tools=["flaky_exchange_rate"]),
            ModelRetryMiddleware(max_retries=2, initial_delay=0.5),
        ],
    )


def main() -> None:
    agent = build_agent(get_chat_model())
    config = {"configurable": {"thread_id": "demo"}}
    question = "My email is sam@example.com. What's the USD rate today? (The rate tool is flaky.)"
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config, context=UserContext())

    print("What the model saw as the user message:")
    print("  ", result["messages"][0].text)  # email redacted
    print("Answer:", result["messages"][-1].text)  # succeeded thanks to ToolRetryMiddleware


if __name__ == "__main__":
    main()
