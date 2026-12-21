"""Step 2: LangSmith, hosted tracing switched on with environment variables only.

LangChain sends traces to LangSmith automatically when these are set (repo-root .env):
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...        (free tier: https://smith.langchain.com)
    LANGSMITH_PROJECT=llm-engineering-course
No code changes are needed. This script also shows how to make traces *searchable*
with run names, tags and metadata, and how to trace plain Python with @traceable.

Run:  uv run 02_langsmith_tracing.py
"""

import os

from langsmith import traceable

import llm_config  # noqa: F401  (loads LANGSMITH_* from the repo-root .env)
from agent import build_agent
from llm_config import get_chat_model


def langsmith_enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true" and bool(os.environ.get("LANGSMITH_API_KEY"))


def run_config(user_id: str, feature: str) -> dict:
    """Per-call config: a readable run name, tags to filter on and metadata to group by."""
    return {
        "run_name": f"weather-agent:{feature}",
        "tags": ["weather-agent", f"feature:{feature}", "env:dev"],
        "metadata": {"user_id": user_id, "app_version": "1.0.0"},
    }


@traceable(name="answer_question", run_type="chain")
def answer_question(agent, question: str, user_id: str) -> str:
    """@traceable wraps any function: it becomes the parent span of everything inside it."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config=run_config(user_id, feature="compare"))
    return result["messages"][-1].text


def main() -> None:
    if not langsmith_enabled():
        print("LangSmith is off. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in the repo-root .env,\n"
              "then re-run. (Step 1's local tracer works with no account.)")
        return
    agent = build_agent(get_chat_model())
    print(answer_question(agent, "How much warmer is Tokyo than London?", user_id="learner-42"))
    print(f"\nOpen https://smith.langchain.com → project '{os.environ.get('LANGSMITH_PROJECT', 'default')}'"
          " and filter by tag 'feature:compare'.")


if __name__ == "__main__":
    main()
