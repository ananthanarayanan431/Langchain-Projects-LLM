"""Step 3: Langfuse, an open-source alternative (cloud or self-hosted) using a callback handler.

Set in the repo-root .env (keys from https://cloud.langfuse.com or your own instance):
    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    LANGFUSE_BASE_URL=https://cloud.langfuse.com     (LANGFUSE_HOST also works but is deprecated)

Run:  uv run 03_langfuse_tracing.py
"""

import os

import llm_config  # noqa: F401  (loads LANGFUSE_* from the repo-root .env)
from agent import build_agent
from llm_config import get_chat_model


def langfuse_configured() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def main() -> None:
    if not langfuse_configured():
        print("Langfuse is off. Add LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to the repo-root .env.")
        return

    # Imported here so the rest of the folder works without Langfuse configured.
    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    langfuse = get_client()
    handler = CallbackHandler()  # turns every LangChain run into Langfuse observations
    agent = build_agent(get_chat_model())

    # Trace-level attributes (user, session, tags) let you filter and sum cost per user later.
    with propagate_attributes(user_id="learner-42", session_id="demo-session",
                              tags=["weather-agent"], trace_name="weather-compare"):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "How much warmer is Chennai than Tokyo?"}]},
            config={"callbacks": [handler]},
        )
    print(result["messages"][-1].text)

    langfuse.flush()  # short scripts must flush before exiting or traces are lost
    print("\nOpen your Langfuse project → Traces → 'weather-compare'.")


if __name__ == "__main__":
    main()
