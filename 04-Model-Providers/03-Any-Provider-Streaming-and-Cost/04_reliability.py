"""Step 4: timeouts, retries and fallbacks.

APIs fail: rate limits (429), overloaded servers (529), network blips, outages.
Three layers of defence, cheapest first:
  1. timeout + max_retries on the model (automatic exponential backoff)
  2. .with_fallbacks([...]): if the primary still fails, try another provider
  3. In agents: ModelFallbackMiddleware / ModelRetryMiddleware (see stage 05)

Run:  uv run 04_reliability.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware

from llm_config import LLM_MODEL, get_chat_model


def resilient_model(spec: str = LLM_MODEL, timeout: float = 30, max_retries: int = 2):
    """Same idea, slightly different parameter names per provider."""
    if spec.startswith("ollama:"):
        return get_chat_model(spec, client_kwargs={"timeout": timeout})  # local: no retries needed
    return get_chat_model(spec, timeout=timeout, max_retries=max_retries)


def with_backup(primary, *backups):
    """Try `primary`; on any exception, try each backup in order."""
    return primary.with_fallbacks(list(backups))


def resilient_agent(primary, *backups, tools=()):
    """The agent version: retry the model call, then fall back to other models."""
    return create_agent(
        primary,
        tools=list(tools),
        middleware=[
            ModelRetryMiddleware(max_retries=2, initial_delay=1.0),
            ModelFallbackMiddleware(*backups),
        ],
    )


def main() -> None:
    primary = resilient_model()
    # A deliberately broken primary (bad model + bad key) shows the fallback in action;
    # the backup is whatever LLM_MODEL you configured.
    broken = get_chat_model("openai:this-model-does-not-exist", api_key="invalid", max_retries=0)
    model = with_backup(broken, primary)
    print(model.invoke("Say 'fallback worked' and nothing else.").text)


if __name__ == "__main__":
    main()
