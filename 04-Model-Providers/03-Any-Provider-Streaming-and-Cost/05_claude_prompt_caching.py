"""Step 5: the Claude API and prompt caching.

When many requests share a long prefix (a big system prompt, a document, tool
definitions), providers can cache it: later calls read the prefix from cache at a
fraction of the price and with lower latency.

  * Anthropic (Claude): opt in by marking a content block with
    {"cache_control": {"type": "ephemeral"}}; everything up to it is cached (~5 min).
    Prefixes shorter than ~1-4k tokens (model-dependent) are not cached.
  * OpenAI: automatic for prompts over ~1024 tokens, no code needed.
  * Gemini: implicit caching on recent models, plus an explicit caching API.
Check it worked in `usage_metadata["input_token_details"]`: `cache_creation` on
the first call, `cache_read` on the next ones.

Needs ANTHROPIC_API_KEY.  Run:  uv run 05_claude_prompt_caching.py
"""

from langchain.agents import create_agent
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import HumanMessage, SystemMessage

from llm_config import get_chat_model
from pricing import cost_usd

CLAUDE = "anthropic:claude-haiku-5-5"

# Stand-in for a long, reused context (a handbook, a codebase summary, a contract...).
HANDBOOK = "\n".join(
    f"Policy {i}: Employees may claim up to {i * 100} INR for category {i} expenses with a receipt."
    for i in range(1, 400)
)


def cached_messages(question: str) -> list:
    """Mark the big, unchanging system prompt as cacheable; the question stays uncached."""
    system = SystemMessage(content=[
        {"type": "text", "text": "Answer questions using only this handbook.\n\n" + HANDBOOK,
         "cache_control": {"type": "ephemeral"}},
    ])
    return [system, HumanMessage(question)]


def cache_stats(reply) -> dict:
    details = (reply.usage_metadata or {}).get("input_token_details") or {}
    return {"cache_write": details.get("cache_creation", 0), "cache_read": details.get("cache_read", 0)}


def caching_agent(model, tools=()):
    """In agents, the middleware adds cache_control for you on every model call."""
    return create_agent(model, tools=list(tools), middleware=[AnthropicPromptCachingMiddleware(ttl="5m")])


def main() -> None:
    model = get_chat_model(CLAUDE)
    for question in ["What is the limit for category 7?", "And for category 250?"]:
        reply = model.invoke(cached_messages(question))
        cost = cost_usd(reply.response_metadata.get("model_name", CLAUDE), reply.usage_metadata)
        print(f"{question} -> {reply.text}\n   {cache_stats(reply)}  ~${cost:.5f}")
    print("\nThe second call should show cache_read > 0 and cost much less.")


if __name__ == "__main__":
    main()
