"""Step 1: one line of config, any provider.

`init_chat_model("provider:model")` returns a chat model with the SAME interface
(invoke / stream / bind_tools / with_structured_output) whether it's OpenAI, Claude,
Gemini or a local Ollama model. The repo's `get_chat_model()` wraps it and reads
LLM_MODEL from .env.

This script sends one prompt to every provider you have a key for and compares
answer, latency, tokens and (example) cost.

Run:  uv run 01_switch_providers.py
      uv run 01_switch_providers.py anthropic:claude-haiku-4-5 ollama:llama3.2
"""

import os
import sys
import time

from llm_config import get_chat_model
from pricing import cost_usd

# Which env var each provider needs. Ollama needs no key, just the local server.
CANDIDATES = {
    "openai:gpt-5-mini": "OPENAI_API_KEY",
    "anthropic:claude-haiku-4-5": "ANTHROPIC_API_KEY",
    "google_genai:gemini-2.5-flash": "GOOGLE_API_KEY",
}

PROMPT = "In two sentences, explain what a vector database is to a new engineer."


def available_models() -> list[str]:
    return [spec for spec, key in CANDIDATES.items() if os.environ.get(key)]


def ask(model, prompt: str) -> dict:
    start = time.perf_counter()
    reply = model.invoke(prompt)
    usage = reply.usage_metadata or {}
    name = reply.response_metadata.get("model_name") or reply.response_metadata.get("model", "")
    return {
        "answer": reply.text,
        "seconds": round(time.perf_counter() - start, 2),
        "tokens": usage.get("total_tokens"),
        "cost_usd": cost_usd(name, usage),
    }


def main() -> None:
    specs = sys.argv[1:] or available_models()
    if not specs:
        print("No API keys found. Add one to the repo-root .env, or pass e.g. ollama:llama3.2")
        return
    for spec in specs:
        try:
            result = ask(get_chat_model(spec), PROMPT)
        except Exception as exc:  # a missing key or stopped server shouldn't stop the comparison
            print(f"\n== {spec}: failed: {type(exc).__name__}: {exc}")
            continue
        cost = f"${result['cost_usd']:.6f}" if result["cost_usd"] is not None else "n/a"
        print(f"\n== {spec}  ({result['seconds']}s, {result['tokens']} tokens, ~{cost})")
        print(result["answer"])


if __name__ == "__main__":
    main()
