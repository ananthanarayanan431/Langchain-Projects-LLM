"""Turn token counts into money.

⚠️ EXAMPLE PRICES ONLY: they change often and differ by region and tier.
Copy today's numbers from the provider pricing pages before relying on them:
  OpenAI     https://openai.com/api/pricing
  Anthropic  https://www.anthropic.com/pricing#api
  Google     https://ai.google.dev/gemini-api/docs/pricing
Local models (Ollama) cost $0 per token: you pay in hardware and electricity.
"""

# USD per 1 million tokens: (input, output, cached input)
EXAMPLE_PRICES_PER_MILLION: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.50, 0.01),
    "gpt-6.1-terra": (1.00, 5.00, 0.05),
    "gpt-6.2-sol": (2.00, 10.00, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
}


def price_for(model_name: str) -> tuple[float, float, float] | None:
    """Match 'gpt-6-luna-2026-09-22' or 'models/gemini-3.8-flash' to a table entry (longest match wins)."""
    name = model_name.lower()
    matches = [key for key in EXAMPLE_PRICES_PER_MILLION if key in name]
    return EXAMPLE_PRICES_PER_MILLION[max(matches, key=len)] if matches else None


def cost_usd(model_name: str, usage: dict) -> float | None:
    """Cost of one call (or a sum of calls) from a LangChain `usage_metadata` dict.

    Cached input tokens (prompt caching) are billed at the cheaper cached rate.
    Returns None for unknown or local models.
    """
    prices = price_for(model_name)
    if prices is None:
        return None
    input_price, output_price, cached_price = prices
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    fresh_input = usage.get("input_tokens", 0) - cached
    return (fresh_input * input_price + cached * cached_price + usage.get("output_tokens", 0) * output_price) / 1_000_000
