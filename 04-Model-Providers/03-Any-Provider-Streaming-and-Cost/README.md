# Any Provider: Streaming, Cost and Reliability

> **Stage 04 · Model Providers** · ~1.5 hours · Prerequisite: [01 · Tool Calling and the Agent Loop](../../01-Foundations/07-Tool-Calling-and-Agent-Loop)

## What you'll learn
- How to switch between **OpenAI, Claude (Anthropic), Gemini and local Ollama** models by changing one line of config.
- How to **stream** tokens (`stream` / `astream`) and measure time-to-first-token.
- How to read **`usage_metadata`**, total it across a workflow and turn tokens into **cost**.
- How to make calls reliable with **timeouts, retries and fallbacks**, including in agents (middleware).
- How to use the **Claude API** with **prompt caching** to cut cost and latency on long, reused prompts.

## Why it matters
Choosing a model is a trade-off between quality, speed, cost and privacy, and the best choice changes every few months. Code that is tied to one provider makes that choice expensive to revisit. Streaming makes apps feel fast. Cost tracking stops surprise bills. Retries and fallbacks keep an app working during provider outages, which happen to every provider.

## How it works
```
LLM_MODEL="anthropic:claude-haiku-4-5"  ─►  get_chat_model()  ─►  same .invoke/.stream/.bind_tools API
                                                     │
          reply.usage_metadata ─► pricing.cost_usd() ─► $ per call / per workflow
          primary.with_fallbacks([backup])           ─► survives outages
          cache_control on a long prefix             ─► cache_read tokens at ~10% of the price
```

| Provider | `LLM_MODEL` example | Key in `.env` |
|----------|---------------------|---------------|
| OpenAI | `openai:gpt-5-mini` | `OPENAI_API_KEY` |
| Anthropic (Claude) | `anthropic:claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `google_genai:gemini-2.5-flash` | `GOOGLE_API_KEY` |
| Ollama (local, free) | `ollama:llama3.2` | none, see [04 · Local Models](../04-Local-Models-with-Ollama) |

## Run it
```bash
cd 04-Model-Providers/03-Any-Provider-Streaming-and-Cost
uv run 01_switch_providers.py            # same prompt to every provider you have a key for
uv run 02_streaming.py                   # token streaming + two async streams at once
uv run 03_usage_and_cost.py              # tokens and cost for a two-step workflow
uv run 04_reliability.py                 # a broken primary model falls back to yours
uv run 05_claude_prompt_caching.py       # Claude + prompt caching (needs ANTHROPIC_API_KEY)
uv run pytest                            # offline tests, no API key needed
```

## Files
| File | What it shows |
|------|---------------|
| `pricing.py` | Cost from `usage_metadata`, with cached tokens at the cached rate. **Prices are examples, so update them.** |
| `01_switch_providers.py` | `init_chat_model("provider:model")`, comparing answers, latency, tokens and cost |
| `02_streaming.py` | `stream`, summing chunks into a full message, `astream` + `asyncio.gather` |
| `03_usage_and_cost.py` | `get_usage_metadata_callback()` to total usage across many calls |
| `04_reliability.py` | `timeout`/`max_retries`, `.with_fallbacks()`, `ModelRetryMiddleware` + `ModelFallbackMiddleware` |
| `05_claude_prompt_caching.py` | Claude via LangChain, `cache_control` blocks, `AnthropicPromptCachingMiddleware` |
| `tests/` | Offline tests with fake models, including a model that always fails |

## Exercises
1. Run `01_switch_providers.py` with three providers. Which is fastest? Which answer do you prefer? Was the cheapest one good enough?
2. Update `pricing.py` with today's prices from the provider pages, then work out the monthly cost of 10,000 runs a day of `03_usage_and_cost.py`.
3. Show a live token counter while streaming in `02_streaming.py` (hint: count chunks, then compare with `usage_metadata`).
4. Make the fallback **cheaper-first**: try a small model and fall back to a large one only on failure. When would you do the opposite?
5. In `05_claude_prompt_caching.py`, shrink `HANDBOOK` to 50 policies. Does caching still happen? Find the minimum cacheable length in the Anthropic docs.

## Next
➡️ [04 · Local Models with Ollama](../04-Local-Models-with-Ollama): run models on your own machine for free.

## Further reading
- [LangChain: Models](https://docs.langchain.com/oss/python/langchain/models) (init_chat_model, streaming, token usage)
- [LangChain: Middleware](https://docs.langchain.com/oss/python/langchain/middleware) (model retry and fallback)
- [Anthropic: Prompt caching](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)
- [OpenAI: Prompt caching](https://platform.openai.com/docs/guides/prompt-caching)
- [Gemini: Context caching](https://ai.google.dev/gemini-api/docs/caching)
