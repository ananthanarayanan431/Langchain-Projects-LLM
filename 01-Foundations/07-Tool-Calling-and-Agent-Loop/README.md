# Tool Calling and the Agent Loop

> **Stage 01 · Foundations** · ~1 hour · Prerequisite: [06 · Structured Output](../06-Structured-Output)

## What you'll learn
- How **function/tool calling** works: the model never runs code, it *requests* a call with JSON arguments.
- How a Python function becomes a tool: **type hints → JSON schema** and **docstring → description**.
- How to write an **agent loop by hand** in about 40 lines, with the two safety rules every agent needs.

## Why it matters
Every agent framework (LangChain `create_agent`, LangGraph, CrewAI, the OpenAI and Claude Agent SDKs) is this same loop with extras. Once you've written it yourself, you can read and debug any of them. That's why this project comes before [05 · Agents](../../05-Agents).

## How it works
```
question ─► model (with tool schemas) ─► tool_calls? ──no──► final answer
                 ▲                           │ yes
                 └──── ToolMessage(result) ◄─┴─ your code runs the tool
```
Safety rules built into `run_agent`:
1. **A step limit**, so the agent can never loop forever (or spend forever).
2. **Errors as data:** a failing tool returns `"Error: ..."` to the model instead of crashing, so the model can correct itself.

## Run it
```bash
cd 01-Foundations/07-Tool-Calling-and-Agent-Loop
uv run 01_tool_calling_basics.py        # one round trip, prints the tool schemas
uv run 02_agent_loop_from_scratch.py    # multi-step loop: weather + maths + conversion
uv run pytest                           # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-6-luna`). Set it to `anthropic:claude-sonnet-5-5`, `google_genai:gemini-3.8-flash` or `ollama:llama3.2` to switch provider, with no code changes.

## Files
| File | What it shows |
|------|---------------|
| `tools.py` | Three tools, a safe calculator (never `eval()` model output!) and errors returned as data |
| `01_tool_calling_basics.py` | The raw protocol: `bind_tools` → `tool_calls` → `ToolMessage` → answer |
| `02_agent_loop_from_scratch.py` | The full agent loop with a step limit and error handling |
| `tests/` | Offline tests using a scripted fake model (`llm_config.testing.FakeToolModel`) |

## Exercises
1. Add a `currency_convert(amount, from_ccy, to_ccy)` tool with fixed rates. Did you need to change the loop?
2. Make a tool description vague (for example `"does stuff"`) and watch the model stop using it. Descriptions are prompts.
3. Add a **token budget**: stop when `reply.usage_metadata["total_tokens"]` summed across steps exceeds a limit.
4. Log every step to a `trace.jsonl` file. You've just built basic tracing (see [06 · Evaluation / Tracing](../../06-Evaluation/03-Tracing-and-Observability)).
5. Write a test where the model asks for two tools in **one** reply (parallel tool calls).

## Further reading
- [LangChain: Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain: Agents](https://docs.langchain.com/oss/python/langchain/agents) (what you'll use next, in stage 05)
