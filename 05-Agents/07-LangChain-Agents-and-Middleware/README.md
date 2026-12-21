# LangChain Agents and Middleware

> **Stage 05 · Agents** · ~2 hours · Prerequisite: [06 · LangGraph Fundamentals](../06-LangGraph-Fundamentals)

## What you'll learn
- Build agents with LangChain 1.x **`create_agent`**: tools, a system prompt, threads, streaming.
- Get **typed results** with `response_format` (a Pydantic model instead of free text).
- Pass **runtime context** (user, settings, permissions) to tools through `ToolRuntime`, kept out of the prompt.
- Add production features with **prebuilt middleware**: summarization, PII redaction, call limits, retries, and **human-in-the-loop** approve/edit/reject.
- Write **custom middleware** with `@before_model`, `@wrap_tool_call` and `@dynamic_prompt`.

## Why it matters
`create_agent` is the standard way to build agents in LangChain 1.x. It replaces the legacy `initialize_agent` / `AgentExecutor` you saw in [01 · ReAct Agent](../01-ReAct-Agent) and [02 · Code Interpreter Agent](../02-Code-Interpreter-Agent). Most of the real engineering in an agent sits **around** the model: limits, approvals, privacy, retries, logging. Middleware is where that code lives, so your agent logic stays small.

## How it works
`create_agent` is the loop you wrote by hand in [01-Foundations/07](../../01-Foundations/07-Tool-Calling-and-Agent-Loop), built as the LangGraph graph from [06 · step 7](../06-LangGraph-Fundamentals/07_react_agent_graph.py):

| Hand-written loop (01-Foundations/07) | `create_agent` |
|---|---|
| `SystemMessage(SYSTEM_PROMPT)` | `system_prompt="..."` or `@dynamic_prompt` |
| `model.bind_tools(tools)` | `tools=[...]` |
| `for step in range(max_steps)` | `ModelCallLimitMiddleware` / `recursion_limit` |
| `try/except` around each tool | built in, plus `ToolRetryMiddleware` |
| your own `interrupt` logic | `HumanInTheLoopMiddleware` |

Middleware hooks into each step of the loop:
```
before_agent → [ before_model → wrap_model_call(model) → after_model → wrap_tool_call(tool) ]* → after_agent
```

## Run it
```bash
cd 05-Agents/07-LangChain-Agents-and-Middleware
uv run 01_create_agent_basics.py            # the loop in one call + its Mermaid graph
uv run 02_structured_output.py              # typed PackingAdvice object
uv run 03_runtime_context_and_threads.py    # °C vs °F per user, memory per thread
uv run 04_prebuilt_middleware.py            # PII redaction, limits, retries, summarization
uv run 05_human_in_the_loop_middleware.py   # approve / edit / reject an email (interactive)
uv run 06_custom_middleware.py              # your own logging, tool guard, dynamic prompt
uv run pytest                               # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-6-luna`). For free local runs use `ollama:llama3.2`, or any model that supports tool calling.

## Files
| File | What it shows |
|------|---------------|
| `tools.py` | Fake-data tools; `UserContext`; `get_weather` reads `runtime.context` |
| `01_create_agent_basics.py` | `create_agent`, streaming updates, mapping to the hand-written loop |
| `02_structured_output.py` | `response_format=PackingAdvice` → `result["structured_response"]` |
| `03_runtime_context_and_threads.py` | `context_schema`, `ToolRuntime`, checkpointer threads |
| `04_prebuilt_middleware.py` | Summarization, PII (redact/mask), model/tool call limits, tool/model retry |
| `05_human_in_the_loop_middleware.py` | Approval policy per tool; resume with `Command(resume={"decisions": [...]})` |
| `06_custom_middleware.py` | `@before_model` audit log, `@wrap_tool_call` guard and timer, `@dynamic_prompt` per role |
| `tests/` | 11 offline tests covering every script and middleware |

## Exercises
1. Add `PIIMiddleware("ip", strategy="block")` and send a message with an IP address. What happens?
2. Change the HITL policy so `send_email` may be approved or rejected but **not** edited.
3. Write `@after_model` middleware that rejects any answer longer than 100 words and asks the model to shorten it.
4. Give `UserContext` a `max_tool_calls` field and enforce it in a `@wrap_tool_call` middleware.
5. Add `ModelFallbackMiddleware` so the agent switches to a second provider when the first one errors.

## Further reading
- [Agents](https://docs.langchain.com/oss/python/langchain/agents) · [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [Middleware overview](https://docs.langchain.com/oss/python/langchain/middleware) · [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- [What's new in LangChain v1](https://docs.langchain.com/oss/python/releases/langchain-v1)

**Next:** [08 · Agent Memory](../08-Agent-Memory)
