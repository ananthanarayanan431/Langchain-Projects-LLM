# Tracing and Observability

> **Stage 06 · Evaluation** · ~1.5 hours · Prerequisite: [01 · Tool Calling and the Agent Loop](../../01-Foundations/07-Tool-Calling-and-Agent-Loop)

## What you'll learn
- What a **trace** is: a tree of every model call and tool call, each with its inputs, outputs, latency and tokens.
- How to build a **zero-account tracer** with LangChain callbacks that writes JSONL and estimates **cost**.
- How to read a trace file: cost per run, slowest step, error rate.
- How to switch on **LangSmith** with environment variables only, and make traces searchable with run names, tags and metadata.
- How to send the same traces to **Langfuse** (open source, cloud or self-hosted) with its callback handler.

## Why it matters
Agents fail in ways you can only see in the trace: a wrong tool argument, a loop that retries ten times, one slow call that dominates latency, a prompt that quietly doubles your bill. Roadmaps list tracing next to evals because you can't improve what you can't see. Tracing is also the raw material for evals: real traces become test cases ([04 · Agent Evals](../04-Agent-Evals)).

## How it works
```
agent.invoke(..., config={"callbacks": [tracer]})
        │
        ├─ on_chat_model_start ─► on_llm_end    → {"kind": "llm", tokens, cost_usd, latency_ms}
        ├─ on_tool_start ───────► on_tool_end   → {"kind": "tool", input, output, latency_ms}
        │                       └ on_tool_error → {"kind": "tool", "error": "ValueError: ..."}
        └─ every record carries the same trace_id (the top-level run)
```
LangSmith and Langfuse hook into exactly the same callbacks; they just ship the events to a UI instead of a file.

**OpenTelemetry note:** OpenTelemetry (OTel) is the vendor-neutral standard for traces. Langfuse v3+ is built on OTel. LangSmith accepts OTel traces, and the GenAI semantic conventions define standard span attributes for model calls (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, and so on). If your company already runs an OTel collector (Grafana Tempo, Honeycomb, Datadog…), you can export LLM spans there instead of to an LLM-specific tool.

## Run it
```bash
cd 06-Evaluation/03-Tracing-and-Observability
uv run 01_local_jsonl_tracer.py      # runs the agent twice, writes traces/trace.jsonl, prints a report
uv run report.py traces/trace.jsonl  # re-read any trace file
uv run 02_langsmith_tracing.py       # needs LANGSMITH_TRACING=true + LANGSMITH_API_KEY in the root .env
uv run 03_langfuse_tracing.py        # needs LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY in the root .env
uv run pytest                        # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env`. Cost estimates use the **example** price table in `local_tracer.py`. Prices change, so check your provider's pricing page.

## Files
| File | What it shows |
|------|---------------|
| `agent.py` | A small `create_agent` agent; `ToolErrorMiddleware` turns tool exceptions into messages the model can read |
| `local_tracer.py` | `JsonlTracer` callback handler: latency, tokens, cost, errors and trace grouping |
| `report.py` | Summarises a trace file: per-run cost and tokens, slowest steps, error rate |
| `01_local_jsonl_tracer.py` | Traces two questions, one of which triggers a tool error |
| `02_langsmith_tracing.py` | Env-var tracing, plus `run_name`, `tags`, `metadata` and `@traceable` |
| `03_langfuse_tracing.py` | Langfuse `CallbackHandler`, `propagate_attributes` (user, session, tags) and `flush()` |
| `tests/` | Offline tests with a scripted fake model (`llm_config.testing.FakeToolModel`) |

## Exercises
1. Add a `p95_latency_ms` metric to `report.py`. Why do teams track p95 instead of the average?
2. Add a **budget alarm**: make `JsonlTracer` raise (or warn) once a single trace costs more than $0.01.
3. Switch `LLM_MODEL` between two providers, run step 1 for each, and compare cost and latency in the report.
4. In LangSmith or Langfuse, find the trace for the "Atlantis" question. Where exactly does the error appear, and what did the model do next?
5. Turn three of your traces into a JSONL golden dataset for [04 · Agent Evals](../04-Agent-Evals).

## Further reading
- [LangChain: Observability with LangSmith](https://docs.langchain.com/langsmith/observability)
- [LangChain: Callbacks](https://python.langchain.com/docs/concepts/callbacks/)
- [Langfuse: LangChain integration](https://langfuse.com/integrations/frameworks/langchain)
- [OpenTelemetry: GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
