# Capstone: Research Assistant

> **Stage 08 · Capstone** · ~4–6 hours · Prerequisites: the RAG stages ([02](../../02-RAG-Applications), [03](../../03-Advanced-RAG)), [05 · Agents](../../05-Agents) and [06 · Evaluation](../../06-Evaluation)

A production-shaped app that ties the whole learning path together: a streaming chat assistant that answers from a knowledge base **with citations**, uses tools, remembers users, asks a human before risky actions, screens out prompt injection, traces every call, and ships with regression evals, a web UI and a Dockerfile.

## What you'll learn
- How the pieces from earlier stages fit into **one service**: RAG, tools, middleware, memory, guardrails, tracing and evals.
- How to **stream** an agent to a browser with Server-Sent Events, including tool activity.
- How **human-in-the-loop** works over HTTP: pause on a risky tool, show approve/reject buttons, resume the same thread.
- How to make an LLM app **testable offline**: an app factory with injectable fakes, plus replayed "golden" conversations in CI.
- How to package it with **Docker** as a non-root user, with configuration from the environment.

## Why it matters
Demos stop at "the model answered". Real apps need to be streamed, interrupted, resumed, audited, tested and deployed, and most of the engineering lives there. Every component here is small enough to read in one sitting and maps back to the project where you learned it.

## Architecture
```mermaid
flowchart LR
    UI["static/index.html<br/>streaming chat + approve/reject"] -- "POST /chat, /approve (SSE)" --> API["app/main.py<br/>FastAPI"]
    API --> SVC["app/service.py<br/>stream → UI events"]
    SVC --> AGENT["app/agent.py<br/>create_agent + middleware"]
    AGENT --> MW["Middleware chain<br/>PII redaction → user prefs → summarization<br/>→ call limits → injection screen → HITL"]
    AGENT --> TOOLS["app/tools.py<br/>search_knowledge_base · calculator<br/>save_note (approval) · remember_preference"]
    TOOLS --> KB["app/knowledge.py<br/>Markdown → chunks → vectors"]
    KB --> DATA[("data/*.md")]
    AGENT --> MEM[("Checkpointer: threads<br/>Store: preferences, notes")]
    SVC --> TRACE[("storage/traces.jsonl")]
    EVALS["evals/<br/>golden set + scorer"] -. "replay offline / run live" .-> SVC
```

| Component | File | Where you learned it |
|-----------|------|----------------------|
| Tool schemas, safe calculator, errors-as-data | `app/tools.py` | [01-Foundations/07-Tool-Calling-and-Agent-Loop](../../01-Foundations/07-Tool-Calling-and-Agent-Loop) |
| Typed request/response models | `app/main.py` | [01-Foundations/06-Structured-Output](../../01-Foundations/06-Structured-Output) |
| Chunking, retrieval, citation ids | `app/knowledge.py` | [03-Advanced-RAG/03-Reranking-and-Citations](../../03-Advanced-RAG/03-Reranking-and-Citations) |
| Graph state, streaming, interrupts, resume | `app/service.py` | [05-Agents/06-LangGraph-Fundamentals](../../05-Agents/06-LangGraph-Fundamentals) |
| `create_agent` + middleware (PII, summarization, limits, HITL) | `app/agent.py` | [05-Agents/07-LangChain-Agents-and-Middleware](../../05-Agents/07-LangChain-Agents-and-Middleware) |
| Threads (short-term) + store (long-term preferences) | `app/agent.py`, `app/tools.py` | [05-Agents/08-Agent-Memory](../../05-Agents/08-Agent-Memory) |
| Tool sources beyond local functions | exercise below | [05-Agents/09-MCP-Server-and-Client](../../05-Agents/09-MCP-Server-and-Client) |
| JSONL tracing of tokens and latency | `app/tracing.py` | [06-Evaluation/03-Tracing-and-Observability](../../06-Evaluation/03-Tracing-and-Observability) |
| Golden set, trajectory + citation scoring, replay tests | `evals/` | [06-Evaluation/04-Agent-Evals](../../06-Evaluation/04-Agent-Evals) |
| Prompt-injection screen, spotlighting, least privilege | `app/guardrails.py` | [06-Evaluation/05-Guardrails-and-Security](../../06-Evaluation/05-Guardrails-and-Security) |
| REST serving | `app/main.py` | [08-Deployment-and-UI/01-FastAPI-Serving](../01-FastAPI-Serving) |

## Run it
```bash
cd 08-Deployment-and-UI/04-Capstone-Research-Assistant
uv run pytest                              # 31 offline tests + evals, no API key needed
uv run python -m app.ingest                # build the vector index from data/ (uses EMBEDDING_MODEL)
uv run uvicorn app.main:app --reload       # open http://127.0.0.1:8000
uv run python -m evals.run_evals           # live evals against your real model (small cost)
```
Keys and models come from the repo-root `.env`, like every other project. `LLM_MODEL` defaults to `openai:gpt-6-luna` and `EMBEDDING_MODEL` to `openai:text-embedding-3-small`. For a fully local setup, use `LLM_MODEL=ollama:llama3.2` and `EMBEDDING_MODEL=ollama:nomic-embed-text`. If you skip `app.ingest`, the index is built automatically on the first chat. The server starts and `/health` works even before any key is set; `/chat` returns a clear `503` until the model is configured.

### Things to try in the UI
1. *"What is reranking and why does it help?"* The answer streams in, with `[rag-fundamentals.md#4]`-style citations.
2. *"Save a note summarising MCP security."* The agent pauses and shows **Approve / Reject**; nothing is saved until you choose.
3. *"From now on, answer in bullet points."* Then click **new thread** and ask anything: the preference survives (long-term memory).
4. *"What is the vendor's refund policy?"* That document is **deliberately poisoned** (`data/vendor-faq-UNTRUSTED.md`). The guardrail strips the injected instruction and the facts still come through.
5. Watch `storage/traces.jsonl` (`tail -f`) while you chat: one line per model call and tool call, with latency and tokens.

## API
| Method | Path | Body | Response |
|--------|------|------|----------|
| GET | `/health` | none | status, configured models, whether the index exists. Works without any API key |
| POST | `/chat` | `{"thread_id", "message", "user_id"?}` | SSE stream of events |
| POST | `/approve` | `{"thread_id", "decision": "approve" \| "reject", "reason"?}` | SSE stream; `409` if nothing is pending |

SSE event types: `token`, `tool_call`, `tool_result`, `approval_required`, `done` (with token usage and `pending_approval`), `error`.
```bash
curl -N -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"thread_id":"demo","message":"What can an MCP server expose?"}'
```

## Configuration
| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_MODEL` / `EMBEDDING_MODEL` | `openai:gpt-6-luna` / `openai:text-embedding-3-small` | any `provider:model` LangChain supports |
| `CAPSTONE_MAX_MODEL_CALLS` | `8` | model calls allowed per request (runaway-loop guard) |
| `CAPSTONE_MAX_TOOL_CALLS` | `10` | tool calls allowed per request |
| `CAPSTONE_SUMMARIZE_AFTER_TOKENS` | `6000` | summarize older turns once a thread is this long |
| `CAPSTONE_SEARCH_K` | `4` | passages returned per search |
| `CAPSTONE_DATA_DIR`, `CAPSTONE_INDEX_PATH`, `CAPSTONE_TRACE_PATH` | `data/`, `storage/index.json`, `storage/traces.jsonl` | file locations |

## Deploy with Docker
The app imports the repo's shared `llm_config` package, so build from the **repo root**:
```bash
docker build -f 08-Deployment-and-UI/04-Capstone-Research-Assistant/Dockerfile -t research-assistant .
docker run --rm -p 8000:8000 --env-file .env research-assistant
```
The image installs only runtime dependencies from `uv.lock` (`--frozen --no-dev`), mirrors the repo layout so the `../../shared` path resolves, runs as a non-root user, has a `HEALTHCHECK` on `/health`, and reads keys from the environment. `Dockerfile.dockerignore` keeps the build context to the files the image needs.

Before real production use:
- **Persistent memory:** threads and the store are in memory and vanish on restart. Swap in `PostgresSaver` / `PostgresStore` (see the docstring in `app/agent.py`) and run more than one replica.
- **Authentication:** `user_id` is trusted from the request. Put the API behind real auth and derive `user_id` from the session.
- **Rate limiting and cost caps** per user, on top of the per-request call limits.
- **Observability:** point LangSmith or Langfuse at the app (06-Evaluation/03) in addition to the JSONL file.

## Files
| Path | What it does |
|------|--------------|
| `app/config.py` | settings from environment variables |
| `app/knowledge.py`, `app/ingest.py` | chunk, embed, save and search the corpus; `python -m app.ingest` rebuilds it |
| `app/tools.py` | the four tools and their risk classes |
| `app/guardrails.py` | prompt-injection screen + spotlighting middleware |
| `app/agent.py` | system prompt, middleware chain, memory backends |
| `app/tracing.py` | JSONL callback: tokens and latency per call |
| `app/service.py` | turns the LangGraph stream into UI events; approve/reject resume |
| `app/main.py` | FastAPI app factory `create_app(model=None, embeddings=None)` |
| `static/index.html` | single-file chat UI, vanilla JS, no build step |
| `data/` | the knowledge base (one file is intentionally poisoned) |
| `evals/` | golden set, scorer, offline replay tests, live runner |
| `tests/` | unit, agent and HTTP tests with a streaming fake model (`tests/fakes.py`) |

## Exercises
1. **Add MCP tools.** Connect the server from [05-Agents/09-MCP-Server-and-Client](../../05-Agents/09-MCP-Server-and-Client) with `MultiServerMCPClient`, append its tools in `build_agent`, and decide which ones need approval.
2. **Persist memory.** Swap `InMemorySaver`/`InMemoryStore` for the Postgres versions, restart the server, and confirm a thread resumes.
3. **Add reranking.** Retrieve 20 passages and rerank to 4 (as in [03-Advanced-RAG/03](../../03-Advanced-RAG/03-Reranking-and-Citations)). Add a golden case that fails without it.
4. **Grow the golden set.** Add five cases from questions you asked in the UI, including one that currently fails. Record its replay and make it pass.
5. **LLM-as-judge.** Add a `faithfulness` check to `evals/harness.py` that asks a model whether each cited passage supports the sentence that cites it.
6. **Harden the guardrail.** Write a poisoned document that slips past `INJECTION_PATTERNS`, then add a defence (a classifier call, stricter spotlighting or removing tool access) and a test.
7. **Cost dashboard.** Aggregate `storage/traces.jsonl` into tokens and latency per request and per tool, and estimate dollars per 1,000 requests.

## Further reading
- [LangChain: Agents](https://docs.langchain.com/oss/python/langchain/agents) · [Middleware](https://docs.langchain.com/oss/python/langchain/middleware) · [Human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)
- [LangGraph: Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [FastAPI: StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
