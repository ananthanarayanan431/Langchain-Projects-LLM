# Agent Memory

> **Stage 05 · Agents** · ~1.5 hours · Prerequisite: [07 · LangChain Agents and Middleware](../07-LangChain-Agents-and-Middleware)

## What you'll learn
- **Short-term memory**: the conversation inside one thread, and how to keep it small with **trimming** vs **summarizing**.
- **Long-term memory** with a LangGraph **Store**: JSON documents in per-user **namespaces**, with **semantic search** over embeddings.
- Giving an agent **memory tools** (`save_memory`, `recall_memories`, `forget_memory`) that it calls on its own.
- **Profile** vs **episodic** memory, and auto-injecting the profile into every prompt.
- **Privacy**: letting users view and delete everything you remember about them.

## Why it matters
Without memory, every conversation starts from zero, and users have to repeat their name, goals and preferences. With careless memory, the agent overflows its context window, leaks one user's data to another, or keeps things the user asked it to forget. This project covers both halves: remembering usefully and forgetting on request.

## How it works
```
                 short-term (checkpointer)            long-term (Store)
scope            one thread_id                        across all threads
holds            the message history                  JSON docs: (user_id, "memories") / (user_id, "profile")
grows?           yes, so trim or summarize            only when the agent saves something
lookup           automatic (whole thread)             semantic search: store.search(ns, query=...)
```
| Memory type | Example | Stored as | Best for |
|---|---|---|---|
| **Episodic / semantic** | "prefers diagrams", "exam in March" | many small docs, searched by meaning | open-ended facts that pile up |
| **Profile** | `{name, level, goals}` | one doc per user, updated in place | facts used on *every* turn |

Tools get the store and the user through `ToolRuntime` (`runtime.store`, `runtime.context.user_id`). The model never chooses whose namespace to read, so one user can't prompt their way into another user's memories.

## Run it
```bash
cd 05-Agents/08-Agent-Memory
uv run 01_short_term_memory.py     # trimming forgets the user's name; summarizing keeps it
uv run 02_long_term_store.py       # needs only EMBEDDING_MODEL (no chat model)
uv run 03_memory_tools_agent.py    # saves on "monday", recalls in a new "friday" thread
uv run 04_profile_and_privacy.py   # profile extraction, auto-personalisation, delete-all
uv run pytest                      # offline tests (fake model + fake embeddings), no API key
```
Chat model: `LLM_MODEL`. Embeddings: `EMBEDDING_MODEL` (default `openai:text-embedding-3-small`). Both are set in the repo-root `.env`. For a free local setup use `ollama:llama3.2` and `ollama:nomic-embed-text`.

## Files
| File | What it shows |
|------|---------------|
| `memory.py` | Store setup, namespaces, `save` / `search` / `list_all` / `delete_all`, and the three memory tools |
| `01_short_term_memory.py` | A `@before_model` trimming middleware vs `SummarizationMiddleware` |
| `02_long_term_store.py` | `put` / `search(query=)` / `search(filter=)` / `get`; users isolated by namespace |
| `03_memory_tools_agent.py` | `create_agent(store=..., checkpointer=...)` remembering across threads |
| `04_profile_and_privacy.py` | `UserProfile` extraction, `@dynamic_prompt` reading the store, view/delete |
| `tests/` | 6 offline tests: trimming, summarizing, isolation, cross-thread recall, forget, delete-all |

## Exercises
1. Add a `ttl` (time to live) to saved memories with `store.put(..., ttl=...)` so goals expire after 30 days.
2. Stop the agent saving duplicates: in `save_memory`, search first and skip anything with a score above 0.9.
3. Write a `@before_model` middleware that automatically recalls the top 3 memories for the latest user message and adds them to the prompt (no tool call needed). Compare the cost with the tool approach.
4. Add a test proving that `save_memory` refuses text that looks like a card number. Hint: reuse `PIIMiddleware` from project 07.
5. Swap `InMemoryStore` for `PostgresStore` (`langgraph-checkpoint-postgres`) and check that memories survive a restart.

## Further reading
- [Memory overview](https://docs.langchain.com/oss/python/concepts/memory)
- [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) · [Long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)
- [LangGraph persistence and stores](https://docs.langchain.com/oss/python/langgraph/persistence)

**Next:** [09 · MCP Server and Client](../09-MCP-Server-and-Client)
