# LangGraph Fundamentals

> **Stage 05 · Agents** · ~2 hours · Prerequisite: [01-Foundations / 07 · Tool Calling and the Agent Loop](../../01-Foundations/07-Tool-Calling-and-Agent-Loop)

## What you'll learn
- The three building blocks: **state** (a `TypedDict` with *reducers*), **nodes** (functions) and **edges**.
- **Conditional routing** and **loops**, plus the `recursion_limit` safety net.
- **Parallel fan-out / fan-in**: static branches and dynamic map-reduce with `Send`.
- **Persistence**: checkpointers, `thread_id`, state history and **time travel** (replay and fork).
- **Human-in-the-loop** with `interrupt()` and `Command(resume=...)`: approve, edit or reject.
- **Streaming** (`values`, `updates`, `messages`) and drawing a graph as **Mermaid**.
- Rebuilding your hand-written agent loop as a graph with `ToolNode` + `tools_condition`.

## Why it matters
A plain loop is fine for a demo. Real agents also need to branch, run steps in parallel, pause for a human, survive a crash and resume, and show you exactly what happened. LangGraph gives you those features as a graph of plain Python functions. It is also the runtime under LangChain's `create_agent` (the next project), so understanding it means you can debug or customise any LangChain agent.

## How it works
```
           ┌──────────── state (TypedDict + reducers) ───────────┐
START ──► node A ──► router ──► node B ──► END        checkpointer saves state
                       └──────► node C ─┘             after every step (thread_id)
```
- A node returns a **partial update**: only the keys it changes.
- A key **without** a reducer is overwritten; a key with `operator.add` / `add_messages` is appended to. Parallel branches writing the same key **need** a reducer.
- `interrupt()` saves the state and stops the run. `Command(resume=...)` re-runs that node, and this time `interrupt()` returns the human's answer.

Scripts 01–05 use **no LLM at all**, so you can learn the mechanics without an API key.

## Run it
```bash
cd 05-Agents/06-LangGraph-Fundamentals
uv run 01_state_nodes_edges.py              # no API key needed
uv run 02_conditional_routing_and_loops.py  # no API key needed
uv run 03_parallel_fan_out.py               # no API key needed
uv run 04_persistence_and_time_travel.py    # no API key needed
uv run 05_human_in_the_loop.py              # no API key needed, asks for your decision
uv run 06_llm_chatbot_and_streaming.py      # needs LLM_MODEL + key in the root .env
uv run 07_react_agent_graph.py              # needs LLM_MODEL + key in the root .env
uv run pytest                               # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-5-mini`). Use `ollama:llama3.2` to run scripts 06–07 for free on your machine.

## Files
| File | What it shows |
|------|---------------|
| `01_state_nodes_edges.py` | State, reducers (overwrite vs append), a linear pipeline, Mermaid output |
| `02_conditional_routing_and_loops.py` | A ticket router; a draft → revise loop; `recursion_limit` |
| `03_parallel_fan_out.py` | Static parallel branches that join, and dynamic map-reduce with `Send` |
| `04_persistence_and_time_travel.py` | Threads, `get_state`, `get_state_history`, forking with `update_state` |
| `05_human_in_the_loop.py` | `interrupt()` + `Command(resume=...)` approval flow (approve / edit / reject) |
| `06_llm_chatbot_and_streaming.py` | `MessagesState` chatbot with per-thread memory; `updates` and token streaming |
| `07_react_agent_graph.py` | The agent loop from 01-Foundations/07 as a graph: `ToolNode` + `tools_condition` |
| `tests/` | Offline tests for every script (fake model for 06 and 07) |

## Exercises
1. In `02`, add an `"urgent"` route for tickets containing "down" or "outage" that skips the queue.
2. In `03`, add a third static check (`docs_check`). What happens if you remove the `operator.add` reducer from `findings`?
3. Swap `InMemorySaver` in `04` for `SqliteSaver` (`uv add langgraph-checkpoint-sqlite`), run it twice and see the cart survive a restart.
4. In `05`, add a second `interrupt()` that asks *"Add a CC?"*, and write a test for it.
5. In `07`, put `interrupt()` in front of the `multiply` tool so a human approves each calculation. The next project does this with one line of middleware.

## Further reading
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Graph API: state, nodes, edges](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)

**Next:** [07 · LangChain Agents and Middleware](../07-LangChain-Agents-and-Middleware)
