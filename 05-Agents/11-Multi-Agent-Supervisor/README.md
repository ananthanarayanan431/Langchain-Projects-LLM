# Multi-Agent: Supervisor and Router

> **Stage 05 · Agents** · ~1.5 hours · Prerequisite: [07 · LangChain Agents and Middleware](../07-LangChain-Agents-and-Middleware)

## What you'll learn
- The **supervisor** pattern: specialist sub-agents (a researcher and a writer) wrapped as **tools** of a coordinating agent.
- The **router + handoffs** pattern as an explicit LangGraph graph, using `Command(goto=...)`.
- How to **bound handoffs** so agents can't ping-pong forever.
- **When multi-agent is worth it**, and when one agent with good tools is better.

## Why it matters
As an agent gains tools and responsibilities, its prompt bloats and it starts picking the wrong tool. Splitting the work gives each agent a short prompt, a small tool set and only the context it needs. Every extra agent costs model calls, latency and debugging effort, though, so knowing *when not to* matters as much as knowing how.

## How it works
**1. Supervisor (sub-agents as tools)**
```
user ─► supervisor ──ask_researcher(task)──► researcher (search_facts tool) ─► notes
             │      ──ask_writer(brief+notes)► writer (no tools)             ─► draft
             └─► final answer
```
Each sub-agent receives only its task string, not the whole conversation (**context isolation**).

**2. Router with handoffs (explicit graph)**
```
START ─► triage ──Command(goto)──► billing ⇄ tech ─► END      (at most MAX_HANDOFFS = 1 transfer)
```
One cheap structured routing decision, then a focused specialist. If triage guessed wrong, a specialist calls `transfer_to`, and the **graph** (not the model) enforces the handoff limit.

### When is multi-agent worth it?
| Use a single agent when… | Consider multi-agent when… |
|---|---|
| fewer than ~10 tools and one domain | tool sets are large and clearly separable by domain |
| steps are sequential and short | sub-tasks benefit from separate, focused prompts or models |
| cost and latency matter most | independent sub-tasks can run in parallel |
| you're still prototyping | teams own different specialists (billing vs tech) |

The test suite counts calls: this supervisor makes **6 LLM calls** where a single agent would make 2–4.

### How this compares to the earlier projects
| Project | Style | Control |
|---|---|---|
| [04 · CrewAI Trip Planner](../04-CrewAI-Trip-Planner) | Role-based "crew" with tasks | Framework decides the order |
| [05 · Mixture of Agents](../05-Mixture-of-Agents) | Several LLMs answer, an aggregator merges | Fixed layers, no tools |
| **11 · Supervisor** (`01_…`) | Agents as tools of an agent | The supervisor model decides |
| **11 · Router** (`02_…`) | Explicit graph with handoffs | You decide (edges + limits) |

## Run it
```bash
cd 05-Agents/11-Multi-Agent-Supervisor
uv run 01_supervisor_subagents_as_tools.py "Heat pump or gas boiler? Write a short note for a homeowner."
uv run 02_router_with_handoffs.py "Why is invoice INV-1002 marked overdue?"
uv run 02_router_with_handoffs.py "The dashboard is very slow today"
uv run pytest                                   # offline tests, no API key needed
```
All agents use `LLM_MODEL` from the repo-root `.env`. `build_supervisor(model, researcher_model=..., writer_model=...)` lets you give sub-agents a cheaper or different model.

## Files
| File | What it shows |
|------|---------------|
| `knowledge.py` | A tiny offline research library so the researcher has something real to search |
| `supervisor.py` | Researcher and writer built with `create_agent`, wrapped as tools of a supervisor |
| `router.py` | Triage with structured `Route`, specialists with their own tools, bounded `Command` handoffs |
| `01_supervisor_subagents_as_tools.py` | Runs the supervisor, prints delegations, counts LLM calls |
| `02_router_with_handoffs.py` | Streams the graph so you can watch triage and handoffs |
| `tests/` | One scripted fake model per agent; delegation, routing and the handoff cap |

## Exercises
1. Add a `fact_checker` sub-agent that verifies the writer's draft against the notes before the supervisor answers.
2. Give the researcher a cheaper model and the writer a stronger one. Compare cost and quality.
3. Make the supervisor run two research tasks **in parallel** (the model can emit two tool calls in one turn). Check the trace.
4. Add a third department (`sales`) to the router. Which parts of the code had to change?
5. Rebuild the supervisor as a single agent with all three tools (`search_facts`, plus writing done by the agent itself). Is the output worse? Is it cheaper?

## Further reading
- [LangChain: Multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent)
- [LangGraph: Graph API and `Command`](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Anthropic: How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
