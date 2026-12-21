# Stage 05 · Agents

An agent is a loop where the model decides which tools to call until a task is done (you wrote one by hand in [01-Foundations/07](../01-Foundations/07-Tool-Calling-and-Agent-Loop)). This stage goes from the classic ReAct pattern to the current stack: **LangGraph**, LangChain 1.x `create_agent` with middleware, memory, **MCP** and multi-agent systems.

## Learning goals
- Understand the ReAct pattern and how tools are wired into an agent
- Build stateful workflows with LangGraph: routing, loops, persistence, human-in-the-loop
- Build production-style agents with `create_agent` and middleware (approval gates, summarization, PII, limits)
- Give agents short-term and long-term memory
- Expose and consume tools through the Model Context Protocol (MCP)
- Build agentic RAG and decide when multi-agent is worth its cost

## Projects, in order
**Part A: classic agents (2023–24 APIs, still useful for the concepts)**

| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [ReAct Agent](01-ReAct-Agent) | ReAct from scratch with custom callbacks (paper included) | root |
| 02 | [Code Interpreter Agent](02-Code-Interpreter-Agent) | Python REPL and CSV agents | root |
| 03 | [PandasAI Data Analysis](03-PandasAI-Data-Analysis) | Natural-language data analysis: [`cricket/`](03-PandasAI-Data-Analysis/cricket) (India vs England series) and [`pandasai_cricket/`](03-PandasAI-Data-Analysis/pandasai_cricket) (scorecards) | root (`--extra agents`) |
| 04 | [CrewAI Trip Planner](04-CrewAI-Trip-Planner) | Role-based multi-agent crew | own |
| 05 | [Mixture of Agents](05-Mixture-of-Agents) | Combining several LLMs | root (`--extra agents`) |

**Part B: the modern stack (LangChain 1.x / LangGraph)**

| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 06 | [LangGraph Fundamentals](06-LangGraph-Fundamentals) | State, nodes, edges, routing, persistence, interrupts, time travel, streaming | own |
| 07 | [LangChain Agents & Middleware](07-LangChain-Agents-and-Middleware) | `create_agent`, structured output, runtime context, HITL, PII, limits, custom middleware | own |
| 08 | [Agent Memory](08-Agent-Memory) | Threads, summarization, long-term semantic memory, memory tools, deletion | own |
| 09 | [MCP Server & Client](09-MCP-Server-and-Client) | Build an MCP server; use it from an agent, MCP Inspector and Claude | own |
| 10 | [Agentic RAG](10-Agentic-RAG) | Grade → rewrite → retry → generate with citations → groundedness check | own |
| 11 | [Multi-Agent Supervisor](11-Multi-Agent-Supervisor) | Supervisor and sub-agents, handoffs, when *not* to use multi-agent | own |

> The Part A projects use the legacy `AgentExecutor` / `initialize_agent` APIs. LangChain 1.x replaces them with `create_agent` (project 07). Do Part A for the ideas and Part B for how agents are built today.

## Ready to move on when you can…
- [ ] draw your agent as a graph and say where state is saved
- [ ] add an approval step before any tool that writes, pays or deletes
- [ ] connect an MCP server to an agent and to Claude
- [ ] argue for a single agent or multiple agents for a given task

**← Previous** [Stage 04](../04-Model-Providers) · **Next →** [Stage 06 · Evaluation](../06-Evaluation)
