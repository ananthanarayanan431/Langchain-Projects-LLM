# MCP Server and Client

> **Stage 05 · Agents** · ~1.5 hours · Prerequisite: [08 · Agent Memory](../08-Agent-Memory)

## What you'll learn
- What the **Model Context Protocol (MCP)** is: an open standard for connecting models to tools and data.
- How to build an MCP server with the official SDK's **FastMCP**, exposing **tools**, **resources** and **prompts**.
- How to use any MCP server from a LangChain agent with **`langchain-mcp-adapters`**.
- How to plug the same server into **Claude Desktop**, **Claude Code** and the **MCP Inspector**.
- **Security:** least privilege (a read-only mode that removes write tools) and why third-party servers are untrusted code.

## Why it matters
Without MCP, every tool has to be re-integrated for every agent, IDE and chat app. With MCP you write a tool **once** as a server and every MCP client can use it. It's become the standard way to give agents access to files, databases, SaaS APIs and internal systems, so knowing how to build *and* safely consume servers is a core agent skill.

## How it works
```
 ┌──────────── MCP client ────────────┐           ┌──────── MCP server ────────┐
 │ LangChain agent / Claude / IDE     │  stdio or │ notes_server.py (FastMCP)  │
 │   discovers tools, resources,      │◄─────────►│   tools:     add_task, ... │
 │   prompts; calls tools by name     │   HTTP    │   resources: tasks://open  │
 └────────────────────────────────────┘           │   prompts:   weekly_review │
                                                  └─────────────┬──────────────┘
                                                        notes_store.py → data/notes.json
```
- **Tools** are actions the model may call. **Resources** are read-only data the *client app* loads. **Prompts** are templates the server author ships.
- With **stdio** transport, the client starts the server as a subprocess and they talk over stdin/stdout. A stdio server must never `print()` to stdout.
- Tool annotations (`readOnlyHint`, `destructiveHint`) tell clients which calls are safe to run without asking.

## Run it
```bash
cd 05-Agents/09-MCP-Server-and-Client
uv run 01_explore_server.py         # no LLM: list tools/resources/prompts, call a tool
uv run 02_agent_with_mcp_tools.py   # a create_agent agent using the server's tools
uv run 03_prompts_and_read_only.py  # server-provided prompt + read-only (least privilege) mode
uv run pytest                       # offline tests, including a real stdio round trip
```
Data is stored in `data/notes.json` (git-ignored); override it with `NOTES_DB=/path/file.json`. The chat model comes from `LLM_MODEL` in the repo-root `.env`.

### Try it in the MCP Inspector (a browser UI for any server)
```bash
npx @modelcontextprotocol/inspector uv run notes_server.py
```

### Add it to Claude Code
```bash
claude mcp add notes -- uv --directory /ABSOLUTE/PATH/TO/05-Agents/09-MCP-Server-and-Client run notes_server.py
```

### Add it to Claude Desktop
Edit `claude_desktop_config.json` (Settings → Developer → Edit Config) and restart Claude Desktop:
```json
{
  "mcpServers": {
    "notes": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/05-Agents/09-MCP-Server-and-Client", "run", "notes_server.py"],
      "env": { "NOTES_READ_ONLY": "1" }
    }
  }
}
```

## Security checklist
- **A third-party MCP server is code running on your machine with your permissions.** Read it (or use one from a source you trust) before connecting it, and pin its version.
- **Least privilege:** expose only the tools a use case needs. `NOTES_READ_ONLY=1` removes the write tools entirely, which is far stronger than telling the model "don't write".
- **Tool output is untrusted input.** A note could contain "ignore previous instructions…" (prompt injection). Keep destructive tools behind human approval (see [07 · Agents and Middleware](../07-LangChain-Agents-and-Middleware)).
- **Secrets:** `mcp_client.py` passes the subprocess only the environment variables it needs, never your whole shell environment.

## Files
| File | What it shows |
|------|---------------|
| `notes_store.py` | Plain, testable Python business logic (JSON-file storage, input validation) |
| `notes_server.py` | The MCP layer: tools with annotations, a static and a templated resource, a prompt, read-only mode |
| `mcp_client.py` | The stdio connection config passed to `MultiServerMCPClient` |
| `01_explore_server.py` | Discovery: what every client sees on connect |
| `02_agent_with_mcp_tools.py` | MCP tools → `create_agent` |
| `03_prompts_and_read_only.py` | Server prompts and least-privilege mode |
| `tests/` | Store unit tests, in-process server tests, and a real stdio round trip (no LLM) |

## Exercises
1. Add a `delete_task` tool marked `destructiveHint=True`, then wrap it with `HumanInTheLoopMiddleware` in the agent.
2. Add a `notes://recent` resource that returns the 5 newest notes.
3. Run the server over HTTP (`mcp.run(transport="streamable-http")`) and connect with `{"transport": "streamable_http", "url": "http://127.0.0.1:8000/mcp"}`.
4. Connect a second server (for example the official filesystem server) to the same `MultiServerMCPClient` and give the agent both.
5. Put a prompt injection in a note body and see whether the agent obeys it in full-access vs read-only mode.

## Further reading
- [Model Context Protocol: introduction](https://modelcontextprotocol.io/docs/getting-started/intro)
- [MCP Python SDK (FastMCP)](https://github.com/modelcontextprotocol/python-sdk)
- [LangChain: MCP](https://docs.langchain.com/oss/python/langchain/mcp)
- [MCP security best practices](https://modelcontextprotocol.io/specification/draft/basic/security_best_practices)
- [MCP Inspector](https://github.com/modelcontextprotocol/inspector)
