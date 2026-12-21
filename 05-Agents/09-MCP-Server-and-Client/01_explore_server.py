"""Step 1: talk to the MCP server WITHOUT any LLM, to see what it offers.

This is what every MCP client does when it connects: discover the tools (with their JSON
schemas), the resources and the prompts. No API key needed.

Run:  uv run 01_explore_server.py
"""

import asyncio

from mcp_client import make_client


async def explore(client) -> None:
    tools = await client.get_tools()
    print("TOOLS")
    for t in tools:
        print(f"  {t.name}{list(t.args_schema['properties'])}: {t.description}")

    add_task = next(t for t in tools if t.name == "add_task")
    result = await add_task.ainvoke({"title": "Try MCP", "priority": "high"})
    # MCP returns a list of content blocks; text blocks hold the tool's JSON output
    print("\nCalling add_task directly ->", " ".join(b["text"] for b in result if b.get("type") == "text"))

    print("\nRESOURCE tasks://open")
    for blob in await client.get_resources("notes", uris="tasks://open"):
        print(blob.as_string())

    print("PROMPT weekly_review")
    for message in await client.get_prompt("notes", "weekly_review", arguments={"focus": "work"}):
        print(f"  [{message.type}] {message.content}")


def main() -> None:
    asyncio.run(explore(make_client()))


if __name__ == "__main__":
    main()
