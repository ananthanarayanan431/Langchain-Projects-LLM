"""Step 3: use a server-provided prompt, and lock the server down to read-only.

* Prompts let the server author ship good instructions ("weekly review") to every client.
* Least privilege: with NOTES_READ_ONLY=1 the write tools do not exist at all, so even a
  prompt-injected model cannot add or change data. Removing a tool beats asking nicely.

Run:  uv run 03_prompts_and_read_only.py
"""

import asyncio

from langchain.agents import create_agent

from llm_config import get_chat_model
from mcp_client import make_client


async def tool_names(client) -> list[str]:
    return sorted(t.name for t in await client.get_tools())


async def weekly_review(model, client) -> str:
    tools = await client.get_tools()
    messages = await client.get_prompt("notes", "weekly_review", arguments={"focus": "deadlines"})
    agent = create_agent(model, tools)
    result = await agent.ainvoke({"messages": messages})
    return result["messages"][-1].text


async def demo() -> None:
    print("Full access tools: ", await tool_names(make_client()))
    read_only = make_client(read_only=True)
    print("Read-only tools:   ", await tool_names(read_only))
    print("\nWeekly review (read-only server):\n" + await weekly_review(get_chat_model(), read_only))


def main() -> None:
    asyncio.run(demo())


if __name__ == "__main__":
    main()
