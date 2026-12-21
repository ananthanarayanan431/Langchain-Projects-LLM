"""Step 2: give the server's tools to a LangChain agent.

The agent does not know or care that the tools live in another process: the adapter
turns each MCP tool into a normal LangChain tool. Swap in any MCP server (GitHub,
filesystem, databases...) the same way.

Run:  uv run 02_agent_with_mcp_tools.py
"""

import asyncio

from langchain.agents import create_agent

from llm_config import get_chat_model
from mcp_client import make_client

REQUEST = (
    "Add a high-priority task 'Renew passport' due 2027-01-15, save a note titled "
    "'Passport' saying the photo booth is on Main Street, then tell me all my open tasks."
)


async def run(model, client, request: str = REQUEST) -> str:
    tools = await client.get_tools()
    agent = create_agent(model, tools, system_prompt="You manage the user's notes and tasks. Be concise.")
    result = await agent.ainvoke({"messages": [{"role": "user", "content": request}]})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []) or []:
            print(f"  -> {call['name']}({call['args']})")
    return result["messages"][-1].text


def main() -> None:
    print(asyncio.run(run(get_chat_model(), make_client())))


if __name__ == "__main__":
    main()
