"""Step 1: LangChain 1.x `create_agent`: the agent loop you wrote by hand, in one call.

Remember `run_agent` from 01-Foundations/07? `create_agent` is that same loop
(model -> tools -> model ... -> answer), built on LangGraph, so you also get streaming,
checkpoints and middleware. It replaces the legacy `initialize_agent` / `AgentExecutor`
used in 05-Agents/01-ReAct-Agent and 02-Code-Interpreter-Agent.

    hand-written loop (01-Foundations/07)      create_agent
    ───────────────────────────────────────    ─────────────────────────────
    SystemMessage(SYSTEM_PROMPT)               system_prompt="..."
    model.bind_tools(tools)                    tools=[...]
    for step in range(max_steps)               recursion_limit / ModelCallLimitMiddleware
    try/except around tool.invoke              built in (+ ToolRetryMiddleware)

Run:  uv run 01_create_agent_basics.py
"""

from langchain.agents import create_agent

from llm_config import get_chat_model
from tools import UserContext, get_weather, search_docs

SYSTEM_PROMPT = "You are a helpful study assistant. Use tools for weather and course notes. Be brief."


def build_agent(model):
    return create_agent(model, tools=[get_weather, search_docs], system_prompt=SYSTEM_PROMPT, context_schema=UserContext)


def ask(agent, question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, context=UserContext())
    return result["messages"][-1].text


def main() -> None:
    agent = build_agent(get_chat_model())
    print(agent.get_graph().draw_mermaid())  # yes, it really is a LangGraph graph

    question = "What's the weather in London, and what do my notes say about middleware?"
    for update in agent.stream({"messages": [{"role": "user", "content": question}]},
                               context=UserContext(), stream_mode="updates"):
        for node, change in update.items():
            if change and "messages" in change:
                msg = change["messages"][-1]
                print(f"[{node}]", msg.tool_calls or msg.text)


if __name__ == "__main__":
    main()
