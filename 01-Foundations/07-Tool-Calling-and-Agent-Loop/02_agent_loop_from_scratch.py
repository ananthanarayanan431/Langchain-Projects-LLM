"""Step 2: write the agent loop yourself (about 40 lines) before using a framework.

An "agent" is only this loop:
    while not done:
        ask the model (with tools)
        if it requested tools -> run them, append results, loop again
        else -> that reply is the final answer

The two safety lines every agent needs come first: a step limit and errors-as-data.
Once you have written this, LangChain's `create_agent` (05-Agents) holds no mysteries.

Run:  uv run 02_agent_loop_from_scratch.py
"""

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from llm_config import get_chat_model
from tools import ALL_TOOLS

SYSTEM_PROMPT = (
    "You are a precise assistant. Use the tools for weather and for any arithmetic; "
    "never do maths in your head. If a tool returns an error, fix your input and retry."
)


def run_agent(model, question: str, tools=ALL_TOOLS, max_steps: int = 6, verbose: bool = True) -> str:
    tools_by_name = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]

    for step in range(1, max_steps + 1):  # safety line 1: never loop forever
        reply = model_with_tools.invoke(messages)
        messages.append(reply)

        if not reply.tool_calls:  # no tool requested -> final answer
            return reply.text

        for call in reply.tool_calls:
            tool = tools_by_name.get(call["name"])
            try:  # safety line 2: a failing tool must not crash the loop
                result = tool.invoke(call["args"]) if tool else f"Error: unknown tool {call['name']}"
            except Exception as exc:
                result = f"Error: {exc}"
            if verbose:
                print(f"[step {step}] {call['name']}({call['args']}) -> {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return f"Stopped after {max_steps} steps without a final answer."


def main() -> None:
    question = (
        "Compare the weather in Chennai and London. How many degrees warmer is Chennai, "
        "and what is Chennai's temperature in Fahrenheit?"
    )
    print("\nAnswer:", run_agent(get_chat_model(), question))


if __name__ == "__main__":
    main()
